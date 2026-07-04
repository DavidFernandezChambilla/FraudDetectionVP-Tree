# -*- coding: utf-8 -*-



import os
import json
import time
import pickle
import heapq
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_recall_curve,
    f1_score, confusion_matrix, ConfusionMatrixDisplay,
)

# ============================================================
# CONFIGURACIÓN — AJUSTA ESTAS RUTAS A TU COMPUTADORA
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
PROC_DIR = os.path.join(BASE_DIR, "procesado")
os.makedirs(PROC_DIR, exist_ok=True)

RANDOM_SEED = 42
K_VECINOS = 15
LEAF_SIZE = 30
CHUNKSIZE = 1_000_000

# Cuántos puntos de entrenamiento usar para construir el VP-Tree final.
# None = usar TODO el historial de entrenamiento (~7.1M puntos).
MAX_TRAIN_PARA_ARBOL = None

# Tamaño de la muestra de evaluación (se toma con la TASA REAL de fraude).
# Con el árbol completo (~7.1M puntos) cada consulta puede tardar
# ~80-130 ms (ver la sección 6 de escalabilidad), así que:
#   N_EVAL=5,000   -> unos 7-11 minutos, ya es una muestra confiable
#   N_EVAL=30,000  -> puede tomar 40-65 minutos
# Súbelo solo si tienes tiempo/paciencia; 5,000-10,000 alcanza para
# estimar AUC-ROC/AUC-PR de forma estable.
N_EVAL = 5_000

np.random.seed(RANDOM_SEED)
rng_global = np.random.default_rng(RANDOM_SEED)

FEATURE_NAMES = [
    "log_amount", "amount_zscore", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "is_weekend", "has_error", "is_online", "use_chip_swipe", "use_chip_chip",
    "merchant_freq_log", "merchant_rare", "has_chip", "card_on_dark_web",
    "credit_limit", "current_age", "yearly_income", "total_debt",
    "credit_score", "debt_to_income",
]

X_CACHE = os.path.join(PROC_DIR, "X_full_unificado.npy")
Y_CACHE = os.path.join(PROC_DIR, "y_full_unificado.npy")

# %%
# ------------------------------------------------------------
# 1. Insumos: estadísticas por transacción SIN fuga temporal (paso 00)
#    o estadísticas globales (paso 01) como fallback.
# ------------------------------------------------------------
_hist_client_path   = os.path.join(PROC_DIR, "client_stats_historicas.pkl")
_hist_merchant_path = os.path.join(PROC_DIR, "merchant_freq_historica.pkl")

_USE_CAUSAL_STATS = os.path.exists(_hist_client_path) and os.path.exists(_hist_merchant_path)

if _USE_CAUSAL_STATS:
    # Estadísticas CAUSALES: prior_mean/std/count calculados solo con
    # transacciones ANTERIORES en el tiempo -> sin fuga temporal.
    print("[INFO] Usando estadísticas CAUSALES sin fuga temporal "
          "(client_stats_historicas.pkl + merchant_freq_historica.pkl)")
    with open(_hist_client_path, "rb") as f:
        _client_hist = pickle.load(f)   # tx_id -> (prior_mean, prior_std, prior_count)
    with open(_hist_merchant_path, "rb") as f:
        _merchant_hist = pickle.load(f) # tx_id -> prior_merchant_count
    # Placeholders globales puestos a None para detectar usos accidentales
    client_mean = client_std = merchant_count = None
else:
    # Fallback: estadísticas GLOBALES del script 01 (incluyen fuga temporal).
    # Ejecuta 00_stats_historicas.py para eliminar esta limitación.
    print("[AVISO] 00_stats_historicas.py no se ha ejecutado. "
          "Se usarán estadísticas GLOBALES (con posible fuga temporal).")
    with open(os.path.join(PROC_DIR, "client_stats.pkl"), "rb") as f:
        cstats = pickle.load(f)
    with open(os.path.join(PROC_DIR, "merchant_count.pkl"), "rb") as f:
        merchant_count = pickle.load(f)
    client_mean = {k: cstats["sum"][k] / cstats["count"][k] for k in cstats["sum"]}
    client_std = {}
    for k in cstats["sum"]:
        n_k = cstats["count"][k]
        mean_k = client_mean[k]
        var_k = cstats["sumsq"][k] / n_k - mean_k ** 2
        client_std[k] = np.sqrt(max(var_k, 1e-6))
    _client_hist = _merchant_hist = None

with open(os.path.join(DATA_DIR, "train_fraud_labels.json")) as f:
    labels = json.load(f)["target"]
labels = {int(k): 1 if v == "Yes" else 0 for k, v in labels.items()}
n_fraud_real = sum(labels.values())
print(f"Transacciones etiquetadas: {len(labels):,}")
print(f"Fraude real: {n_fraud_real:,} ({n_fraud_real/len(labels)*100:.3f}%) "
      f"<- ESTA es la tasa que hay que respetar al evaluar")

cards = pd.read_csv(os.path.join(DATA_DIR, "cards_data.csv"))
cards["has_chip"] = (cards["has_chip"] == "YES").astype(int)
cards["card_on_dark_web"] = (cards["card_on_dark_web"] == "Yes").astype(int)
cards["credit_limit"] = cards["credit_limit"].str.replace("$", "", regex=False).astype(float)
card_credit_limit = dict(zip(cards["id"], cards["credit_limit"]))
card_has_chip = dict(zip(cards["id"], cards["has_chip"]))
card_dark_web = dict(zip(cards["id"], cards["card_on_dark_web"]))

users = pd.read_csv(os.path.join(DATA_DIR, "users_data.csv"))
for col in ["yearly_income", "total_debt"]:
    users[col] = users[col].str.replace("$", "", regex=False).astype(float)
user_age = dict(zip(users["id"], users["current_age"]))
user_income = dict(zip(users["id"], users["yearly_income"]))
user_debt = dict(zip(users["id"], users["total_debt"]))
user_score = dict(zip(users["id"], users["credit_score"]))
user_dti = {
    i: (user_debt[i] / user_income[i] if user_income.get(i, 0) else 0.0)
    for i in users["id"]
}

# %%
# ------------------------------------------------------------
# 2. Construcción de features RICAS, en chunks, SOLO para las filas
#    con etiqueta conocida (~8.9M de las 13.3M transacciones).
#    Si ya se corrió antes, se reutiliza el cache en disco.
# ------------------------------------------------------------
if os.path.exists(X_CACHE) and os.path.exists(Y_CACHE):
    print("Cargando features desde cache en disco...")
    X_full = np.load(X_CACHE)
    y_full = np.load(Y_CACHE)
else:
    t0 = time.time()
    feat_chunks, y_chunks = [], []
    n_read = n_kept = 0

    for chunk in pd.read_csv(
        os.path.join(DATA_DIR, "transactions_data.csv"), chunksize=CHUNKSIZE
    ):
        n_read += len(chunk)
        mask = chunk["id"].isin(labels)
        if not mask.any():
            print(f"{n_read:,} leídas | 0 etiquetadas en este chunk")
            continue
        c = chunk[mask]

        amt = c["amount"].str.replace("$", "", regex=False).astype(float)
        date = pd.to_datetime(c["date"])
        hour = date.dt.hour.values
        dow = date.dt.dayofweek.values

        if _USE_CAUSAL_STATS:
            # Estadísticas CAUSALES: por transaction_id -> sin fuga temporal
            tx_ids = c["id"].values
            cmean  = np.array([_client_hist.get(i, (0.0, 1.0, 0))[0] for i in tx_ids], dtype=float)
            cstd   = np.array([_client_hist.get(i, (0.0, 1.0, 0))[1] for i in tx_ids], dtype=float)
            mfreq  = np.array([float(_merchant_hist.get(i, 0)) + 1.0  for i in tx_ids])
        else:
            # Fallback: estadísticas globales (por client_id / merchant_id)
            cmean  = c["client_id"].map(client_mean).fillna(0.0).values
            cstd   = c["client_id"].map(client_std).fillna(1.0).values
            mfreq  = c["merchant_id"].map(merchant_count).fillna(1).values

        feats = np.column_stack([
            np.sign(amt.values) * np.log1p(np.abs(amt.values)),          # log_amount
            (amt.values - cmean) / cstd,                                  # amount_zscore
            np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24), # hour_sin/cos
            np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),     # dow_sin/cos
            (dow >= 5).astype(float),                                     # is_weekend
            c["errors"].notna().astype(float).values,                     # has_error
            (c["use_chip"] == "Online Transaction").astype(float).values, # is_online
            (c["use_chip"] == "Swipe Transaction").astype(float).values,  # use_chip_swipe
            (c["use_chip"] == "Chip Transaction").astype(float).values,   # use_chip_chip
            np.log1p(mfreq),                                              # merchant_freq_log
            (mfreq < 5).astype(float),                                    # merchant_rare
            c["card_id"].map(card_has_chip).fillna(0).values,             # has_chip
            c["card_id"].map(card_dark_web).fillna(0).values,             # card_on_dark_web
            c["card_id"].map(card_credit_limit).fillna(0).values,         # credit_limit
            c["client_id"].map(user_age).fillna(0).values,                # current_age
            c["client_id"].map(user_income).fillna(0).values,             # yearly_income
            c["client_id"].map(user_debt).fillna(0).values,               # total_debt
            c["client_id"].map(user_score).fillna(0).values,              # credit_score
            c["client_id"].map(user_dti).fillna(0).values,                # debt_to_income
        ]).astype(np.float32)

        feat_chunks.append(feats)
        y_chunks.append(c["id"].map(labels).values.astype(np.int8))

        n_kept += len(c)
        print(f"{n_read:,} leídas | {n_kept:,} etiquetadas acumuladas "
              f"| {time.time()-t0:.1f}s")

    X_full = np.vstack(feat_chunks)
    y_full = np.concatenate(y_chunks)
    del feat_chunks, y_chunks

    np.save(X_CACHE, X_full)
    np.save(Y_CACHE, y_full)
    print(f"Features guardadas en cache ({time.time()-t0:.1f}s total)")

print("Shape:", X_full.shape,
      f"| fraude: {y_full.sum():,} ({y_full.mean()*100:.3f}%)")

# %%
# ------------------------------------------------------------
# 3. Estandarizar y dividir train/test RESPETANDO la tasa real
#    (train_test_split con stratify mantiene la proporción 0.15%
#    tanto en train como en test; a diferencia del script 03, aquí
#    NO se sobremuestrea antes de partir).
# ------------------------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_full)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_full, test_size=0.2, stratify=y_full, random_state=RANDOM_SEED
)
print("train:", X_train.shape, f"({y_train.mean()*100:.3f}% fraude) | "
      "test:", X_test.shape, f"({y_test.mean()*100:.3f}% fraude)")

if MAX_TRAIN_PARA_ARBOL is not None and len(X_train) > MAX_TRAIN_PARA_ARBOL:
    idx_sub = rng_global.choice(len(X_train), MAX_TRAIN_PARA_ARBOL, replace=False)
    X_train_tree, y_train_tree = X_train[idx_sub], y_train[idx_sub]
else:
    X_train_tree, y_train_tree = X_train, y_train
print(f"Puntos usados para construir el VP-Tree final: {len(X_train_tree):,}")

# %%
# ------------------------------------------------------------
# 3b. REDUCCIÓN DE DIMENSIONALIDAD — PCA
#
#    PROBLEMA: Con 21 dimensiones, las distancias en el espacio de
#    alta dimensión tienden a converger (la diferencia entre la
#    distancia al vecino más cercano y al más lejano se hace cada
#    vez más pequeña). Esto debilita la desigualdad triangular y
#    obliga al VP-Tree a explorar muchas más ramas, acercándose
#    a la complejidad O(n) de la fuerza bruta.
#
#    SOLUCIÓN: PCA proyecta las 21 features a un espacio de menor
#    dimensión preservando la varianza máxima. El número de
#    componentes se elige con el criterio del "codo": el punto a
#    partir del cual añadir más componentes apenas aporta varianza.
#
#    IMPORTANTE para el VP-Tree:
#    - La distancia Euclidiana en el espacio PCA preserva
#      aproximadamente el orden de distancias del espacio original
#      (teorema de Johnson-Lindenstrauss), por lo que el VP-Tree
#      sigue siendo conceptualmente correcto.
#    - Se ajusta el PCA SOLO sobre X_train (sin ver X_test) para
#      evitar fuga de información entre conjuntos.
# ------------------------------------------------------------
N_COMPONENTS_SCAN = [5, 7, 8, 10, 13, 21]  # dimensiones a comparar

# Ajustar PCA completo sobre el conjunto de entrenamiento
pca_full = PCA(n_components=min(21, X_train.shape[1]),
               random_state=RANDOM_SEED)
pca_full.fit(X_train)

evr = pca_full.explained_variance_ratio_
cum_evr = np.cumsum(evr)

print("\nVarianza explicada acumulada por componentes PCA:")
for n in N_COMPONENTS_SCAN:
    if n <= len(cum_evr):
        print(f"  {n:>3} componentes -> {cum_evr[n-1]*100:.2f}% de varianza explicada")

# Graficar varianza explicada (útil para la tesis)
plt.figure(figsize=(7, 4))
plt.bar(range(1, len(evr)+1), evr * 100, alpha=0.7, label="Individual")
plt.plot(range(1, len(evr)+1), cum_evr * 100, marker="o",
         color="red", label="Acumulada")
plt.axhline(95, color="gray", linestyle="--", alpha=0.6, label="95% varianza")
plt.xlabel("Componente principal")
plt.ylabel("Varianza explicada (%)")
plt.title("PCA: varianza explicada por componente")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PROC_DIR, "pca_varianza_explicada.png"), dpi=150)
plt.show()

# Selección automática: mínimo n_components que explica >= 95% de varianza,
# con un máximo de 13 (mitad del espacio original) para preservar ventaja
# del VP-Tree sobre fuerza bruta.
N_PCA = int(np.searchsorted(cum_evr, 0.95)) + 1
N_PCA = min(N_PCA, 13)  # tope: no usar más de 13 componentes
print(f"\nN_PCA seleccionado automáticamente: {N_PCA} "
      f"(varianza explicada: {cum_evr[N_PCA-1]*100:.2f}%)")

# Proyectar train y test al espacio reducido
pca = PCA(n_components=N_PCA, random_state=RANDOM_SEED)
X_train_pca = pca.fit_transform(X_train)   # ajuste SOLO en train
X_test_pca  = pca.transform(X_test)        # aplicar misma proyección a test
print(f"Shape reducido -> train: {X_train_pca.shape} | test: {X_test_pca.shape}")

# Subconjunto para el árbol (igual que X_train_tree pero en espacio PCA)
if MAX_TRAIN_PARA_ARBOL is not None and len(X_train_pca) > MAX_TRAIN_PARA_ARBOL:
    X_train_tree_pca = X_train_pca[idx_sub]   # reutiliza idx_sub de sección 3
else:
    X_train_tree_pca = X_train_pca

# %%
# ------------------------------------------------------------
# 4. VP-Tree con soporte de distancia PONDERADA
#
#    Para resolver el "Efecto de Personalización Absoluta" (las
#    variables demográficas estáticas del cliente hacen que el VP-Tree
#    prefiera siempre las transacciones del MISMO cliente como vecinos,
#    ignorando el comportamiento de fraude de otros clientes similares)
#    se añade soporte de pesos por dimensión.
#
#    TRUCO EFICIENTE: en vez de cambiar el cálculo de la norma, se
#    pre-transforma X internamente: X_w = X * sqrt(w). Con este cambio
#    la norma Euclidiana estándar ||X_w[i] - target_w|| equivale
#    exactamente a la distancia Euclidiana ponderada:
#       d_w(a,b) = sqrt( sum_i w_i * (a_i - b_i)^2 )
#    La desigualdad triangular se preserva siempre que w_i >= 0.
# ------------------------------------------------------------
class VPTree:
    def __init__(self, leaf_size=30, n_candidates=5, n_sample=50,
                 weights=None, random_state=42):
        """
        Parámetros
        ----------
        weights : array-like de longitud n_features, opcional
            Peso w_i >= 0 por dimensión. El árbol opera en el espacio
            re-escalado X * sqrt(w), equivalente a la distancia ponderada
            d_w(a,b) = sqrt(sum w_i*(a_i-b_i)^2).
            None = todos los pesos 1 (Euclidiana estándar).
        """
        self.leaf_size = leaf_size
        self.n_candidates = n_candidates
        self.n_sample = n_sample
        self.weights = weights
        self.rng = np.random.default_rng(random_state)

    def fit(self, X):
        if self.weights is not None:
            sw = np.sqrt(np.asarray(self.weights, dtype=np.float32))
            self.X = X * sw          # espacio re-escalado, O(n*d)
            self._sqrt_w = sw
        else:
            self.X = X
            self._sqrt_w = None
        idxs = np.arange(len(self.X))
        self.root = self._build(idxs)
        return self

    def _build(self, idxs):
        if len(idxs) <= self.leaf_size:
            return {"leaf": True, "idxs": idxs}

        # Heurística de Yianilos: elegir el candidato con mayor varianza
        # de distancias hacia una muestra del subconjunto actual.
        n_cand = min(len(idxs), self.n_candidates)
        n_samp = min(len(idxs), self.n_sample)

        candidates = self.rng.choice(idxs, n_cand, replace=False)
        sample     = self.rng.choice(idxs, n_samp, replace=False)

        best_vp, best_var = None, -1.0
        for cand in candidates:
            d_cand = np.linalg.norm(self.X[sample] - self.X[cand], axis=1)
            var_cand = np.var(d_cand)
            if var_cand > best_var:
                best_var, best_vp = var_cand, cand

        vp   = best_vp
        rest = idxs[idxs != vp]
        d    = np.linalg.norm(self.X[rest] - self.X[vp], axis=1)
        mu   = np.median(d)
        inside  = rest[d <= mu]
        outside = rest[d >  mu]
        if len(inside) == 0 or len(outside) == 0:
            return {"leaf": True, "idxs": idxs}
        return {
            "leaf": False, "vp": vp, "mu": mu,
            "inside":  self._build(inside),
            "outside": self._build(outside),
        }

    def _transform_target(self, target):
        """Aplica la misma transformación sqrt(w) al vector de consulta."""
        if self._sqrt_w is not None:
            return target * self._sqrt_w
        return target

    def query(self, target, k=10):
        t = self._transform_target(target)
        heap = []
        self._search(self.root, t, k, heap)
        heap.sort(key=lambda x: -x[0])
        return [(idx, -negd) for negd, idx in heap]

    def _search(self, node, target, k, heap):
        if node["leaf"]:
            idxs  = node["idxs"]
            dists = np.linalg.norm(self.X[idxs] - target, axis=1)
            for i, d in zip(idxs, dists):
                self._push(heap, k, i, d)
            return
        vp, mu = node["vp"], node["mu"]
        d = np.linalg.norm(self.X[vp] - target)
        self._push(heap, k, vp, d)
        tau = -heap[0][0] if len(heap) == k else np.inf
        if d < mu:
            if d - tau <= mu:
                self._search(node["inside"],  target, k, heap)
            tau = -heap[0][0] if len(heap) == k else np.inf
            if d + tau >= mu:
                self._search(node["outside"], target, k, heap)
        else:
            if d + tau >= mu:
                self._search(node["outside"], target, k, heap)
            tau = -heap[0][0] if len(heap) == k else np.inf
            if d - tau <= mu:
                self._search(node["inside"],  target, k, heap)

    @staticmethod
    def _push(heap, k, idx, d):
        if len(heap) < k:
            heapq.heappush(heap, (-d, idx))
        elif d < -heap[0][0]:
            heapq.heapreplace(heap, (-d, idx))


def brute_force_query(X, target, k):
    d = np.linalg.norm(X - target, axis=1)
    idx = np.argpartition(d, k)[:k]
    return idx


# %%
# ------------------------------------------------------------
# 4b. DEFINICIÓN DE LOS TRES ESPACIOS MÉTRICOS
#
#   Las features tienen dos grupos según si son dinámicas (cambian por
#   transacción) o estáticas (iguales para todas las transacciones del
#   mismo cliente). Mezclarlas sin ponderar provoca el "Efecto de
#   Personalización Absoluta": la distancia en las dimensiones estáticas
#   es 0 para transacciones del mismo cliente, lo que hace que el VP-Tree
#   siempre devuelva transacciones del propio cliente como vecinos, y
#   el primer fraude de un cliente limpio no se detecta nunca.
#
#   Se implementan y comparan tres configuraciones:
#     FULL     : todas las 21 features, pesos iguales (comportamiento previo)
#     CONDUCTUAL: solo las 13 features dinámicas; excluye demográficas estáticas
#     HIBRIDO  : las 21 features con pesos reducidos (0.1x) en demográficas,
#                dejando que los patrones de comportamiento dominen
# ------------------------------------------------------------
_N_FEAT = X_train.shape[1]     # 21 features

# Índices según FEATURE_NAMES (0-indexed)
_IDX_BEHAVIORAL = list(range(13))    # 0-12: log_amount .. merchant_rare
_IDX_STATIC     = list(range(13, _N_FEAT))  # 13-20: has_chip .. debt_to_income

# Espacio CONDUCTUAL: máscara booleana que anula dimensiones estáticas
_MASK_CONDUCTUAL = np.zeros(_N_FEAT, dtype=np.float32)
_MASK_CONDUCTUAL[_IDX_BEHAVIORAL] = 1.0

# Espacio HÍBRIDO: dimensiones dinámicas con peso 1.0, estáticas con 0.1
_W_HIBRIDO = np.ones(_N_FEAT, dtype=np.float32)
_W_HIBRIDO[_IDX_STATIC] = 0.1

# Cada entrada: (pesos, X_train_override, X_test_override)
# Si X_train_override es None -> usa X_train_tree / X_test por defecto
ESPACIOS_METRICOS = {
    "FULL (sin ponderar)":               (None,              None,              None),
    "CONDUCTUAL (solo dinámicas)":       (_MASK_CONDUCTUAL,  None,              None),
    "HÍBRIDO (dinámicas×1, estáticas×0.1)": (_W_HIBRIDO,  None,              None),
    f"PCA ({N_PCA} componentes)": (None, X_train_tree_pca,  X_test_pca),
}

# %%
# ------------------------------------------------------------
# 5. Validar correctitud del VP-Tree con Yianilos: debe dar los MISMOS
#    vecinos que fuerza bruta (algoritmo exacto, no aproximado)
# ------------------------------------------------------------
from sklearn.neighbors import NearestNeighbors

tree_check = VPTree(leaf_size=LEAF_SIZE, random_state=RANDOM_SEED).fit(X_train_tree)

n_check = 100
check_idx = rng_global.choice(len(X_test), n_check, replace=False)
nn_bf = NearestNeighbors(n_neighbors=K_VECINOS, algorithm="brute").fit(X_train_tree)
_, bf_neighbors = nn_bf.kneighbors(X_test[check_idx])

coincidencias = []
for pos, qi in enumerate(check_idx):
    vp_result = tree_check.query(X_test[qi], k=K_VECINOS)
    vp_set = set(idx for idx, _ in vp_result)
    coincidencias.append(len(vp_set & set(bf_neighbors[pos])) / K_VECINOS)

print(f"Coincidencia VP-Tree vs fuerza bruta: {np.mean(coincidencias)*100:.1f}% "
      f"(debe ser 100%)")

# %%
# ------------------------------------------------------------
# 6. Escalabilidad UNIFICADA: una sola curva desde 1,000 hasta el
#    total de puntos de entrenamiento (~7.1M si MAX_TRAIN_PARA_ARBOL
#    = None), con ~20 features (punto intermedio entre 03 y 04)
# ------------------------------------------------------------
K = K_VECINOS
n_queries = 20
max_n = len(X_train_tree)
Ns = sorted(set(
    n for n in [1_000, 10_000, 100_000, 1_000_000, 5_000_000, max_n] if n <= max_n
))

resultados_escala = []
for N in Ns:
    idx_n = rng_global.choice(max_n, N, replace=False)
    Xn = X_train_tree[idx_n]

    t0 = time.time()
    t_n = VPTree(leaf_size=LEAF_SIZE, random_state=RANDOM_SEED).fit(Xn)
    build_t = time.time() - t0

    query_idx = rng_global.choice(N, n_queries, replace=False)

    t0 = time.time()
    for qi in query_idx:
        t_n.query(Xn[qi], k=K)
    vp_time = (time.time() - t0) / n_queries

    t0 = time.time()
    for qi in query_idx:
        brute_force_query(Xn, Xn[qi], K)
    bf_time = (time.time() - t0) / n_queries

    resultados_escala.append((N, vp_time, bf_time, build_t))
    print(f"N={N:>10,} | build={build_t:7.1f}s | VP-Tree={vp_time*1000:8.3f} ms/q "
          f"| Fuerza bruta={bf_time*1000:8.3f} ms/q | speedup={bf_time/vp_time:.2f}x")

Ns_plot = [r[0] for r in resultados_escala]
vp_ms = [r[1] * 1000 for r in resultados_escala]
bf_ms = [r[2] * 1000 for r in resultados_escala]

plt.figure(figsize=(8, 5))
plt.plot(Ns_plot, vp_ms, marker="o", label="VP-Tree")
plt.plot(Ns_plot, bf_ms, marker="o", label="Fuerza bruta")
plt.xscale("log")
plt.yscale("log")
plt.xlabel("N (tamaño del dataset, escala log)")
plt.ylabel("Tiempo por consulta (ms, escala log)")
plt.title(f"Escalabilidad unificada VP-Tree vs Fuerza bruta ({X_full.shape[1]} features)")
plt.legend()
plt.grid(alpha=0.3, which="both")
plt.tight_layout()
plt.savefig(os.path.join(PROC_DIR, "escalabilidad_unificada.png"), dpi=150)
plt.show()

# %%
# ------------------------------------------------------------
# 7. Construir los tres VP-Trees FINALES y comparar AUC-PR entre espacios
#    Esta es la contribución central: demostrar que el espacio conductual
#    (sin variables demográficas estáticas) detecta mejor el fraude al
#    no privilegiar siempre las transacciones del propio cliente.
# ------------------------------------------------------------
def _evaluar_espacio(X_tr, y_tr, X_te, y_te, weights, eval_idx, nombre,
                     X_tr_override=None, X_te_override=None):
    """
    Construye un VP-Tree y evalúa AUC-ROC / AUC-PR.
    Si X_tr_override / X_te_override se proporcionan (caso PCA), el árbol
    se construye sobre esas matrices en lugar de X_tr / X_te.
    """
    X_fit  = X_tr_override if X_tr_override is not None else X_tr
    X_eval = X_te_override if X_te_override is not None else X_te

    t0 = time.time()
    arbol = VPTree(leaf_size=LEAF_SIZE, weights=weights,
                   random_state=RANDOM_SEED).fit(X_fit)
    build_s = time.time() - t0
    print(f"  [{nombre}] árbol construido en {build_s:.1f}s "
          f"({X_fit.shape[1]}D)")

    s_pond = []
    t0 = time.time()
    for n_done, i in enumerate(eval_idx, 1):
        res = arbol.query(X_eval[i], k=K_VECINOS)
        idxv = np.array([idx for idx, _ in res])
        dsts = np.array([d   for _, d  in res])
        s_pond.append(score_ponderado(idxv, dsts, y_tr))
        if n_done % PROGRESS_EVERY == 0 or n_done == len(eval_idx):
            elapsed = time.time() - t0
            eta = (len(eval_idx) - n_done) * elapsed / n_done
            print(f"    {n_done:,}/{len(eval_idx):,} "
                  f"({elapsed/n_done*1000:.1f} ms/q) ETA={eta:.0f}s")
    s_pond = np.array(s_pond)
    y_ev   = y_te[eval_idx]
    roc  = roc_auc_score(y_ev, s_pond)
    pr   = average_precision_score(y_ev, s_pond)
    print(f"  [{nombre}] AUC-ROC={roc:.4f} | AUC-PR={pr:.4f} "
          f"(baseline aleatorio ~{y_ev.mean():.4f})")
    return arbol, s_pond, roc, pr


def score_fraccion(idx_vecinos, dists, y_hist):
    """Score original: fracción simple de vecinos fraude."""
    return y_hist[idx_vecinos].mean()


def score_ponderado(idx_vecinos, dists, y_hist, eps=1e-6):
    """Score por distancia inversa (más resolución con fraude raro)."""
    w = 1.0 / (np.array(dists) + eps)
    return float(np.sum(w * y_hist[idx_vecinos]) / np.sum(w))


eval_idx = rng_global.choice(len(X_test), min(N_EVAL, len(X_test)), replace=False)
PROGRESS_EVERY = 500

resultados_espacios = {}
print("\n" + "=" * 65)
print("COMPARACIÓN DE ESPACIOS MÉTRICOS (detección de fraude)")
print("=" * 65)
for nombre_espacio, (pesos, X_tr_ov, X_te_ov) in ESPACIOS_METRICOS.items():
    print(f"\n→ Espacio: {nombre_espacio}")
    arbol_esp, scores_esp, roc_esp, pr_esp = _evaluar_espacio(
        X_train_tree, y_train_tree, X_test, y_test,
        pesos, eval_idx, nombre_espacio,
        X_tr_override=X_tr_ov, X_te_override=X_te_ov,
    )
    resultados_espacios[nombre_espacio] = {
        "arbol": arbol_esp, "scores": scores_esp,
        "auc_roc": roc_esp, "auc_pr": pr_esp,
    }

print("\n" + "-" * 65)
print(f"{'Espacio métrico':<40} {'AUC-ROC':>8} {'AUC-PR':>8}")
print("-" * 65)
for nombre_espacio, res in resultados_espacios.items():
    print(f"{nombre_espacio:<40} {res['auc_roc']:>8.4f} {res['auc_pr']:>8.4f}")
print("-" * 65)

# El árbol y scores del espacio CONDUCTUAL pasan a ser el principal
_nombre_principal = "CONDUCTUAL (solo dinámicas)"
tree        = resultados_espacios[_nombre_principal]["arbol"]
scores_pond = resultados_espacios[_nombre_principal]["scores"]
y_eval      = y_test[eval_idx]

# %%
# Curva Precision-Recall + selección de umbral óptimo (max F1)
scores_eval = scores_pond
auc_pr = average_precision_score(y_eval, scores_eval)

for nombre, scores in [("fracción simple (FULL)",
                         resultados_espacios["FULL (sin ponderar)"]["scores"]),
                        ("ponderado distancia CONDUCTUAL", scores_pond)]:
    aroc = roc_auc_score(y_eval, scores)
    apr  = average_precision_score(y_eval, scores)
    print(f"[{nombre}] AUC-ROC={aroc:.4f} | AUC-PR={apr:.4f}")

precision, recall, thresholds = precision_recall_curve(y_eval, scores_eval)
f1_scores = 2 * precision * recall / (precision + recall + 1e-12)
best_i = np.argmax(f1_scores[:-1]) if len(thresholds) > 0 else 0
best_threshold = thresholds[best_i] if len(thresholds) > 0 else 0.5
print(f"\nUmbral que maximiza F1: {best_threshold:.5f} "
      f"(precision={precision[best_i]:.3f}, recall={recall[best_i]:.3f}, "
      f"F1={f1_scores[best_i]:.3f})")

plt.figure(figsize=(6, 5))
plt.plot(recall, precision)
plt.scatter([recall[best_i]], [precision[best_i]], color="red", zorder=5,
            label=f"umbral óptimo (F1={f1_scores[best_i]:.2f})")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title(f"Curva Precision-Recall a tasa real de fraude (AUC-PR={auc_pr:.3f})")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PROC_DIR, "precision_recall_unificado.png"), dpi=150)
plt.show()

# %%
# Matriz de confusión con el umbral óptimo (no 0.5, que casi nunca se
# alcanza con fraude real al 0.15%)
y_pred = (scores_eval >= best_threshold).astype(int)
cm = confusion_matrix(y_eval, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No fraude", "Fraude"])
disp.plot(cmap="Blues", values_format="d")
plt.title(f"Matriz de confusión (umbral óptimo={best_threshold:.4f})")
plt.tight_layout()
plt.savefig(os.path.join(PROC_DIR, "matriz_confusion_unificada.png"), dpi=150)
plt.show()
print(cm)

# %%
# ------------------------------------------------------------
# 9. Alternativa operativa: en antifraude real casi nunca se usa un
#    umbral fijo, se manda a revisión manual el top-X% de score más
#    alto. Aquí mostramos precision/recall para varios percentiles.
# ------------------------------------------------------------
print("\nAlertas por percentil de score más alto (uso operativo típico):")
for pct in [0.1, 0.5, 1, 2, 5]:
    n_alert = max(1, int(len(scores_eval) * pct / 100))
    top_idx = np.argsort(scores_eval)[-n_alert:]
    tp = y_eval[top_idx].sum()
    prec = tp / n_alert
    rec = tp / max(y_eval.sum(), 1)
    print(f"  top {pct:>4}% ({n_alert:>4} transacciones marcadas) -> "
          f"precision={prec:.3f} | recall={rec:.3f}")

# %%
# ------------------------------------------------------------
# 10. Comparación explícita con el enfoque SESGADO del script 03
#     original (evaluando sobre una muestra sobremuestreada 1:15)
#     para dejar constancia de cuánto infla el AUC-PR el sobremuestreo.
# ------------------------------------------------------------
idx_fraud_test = np.where(y_eval == 1)[0]
idx_nofraud_test = np.where(y_eval == 0)[0]
n_neg_biased = min(len(idx_fraud_test) * 15, len(idx_nofraud_test))
idx_neg_biased = rng_global.choice(idx_nofraud_test, n_neg_biased, replace=False)
idx_biased = np.concatenate([idx_fraud_test, idx_neg_biased])

auc_pr_biased = average_precision_score(y_eval[idx_biased], scores_eval[idx_biased])
print(f"\nSi se evaluara con sobremuestreo 1:15 (como el script 03 original), "
      f"tasa de fraude artificial={y_eval[idx_biased].mean()*100:.2f}% "
      f"-> AUC-PR = {auc_pr_biased:.4f}")
print(f"Evaluando con la tasa REAL (0.15%) -> AUC-PR = {auc_pr:.4f}")
print("La diferencia es el sesgo que introducía evaluar por separado "
      "sobre la muestra del script 02/03 en vez de sobre la tasa real.")

# %%
# ------------------------------------------------------------
# 11a. Construir el vector de features de una transacción NUEVA a partir
#      de datos crudos (lo que tendrías en un sistema real: monto, fecha,
#      cliente, tarjeta, comercio, canal, si tuvo error). Usa los MISMOS
#      diccionarios/estadísticas ya calculados en las secciones 1 y 2.
# ------------------------------------------------------------
def construir_features_transaccion_nueva(
    monto, fecha, client_id, card_id, merchant_id,
    use_chip="Chip Transaction", tuvo_error=False,
):
    """
    Recibe los datos crudos de una transacción nueva y devuelve su vector
    de 20 features YA ESCALADO (listo para pasarle a tree.query).

    Parámetros
    ----------
    monto : float           -> monto de la transacción, ej. 45.90
    fecha : str o datetime  -> ej. "2024-03-15 14:32:00"
    client_id : int         -> id del cliente (debe existir en users_data.csv)
    card_id : int           -> id de la tarjeta (debe existir en cards_data.csv)
    merchant_id : int       -> id del comercio
    use_chip : str          -> "Chip Transaction", "Swipe Transaction" u
                                "Online Transaction"
    tuvo_error : bool       -> True si la transacción vino con algún error
                                reportado (tarjeta rechazada, monto inválido, etc.)

    Si el cliente/tarjeta/comercio es COMPLETAMENTE nuevo (no visto en el
    historial), se usan valores neutros (0) para esos campos -> el score
    de fraude dependerá más de monto/hora/canal en ese caso.
    """
    fecha = pd.to_datetime(fecha)
    hour, dow = fecha.hour, fecha.dayofweek

    # Para nuevas transacciones en modo causal usamos 0.0 / 1.0 como neutros
    if _USE_CAUSAL_STATS:
        # En producción real este cliente no tiene historial previo disponible
        # en los .pkl (solo cubre el conjunto de entrenamiento). Se usa prior neutro.
        cmean = 0.0
        cstd  = 1.0
        mfreq = 1.0
    else:
        cmean = client_mean.get(client_id, 0.0) if client_mean else 0.0
        cstd  = client_std.get(client_id, 1.0)  if client_std  else 1.0
        mfreq = merchant_count.get(merchant_id, 1) if merchant_count else 1

    vector = np.array([[
        np.sign(monto) * np.log1p(abs(monto)),                 # log_amount
        (monto - cmean) / cstd,                                 # amount_zscore
        np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
        1.0 if dow >= 5 else 0.0,                                # is_weekend
        1.0 if tuvo_error else 0.0,                              # has_error
        1.0 if use_chip == "Online Transaction" else 0.0,        # is_online
        1.0 if use_chip == "Swipe Transaction" else 0.0,         # use_chip_swipe
        1.0 if use_chip == "Chip Transaction" else 0.0,          # use_chip_chip
        np.log1p(mfreq),                                         # merchant_freq_log
        1.0 if mfreq < 5 else 0.0,                               # merchant_rare
        float(card_has_chip.get(card_id, 0)),                    # has_chip
        float(card_dark_web.get(card_id, 0)),                    # card_on_dark_web
        float(card_credit_limit.get(card_id, 0.0)),              # credit_limit
        float(user_age.get(client_id, 0.0)),                     # current_age
        float(user_income.get(client_id, 0.0)),                  # yearly_income
        float(user_debt.get(client_id, 0.0)),                    # total_debt
        float(user_score.get(client_id, 0.0)),                   # credit_score
        float(user_dti.get(client_id, 0.0)),                     # debt_to_income
    ]], dtype=np.float32)

    return scaler.transform(vector)[0]


# ------------------------------------------------------------
# 11b. Caso de uso real: clasificar una transacción nueva en tiempo real
# ------------------------------------------------------------
def evaluar_transaccion_nueva(vector_transaccion, arbol, y_hist, k=K_VECINOS,
                               umbral=best_threshold):
    t0 = time.perf_counter()
    vecinos = arbol.query(vector_transaccion, k=k)
    idx_vecinos = np.array([idx for idx, _ in vecinos])
    dists = np.array([d for _, d in vecinos])
    score = score_ponderado(idx_vecinos, dists, y_hist)
    latencia_ms = (time.perf_counter() - t0) * 1000
    return score >= umbral, score, latencia_ms


print("\n" + "=" * 60)
print("DEMOSTRACIÓN A: transacciones ya escaladas (del set de prueba)")
print("=" * 60)
demo_idx = rng_global.choice(len(X_test), 10, replace=False)
for i in demo_idx:
    es_sosp, score, latencia = evaluar_transaccion_nueva(X_test[i], tree, y_train_tree)
    real = "FRAUDE" if y_test[i] == 1 else "no fraude"
    pred = "SOSPECHOSA" if es_sosp else "normal"
    print(f"Transacción real={real:10s} | score={score:.4f} | predicción={pred:10s} "
          f"| latencia={latencia:.2f} ms")

# %%
print("\n" + "=" * 60)
print("DEMOSTRACIÓN B: transacción NUEVA desde datos crudos, end-to-end")
print("=" * 60)

# Ejemplo: reemplaza estos valores por los de una transacción real
vector_nuevo = construir_features_transaccion_nueva(
    monto=850.00,
    fecha="2024-03-15 03:12:00",
    client_id=int(users["id"].iloc[0]),      # ejemplo: primer cliente del dataset
    card_id=int(cards["id"].iloc[0]),        # ejemplo: primera tarjeta del dataset
    merchant_id=12345,                        # comercio (puede ser desconocido)
    use_chip="Online Transaction",
    tuvo_error=False,
)
es_sosp, score, latencia = evaluar_transaccion_nueva(vector_nuevo, tree, y_train_tree)
print(f"score={score:.4f} | predicción={'SOSPECHOSA' if es_sosp else 'normal'} "
      f"| latencia={latencia:.2f} ms | umbral usado={best_threshold:.4f}")

# %%
# ------------------------------------------------------------
# 12. Exportar modelo completo para la demostración interactiva
# ------------------------------------------------------------
modelo_exportado = {
    "scaler": scaler,
    "pca": pca,
    "best_threshold": best_threshold,
    "y_train_tree": y_train_tree,
    "card_has_chip": card_has_chip,
    "card_dark_web": card_dark_web,
    "card_credit_limit": card_credit_limit,
    "user_age": user_age,
    "user_income": user_income,
    "user_debt": user_debt,
    "user_score": user_score,
    "user_dti": user_dti,
    "_USE_CAUSAL_STATS": _USE_CAUSAL_STATS,
    "_client_hist": _client_hist,
    "_merchant_hist": _merchant_hist,
    "client_mean": client_mean,
    "client_std": client_std,
    "merchant_count": merchant_count,
    "resultados_espacios": {
        nombre: {
            "arbol": res["arbol"],
            "auc_roc": res["auc_roc"],
            "auc_pr": res["auc_pr"]
        } for nombre, res in resultados_espacios.items()
    },
    "FEATURE_NAMES": FEATURE_NAMES,
    "K_VECINOS": K_VECINOS
}

with open(os.path.join(PROC_DIR, "modelo_final.pkl"), "wb") as f:
    pickle.dump(modelo_exportado, f, protocol=4)

print("\n" + "=" * 60)
print("¡Modelo exportado con éxito a procesado/modelo_final.pkl!")
print("Usa el script de demostración interactiva para evaluar transacciones en tiempo real.")
print("=" * 60)
