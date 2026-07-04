# -*- coding: utf-8 -*-
"""
Script de Demostración Interactiva para el Asesor de Tesis
Carga el modelo preentrenado desde procesado/modelo_final.pkl y permite evaluar transacciones en tiempo real.
"""

import os
import sys
import time
import pickle
import heapq
import numpy as np
import pandas as pd

# ------------------------------------------------------------
# 1. Definición de la clase VPTree para que pickle pueda deserializarla correctamente
# ------------------------------------------------------------
class VPTree:
    def __init__(self, leaf_size=30, n_candidates=5, n_sample=50,
                 weights=None, random_state=42):
        self.leaf_size = leaf_size
        self.n_candidates = n_candidates
        self.n_sample = n_sample
        self.weights = weights
        self.rng = np.random.default_rng(random_state)

    def fit(self, X):
        if self.weights is not None:
            sw = np.sqrt(np.asarray(self.weights, dtype=np.float32))
            self.X = X * sw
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

# Inyectar VPTree en __main__ para evitar fallos de pickle
sys.modules['__main__'].VPTree = VPTree

# Colores ANSI para presentación premium en terminal
C_GREEN = "\033[92m"
C_RED = "\033[91m"
C_YELLOW = "\033[93m"
C_CYAN = "\033[96m"
C_BOLD = "\033[1m"
C_END = "\033[0m"

# ------------------------------------------------------------
# 2. Cargar modelo y componentes
# ------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "procesado", "modelo_final.pkl")

if not os.path.exists(MODEL_PATH):
    print(f"{C_RED}{C_BOLD}[ERROR] No se encuentra '{MODEL_PATH}'.{C_END}")
    print("Debes ejecutar primero: python \"02_vptree + evaluacion.py\" para entrenar y guardar el modelo.")
    sys.exit(1)

print(f"{C_CYAN}Cargando modelo final de detección desde {MODEL_PATH}...{C_END}")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

scaler = model["scaler"]
pca = model["pca"]
best_threshold = model["best_threshold"]
y_train_tree = model["y_train_tree"]
card_has_chip = model["card_has_chip"]
card_dark_web = model["card_dark_web"]
card_credit_limit = model["card_credit_limit"]
user_age = model["user_age"]
user_income = model["user_income"]
user_debt = model["user_debt"]
user_score = model["user_score"]
user_dti = model["user_dti"]
_USE_CAUSAL_STATS = model["_USE_CAUSAL_STATS"]
_client_hist = model["_client_hist"]
_merchant_hist = model["_merchant_hist"]
client_mean = model["client_mean"]
client_std = model["client_std"]
merchant_count = model["merchant_count"]
resultados_espacios = model["resultados_espacios"]
K_VECINOS = model["K_VECINOS"]

print(f"{C_GREEN}¡Modelo cargado correctamente! Umbral óptimo F1 para alertas: {best_threshold:.4f}{C_END}\n")

# ------------------------------------------------------------
# 3. Funciones auxiliares de evaluación
# ------------------------------------------------------------
def construir_features(monto, fecha, client_id, card_id, merchant_id, use_chip, tuvo_error):
    fecha = pd.to_datetime(fecha)
    hour, dow = fecha.hour, fecha.dayofweek

    if _USE_CAUSAL_STATS:
        cmean = 0.0
        cstd  = 1.0
        mfreq = 1.0
    else:
        cmean = client_mean.get(client_id, 0.0) if client_mean else 0.0
        cstd  = client_std.get(client_id, 1.0)  if client_std  else 1.0
        mfreq = merchant_count.get(merchant_id, 1) if merchant_count else 1

    vector = np.array([[
        np.sign(monto) * np.log1p(abs(monto)),
        (monto - cmean) / cstd,
        np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
        1.0 if dow >= 5 else 0.0,
        1.0 if tuvo_error else 0.0,
        1.0 if use_chip == "Online Transaction" else 0.0,
        1.0 if use_chip == "Swipe Transaction" else 0.0,
        1.0 if use_chip == "Chip Transaction" else 0.0,
        np.log1p(mfreq),
        1.0 if mfreq < 5 else 0.0,
        float(card_has_chip.get(card_id, 0)),
        float(card_dark_web.get(card_id, 0)),
        float(card_credit_limit.get(card_id, 0.0)),
        float(user_age.get(client_id, 0.0)),
        float(user_income.get(client_id, 0.0)),
        float(user_debt.get(client_id, 0.0)),
        float(user_score.get(client_id, 0.0)),
        float(user_dti.get(client_id, 0.0)),
    ]], dtype=np.float32)

    return scaler.transform(vector)[0]

def score_ponderado(idx_vecinos, dists, y_hist, eps=1e-6):
    w = 1.0 / (np.array(dists) + eps)
    return float(np.sum(w * y_hist[idx_vecinos]) / np.sum(w))

def evaluar_en_todos_los_espacios(monto, fecha, client_id, card_id, merchant_id, use_chip, tuvo_error):
    # Construir feature vector (21D)
    x_scaled = construir_features(monto, fecha, client_id, card_id, merchant_id, use_chip, tuvo_error)
    
    print(f"\n{C_BOLD}Evaluando transacción en los diferentes espacios métricos del VP-Tree...{C_END}")
    print("-" * 75)
    
    # Evaluar en cada espacio
    for nombre, res in resultados_espacios.items():
        arbol = res["arbol"]
        
        # Si es el espacio PCA, proyectar primero el target
        if "PCA" in nombre:
            target = pca.transform(x_scaled.reshape(1, -1))[0]
        else:
            target = x_scaled
            
        t0 = time.perf_counter()
        vecinos = arbol.query(target, k=K_VECINOS)
        latencia = (time.perf_counter() - t0) * 1000
        
        idx_vecinos = np.array([idx for idx, _ in vecinos])
        dists = np.array([d for _, d in vecinos])
        score = score_ponderado(idx_vecinos, dists, y_train_tree)
        
        es_fraude = score >= best_threshold
        color = C_RED if es_fraude else C_GREEN
        prediccion = "SOSPECHOSA (FRAUDE)" if es_fraude else "NORMAL (LÍCITO)"
        
        # Conteo de fraude en los vecinos
        n_fraude_vecinos = int(y_train_tree[idx_vecinos].sum())
        
        print(f"-> {C_BOLD}{nombre:<38}{C_END} | Score: {color}{score:.4f}{C_END} (Umbral: {best_threshold:.4f})")
        print(f"   Decisión: {color}{prediccion}{C_END} | Vecinos fraude: {n_fraude_vecinos}/{K_VECINOS} | Latencia: {latencia:.2f} ms")
        print(f"   Distancias de los 3 vecinos más cercanos: {dists[:3]}")
        print("-" * 75)

# ------------------------------------------------------------
# 4. Scenarios Preconfigurados (Demostraciones académicas)
# ------------------------------------------------------------
SCENARIOS = {
    "1": {
        "titulo": "Transacción Lícita Cotidiana",
        "monto": 45.50,
        "fecha": "2024-03-15 12:30:00",
        "client_id": 0,  # Se asigna dinámicamente el primero disponible
        "card_id": 0,    # Se asigna dinámicamente
        "merchant_id": 12,
        "use_chip": "Chip Transaction",
        "tuvo_error": False,
        "descripcion": "Un monto pequeño ($45.50) usando Chip físico en horas de almuerzo. Comportamiento totalmente legítimo."
    },
    "2": {
        "titulo": "Fraude Típico Online Nocturno (Monto Alto + Dark Web)",
        "monto": 2450.00,
        "fecha": "2024-03-16 03:15:00",
        "client_id": 0,
        "card_id": 0,
        "merchant_id": 99999,  # Comercio nuevo/raro
        "use_chip": "Online Transaction",
        "tuvo_error": True,     # Fallos previos de contraseña/monto
        "descripcion": "Transacción de $2,450 realizada en línea a las 3:15 AM de un fin de semana, con la tarjeta listada previamente en la Dark Web y con errores de procesamiento."
    },
    "3": {
        "titulo": "Caso Crítico: Primer Fraude en Cliente Limpio (Demostración de Sesgo)",
        "monto": 890.00,
        "fecha": "2024-03-17 04:05:00",
        "client_id": 0,
        "card_id": 0,
        "merchant_id": 8888,
        "use_chip": "Online Transaction",
        "tuvo_error": False,
        "descripcion": "El cliente tiene un historial 100% libre de fraudes. De repente ocurre un cobro online sospechoso de $890 a las 4 AM.\n"
                       f"• El espacio {C_RED}FULL{C_END} fallará (dirá LÍCITO) porque las variables demográficas idénticas lo empujan a asociarse con sus propios vecinos pasados.\n"
                       f"• El espacio {C_GREEN}CONDUCTUAL{C_END} detectará el fraude al ignorar quién es el cliente y enfocarse solo en el comportamiento anómalo."
    }
}

# Configurar ids dinámicos usando los datos que cargó el modelo
first_user = list(user_age.keys())[0] if user_age else 0
first_card = list(card_has_chip.keys())[0] if card_has_chip else 0

for k in SCENARIOS:
    SCENARIOS[k]["client_id"] = first_user
    SCENARIOS[k]["card_id"] = first_card

# ------------------------------------------------------------
# 5. Interfaz de Consola Interactiva
# ------------------------------------------------------------
def main():
    while True:
        print(f"\n{C_CYAN}{C_BOLD}======================================================================{C_END}")
        print(f"{C_CYAN}{C_BOLD}   SISTEMA DE DETECCIÓN DE FRAUDE FINANCIERO (VP-TREE & METRIC SPACES){C_END}")
        print(f"{C_CYAN}{C_BOLD}======================================================================{C_END}")
        print("Elige una opción para realizar pruebas y mostrárselas a tu asesor:")
        print(f" {C_BOLD}1.{C_END} [Escenario 1] Transacción Lícita Cotidiana")
        print(f" {C_BOLD}2.{C_END} [Escenario 2] Fraude Típico Online Nocturno")
        print(f" {C_BOLD}3.{C_END} [Escenario 3] Primer Fraude en Cliente Limpio (Demostración de Sesgo Académico)")
        print(f" {C_BOLD}4.{C_END} Ingresar transacción de manera MANUAL")
        print(f" {C_BOLD}5.{C_END} Salir")
        
        opcion = input(f"\n{C_BOLD}Selecciona una opción (1-5): {C_END}").strip()
        
        if opcion in ["1", "2", "3"]:
            sc = SCENARIOS[opcion]
            print(f"\n{C_YELLOW}{C_BOLD}Ejecutando Escenario: {sc['titulo']}{C_END}")
            print(f"Descripción: {sc['descripcion']}")
            print(f"Monto: ${sc['monto']:.2f} | Fecha: {sc['fecha']} | Canal: {sc['use_chip']}")
            print(f"ID Cliente: {sc['client_id']} | ID Tarjeta: {sc['card_id']} | Hubo error: {sc['tuvo_error']}")
            
            evaluar_en_todos_los_espacios(
                monto=sc["monto"],
                fecha=sc["fecha"],
                client_id=sc["client_id"],
                card_id=sc["card_id"],
                merchant_id=sc["merchant_id"],
                use_chip=sc["use_chip"],
                tuvo_error=sc["tuvo_error"]
            )
            
        elif opcion == "4":
            print(f"\n{C_YELLOW}{C_BOLD}--- Ingresar Transacción Manualmente ---{C_END}")
            try:
                monto = float(input("Monto en USD (ej. 120.50): "))
                fecha = input("Fecha y hora (ej. YYYY-MM-DD HH:MM:SS, o presiona Enter para hora actual): ").strip()
                if not fecha:
                    fecha = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
                
                print(f"Clientes válidos en dataset (ejemplos): {list(user_age.keys())[:5]}")
                client_id = int(input(f"ID del Cliente (Enter para usar el primero: {first_user}): ") or first_user)
                
                print(f"Tarjetas válidas en dataset (ejemplos): {list(card_has_chip.keys())[:5]}")
                card_id = int(input(f"ID de Tarjeta (Enter para usar la primera: {first_card}): ") or first_card)
                
                merchant_id = int(input("ID del Comercio (ej. 12345): ") or 12345)
                
                print("Canal / Método de pago:")
                print("  1. Chip Transaction (Físico con chip)")
                print("  2. Swipe Transaction (Físico con banda)")
                print("  3. Online Transaction (Internet)")
                canal_op = input("Selecciona canal (1-3, por defecto 1): ").strip()
                use_chip = "Chip Transaction"
                if canal_op == "2":
                    use_chip = "Swipe Transaction"
                elif canal_op == "3":
                    use_chip = "Online Transaction"
                    
                error_op = input("¿La transacción reportó algún error de seguridad/procesamiento? (s/n, por defecto n): ").strip().lower()
                tuvo_error = error_op == "s"
                
                print(f"\nProcesando transacción manual...")
                evaluar_en_todos_los_espacios(
                    monto=monto,
                    fecha=fecha,
                    client_id=client_id,
                    card_id=card_id,
                    merchant_id=merchant_id,
                    use_chip=use_chip,
                    tuvo_error=tuvo_error
                )
            except ValueError as e:
                print(f"{C_RED}Error: Entrada inválida. Ingresa números y formatos correctos. ({e}){C_END}")
                
        elif opcion == "5":
            print(f"\n{C_CYAN}Saliendo de la demostración. ¡Éxito en tu defensa de tesis!{C_END}")
            break
        else:
            print(f"{C_RED}Opción inválida. Elige un número de 1 a 5.{C_END}")

        input(f"\n{C_BOLD}Presiona Enter para continuar...{C_END}")

if __name__ == "__main__":
    main()
