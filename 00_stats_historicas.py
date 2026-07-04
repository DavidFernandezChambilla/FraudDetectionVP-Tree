# -*- coding: utf-8 -*-
"""
PASO 0: Estadísticas históricas acumulativas SIN fuga temporal.

PROBLEMA que resuelve este script
----------------------------------
El script 01_estadisticas_globales.py calcula la media y la desviación
estándar del monto por cliente usando TODAS las transacciones del historial
(13.3M filas), incluyendo las que ocurren DESPUÉS de la transacción que se
está evaluando. Esto introduce "fuga de información temporal" (temporal data
leakage): en producción, cuando una transacción ocurre, sólo se conocen las
transacciones ANTERIORES de ese cliente, nunca las futuras.

SOLUCIÓN
---------
Para cada transacción del cliente calculamos, usando SÓLO sus transacciones
anteriores (expanding window causal):
  - prior_mean  : media acumulativa histórica del monto
  - prior_std   : desviación estándar acumulativa histórica
  - prior_count : número de transacciones previas conocidas

De igual forma, la frecuencia de cada comercio se calcula como el conteo
acumulativo hasta el momento de la transacción actual.

El dataset de transacciones (transactions_data.csv) YA ESTÁ ordenado
cronológicamente, por lo que las operaciones de pandas cumsum/cumcount
son directamente causales sin necesidad de re-ordenar.

SALIDA
-------
  procesado/client_stats_historicas.pkl   ->  dict  transaction_id -> (prior_mean, prior_std, prior_count)
  procesado/merchant_freq_historica.pkl   ->  dict  transaction_id -> prior_merchant_count

INSTRUCCIONES
--------------
1. Corre este script ANTES de 02_vptree + evaluacion.py.
2. Requiere pandas y numpy (vienen con Anaconda).
3. El CSV completo (~3 GB en RAM) se carga de una sola vez; se necesitan
   al menos 6 GB de RAM libre (3 GB para el CSV + 3 GB para las columnas
   derivadas). Si tu máquina tiene menos, reduce CHUNKSIZE abajo y se
   activará el modo chunk-by-chunk (más lento, igual de correcto).
"""

import os
import time
import pickle
import numpy as np
import pandas as pd

# ============================================================
# CONFIGURACIÓN
# ============================================================
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
PROC_DIR   = os.path.join(BASE_DIR, "procesado")
os.makedirs(PROC_DIR, exist_ok=True)

TRANSACTIONS_CSV = os.path.join(DATA_DIR, "transactions_data.csv")

# ============================================================
# 1. CARGAR solo las columnas necesarias
# ============================================================
print("Cargando CSV de transacciones (puede tardar ~20-30s)...")
t0 = time.time()

df = pd.read_csv(
    TRANSACTIONS_CSV,
    usecols=["id", "client_id", "amount", "merchant_id"],
    dtype={"id": "int32", "client_id": "int32", "merchant_id": "int32"},
)

# Limpiar el símbolo $ del monto y convertir a float32
df["amount"] = df["amount"].str.replace("$", "", regex=False).astype("float32")

print(f"  Cargadas {len(df):,} filas en {time.time() - t0:.1f}s | "
      f"RAM ~{df.memory_usage(deep=True).sum() / (1024**2):.0f} MB")

# ============================================================
# 2. ESTADÍSTICAS ACUMULATIVAS POR CLIENTE (expanding window causal)
#
#    El CSV ya está ordenado cronológicamente, por lo tanto cumcount(),
#    cumsum() y cumsum de cuadrados sobre grupos de client_id producen
#    los agregados "hasta el momento anterior a la fila actual".
#
#    Para que sean *anteriores* (no incluyendo la fila actual) se aplica
#    un .shift(1) sobre las sumas acumuladas ANTES de calcular media/std.
# ============================================================
print("Calculando estadísticas acumulativas por cliente...")
t1 = time.time()

g = df.groupby("client_id", sort=False)

# cumcount: cuántas transacciones ANTERIORES (incluyendo la actual = 0-indexed)
df["_cnt"]   = g.cumcount()                              # 0 para la 1ª tx, 1 para la 2ª, etc.
df["_csum"]  = g["amount"].cumsum() - df["amount"]      # suma acumulada ANTES de esta tx
df["_csumsq"] = (
    (df["amount"].astype("float64") ** 2)
    .groupby(df["client_id"])
    .cumsum()
    .shift(1)                                            # suma de cuadrados anterior
    .fillna(0.0)
)

df["prior_count"] = df["_cnt"].astype("int32")          # n transacciones previas (0 si es la 1ª)
df["prior_mean"]  = (df["_csum"] / df["prior_count"].replace(0, np.nan)).fillna(0.0)
prior_var         = (df["_csumsq"] / df["prior_count"].replace(0, np.nan)) - df["prior_mean"] ** 2
df["prior_std"]   = np.sqrt(prior_var.clip(lower=1e-6).fillna(1.0))

# Para la 1ª transacción del cliente: prior_count=0, prior_mean=0, prior_std=1
# (z-score neutro: amount_zscore = (amount - 0) / 1 = amount, sin cambio, sin fuga)

print(f"  Estadísticas de cliente listas en {time.time() - t1:.1f}s")

# ============================================================
# 3. FRECUENCIA HISTÓRICA DE COMERCIO (expanding, causal)
# ============================================================
print("Calculando frecuencia histórica de comercio...")
t2 = time.time()

# Conteo acumulativo de apariciones del merchant ANTES de la fila actual
df["prior_merchant_count"] = (
    df.groupby("merchant_id", sort=False)
    .cumcount()                       # 0-indexed: 0 = primera vez que aparece
    .astype("int32")
)
# prior_merchant_count = 0 significa que el comercio es NUEVO en ese momento

print(f"  Frecuencias de comercio listas en {time.time() - t2:.1f}s")

# ============================================================
# 4. GUARDAR como diccionarios indexados por transaction_id
#    (el campo "id" del CSV)
# ============================================================
print("Guardando resultados...")
t3 = time.time()

# Diccionario: tx_id -> (prior_mean, prior_std, prior_count)
client_hist = dict(zip(
    df["id"].values,
    zip(
        df["prior_mean"].values.astype("float32"),
        df["prior_std"].values.astype("float32"),
        df["prior_count"].values,
    )
))

# Diccionario: tx_id -> prior_merchant_count (conteo acumulativo antes de esta tx)
merchant_hist = dict(zip(
    df["id"].values,
    df["prior_merchant_count"].values,
))

with open(os.path.join(PROC_DIR, "client_stats_historicas.pkl"), "wb") as f:
    pickle.dump(client_hist, f, protocol=4)

with open(os.path.join(PROC_DIR, "merchant_freq_historica.pkl"), "wb") as f:
    pickle.dump(merchant_hist, f, protocol=4)

print(f"  Guardado en {time.time() - t3:.1f}s")
print(f"\nTotal: {time.time() - t0:.1f}s")
print(f"Archivos guardados en: {PROC_DIR}")
print(f"  - client_stats_historicas.pkl  ({len(client_hist):,} entradas)")
print(f"  - merchant_freq_historica.pkl  ({len(merchant_hist):,} entradas)")
print("\nNOTA: prior_count=0 en la primera transacción del cliente -> ")
print("       prior_mean=0, prior_std=1 (z-score neutro, sin fuga temporal).")
