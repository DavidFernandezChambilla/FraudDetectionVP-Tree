# -*- coding: utf-8 -*-
"""
PASO 1: Estadísticas globales por cliente y frecuencia de comercios.

Este script hace UNA pasada completa sobre transactions_data.csv (13.3M filas)
para calcular, por cliente:
    - suma de montos
    - suma de montos^2
    - cantidad de transacciones
Y por comercio:
    - frecuencia global (cuántas veces aparece)

Estos agregados dependen de TODO el historial, por eso se calculan antes de
hacer cualquier muestreo.

INSTRUCCIONES PARA SPYDER / ANACONDA:
1. Cambia la variable DATA_DIR de abajo a la carpeta donde tengas los CSV/JSON
   (la carpeta que sale al descomprimir FraudDetection.zip -> .../FraudDetection/data)
2. Cambia OUTPUT_DIR a donde quieras guardar los .pkl intermedios.
3. Corre el script completo (F5) o por celdas (Ctrl+Enter) si lo divides con "# %%"
4. Requiere: pandas, numpy (vienen con Anaconda por defecto)
"""

import pandas as pd
import numpy as np
import time
import pickle
import os

# ============================================================
# CONFIGURACIÓN — AJUSTA ESTAS RUTAS A TU COMPUTADORA
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "procesado")

os.makedirs(OUTPUT_DIR, exist_ok=True)

TRANSACTIONS_PATH = os.path.join(DATA_DIR, "transactions_data.csv")

# %%
t0 = time.time()
client_sum = {}
client_sumsq = {}
client_count = {}
merchant_count = {}
n = 0

# Se lee en chunks (bloques) de 2 millones de filas para no saturar la RAM
for chunk in pd.read_csv(
    TRANSACTIONS_PATH,
    usecols=["client_id", "amount", "merchant_id"],
    chunksize=2_000_000,
):
    # limpiar el símbolo $ del monto y convertir a float
    amt = chunk["amount"].str.replace("$", "", regex=False).astype(float)
    chunk = chunk.assign(amt=amt)

    # acumular suma y conteo por cliente
    g = chunk.groupby("client_id")["amt"].agg(["sum", "count"])
    for cid, row in g.iterrows():
        client_sum[cid] = client_sum.get(cid, 0.0) + row["sum"]
        client_count[cid] = client_count.get(cid, 0) + row["count"]

    # acumular suma de cuadrados (para poder calcular std después)
    gsq = chunk.groupby("client_id")["amt"].apply(lambda d: (d ** 2).sum())
    for cid, val in gsq.items():
        client_sumsq[cid] = client_sumsq.get(cid, 0.0) + val

    # acumular frecuencia de comercios
    mc = chunk["merchant_id"].value_counts()
    for mid, cnt in mc.items():
        merchant_count[mid] = merchant_count.get(mid, 0) + cnt

    n += len(chunk)
    print(f"{n:,} filas procesadas | {round(time.time() - t0, 1)} s")

print("Terminado en", round(time.time() - t0, 1), "segundos")

# %%
# Guardar resultados intermedios (los usa el script 02)
with open(os.path.join(OUTPUT_DIR, "client_stats.pkl"), "wb") as f:
    pickle.dump(
        {"sum": client_sum, "sumsq": client_sumsq, "count": client_count}, f
    )
with open(os.path.join(OUTPUT_DIR, "merchant_count.pkl"), "wb") as f:
    pickle.dump(merchant_count, f)

print("Archivos guardados en:", OUTPUT_DIR)
