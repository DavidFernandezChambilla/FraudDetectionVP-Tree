# Verificación de Mejoras — Sistema VP-Tree para Detección de Fraude

Análisis actualizado tras implementar las cuatro mejoras propuestas en el documento anterior.
Cada problema se evalúa con: ✅ **Resuelto** / ⚠️ **Parcialmente resuelto** / ❌ **Pendiente**.

---

## A. Fuga de Información Temporal → ✅ RESUELTO

### Qué se implementó
- **Nuevo script `00_stats_historicas.py`**: calcula, para cada transacción, el `prior_mean`, `prior_std` y `prior_merchant_count` usando **únicamente** las transacciones anteriores en el tiempo, mediante `cumsum().shift(1)` sobre el CSV ordenado cronológicamente.
- **Detección automática en `02_vptree + evaluacion.py`** (líneas 66–98): si existen los `.pkl` causales (`client_stats_historicas.pkl`, `merchant_freq_historica.pkl`), los usa; si no, recurre a los globales con un aviso visible.
- El flag `_USE_CAUSAL_STATS` controla qué rama se toma en el loop de features (líneas 158–168).

### Calidad de la solución
- ✅ La primera transacción de un cliente recibe `prior_mean=0`, `prior_std=1` (Z-score neutro), sin inventar estadísticas.
- ✅ El ajuste es sobre `X_train` únicamente (el PCA y el StandardScaler no ven `X_test` antes de tiempo).
- ✅ `construir_features_transaccion_nueva()` también tiene el fallback correcto para modo causal (líneas ~694-704).

### Caveat menor que queda
> El cache en disco (`X_full_unificado.npy`) **no distingue** si fue generado con estadísticas causales o globales. Si primero se corrió sin `00_stats_historicas.py` y luego se corre con él, el script cargará el cache obsoleto. **Recomendación**: borrar el cache (`.npy`) cuando se active por primera vez el modo causal, o añadir un flag de versión al nombre del archivo.

---

## B. Efecto de Personalización Absoluta → ✅ RESUELTO

### Qué se implementó
- **Sección 4b** (líneas 438–477): define `_IDX_BEHAVIORAL` (índices 0–12, features dinámicas) e `_IDX_STATIC` (índices 13–20, demográficas estáticas).
- **Tres espacios métricos** en `ESPACIOS_METRICOS`:
  - `FULL`: pesos 1.0 en todas las dimensiones (comportamiento original).
  - `CONDUCTUAL`: peso 0.0 en demográficas estáticas (se anulan completamente).
  - `HÍBRIDO`: peso 1.0 en dinámicas, 0.1 en estáticas.
- **VPTree** ahora acepta `weights` y pre-transforma internamente `X_w = X × √w`, preservando la desigualdad triangular (líneas 342–352).
- **Sección 7** compara los cuatro espacios (incluyendo PCA) en AUC-ROC y AUC-PR automáticamente.

### Calidad de la solución
- ✅ La transformación `√w` es matemáticamente exacta: `‖X_w[i] - target_w‖ = d_w(a,b)`.
- ✅ La desigualdad triangular se preserva para todo `w_i ≥ 0`.
- ✅ El árbol CONDUCTUAL pasa a ser el árbol **principal** del resto del script (línea 641–643).
- ✅ `_evaluar_espacio` reporta las dimensiones del espacio en que se construye el árbol.

### Caveat menor que queda
> La clasificación de features en "dinámicas vs. estáticas" es manual (basada en los índices 0–12 y 13–20). Si en el futuro se añade o reordena alguna feature en `FEATURE_NAMES`, los índices deberán actualizarse manualmente en `_IDX_BEHAVIORAL` e `_IDX_STATIC`.

---

## C. Algoritmo de Selección del Vantage Point (Yianilos) → ✅ RESUELTO

### Qué se implementó
- **`VPTree._build`** (líneas 354–385): en lugar de elegir el pivote aleatoriamente, evalúa `n_candidates=5` candidatos y elige el que maximiza la varianza de distancias sobre una muestra de `n_sample=50` puntos del subconjunto actual.
- Los parámetros `n_candidates` y `n_sample` son configurables desde el constructor.

### Calidad de la solución
- ✅ Correcto: la varianza alta en las distancias indica que el pivote está en la periferia, maximizando la mediana como punto de corte equilibrado.
- ✅ Costo adicional de construcción controlado: `O(n_candidates × n_sample × d)` por nodo, despreciable frente a `O(n log n)` del árbol.
- ✅ El árbol sigue siendo exacto (100% de coincidencia contra fuerza bruta, validado en sección 5).

### Caveat menor que queda
> Con `n_candidates=5` y `n_sample=50` sobre 7M de puntos, el overhead de construcción es pequeño. Sin embargo, **no se mide empíricamente** en el script cuánto mejora el speedup de consulta respecto a la versión aleatoria previa. Para la tesis, sería valioso agregar esa comparación (construir un árbol con `n_candidates=1` equivale al aleatorio original y medir el speedup de ambos).

---

## D. Maldición de la Dimensionalidad (PCA) → ✅ RESUELTO

### Qué se implementó
- **Import** `from sklearn.decomposition import PCA` (línea 14).
- **Sección 3b** (líneas 233–305):
  1. Ajusta `pca_full` con **todos** los componentes sobre `X_train` únicamente.
  2. Imprime la varianza acumulada explicada para `[5, 7, 8, 10, 13, 21]` componentes.
  3. Genera y guarda `pca_varianza_explicada.png` en `procesado/`.
  4. Selección automática de `N_PCA`: mínimo número de componentes que explica ≥ 95% de varianza, con tope de 13.
  5. Proyecta `X_train_pca` y `X_test_pca` (ajuste solo en train).
- **Sección 7**: incluye `f"PCA ({N_PCA} componentes)"` en `ESPACIOS_METRICOS` como cuarta entrada, con matrices propias `X_train_tree_pca` / `X_test_pca`.

### Calidad de la solución
- ✅ El PCA se ajusta **solo en `X_train`** (sin fuga de `X_test`).
- ✅ La selección automática de `N_PCA` es reproducible y documentada.
- ✅ El espacio PCA participa en la misma comparación de AUC-ROC/AUC-PR que los demás espacios.

### Caveat importante que queda
> El espacio PCA **no es compatible con el espacio CONDUCTUAL** tal como está implementado: el espacio CONDUCTUAL aplica pesos sobre las 21 features originales, mientras que el PCA proyecta a un espacio latente donde las dimensiones no corresponden a features interpretables. Para combinar ambas ideas (reducir dimensión Y excluir demográficas), habría que aplicar primero el PCA solo sobre las 13 features conductuales. Esta combinación puede añadirse como trabajo futuro en la tesis.

---

## Resumen de Estado

| Problema | Estado | Implementación |
|---|:---:|---|
| A. Fuga temporal | ✅ | `00_stats_historicas.py` + flag `_USE_CAUSAL_STATS` |
| B. Personalización absoluta | ✅ | Tres espacios métricos + `weights` en VPTree |
| C. Vantage Point aleatorio | ✅ | Heurística de Yianilos en `_build` |
| D. Maldición dimensionalidad | ✅ | PCA en sección 3b + cuarto espacio en sección 7 |

## Único Riesgo de Ejecución Pendiente

> [!WARNING]
> El cache `X_full_unificado.npy` fue generado **antes** de implementar las estadísticas causales. Al ejecutar el script con `00_stats_historicas.py` ya corrido, **el cache se cargará sin regenerarse**, por lo que las features de `amount_zscore` y `merchant_freq_log` seguirán siendo las globales (sesgadas). Para que las mejoras de la sección A surtan efecto en las features:
>
> ```bash
> rm procesado/X_full_unificado.npy procesado/y_full_unificado.npy
> ```
> Después de borrar el cache, la próxima ejecución de `02_vptree + evaluacion.py` regenerará las features usando las estadísticas causales.

## Orden de Ejecución Correcto (para tu tesis)

```
1.  python 00_stats_historicas.py         # Estadísticas causales (una vez)
2.  python 01_estadisticas_globales.py    # Solo si quieres el baseline sesgado
3.  rm procesado/X_full_unificado.npy     # Borrar cache obsoleto (una vez)
    rm procesado/y_full_unificado.npy
4.  python "02_vptree + evaluacion.py"    # Script principal (todo en uno)
```
