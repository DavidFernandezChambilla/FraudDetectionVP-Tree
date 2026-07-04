# Sistema de Detección de Fraude con VP-Tree y Espacios Métricos Ponderados

Este repositorio contiene la implementación del proyecto **"Sistema de búsqueda eficiente de transacciones similares mediante VP-Tree para apoyar la detección de fraude financiero"** desarrollado para el Trabajo Final del Doctorado en Estructura de Datos Avanzados.

## 📌 Resumen del Proyecto

El sistema implementa una estructura de datos de búsqueda métrica en espacios multi-dimensionales (**Vantage Point Tree** o **VP-Tree**) optimizada para la detección de anomalías y fraudes en tiempo real sobre un volumen de más de 13 millones de transacciones. 

Para alcanzar el rigor metodológico necesario a nivel de doctorado, la implementación resuelve cuatro problemas clave de los enfoques tradicionales:
1. **Fuga de Información Temporal (Temporal Leakage):** Uso de ventanas causales acumulativas para estadísticas históricas de los clientes, impidiendo "ver el futuro" al evaluar transacciones pasadas.
2. **Efecto de Personalización Absoluta (Sesgo Demográfico):** Implementación de una distancia métrica ponderada que permite desacoplar los datos conductuales dinámicos de los datos demográficos estáticos, resolviendo el problema de detección en clientes sin historial previo de fraude.
3. **Optimización del Vantage Point (Heurística de Yianilos):** Selección inteligente del pivote basada en la maximización de la varianza para mejorar la capacidad de poda y acelerar las consultas.
4. **Maldición de la Dimensionalidad:** Aplicación de PCA (Análisis de Componentes Principales) reduciendo el espacio de 21 dimensiones a componentes principales óptimas sin pérdida de fidelidad.

---

## 🛠️ Estructura del Proyecto

* **`00_stats_historicas.py`**: Precalcula estadísticas acumulativas sin fuga temporal (Z-scores dinámicos).
* **`01_estadisticas_globales.py`**: Script complementario para estadísticas globales (baseline tradicional con sesgo temporal).
* **`02_vptree + evaluacion.py`**: Pipeline unificado que entrena los VP-Trees en diferentes espacios métricos, valida exactitud frente a fuerza bruta, mide curvas de escalabilidad y reporta el AUC-ROC y AUC-PR bajo la tasa real del 0.15% de incidentes.
* **`demo_interactiva.py`**: Interfaz de consola interactiva para demostraciones en vivo (defensa de tesis).
* **`verificacion_mejoras.md`**: Reporte técnico detallado con la justificación metodológica de cada mejora.

---

## 🚀 Guía de Ejecución

### 1. Preprocesar estadísticas causales:
```bash
python 00_stats_historicas.py
```

### 2. Ejecutar entrenamiento y evaluación comparativa:
Este script generará gráficos de PCA y de escalabilidad en `procesado/` y entrenará los modelos finales:
```bash
python "02_vptree + evaluacion.py"
```

### 3. Iniciar demostración interactiva:
Permite ingresar transacciones manuales o correr escenarios preparados para comparar el espacio Conductual vs. el espacio Completo (FULL):
```bash
python demo_interactiva.py
```

---

## 📊 Espacios Métricos Comparados

* **FULL (Sin ponderar):** Distancia euclidiana sobre las 21 variables. Tiende a sufrir de sobre-personalización por variables estáticas.
* **CONDUCTUAL (Recomendado):** Anula las dimensiones estáticas de edad, ingresos y deudas, enfocándose puramente en patrones conductuales transaccionales.
* **HÍBRIDO:** Asigna un peso de $0.1$ a las variables demográficas estáticas y $1.0$ a las transacciones dinámicas.
* **PCA:** Reducción lineal a dimensiones representativas para evitar la convergencia de distancias en alta dimensión.
