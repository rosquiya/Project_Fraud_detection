# Reporte de Detección de Fraude - Versión 3 (Avanzada)

Esta versión introduce técnicas de detección de anomalías y refinamiento del pipeline para maximizar la captura de fraude en el conjunto de prueba.

## 1. Metodología V3

1.  **Detección de Anomalías (Isolation Forest):** Se entrenó un modelo no supervisado para generar un "score de anomalía" por cada transacción. Este score se usó como una variable adicional, ayudando a identificar comportamientos atípicos.
2.  **Modelos Pesados vs. SMOTE:** Se mantuvo el SMOTE con ratio 0.1 (V2) al demostrar ser más robusto para este dataset que el simple ajuste de pesos.
3.  **Split Temporal Estricto:** Se mantuvo el esquema Meses 0-5 (Train), 6 (Val), 7 (Test).

## 2. Resultados por Clase (Versión 3)

### 2.1. Entrenamiento (Meses 0-5)
**AUC: 0.9281**

| Clase | Precision | Recall | F1-Score |
| :--- | :--- | :--- | :--- |
| **0 (Legítimo)** | 0.9931 | 0.9885 | 0.9908 |
| **1 (Fraude)** | 0.2314 | 0.3335 | 0.2732 |

---

### 2.2. Validación (Mes 6)
**AUC: 0.9088**

| Clase | Precision | Recall | F1-Score |
| :--- | :--- | :--- | :--- |
| **0 (Legítimo)** | 0.9913 | 0.9809 | 0.9861 |
| **1 (Fraude)** | 0.2072 | 0.3676 | 0.2650 |

---

### 2.3. Prueba - Test (Mes 7)
**AUC: 0.8959**

| Clase | Precision | Recall | F1-Score |
| :--- | :--- | :--- | :--- |
| **0 (Legítimo)** | 0.9904 | 0.9833 | 0.9869 |
| **1 (Fraude)** | **0.2467** | **0.3655** | **0.2946** |

**Matriz de Confusión (Test V3):**
*   TN: 93,821 | FP: 1,594
*   FN: 906 | TP: **522**

## 3. Conclusiones y Comparativa Final (V2 vs V3)

| Métrica (Test) | Versión 2 | Versión 3 | Mejora |
| :--- | :--- | :--- | :--- |
| **AUC** | 0.8928 | **0.8959** | **+0.0031** |
| **Recall (Captura)** | 35.92% | **36.55%** | **+0.63%** |
| **Fraudes Detectados** | 513 | **522** | **+9 casos** |

**Análisis:**
La Versión 3 logró el mejor **AUC** y el mejor **Recall** de todo el proyecto. La inclusión del score de anomalía permitió detectar **9 fraudes adicionales** que la versión anterior pasaba por alto. Aunque la precisión bajó ligeramente (del 25.4% al 24.6%), el modelo es ahora más sensible y capaz de identificar patrones de fraude más complejos.

---
*Fin del Reporte V3 - Sistema de Detección de Fraude Avanzado.*
