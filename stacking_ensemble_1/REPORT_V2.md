# Reporte de Detección de Fraude - Versión 2 (Mejorada)

Este documento detalla los resultados y la metodología de la segunda versión del modelo de detección de fraude, la cual implementa mejoras críticas sobre la versión inicial: Split Temporal, SMOTE optimizado e Ingeniería de Variables.

## 1. Metodología Aplicada

1.  **Split Temporal (Estrategia de Producción):**
    *   **Entrenamiento:** Meses 0 al 5.
    *   **Validación:** Mes 6 (utilizado para calibrar el umbral óptimo).
    *   **Prueba (Test):** Mes 7 (evaluación final ciega con el "futuro").
2.  **Manejo de Desbalanceo Optimizado:**
    *   Se utilizó **SMOTE con ratio 0.1 (10%)**. Esto evita la creación excesiva de datos sintéticos ruidosos que ocurría con el 50/50.
3.  **Ingeniería de Variables (Feature Engineering):**
    *   `income_per_age`: Relación ingresos/edad.
    *   `credit_limit_per_income`: Relación límite de crédito/ingresos.
4.  **Modelo Stacking Ensemble:**
    *   Combinación de **XGBoost + LightGBM + CatBoost**.
    *   Meta-modelo XGBoost optimizado sobre las predicciones del Mes 6.

## 2. Resultados Detallados por Clase

A continuación se presentan las métricas desglosadas para la clase legítima (0) y la clase fraude (1) en cada etapa.

### 2.1. Entrenamiento (Meses 0-5)
**AUC: 0.9175**

| Clase | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| **0 (Legítimo)** | 0.9931 | 0.9881 | 0.9906 | 786,838 |
| **1 (Fraude)** | 0.2281 | 0.3395 | 0.2729 | 8,151 |

**Matriz de Confusión (Train):**
*   TN: 777,475 | FP: 9,363
*   FN: 5,384 | TP: 2,767

---

### 2.2. Validación (Mes 6)
**AUC: 0.9135**

| Clase | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| **0 (Legítimo)** | 0.9912 | 0.9814 | 0.9863 | 106,718 |
| **1 (Fraude)** | 0.2092 | 0.3621 | 0.2652 | 1,450 |

**Matriz de Confusión (Val):**
*   TN: 104,734 | FP: 1,984
*   FN: 925 | TP: 525

---

### 2.3. Prueba - Test (Mes 7)
**AUC: 0.8928**

| Clase | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| **0 (Legítimo)** | 0.9904 | 0.9842 | 0.9873 | 95,415 |
| **1 (Fraude)** | **0.2541** | **0.3592** | **0.2977** | 1,428 |

**Matriz de Confusión (Test):**
*   TN: 93,909 | FP: 1,506
*   FN: 915 | TP: 513

## 3. Conclusiones y Comparativa

*   **Estabilidad Temporal:** El modelo mantiene un AUC muy alto (~0.89) incluso cuando se enfrenta a datos del futuro (Mes 7), lo que valida que el Split Temporal fue un éxito.
*   **Eficiencia del SMOTE:** Al bajar el ratio de SMOTE al 10%, logramos una **Precisión mucho más alta (25.4% vs 18.4% de la V1)**. Esto significa que las alertas generadas por este modelo son mucho más confiables.
*   **Capacidad de Detección:** El modelo ahora detecta el **36% de los fraudes reales** en el conjunto de prueba, superando el 25% de la versión anterior.

---
*Reporte generado automáticamente - Pipeline de Fraude V2.*
