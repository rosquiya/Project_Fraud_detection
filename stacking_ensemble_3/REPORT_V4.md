# Reporte de Deteccion de Fraude - Version 4 (Recall Focus)

Base: `version_mejorada_3/fraud_v3.py`.

## 1. Objetivo

Mejorar el **recall de la clase 1 (fraude)** manteniendo el **split temporal estricto**:

1. Train: `month <= 5`
2. Val: `month == 6`
3. Test: `month == 7`

## 2. Cambios Implementados (V3 -> V4)

### Pilar 1: Limpieza / sesgo

1. Se mantiene `-1 -> NaN` antes de imputar (igual que V3).
2. Se elimina `device_fraud_count` (segun diccionario, rango `[0,1]`; baja varianza y poco valor para generalizacion).
3. `device_os` deja de ir como categorica ordinal:
1. En train: **target encoding out-of-fold** (sin leakage).
2. En val/test: se aplica el mapping aprendido (fallback a la media global).
3. Se elimina la columna cruda `device_os` del modelo.

### Pilar 2: Nuevas features

Se agregan features derivadas (ver `verision_mejorada_4/feature_engineering_v4.py`). Principales familias:

1. **Velocity**: ratios/diffs entre `velocity_6h`, `velocity_24h`, `velocity_4w` + banderas de spikes.
2. **Financial**: `credit_limit_per_income`, `amount_vs_income`, banderas de outliers.
3. **Identity/Contact**: `identity_mismatch` desde `name_email_similarity`, `dob_suspicious`.
4. **Behavior**: `quick_session`, `abandoned_session`.
5. **Device/History**: `device_email_reuse`, `new_customer`.
6. **Composite**: `risk_score` (suma interpretable de banderas de riesgo).

Se mantiene el **anomaly score** (IsolationForest) como feature adicional (igual que V3).

### Pilar 3: Balanceo

1. V3: SMOTE `sampling_strategy=0.1`
2. V4: **ADASYN** `sampling_strategy=0.2` (solo en train)

### Pilar 4: Threshold

1. V3: umbral optimizado por **F1** en validacion.
2. V4: umbral optimizado por **F2** en validacion (penaliza FN mas fuerte).

## 3. Resultados (Test)

### V3 (baseline)

1. AUC: `0.8959`
2. Precision clase 1: `0.2467`
3. Recall clase 1: `0.3655`
4. Matriz de confusion (test):
1. TN=93821, FP=1594
2. FN=906, TP=522
5. Threshold (val, F1): `0.118868`

### V4 (nuevo)

1. AUC: `0.8858`
2. Precision clase 1: `0.1802`
3. Recall clase 1: `0.4510`
4. Matriz de confusion (test):
1. TN=92486, FP=2929
2. FN=784, TP=644
5. Threshold (val, F2): `0.073465`

### Ganancia clave (fraude=1)

1. Recall: `0.3655 -> 0.4510`  (**+8.55 pp**)
2. Fraudes detectados (TP): `522 -> 644` (**+122**)
3. Fraudes perdidos (FN): `906 -> 784` (**-122**)
4. Costo: FP sube `1594 -> 2929` (**+1335**)

## 4. Artefactos generados

Carpeta: `verision_mejorada_4/artifacts/`

1. Metric as JSON: `metrics_{train,val,test}.json`, `summary_v4.json`
2. Figuras (png) en `verision_mejorada_4/artifacts/figures/`:
1. `confusion_matrix_{train,val,test}.png`
2. `pr_curve_{train,val,test}.png`
3. `roc_curve_{train,val,test}.png`
4. `score_hist_{train,val,test}.png`

## 5. Notas

1. El umbral F2 en V4 prioriza recall, por eso sube FP y baja precision.
2. Si quieres controlar FP sin perder mucho recall, el siguiente ajuste natural es imponer una restriccion (ej: recall minimo) y buscar umbral que minimice FP, o usar un costo explicito (FN:FP).
