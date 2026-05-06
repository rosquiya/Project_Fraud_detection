# Fraud Detection (Final Version)

Este proyecto se presenta como **una sola version final** (pipeline V4), pero documenta el trabajo realizado (EDA, decisiones, y comparacion contra el baseline previo).

## 1. Contexto de negocio

Problema: deteccion de fraude con clases altamente desbalanceadas. El costo de **no detectar fraude (FN)** suele ser mucho mayor que el costo de **revisar una alerta falsa (FP)**.

Objetivo de la version final: **subir recall de la clase 1 (fraude)** de manera controlada y operable (triage por deciles/quintiles).

## 2. Datos

Archivos:
1. `data/raw/Base.csv`
2. `data/raw/Diccionario.xlsx`

Target: `fraud_bool` (1=fraude, 0=legitimo)

Split temporal estricto (sin leakage):
1. Train: `month <= 5`
2. Val: `month == 6`
3. Test: `month == 7`

EDA reproducible: `reports/EDA_REPORT.md` (generado por `src/eda.py`).

## 3. Metodologia (pipeline final)

Codigo: `src/fraud_v4.py` + `src/feature_engineering_v4.py`.

### 3.1 Limpieza

1. Para columnas numericas: `-1 -> NaN` antes de imputar (mejor tratamiento de missing).
2. Se elimina `device_fraud_count` (rango documentado [0,1]; baja varianza y bajo aporte a generalizacion en este dataset).

### 3.2 Feature Engineering (final)

1. Target encoding OOF para `device_os`:
1. Train: encoding out-of-fold (evita leakage).
2. Val/Test: mapping aprendido con fallback a media global.
3. Se elimina `device_os` crudo.

2. Features derivadas (familias):
1. Velocity: ratios/diffs y banderas de spikes.
2. Financial: limites/ingreso, monto/ingreso, banderas de outliers.
3. Identity/Contact: mismatch nombre-email, DOB emails.
4. Behavior: sesion corta, abandono.
5. Device/History: reuse device-email, cliente nuevo.
6. `risk_score`: suma interpretable de banderas.

### 3.3 Preprocesamiento

1. Numericas: imputacion mediana + `StandardScaler`
2. Categoricas restantes: imputacion moda + `OrdinalEncoder`

### 3.4 Señal de anomalia

Se entrena `IsolationForest` (solo train) y su score se agrega como feature adicional.

### 3.5 Balanceo

Se aplica **ADASYN** en train (`sampling_strategy=0.2`) para aumentar sensibilidad (captura) en la frontera.

### 3.6 Modelos

Stacking:
1. Modelos base: XGBoost + LightGBM + CatBoost
2. Meta-model: XGBoost entrenado sobre las probabilidades de los 3 modelos base en validacion

### 3.7 Threshold

El umbral se selecciona en validacion maximizando **F2** (prioriza recall; penaliza FN).

## 4. Resultados (test)

Baseline previo (referencia historica): V3 en `version_mejorada_3`.

### 4.1 Metric as (Clase 1: fraude)

1. V3 (test):
1. Recall(1): 0.3655
2. Precision(1): 0.2467
3. AUC: 0.8959
4. TP=522, FN=906, FP=1594, TN=93821

2. Version final (V4, test):
1. Recall(1): 0.4510
2. Precision(1): 0.1802
3. AUC: 0.8858
4. TP=644, FN=784, FP=2929, TN=92486

Interpretacion de negocio:
1. +122 fraudes detectados (TP)
2. -122 fraudes perdidos (FN)
3. +1335 alertas falsas adicionales (FP)

Figuras generadas (ver `artifacts/figures/`):
1. `pr_curve_test.png`
2. `roc_curve_test.png`
3. `confusion_matrix_test.png`
4. `score_hist_test.png`

## 5. Operacion en produccion (deciles/quintiles)

El output del modelo se usa como **score de riesgo** y se implementa triage por percentiles.

Simulacion reproducible: `src/simulate_triage.py` (usa `artifacts/preds_{val,test}.csv`).

Resumen (TEST):
1. Revisando top 10% de riesgo: se captura 66.9% del fraude
2. Revisando top 20%: se captura 80.6% del fraude
3. Revisando top 30%: se captura 87.3% del fraude

Detalle: `reports/TRIAGE_SIMULATION.md` y `artifacts/triage_deciles_{val,test}.csv`.

## 6. Como ejecutar (reproducible)

Desde la raiz `project_final_fraud/`:

1. EDA
```bash
python src/eda.py
```

2. Entrenamiento + evaluacion + artefactos
```bash
python src/fraud_v4.py
```

3. Simulacion por deciles (operacion)
```bash
python src/simulate_triage.py
```
