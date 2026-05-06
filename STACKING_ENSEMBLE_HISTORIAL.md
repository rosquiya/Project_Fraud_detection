# Historial y Estructura (Paper -> Stacking Ensemble v1..v4)

Este repositorio partio desde una **replicacion guiada por paper** y luego se itero el pipeline en **4 versiones** dentro de `stacking_ensemble_1/` a `stacking_ensemble_4/`.

## 1. Punto de partida: replicacion del paper

Referencia principal:

1. `REPORT.md`: reporte de la replicacion del paper **"Financial Fraud Detection Using Explainable AI and Stacking Ensemble Methods"** aplicado a `Base.csv` con target `fraud_bool`.
2. `fraud_paper_report.py`: script que genera el flujo base y escribe resultados en `./artifacts/`.
3. `artifacts/`: salidas de la replicacion (metricas JSON, figuras, SHAP, permutation importance, threshold optimization, etc.).

En esta etapa se implementa (segun `REPORT.md`):

1. Preprocesamiento (imputacion + encoding de categoricas).
2. Manejo de desbalance con SMOTE (solo train).
3. Seleccion de variables con SHAP.
4. Stacking ensemble (XGBoost + LightGBM + CatBoost, meta XGBoost).
5. Evaluacion (ROC-AUC, PR-AUC, Precision/Recall/F1, confusion matrix).
6. Optimizacion de threshold por F1 desde la curva PR.

Nota: Esta base es la "linea paper". Las carpetas `stacking_ensemble_*` son iteraciones posteriores orientadas a mejorar comportamiento (especialmente en escenario temporal/operativo).

## 2. Iteraciones: stacking_ensemble v1..v4

La numeracion de versiones de carpeta es:

1. `stacking_ensemble_1/` = **Stacking Ensemble v1** (equivalente al reporte "Version 2")
2. `stacking_ensemble_2/` = **Stacking Ensemble v2** (equivalente al reporte "Version 3")
3. `stacking_ensemble_3/` = **Stacking Ensemble v3** (equivalente al reporte "Version 4")
4. `stacking_ensemble_4/` = **Stacking Ensemble v4** (equivalente al reporte "Version 5")

Abajo se resume **que se cambio** y **para que** en cada iteracion.

### 2.1. Stacking Ensemble v1 (`stacking_ensemble_1/`)

Documento: `stacking_ensemble_1/REPORT_V2.md`

Cambio principal: pasar a un esquema mas realista de produccion y mejorar precision/recall en un contexto temporal.

1. **Split temporal** (produccion): Train meses 0-5, Val mes 6, Test mes 7.
2. **SMOTE mas conservador**: `sampling_strategy=0.1` (evita ruido del 50/50).
3. **Feature engineering** simple:
   - `income_per_age`
   - `credit_limit_per_income`
4. **Stacking ensemble** (XGB + LGBM + CatBoost) con meta-modelo calibrado sobre Val.

Mejora buscada: alertas mas confiables (menos falsos positivos) manteniendo captura razonable de fraude.

### 2.2. Stacking Ensemble v2 (`stacking_ensemble_2/`)

Documento: `stacking_ensemble_2/REPORT_V3.md`

Cambio principal: agregar una senal no supervisada para capturar patrones raros.

1. **Anomaly detection**: se agrega `IsolationForest` y su score como feature adicional.
2. Se mantiene el **SMOTE 0.1** (se considero mas robusto que solo usar class weights en este dataset).
3. Se mantiene el **split temporal estricto** (meses 0-5 / 6 / 7).

Mejora buscada: aumentar recall/captura sin perder demasiada precision, detectando transacciones "atipicas" que los modelos supervisados pueden pasar por alto.

### 2.3. Stacking Ensemble v3 (`stacking_ensemble_3/`)

Documento: `stacking_ensemble_3/REPORT_V4.md`

Cambio principal: empujar recall de fraude con mas features y estrategia de threshold mas agresiva (aceptando mas FP).

1. **Limpieza / sesgo**:
   - Mantiene `-1 -> NaN` antes de imputar.
   - Elimina `device_fraud_count` (baja varianza / menor valor de generalizacion).
   - Cambia `device_os` a **target encoding out-of-fold** (sin leakage) y elimina la columna cruda.
2. **Feature engineering ampliado** (familias): velocity, financial, identity/contact, behavior, device/history y `risk_score` interpretable.
3. **Balanceo**: cambia de SMOTE 0.1 a **ADASYN 0.2** (solo train).
4. **Threshold**: optimiza por **F2** en validacion (penaliza FN mas fuerte, prioriza recall).

Mejora buscada: capturar mas fraudes reales (sube TP) aun si aumenta el numero de alertas (FP).

### 2.4. Stacking Ensemble v4 (`stacking_ensemble_4/`)

Documento: `stacking_ensemble_4/REPORT_V5.md`

Cambio principal: controlar falsos positivos y robustecer el stacking, manteniendo mejora real vs v2 (V3 historica).

1. **Evitar leakage/ruido de `month`**: se usa solo para el split temporal y se elimina del set de features.
2. **Refinar stacking**:
   - Meta-modelo pasa a `LogisticRegression` regularizada con estandarizacion (menos overfitting que un meta XGBoost en este contexto).
   - Opcional: agrega features de contexto al meta (`income`, `velocity_6h`, `risk_score`).
3. **Balanceo hibrido**: reemplaza ADASYN por **SMOTE-Tomek** (SMOTE 0.1 + limpieza TomekLinks).
4. **Calibracion del anomaly_score**: transforma el score a **percentiles** basados en train ([0,1]).
5. **Risk score mas quirurgico**: pasa a suma **ponderada** (prioriza identidad vs senales mas ruidosas).

Archivos operativos agregados:

1. `feature_engineering_v5.py`: features v4 ajustadas + target encoding OOF + risk_score ponderado.
2. `rethreshold_v5.py`: recalcula threshold desde `preds_val.csv` sin reentrenar (iteracion rapida).
3. `simulate_triage_v5.py`: simulacion por deciles (operacion/triage).
4. `TRIAGE_SIMULATION.md`: reporte de captura por percentiles de riesgo.

Mejora buscada: reducir FP sin volver a perder la mejora de recall lograda en iteraciones previas, y dejar listo un analisis operativo (triage) para decision de negocio.

## 3. Donde estan los resultados (artefactos)

Cada version deja artefactos en su propia carpeta:

1. Base paper: `./artifacts/`
2. v1: `stacking_ensemble_1/artifacts/`
3. v2: `stacking_ensemble_2/artifacts/`
4. v3: `stacking_ensemble_3/artifacts/`
5. v4: `stacking_ensemble_4/artifacts/`

Tip: Para subir a GitHub mas limpio, normalmente se versiona el codigo y reportes `.md`, y se dejan fuera artefactos pesados (`*.png`, `preds_*.csv`, `catboost_info/`, `__pycache__/`). Si quieres, armo un `.gitignore` recomendado para este repo.
