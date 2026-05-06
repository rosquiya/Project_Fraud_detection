# Reporte de Deteccion de Fraude - Version 5 (Precision Control)

Base: `verision_mejorada_4` (V4) y `version_mejorada_3` (V3 como referencia historica).

Objetivo de V5: **reducir falsos positivos** manteniendo una mejora real de **recall** vs V3.

## 1. Cambios implementados (segun recomendaciones)

1. **Eliminar leakage/ruido de `month`**
   - V5 usa `month` solo para el split temporal.
   - `month` se elimina del set de features.

2. **Refinar stacking (evitar overfitting del meta-modelo)**
   - Meta-modelo: de `XGBClassifier` -> `LogisticRegression` (regularizada) con estandarizacion.
   - (Opcional activado) Se agregan 3 features de contexto al meta-modelo: `income`, `velocity_6h`, `risk_score`.

3. **Sustituir ADASYN por muestreo hibrido**
   - V4: ADASYN(0.2)
   - V5: **SMOTE-Tomek** (SMOTE 0.1 + limpieza por TomekLinks)
   - Nota: en este dataset SMOTE-Tomek es computacionalmente costoso (se ejecuto, pero tarda).

4. **Calibracion / escalado del anomaly_score**
   - El `anomaly_score` (IsolationForest) se transforma a **percentiles** basados en train (rango [0,1]).

5. **Risk score quirurgico**
   - `risk_score` deja de ser suma simple y pasa a ser **suma ponderada**.
   - Se priorizan banderas de identidad (ej: `identity_mismatch`) por encima de señales ruidosas (ej: `quick_session`).

## 2. Arquitectura del codigo

1. `fraud_v5.py`: pipeline completo (split, features, preprocess, anomaly, balanceo, modelos, threshold, artefactos)
2. `feature_engineering_v5.py`: features V5 + target encoding OOF + risk_score ponderado
3. `rethreshold_v5.py`: recalcula el threshold desde `preds_val.csv` sin reentrenar (para iterar rapido)
4. `simulate_triage_v5.py`: simulacion operativa por deciles (top 10/20/30%)

## 3. Resultados

### 3.1 Referencias

V3 (test):
1. Recall(1)=0.3655, Precision(1)=0.2467
2. TP=522, FN=906, FP=1594, TN=93821

V4 (test, F2):
1. Recall(1)=0.4510, Precision(1)=0.1802
2. TP=644, FN=784, FP=2929, TN=92486

### 3.2 V5 (SMOTE-Tomek + LR meta)

V5 entrenado y evaluado.

Como SMOTE-Tomek tarda mucho, el ajuste de threshold se itera con `rethreshold_v5.py` usando las probabilidades ya guardadas.

**V5 (test, threshold optimizado por F2 sobre VAL con `rethreshold_v5.py`):**
1. Recall(1)=0.3908
2. Precision(1)=0.1888
3. Matriz de confusion (test): TN=93017, FP=2398, FN=870, TP=558

Lectura:
1. Vs V4: baja recall (0.4510 -> 0.3908) pero baja FP (2929 -> 2398).
2. Vs V3: sube recall (0.3655 -> 0.3908) y sube TP (522 -> 558) con FP moderado.

## 4. Operacion en produccion (deciles)

El ranking sigue siendo util para triage:
1. Ver `TRIAGE_SIMULATION.md` (generado por `simulate_triage_v5.py`).
2. En TEST, revisando top 10% de riesgo se captura ~63.4% del fraude.

## 5. Archivos generados

Carpeta `artifacts/`:
1. `preds_{train,val,test}.csv`
2. `metrics_{train,val,test}.json`
3. `metrics_{train,val,test}_rethreshold.json` y `summary_rethreshold_v5.json`
4. Figuras en `artifacts/figures/`
