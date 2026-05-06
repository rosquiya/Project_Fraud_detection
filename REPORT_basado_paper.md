# Reporte (Replicacion de Paper) - Deteccion de Fraude

Este repositorio contiene un ejercicio de deteccion de fraude guiado por el paper del PDF provisto: **"Financial Fraud Detection Using Explainable AI and Stacking Ensemble Methods"**.

El objetivo es replicar el flujo metodologico del paper, pero aplicado a nuestro dataset **`Base.csv`** (1,000,000 filas, 32 columnas) con target **`fraud_bool`**.

## 1. Resumen Ejecutivo

Se implemento un framework de deteccion de fraude basado en:

1. Preprocesamiento (manejo de valores faltantes, encoding de categoricas).
2. Manejo de desbalance con **SMOTE** (solo en train).
3. Seleccion de variables con **SHAP** (top-30 por mean(|SHAP|)).
4. Modelo propuesto por el paper: **Stacking** con modelos base `XGBoost + LightGBM + CatBoost` y meta-modelo `XGBoost`.
5. Evaluacion con metricas orientadas a desbalance: ROC-AUC, PR-AUC, Precision/Recall/F1, Matriz de confusion.
6. Optimizacion de umbral (threshold) maximizando F1 via curva Precision-Recall.

Los artefactos (plots, tablas, JSON con metricas) se escriben en `./artifacts/`.

## 2. Dataset

**Archivo:** `Base.csv`

**Target:** `fraud_bool` (binario 0/1).

**Desbalance:** tasa de fraude aproximada ~1.1% (clase minoritaria).

### 2.1. Diccionario de Datos (Data Dictionary)

Se genera automaticamente en `artifacts/data_dictionary.csv` con:

1. `column`: nombre de columna.
2. `role`: `target` o `feature_numeric` o `feature_categorical`.
3. `dtype`: tipo en pandas.
4. `missing_rate_raw`: porcentaje de NaN reales.
5. `missing_rate_with_sentinel`: porcentaje de NaN considerando `-1` como missing (cuando aplica).
6. `nunique`: cardinalidad.
7. `notes`: nota si se detecto `-1` como centinela.

### 2.2. Valores centinela (-1)

En este dataset no hay NA explicitos, pero hay features numericas con valores `-1` que representan "desconocido/no aplica".

Para alinear el tratamiento con el paper (imputacion de missing), se convirtio `-1 -> NaN` **solo en las columnas donde aparece** y luego se imputo con mediana (numericas).

Esta decision evita que `-1` sea interpretado como un valor real (lo que distorsionaria el modelo).

## 3. EDA (Exploratory Data Analysis)

Se generan:

1. `artifacts/class_distribution.png`: distribucion de clases.
2. `artifacts/missing_rate.csv`: missing por columna (incluyendo `-1` como missing).
3. `artifacts/dist_<feature>.png`: distribuciones por clase para un set de variables representativas.
4. `artifacts/eda_summary.json`: resumen cuantitativo.

Nota: El paper menciona que, con muchos features y significados ofuscados, el EDA visual completo se vuelve poco informativo. Por eso se apoya en SHAP para priorizar features. En nuestro caso, el dataset tiene pocas columnas, pero igualmente seguimos el criterio del paper para mantener consistencia metodologica.

## 4. Preprocesamiento

Replicando el paper:

1. **Missing**: imputacion por mediana (numericas) y moda (categoricas).
2. **Encoding**: "label encoding" para categoricas.

Implementacion:

1. `-1 -> NaN` en columnas detectadas con centinela.
2. `SimpleImputer(strategy='median')` para numericas.
3. `SimpleImputer(strategy='most_frequent')` + `OrdinalEncoder` para categoricas.

Se eligio `OrdinalEncoder` (en lugar de one-hot) para mantener la logica del paper (label encoding) y para no inflar dimensionalidad.

## 5. Split Train/Test y SMOTE

1. Split estratificado 80/20.
2. Se mantiene el test con desbalance original (realista).
3. **SMOTE** se aplica **solo en el conjunto de entrenamiento**.

Motivacion (paper): en fraude la clase 1 es rara; si no se balancea, el modelo tiende a predecir siempre 0. SMOTE genera instancias sinteticas de la clase minoritaria para facilitar el aprendizaje.

Importante: aplicar SMOTE antes del split causaria fuga de informacion (data leakage). Por eso se hace solo sobre train.

## 6. Seleccion de Variables con SHAP

Paper:

1. Entrenar un XGBoost en train.
2. Calcular SHAP values.
3. Seleccionar top-30 por `mean(|SHAP|)`.

En este ejercicio:

1. Entrenamos XGBoost sobre el train balanceado con SMOTE.
2. Calculamos SHAP con `shap.TreeExplainer`.
3. Guardamos:
   - `artifacts/shap_importance.csv`
   - `artifacts/shap_summary.png`
   - `artifacts/selected_features.json`

**Por que feature selection:**

1. Reduce dimensionalidad y potencial sobreajuste.
2. Mejora interpretabilidad (top features explicables).
3. Acelera entrenamiento del stacking.
4. Mantiene coherencia con el enfoque "Explainable AI" del paper.

Nota: para escalabilidad, SHAP puede ser costoso; se usa un subsample maximo para calcular SHAP (mantiene el espiritu del paper, pero con runtime razonable).

## 7. Modelo del Paper: Stacking Ensemble

### 7.1. Modelos base

1. XGBoost
2. LightGBM
3. CatBoost

### 7.2. Meta-learner

`XGBoost` entrenado sobre las probabilidades de los modelos base.

### 7.3. Entrenamiento del stacking

Para evitar leakage en el meta-learner, se generan predicciones **out-of-fold** (5-fold CV dentro del train) para entrenar el meta-modelo.

Esto sigue la idea del paper (usar CV estratificada para robustez) y reduce overfitting tipico de stacking.

## 8. Optuna (Tuning)

El paper utiliza Optuna para optimizar hiperparametros de XGBoost.

Aqui se hace un tuning liviano (20 trials) optimizando ROC-AUC con CV estratificada sobre el train balanceado.

Salida: `artifacts/optuna_best_xgb.json`

## 9. Evaluacion

Artefactos principales:

1. `artifacts/metrics_test_thr_0p5.json` y `artifacts/metrics_test_thr_optimized.json`
2. `artifacts/confusion_matrix_*.png`
3. `artifacts/roc_*.png`
4. `artifacts/pr_*.png`
5. `artifacts/cv_auc.json` (AUC por fold, media y desviacion estandar)

Se reportan:

1. ROC-AUC
2. PR-AUC
3. Precision/Recall/F1
4. Matriz de confusion

### 9.2. Resultados (este run)

Los resultados exactos dependen del run (seed, limites de runtime). En el ultimo run quedaron guardados en JSON dentro de `artifacts/`.

Resumen con threshold optimizado (ver `artifacts/metrics_test_thr_optimized.json`):

1. ROC-AUC: `0.8779`
2. PR-AUC: `0.1339`
3. Clase fraude (1): precision `0.1845`, recall `0.2529`, F1 `0.2134`
4. Matriz de confusion: TN `195328`, FP `2466`, FN `1648`, TP `558`

Cross-validation (ver `artifacts/cv_auc.json`, con stacking ligero para CV):

1. ROC-AUC medio: `0.8400` (std `0.0175`)

### 9.1. Optimizacion de umbral

El paper optimiza el threshold maximizando F1.

Aqui se hace lo mismo con `precision_recall_curve` sobre un holdout del train original (sin SMOTE) para calibrar un umbral mas apropiado que 0.5.

Salida: `artifacts/threshold_optimization.json`

## 10. XAI adicional (paper)

El paper incluye LIME, PDP y Permutation Feature Importance.

En este ejercicio se implementa **Permutation Feature Importance** (subsampleado) porque:

1. Es model-agnostic.
2. Es facil de reproducir.
3. Evita dependencia adicional de UI.

Salidas:

1. `artifacts/permutation_importance.csv`
2. `artifacts/permutation_importance_top20.png`

## 11. Como ejecutar

Desde la raiz del proyecto:

```bash
python fraud_paper_report.py
```

Se creara/actualizara la carpeta `artifacts/`.

### 11.1. Controles de runtime (opcional)

Para datasets grandes, el script incluye limites por default para que sea ejecutable. Si quieres mas fidelidad (mas datos, mas trials, etc) puedes ajustar via variables de entorno:

1. `FRAUD_STACK_TRAIN_MAX_ROWS` (default 120000)
2. `FRAUD_SHAP_MAX_SAMPLES` (default 25000)
3. `FRAUD_TUNE_TRIALS` y `FRAUD_TUNE_MAX_ROWS`
4. `FRAUD_CV_MAX_ROWS`
5. `FRAUD_PERM_MAX_SAMPLES`

Tambien puedes saltarte pasos si solo necesitas ciertos artefactos:

1. `FRAUD_SKIP_CV=1`
2. `FRAUD_SKIP_PERM=1`
