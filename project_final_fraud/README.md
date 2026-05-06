# Fraud Detection Project (Final)

Repositorio listo para GitHub como **una sola version final**.

Incluye:
1. Dataset original (`data/raw/`)
2. EDA reproducible
3. Pipeline final de modelado (features + balanceo + threshold orientado a recall)
4. Simulacion operativa por deciles (para revision manual/step-up)
5. Reporte unico que explica todo: `reports/FINAL_REPORT.md`

## Estructura

`data/raw/`
- `Base.csv`
- `Diccionario.xlsx`

`src/`
- `eda.py`: genera `reports/EDA_REPORT.md` + figuras
- `fraud_v4.py`: entrena/evalua y genera `artifacts/*` + figuras
- `feature_engineering_v4.py`: features nuevas y target encoding de `device_os`
- `simulate_triage.py`: simulacion por deciles (cola operativa)

`reports/`
- `FINAL_REPORT.md` (reporte unico, listo para entregar)
- `EDA_REPORT.md` (generado)
- `TRIAGE_SIMULATION.md` (generado)

`artifacts/`
- `metrics_{train,val,test}.json`
- `summary_v4.json`
- `preds_{train,val,test}.csv`
- `triage_deciles_{val,test}.csv`
- `figures/*.png`

## Como correr

Desde la carpeta `project_final_fraud/`:

1. EDA

```bash
python src/eda.py
```

2. Pipeline final (entrena + evalua + genera figuras y CSVs de predicciones)

```bash
python src/fraud_v4.py
```

3. Simulacion operativa por deciles (usa `artifacts/preds_{val,test}.csv`)

```bash
python src/simulate_triage.py
```

Nota: los scripts estan hechos para ejecutarse tal cual en el workspace, sin necesidad de notebooks.
