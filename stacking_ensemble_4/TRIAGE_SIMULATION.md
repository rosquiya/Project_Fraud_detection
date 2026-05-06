# Simulacion Operativa: Deciles de Riesgo

Fuente: `preds_{val,test}.csv` generados por `fraud_v4.py`.

Interpretacion: Decile 10 = top 10% mas riesgoso.

## VAL

Total casos: **108,168** | Total fraude(1): **1,450**

- Revisando top **10%**: capturas **60.1%** del fraude (fraudes capturados 872/1450).
- Revisando top **20%**: capturas **76.8%** del fraude (fraudes capturados 1114/1450).
- Revisando top **30%**: capturas **85.6%** del fraude (fraudes capturados 1241/1450).

Tabla por decil (resumen):


| Decil | Casos | Fraude | Fraud rate | % fraude del total | Recall acumulado | Min proba | Avg proba | Max proba |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 10817 | 872 | 0.0806 | 60.1% | 60.1% | 0.0176 | 0.0791 | 0.5523 |
| 9 | 10817 | 242 | 0.0224 | 16.7% | 76.8% | 0.0085 | 0.0117 | 0.0176 |
| 8 | 10817 | 127 | 0.0117 | 8.8% | 85.6% | 0.0067 | 0.0074 | 0.0085 |
| 7 | 10817 | 74 | 0.0068 | 5.1% | 90.7% | 0.0060 | 0.0063 | 0.0067 |
| 6 | 10816 | 37 | 0.0034 | 2.6% | 93.2% | 0.0056 | 0.0058 | 0.0060 |
| 5 | 10817 | 20 | 0.0018 | 1.4% | 94.6% | 0.0053 | 0.0055 | 0.0056 |
| 4 | 10817 | 21 | 0.0019 | 1.4% | 96.1% | 0.0050 | 0.0052 | 0.0053 |
| 3 | 10817 | 25 | 0.0023 | 1.7% | 97.8% | 0.0046 | 0.0048 | 0.0050 |
| 2 | 10817 | 24 | 0.0022 | 1.7% | 99.4% | 0.0041 | 0.0044 | 0.0046 |
| 1 | 10816 | 8 | 0.0007 | 0.6% | 100.0% | 0.0032 | 0.0038 | 0.0041 |


## TEST

Total casos: **96,843** | Total fraude(1): **1,428**

- Revisando top **10%**: capturas **63.4%** del fraude (fraudes capturados 905/1428).
- Revisando top **20%**: capturas **77.9%** del fraude (fraudes capturados 1113/1428).
- Revisando top **30%**: capturas **85.4%** del fraude (fraudes capturados 1220/1428).

Tabla por decil (resumen):


| Decil | Casos | Fraude | Fraud rate | % fraude del total | Recall acumulado | Min proba | Avg proba | Max proba |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 9685 | 905 | 0.0934 | 63.4% | 63.4% | 0.0149 | 0.0663 | 0.5360 |
| 9 | 9684 | 208 | 0.0215 | 14.6% | 77.9% | 0.0079 | 0.0104 | 0.0149 |
| 8 | 9684 | 107 | 0.0110 | 7.5% | 85.4% | 0.0064 | 0.0070 | 0.0079 |
| 7 | 9685 | 59 | 0.0061 | 4.1% | 89.6% | 0.0059 | 0.0061 | 0.0064 |
| 6 | 9684 | 53 | 0.0055 | 3.7% | 93.3% | 0.0055 | 0.0057 | 0.0059 |
| 5 | 9684 | 22 | 0.0023 | 1.5% | 94.8% | 0.0053 | 0.0054 | 0.0055 |
| 4 | 9685 | 24 | 0.0025 | 1.7% | 96.5% | 0.0049 | 0.0051 | 0.0053 |
| 3 | 9684 | 23 | 0.0024 | 1.6% | 98.1% | 0.0045 | 0.0047 | 0.0049 |
| 2 | 9684 | 14 | 0.0014 | 1.0% | 99.1% | 0.0040 | 0.0043 | 0.0045 |
| 1 | 9684 | 13 | 0.0013 | 0.9% | 100.0% | 0.0031 | 0.0038 | 0.0040 |

