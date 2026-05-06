# Simulacion Operativa: Deciles de Riesgo

Fuente: `preds_{val,test}.csv` generados por `fraud_v4.py`.

Interpretacion: Decile 10 = top 10% mas riesgoso.

## VAL

Total casos: **108,168** | Total fraude(1): **1,450**

- Revisando top **10%**: capturas **68.6%** del fraude (fraudes capturados 995/1450).
- Revisando top **20%**: capturas **83.8%** del fraude (fraudes capturados 1215/1450).
- Revisando top **30%**: capturas **91.7%** del fraude (fraudes capturados 1329/1450).

Tabla por decil (resumen):


| Decil | Casos | Fraude | Fraud rate | % fraude del total | Recall acumulado | Min proba | Avg proba | Max proba |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 10817 | 995 | 0.0920 | 68.6% | 68.6% | 0.0332 | 0.0876 | 0.3811 |
| 9 | 10817 | 220 | 0.0203 | 15.2% | 83.8% | 0.0138 | 0.0220 | 0.0332 |
| 8 | 10817 | 114 | 0.0105 | 7.9% | 91.7% | 0.0074 | 0.0103 | 0.0138 |
| 7 | 10817 | 65 | 0.0060 | 4.5% | 96.1% | 0.0046 | 0.0058 | 0.0074 |
| 6 | 10816 | 31 | 0.0029 | 2.1% | 98.3% | 0.0029 | 0.0037 | 0.0046 |
| 5 | 10817 | 17 | 0.0016 | 1.2% | 99.4% | 0.0015 | 0.0022 | 0.0029 |
| 4 | 10817 | 6 | 0.0006 | 0.4% | 99.9% | 0.0008 | 0.0011 | 0.0015 |
| 3 | 10817 | 2 | 0.0002 | 0.1% | 100.0% | 0.0005 | 0.0006 | 0.0008 |
| 2 | 10817 | 0 | 0.0000 | 0.0% | 100.0% | 0.0003 | 0.0004 | 0.0005 |
| 1 | 10816 | 0 | 0.0000 | 0.0% | 100.0% | 0.0001 | 0.0002 | 0.0003 |


## TEST

Total casos: **96,843** | Total fraude(1): **1,428**

- Revisando top **10%**: capturas **66.9%** del fraude (fraudes capturados 955/1428).
- Revisando top **20%**: capturas **80.6%** del fraude (fraudes capturados 1151/1428).
- Revisando top **30%**: capturas **87.3%** del fraude (fraudes capturados 1247/1428).

Tabla por decil (resumen):


| Decil | Casos | Fraude | Fraud rate | % fraude del total | Recall acumulado | Min proba | Avg proba | Max proba |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 9685 | 955 | 0.0986 | 66.9% | 66.9% | 0.0295 | 0.0815 | 0.4311 |
| 9 | 9684 | 196 | 0.0202 | 13.7% | 80.6% | 0.0108 | 0.0176 | 0.0294 |
| 8 | 9684 | 96 | 0.0099 | 6.7% | 87.3% | 0.0058 | 0.0079 | 0.0108 |
| 7 | 9685 | 73 | 0.0075 | 5.1% | 92.4% | 0.0037 | 0.0047 | 0.0058 |
| 6 | 9684 | 39 | 0.0040 | 2.7% | 95.2% | 0.0020 | 0.0029 | 0.0037 |
| 5 | 9684 | 23 | 0.0024 | 1.6% | 96.8% | 0.0010 | 0.0015 | 0.0020 |
| 4 | 9685 | 16 | 0.0017 | 1.1% | 97.9% | 0.0006 | 0.0008 | 0.0010 |
| 3 | 9684 | 15 | 0.0015 | 1.1% | 98.9% | 0.0004 | 0.0005 | 0.0006 |
| 2 | 9684 | 9 | 0.0009 | 0.6% | 99.6% | 0.0003 | 0.0003 | 0.0004 |
| 1 | 9684 | 6 | 0.0006 | 0.4% | 100.0% | 0.0001 | 0.0002 | 0.0003 |

