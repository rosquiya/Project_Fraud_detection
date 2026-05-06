"""Generate extra test metrics JSON for V4.

Reads `artifacts/metrics_test.json` and writes `artifacts/mas_metricas_test.json`.

Metrics included:
- roc_auc, pr_auc
- tp, fp, fn, tn
- precision_fraude (precision for class 1)
- recall (TPR)
- fpr, fnr
- frd (FDR = FP/(TP+FP))
"""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"


def safe_div(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def main() -> None:
    src = ARTIFACTS / "metrics_test.json"
    dst = ARTIFACTS / "mas_metricas_test.json"

    with open(src, "r", encoding="utf-8") as f:
        m = json.load(f)

    # confusion_matrix layout from sklearn: [[tn, fp], [fn, tp]]
    tn, fp = m["confusion_matrix"][0]
    fn, tp = m["confusion_matrix"][1]
    tn, fp, fn, tp = int(tn), int(fp), int(fn), int(tp)
    n = tn + fp + fn + tp

    report = m["classification_report"]
    # Per-class metrics as reported by sklearn.
    class_0 = {
        "precision": float(report["0"]["precision"]),
        "recall": float(report["0"]["recall"]),
        "f1": float(report["0"]["f1-score"]),
        "support": float(report["0"]["support"]),
    }
    class_1 = {
        "precision": float(report["1"]["precision"]),
        "recall": float(report["1"]["recall"]),
        "f1": float(report["1"]["f1-score"]),
        "support": float(report["1"]["support"]),
    }

    precision_fraude = class_1["precision"]
    recall = safe_div(tp, tp + fn)
    fpr = safe_div(fp, fp + tn)
    fnr = safe_div(fn, fn + tp)
    # User asked for `frd` but clarified it's FDR (false discovery rate).
    frd = safe_div(fp, tp + fp)

    out = {
        "roc_auc": float(m.get("roc_auc", m.get("auc"))),
        "pr_auc": float(m["pr_auc"]),
        "por_clase": {"0": class_0, "1": class_1},
        "precision_fraude": precision_fraude,
        "frd": frd,
        "fnr": fnr,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "recall": recall,
        "fpr": fpr,
        "n": int(n),
        "threshold": float(m.get("threshold")) if "threshold" in m else None,
    }

    with open(dst, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Wrote: {dst}")


if __name__ == "__main__":
    main()
