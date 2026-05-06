"""Recompute threshold from saved probabilities.

Purpose: Avoid re-training (SMOTE-Tomek can be slow). Uses the meta-model probabilities
saved in `artifacts/preds_{train,val,test}.csv` to:

1) Choose threshold on VAL by F1 or F2
2) Re-evaluate TRAIN/VAL/TEST
3) Write `artifacts/metrics_*_rethreshold.json` and `artifacts/summary_rethreshold_v5.json`
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"


def optimize_threshold(y_true: np.ndarray, proba: np.ndarray, objective: str) -> dict:
    precisions, recalls, thresholds = precision_recall_curve(y_true, proba)
    if objective.lower() == "f2":
        f = (5 * precisions[:-1] * recalls[:-1]) / (4 * precisions[:-1] + recalls[:-1] + 1e-12)
        key = "best_f2"
    else:
        f = (2 * precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-12)
        key = "best_f1"
    idx = int(np.argmax(f))
    return {
        "objective": objective.lower(),
        "best_threshold": float(thresholds[idx]),
        key: float(f[idx]),
        "precision_at_best": float(precisions[idx]),
        "recall_at_best": float(recalls[idx]),
    }


def eval_split(y_true: np.ndarray, proba: np.ndarray, thr: float) -> dict:
    y_pred = (proba >= thr).astype(int)
    rep = classification_report(y_true, y_pred, output_dict=True)
    cm = confusion_matrix(y_true, y_pred)
    auc = roc_auc_score(y_true, proba)
    return {
        "auc": float(auc),
        "threshold": float(thr),
        "classification_report": rep,
        "confusion_matrix": cm.tolist(),
    }


def main() -> None:
    objective = "f2"

    val = pd.read_csv(ARTIFACTS / "preds_val.csv")
    thr_info = optimize_threshold(val.y_true.values, val.proba.values, objective=objective)
    thr = thr_info["best_threshold"]

    out = {
        "threshold_selection": thr_info,
        "metrics": {},
    }
    for split in ["train", "val", "test"]:
        df = pd.read_csv(ARTIFACTS / f"preds_{split}.csv")
        res = eval_split(df.y_true.values, df.proba.values, thr)
        out["metrics"][split] = res
        with open(ARTIFACTS / f"metrics_{split}_rethreshold.json", "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)

    with open(ARTIFACTS / "summary_rethreshold_v5.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    test = out["metrics"]["test"]
    print(
        f"Rethreshold ({objective}) test: thr={thr:.6f} "
        f"P1={test['classification_report']['1']['precision']:.4f} "
        f"R1={test['classification_report']['1']['recall']:.4f} "
        f"F1={test['classification_report']['1']['f1-score']:.4f}"
    )


if __name__ == "__main__":
    main()
