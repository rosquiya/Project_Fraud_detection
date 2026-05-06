"""Fraud Detection V5: reduce FP while retaining recall.

Key changes vs V4:
1) `month` is used ONLY for splitting (dropped from features).
2) ADASYN -> SMOTE-Tomek to reduce boundary noise and false positives.
3) IsolationForest anomaly score is scaled to train percentiles.
4) Meta-model: XGBoost -> regularized LogisticRegression (more robust with few inputs).
5) Threshold optimized on validation by F1 (default) or F2 (configurable).

Artifacts:
- metrics_{train,val,test}.json
- summary_v5.json
- preds_{train,val,test}.csv
- figures/*.png
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression

from imblearn.combine import SMOTETomek
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import TomekLinks

from xgboost import XGBClassifier
import lightgbm as lgb
from catboost import CatBoostClassifier

from feature_engineering_v5 import engineer_features_v4 as engineer_features_v5


# Configuration
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT.parent / "Base.csv"
ARTIFACTS = ROOT / "artifacts"
FIGURES = ARTIFACTS / "figures"
ARTIFACTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

TARGET_COL = "fraud_bool"
RANDOM_STATE = 42

# V5 configuration knobs
META_USE_CONTEXT_FEATURES = True
META_CONTEXT_COLS = ["income", "velocity_6h", "risk_score"]
THRESHOLD_OBJECTIVE = "f2"  # "f1" or "f2"
SMOTE_SAMPLING_STRATEGY = 0.1


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Keep V3's known helpful ratios.
    df["income_per_age"] = df["income"] / (df["customer_age"] + 1)
    df["credit_limit_per_income_raw"] = df["proposed_credit_limit"] / (df["income"] + 0.01)
    return df


def sentinel_to_nan(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    out = df.copy()
    for col in numeric_cols:
        if (out[col] == -1).any():
            out[col] = out[col].replace(-1, np.nan)
    return out


def _to_train_percentile(train_scores: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Map scores to [0,1] percentiles using train distribution."""
    train_sorted = np.sort(train_scores)
    # rank in sorted train array
    ranks = np.searchsorted(train_sorted, scores, side="right")
    return (ranks / max(len(train_sorted), 1)).astype(float)


def add_anomaly_score_scaled(
    X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    print("Computing anomaly scores (Isolation Forest)...")
    # Keep this modest to control runtime.
    iso = IsolationForest(n_estimators=120, contamination=0.01, random_state=RANDOM_STATE, n_jobs=-1)
    iso.fit(X_train)
    train_score = iso.decision_function(X_train)
    val_score = iso.decision_function(X_val)
    test_score = iso.decision_function(X_test)

    # Scale to percentiles to avoid dominating by numeric scale.
    train_p = _to_train_percentile(train_score, train_score)
    val_p = _to_train_percentile(train_score, val_score)
    test_p = _to_train_percentile(train_score, test_score)
    return (
        np.column_stack([X_train, train_p]),
        np.column_stack([X_val, val_p]),
        np.column_stack([X_test, test_p]),
    )


def fbeta_from_pr(precisions: np.ndarray, recalls: np.ndarray, beta: float) -> np.ndarray:
    b2 = beta * beta
    return (1 + b2) * (precisions * recalls) / (b2 * precisions + recalls + 1e-12)


def optimize_threshold_f2(y_true: np.ndarray, proba: np.ndarray) -> Dict:
    precisions, recalls, thresholds = precision_recall_curve(y_true, proba)
    # thresholds has len = len(precisions)-1; align by dropping last point.
    f2 = fbeta_from_pr(precisions[:-1], recalls[:-1], beta=2.0)
    idx = int(np.argmax(f2))
    return {
        "best_threshold": float(thresholds[idx]),
        "best_f2": float(f2[idx]),
        "precision_at_best": float(precisions[idx]),
        "recall_at_best": float(recalls[idx]),
    }


def optimize_threshold_f1(y_true: np.ndarray, proba: np.ndarray) -> Dict:
    precisions, recalls, thresholds = precision_recall_curve(y_true, proba)
    f1 = (2 * precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-12)
    idx = int(np.argmax(f1))
    return {
        "best_threshold": float(thresholds[idx]),
        "best_f1": float(f1[idx]),
        "precision_at_best": float(precisions[idx]),
        "recall_at_best": float(recalls[idx]),
    }


def plot_curves(y_true: np.ndarray, proba: np.ndarray, threshold: float, prefix: str) -> Dict[str, float]:
    # PR curve
    precisions, recalls, thresholds = precision_recall_curve(y_true, proba)
    pr_auc = float(auc(recalls, precisions))
    plt.figure(figsize=(7, 5))
    plt.plot(recalls, precisions, label=f"PR AUC={pr_auc:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall ({prefix})")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(FIGURES / f"pr_curve_{prefix}.png", dpi=160)
    plt.close()

    # ROC curve
    fpr, tpr, _ = roc_curve(y_true, proba)
    roc_auc = float(roc_auc_score(y_true, proba))
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f"ROC AUC={roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.7)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC ({prefix})")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIGURES / f"roc_curve_{prefix}.png", dpi=160)
    plt.close()

    # Score histogram
    plt.figure(figsize=(7, 5))
    plt.hist(proba[y_true == 0], bins=60, alpha=0.6, label="Class 0", density=True)
    plt.hist(proba[y_true == 1], bins=60, alpha=0.6, label="Class 1", density=True)
    plt.axvline(threshold, color="black", linestyle="--", label=f"thr={threshold:.4f}")
    plt.xlabel("Predicted probability")
    plt.ylabel("Density")
    plt.title(f"Score Distribution ({prefix})")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="upper center")
    plt.tight_layout()
    plt.savefig(FIGURES / f"score_hist_{prefix}.png", dpi=160)
    plt.close()

    return {"pr_auc": pr_auc, "roc_auc": roc_auc}


def plot_confusion(cm: np.ndarray, prefix: str) -> None:
    plt.figure(figsize=(5.6, 4.6))
    plt.imshow(cm, interpolation="nearest")
    plt.title(f"Confusion Matrix ({prefix})")
    plt.colorbar()
    ticks = np.arange(2)
    plt.xticks(ticks, ["0", "1"])
    plt.yticks(ticks, ["0", "1"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.ylabel("True")
    plt.xlabel("Pred")
    plt.tight_layout()
    plt.savefig(FIGURES / f"confusion_matrix_{prefix}.png", dpi=160)
    plt.close()


def save_predictions_csv(y_true: np.ndarray, proba: np.ndarray, prefix: str) -> None:
    # No stable transaction id in this dataset; keep row_number for reproducibility.
    df = pd.DataFrame(
        {
            "row_number": np.arange(len(y_true), dtype=int),
            "y_true": y_true.astype(int),
            "proba": proba.astype(float),
        }
    )
    df.to_csv(ARTIFACTS / f"preds_{prefix}.csv", index=False)


def main() -> None:
    print("Loading data...")
    df = load_data()
    df = sentinel_to_nan(df)

    # Temporal Split (unchanged)
    train_df = df[df["month"] <= 5].copy()
    val_df = df[df["month"] == 6].copy()
    test_df = df[df["month"] == 7].copy()

    # Drop month from features (use only for split)
    X_train_raw = train_df.drop(columns=[TARGET_COL, "month"])
    y_train = train_df[TARGET_COL].values
    X_val_raw = val_df.drop(columns=[TARGET_COL, "month"])
    y_val = val_df[TARGET_COL].values
    X_test_raw = test_df.drop(columns=[TARGET_COL, "month"])
    y_test = test_df[TARGET_COL].values

    # Feature engineering V4 (fit encoders on train)
    fe_state: Dict = {"random_state": RANDOM_STATE}
    X_train_fe, fe_state = engineer_features_v5(X_train_raw, y=y_train, fit=True, state=fe_state)
    X_val_fe, fe_state = engineer_features_v5(X_val_raw, fit=False, state=fe_state)
    X_test_fe, fe_state = engineer_features_v5(X_test_raw, fit=False, state=fe_state)

    # Preprocessing (numerical + remaining categoricals)
    num_cols = X_train_fe.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_train_fe.select_dtypes(exclude=[np.number]).columns.tolist()

    pre = Pipeline(
        [
            (
                "pre",
                ColumnTransformer(
                    [
                        (
                            "num",
                            Pipeline(
                                [
                                    ("imputer", SimpleImputer(strategy="median")),
                                    ("scaler", StandardScaler()),
                                ]
                            ),
                            num_cols,
                        ),
                        (
                            "cat",
                            Pipeline(
                                [
                                    ("imputer", SimpleImputer(strategy="most_frequent")),
                                    (
                                        "enc",
                                        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                                    ),
                                ]
                            ),
                            cat_cols,
                        ),
                    ]
                ),
            )
        ]
    )

    X_train_p = pre.fit_transform(X_train_fe)
    X_val_p = pre.transform(X_val_fe)
    X_test_p = pre.transform(X_test_fe)

    # Add anomaly score feature
    X_train_p, X_val_p, X_test_p = add_anomaly_score_scaled(X_train_p, X_val_p, X_test_p)

    # SMOTE-Tomek: synthetic minority + boundary cleaning
    print(f"Applying SMOTE-Tomek (SMOTE sampling_strategy={SMOTE_SAMPLING_STRATEGY})...")
    smt = SMOTETomek(
        smote=SMOTE(sampling_strategy=SMOTE_SAMPLING_STRATEGY, random_state=RANDOM_STATE, k_neighbors=3),
        tomek=TomekLinks(sampling_strategy="majority", n_jobs=-1),
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    X_train_bal, y_train_bal = smt.fit_resample(X_train_p, y_train)

    print("Training base models...")
    xgb = XGBClassifier(
        n_estimators=450,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgb.fit(X_train_bal, y_train_bal)

    lgbm = lgb.LGBMClassifier(
        n_estimators=650,
        learning_rate=0.05,
        num_leaves=64,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=RANDOM_STATE,
    )
    lgbm.fit(X_train_bal, y_train_bal)

    cat = CatBoostClassifier(
        iterations=650,
        learning_rate=0.05,
        depth=8,
        verbose=False,
        random_seed=RANDOM_STATE,
    )
    cat.fit(X_train_bal, y_train_bal)

    base_models = {"xgb": xgb, "lgbm": lgbm, "cat": cat}

    # Meta-model on validation (stacking)
    print("Training meta-model...")
    val_probs = np.column_stack([m.predict_proba(X_val_p)[:, 1] for m in base_models.values()])

    def build_meta_X(probs: np.ndarray, X_fe: pd.DataFrame) -> np.ndarray:
        if not META_USE_CONTEXT_FEATURES:
            return probs
        cols = [c for c in META_CONTEXT_COLS if c in X_fe.columns]
        if not cols:
            return probs
        ctx = X_fe[cols].copy()
        # simple impute for meta features
        for c in cols:
            ctx[c] = pd.to_numeric(ctx[c], errors="coerce")
            ctx[c] = ctx[c].fillna(ctx[c].median())
        return np.column_stack([probs, ctx.values])

    X_meta_val = build_meta_X(val_probs, X_val_fe)

    meta_base = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "lr",
                LogisticRegression(
                    penalty="l2",
                    C=1.0,
                    solver="lbfgs",
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    # Optional calibration wrapper (kept off by default)
    use_calibration = False
    if use_calibration:
        meta = CalibratedClassifierCV(meta_base, method="sigmoid", cv=3)
    else:
        meta = meta_base
    meta.fit(X_meta_val, y_val)

    # Optimize threshold by F2 on validation
    val_final_probs = meta.predict_proba(X_meta_val)[:, 1]
    if THRESHOLD_OBJECTIVE.lower() == "f2":
        thr_info = optimize_threshold_f2(y_val, val_final_probs)
    else:
        thr_info = optimize_threshold_f1(y_val, val_final_probs)
    best_thr = thr_info["best_threshold"]
    if "best_f2" in thr_info:
        print(f"Best threshold (F2, val): {best_thr:.6f} | F2={thr_info['best_f2']:.4f} | P={thr_info['precision_at_best']:.4f} | R={thr_info['recall_at_best']:.4f}")
    else:
        print(f"Best threshold (F1, val): {best_thr:.6f} | F1={thr_info['best_f1']:.4f} | P={thr_info['precision_at_best']:.4f} | R={thr_info['recall_at_best']:.4f}")

    def evaluate(X: np.ndarray, X_fe: pd.DataFrame, y: np.ndarray, name: str) -> Dict:
        base_p = np.column_stack([m.predict_proba(X)[:, 1] for m in base_models.values()])
        X_meta = build_meta_X(base_p, X_fe)
        probs = meta.predict_proba(X_meta)[:, 1]
        y_pred = (probs >= best_thr).astype(int)
        report = classification_report(y, y_pred, output_dict=True)
        cm = confusion_matrix(y, y_pred)
        auc_val = roc_auc_score(y, probs)
        curves = plot_curves(y, probs, best_thr, prefix=name)
        plot_confusion(cm, prefix=name)
        res = {
            "auc": float(auc_val),
            "pr_auc": float(curves["pr_auc"]),
            "roc_auc": float(curves["roc_auc"]),
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
            "threshold": float(best_thr),
        }
        with open(ARTIFACTS / f"metrics_{name}.json", "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)

        # For business simulation (deciles/quintiles) we need row-level scores.
        save_predictions_csv(y_true=y, proba=probs, prefix=name)
        return res

    print("Evaluating...")
    m_train = evaluate(X_train_p, X_train_fe, y_train, "train")
    m_val = evaluate(X_val_p, X_val_fe, y_val, "val")
    m_test = evaluate(X_test_p, X_test_fe, y_test, "test")

    # Summary
    summary = {
        "methodology": "V5: drop month feature, device_os target encoding (OOF), +derived features, SMOTE-Tomek, anomaly score scaled to percentiles, LogisticRegression meta-model, threshold by F1/F2, temporal split",
        "best_threshold": float(best_thr),
        "threshold_selection": thr_info,
        "feature_engineering_state": {
            "dropped_columns": ["device_fraud_count", "device_os"],
            "added_columns_hint": "See feature_engineering_v5.py; includes device_os_te, velocity ratios, weighted risk_score, etc.",
        },
        "metrics": {"train": m_train, "val": m_val, "test": m_test},
    }
    with open(ARTIFACTS / "summary_v5.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        "Results (Test V5): "
        f"AUC={m_test['auc']:.4f}, Recall-C1={m_test['classification_report']['1']['recall']:.4f}, "
        f"Precision-C1={m_test['classification_report']['1']['precision']:.4f}, "
        f"F1-C1={m_test['classification_report']['1']['f1-score']:.4f}"
    )


if __name__ == "__main__":
    main()
