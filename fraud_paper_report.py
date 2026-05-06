"""Fraud detection report (paper-replication) for Base.csv.

Implements, as closely as possible, the workflow described in the provided
paper PDF ("Financial Fraud Detection Using Explainable AI and Stacking
Ensemble Methods") but adapted to this dataset:

Workflow:
1) Load data and identify target (fraud_bool)
2) Basic EDA outputs (tables/plots)
3) Preprocessing: sentinel handling (-1), imputation, encoding
4) Train/test split (stratified) with imbalanced test kept intact
5) Class imbalance handling: SMOTE applied only to training data
6) Feature selection: train XGBoost, compute SHAP values, select top-K
7) Model: Stacking ensemble (XGBoost, LightGBM, CatBoost) with XGBoost meta
8) Evaluation: ROC-AUC, PR-AUC, precision/recall/F1, confusion matrix
9) Threshold optimization: maximize F1 on validation predictions
10) XAI add-ons (where feasible): SHAP summary, permutation importance, PDP

Outputs are written to ./artifacts/.

Note: This script is intentionally self-contained and heavily commented to
serve as the basis for a paper-like report.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from imblearn.over_sampling import SMOTE

import shap
import optuna

from xgboost import XGBClassifier
import lightgbm as lgb
from catboost import CatBoostClassifier

import matplotlib


# Use a non-interactive backend so the script can run headless.
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "Base.csv"
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)


TARGET_COL = "fraud_bool"  # dataset-specific; aligns with user's Base.csv
RANDOM_STATE = 42

# Runtime controls (keep methodology intact, but bound compute for 1M rows)
TUNE_TRIALS = int(os.environ.get("FRAUD_TUNE_TRIALS", "12"))
TUNE_MAX_ROWS = int(os.environ.get("FRAUD_TUNE_MAX_ROWS", "120000"))
SHAP_MAX_SAMPLES = int(os.environ.get("FRAUD_SHAP_MAX_SAMPLES", "25000"))
STACK_TRAIN_MAX_ROWS = int(os.environ.get("FRAUD_STACK_TRAIN_MAX_ROWS", "120000"))
PERM_MAX_SAMPLES = int(os.environ.get("FRAUD_PERM_MAX_SAMPLES", "15000"))
CV_MAX_ROWS = int(os.environ.get("FRAUD_CV_MAX_ROWS", "40000"))
SKIP_CV = os.environ.get("FRAUD_SKIP_CV", "0") == "1"
SKIP_PERM = os.environ.get("FRAUD_SKIP_PERM", "0") == "1"


@dataclass(frozen=True)
class DatasetProfile:
    n_rows: int
    n_cols: int
    target_rate: float
    numeric_cols: List[str]
    categorical_cols: List[str]
    sentinel_minus_one_cols: List[str]


def _save_json(obj: object, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=True), encoding="utf-8")


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}")
    df = pd.read_csv(path)
    if TARGET_COL not in df.columns:
        raise ValueError(f"Expected target column '{TARGET_COL}' not found.")
    return df


def profile_dataset(df: pd.DataFrame) -> DatasetProfile:
    y = df[TARGET_COL]
    # assume binary 0/1
    target_rate = float((y == 1).mean())
    numeric_cols = [c for c in df.columns if c != TARGET_COL and pd.api.types.is_numeric_dtype(df[c])]
    categorical_cols = [c for c in df.columns if c != TARGET_COL and not pd.api.types.is_numeric_dtype(df[c])]

    sentinel_minus_one_cols: List[str] = []
    for c in numeric_cols:
        s = df[c]
        # In this dataset, -1 appears to be a sentinel for "unknown" in multiple fields.
        if (s == -1).any():
            sentinel_minus_one_cols.append(c)

    return DatasetProfile(
        n_rows=int(df.shape[0]),
        n_cols=int(df.shape[1]),
        target_rate=target_rate,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        sentinel_minus_one_cols=sentinel_minus_one_cols,
    )


def build_preprocessor(numeric_cols: List[str], categorical_cols: List[str], sentinel_minus_one_cols: List[str]) -> ColumnTransformer:
    """Create a preprocessing transformer.

Paper baseline:
 - Numerical: median imputation
 - Categorical: most-frequent imputation + label encoding

Dataset adaptation:
 - Convert numeric sentinels (-1) to NaN *before* imputation.
   This matches the intent in the paper (missing value handling) while
   respecting dataset-specific encoding.

We use OrdinalEncoder (label-like) rather than one-hot to stay closer
to the paper's "label encoding" description.
"""

    # For numeric columns we impute after sentinel handling.
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            # handle_unknown ensures transform works with unseen categories in test
            ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]
    )

    pre = ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return pre


def sentinel_to_nan(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    if not cols:
        return df
    out = df.copy()
    out[cols] = out[cols].replace(-1, np.nan)
    return out


def run_eda(df: pd.DataFrame, profile: DatasetProfile) -> Dict[str, object]:
    """Generate EDA artifacts and return a summary dictionary."""

    summary: Dict[str, object] = {}
    summary["shape"] = [profile.n_rows, profile.n_cols]
    summary["target"] = TARGET_COL
    summary["fraud_rate"] = profile.target_rate
    summary["n_numeric"] = len(profile.numeric_cols)
    summary["n_categorical"] = len(profile.categorical_cols)
    summary["sentinel_minus_one_cols"] = profile.sentinel_minus_one_cols

    # Basic missingness (after sentinel->NaN so it shows up as missing)
    df_m = sentinel_to_nan(df, profile.sentinel_minus_one_cols)
    miss_rate = df_m.isna().mean().sort_values(ascending=False)
    miss_rate.to_csv(ARTIFACTS / "missing_rate.csv")
    summary["missing_max_rate"] = float(miss_rate.max())

    # Target distribution bar chart
    vc = df[TARGET_COL].value_counts().sort_index()
    plt.figure(figsize=(5, 3))
    plt.bar([str(i) for i in vc.index.tolist()], vc.values)
    plt.title("Class distribution (fraud_bool)")
    plt.xlabel("class")
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(ARTIFACTS / "class_distribution.png", dpi=150)
    plt.close()

    # Numeric distributions (a small selection for readability)
    # We pick a few representative fields that commonly matter in fraud.
    candidates = [
        "proposed_credit_limit",
        "credit_risk_score",
        "session_length_in_minutes",
        "velocity_24h",
        "name_email_similarity",
    ]
    chosen = [c for c in candidates if c in df.columns]
    for c in chosen:
        plt.figure(figsize=(6, 3.2))
        # show class-conditional histograms
        a = df_m.loc[df_m[TARGET_COL] == 0, c]
        b = df_m.loc[df_m[TARGET_COL] == 1, c]
        plt.hist(a.dropna(), bins=50, alpha=0.7, label="non-fraud", density=True)
        plt.hist(b.dropna(), bins=50, alpha=0.7, label="fraud", density=True)
        plt.title(f"{c} distribution by class")
        plt.xlabel(c)
        plt.ylabel("density")
        plt.legend()
        plt.tight_layout()
        plt.savefig(ARTIFACTS / f"dist_{c}.png", dpi=150)
        plt.close()

    # Data dictionary: column name, dtype, role, missing rate, unique count
    dd = []
    for c in df.columns:
        role = "target" if c == TARGET_COL else ("feature_categorical" if c in profile.categorical_cols else "feature_numeric")
        dd.append(
            {
                "column": c,
                "role": role,
                "dtype": str(df[c].dtype),
                "missing_rate_raw": float(df[c].isna().mean()),
                "missing_rate_with_sentinel": float(df_m[c].isna().mean()),
                "nunique": int(df[c].nunique(dropna=False)),
                "notes": "-1 treated as missing" if c in profile.sentinel_minus_one_cols else "",
            }
        )
    pd.DataFrame(dd).to_csv(ARTIFACTS / "data_dictionary.csv", index=False)
    summary["data_dictionary_path"] = str((ARTIFACTS / "data_dictionary.csv").name)

    _save_json(summary, ARTIFACTS / "eda_summary.json")
    return summary


def tune_xgb_with_optuna(X: np.ndarray, y: np.ndarray, n_trials: int = 20) -> Dict[str, object]:
    """Optuna tuning as described in the paper (kept lightweight).

    We optimize ROC-AUC on a stratified 3-fold CV on the *training* set.
    """

    # Subsample for tuning if training is huge; preserves direction of tuning
    # while keeping runtime bounded.
    if X.shape[0] > TUNE_MAX_ROWS:
        rng = np.random.default_rng(RANDOM_STATE)
        idx = rng.choice(X.shape[0], size=TUNE_MAX_ROWS, replace=False)
        X_t, y_t = X[idx], y[idx]
    else:
        X_t, y_t = X, y

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1200),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        }

        # Keep objective stable; use a fixed evaluation metric.
        clf = XGBClassifier(
            **params,
            objective="binary:logistic",
            eval_metric="auc",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=os.cpu_count() or 4,
        )

        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
        aucs = []
        for tr, va in cv.split(X_t, y_t):
            clf.fit(X_t[tr], y_t[tr])
            p = clf.predict_proba(X_t[va])[:, 1]
            aucs.append(roc_auc_score(y_t[va], p))
        return float(np.mean(aucs))

    cache_path = ARTIFACTS / "optuna_best_xgb.json"
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = dict(study.best_params)
    best["best_value_auc"] = float(study.best_value)
    _save_json(best, cache_path)
    return best


def compute_shap_topk_features(
    model: XGBClassifier,
    X_train: np.ndarray,
    feature_names: List[str],
    k: int = 30,
    max_samples: int = SHAP_MAX_SAMPLES,
) -> List[str]:
    """Select top-k features by mean(|SHAP|) using TreeExplainer.

    For large datasets, we subsample for SHAP computation to keep runtime
    reasonable. This preserves the spirit of the paper's approach.
    """
    n = X_train.shape[0]
    if n > max_samples:
        rng = np.random.default_rng(RANDOM_STATE)
        idx = rng.choice(n, size=max_samples, replace=False)
        X_shap = X_train[idx]
    else:
        X_shap = X_train

    explainer = shap.TreeExplainer(model)
    # For binary classification, shap_values is (n_samples, n_features)
    shap_values = explainer.shap_values(X_shap)
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    order = np.argsort(mean_abs)[::-1]
    topk_idx = order[:k]
    topk = [feature_names[i] for i in topk_idx]

    # Save SHAP importance table and summary plot
    imp = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs}).sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(ARTIFACTS / "shap_importance.csv", index=False)

    plt.figure(figsize=(8, 6))
    shap.summary_plot(shap_values, X_shap, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig(ARTIFACTS / "shap_summary.png", dpi=150)
    plt.close()

    _save_json({"topk": topk, "k": k}, ARTIFACTS / "selected_features.json")
    return topk


def build_stacking_models(best_xgb_params: Dict[str, object] | None = None) -> Tuple[Dict[str, object], XGBClassifier]:
    """Return base learners dict and meta learner.

    Paper: base = XGBoost + LightGBM + CatBoost, meta = XGBoost.

    Note: We use relatively conservative defaults for LGBM and CatBoost to
    keep runtime manageable; XGB can take the tuned params.
    """
    xgb_params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "random_state": RANDOM_STATE,
        "n_jobs": os.cpu_count() or 4,
    }
    if best_xgb_params:
        # Only include parameters that XGBClassifier understands.
        for k in list(best_xgb_params.keys()):
            if k in {
                "n_estimators",
                "max_depth",
                "learning_rate",
                "subsample",
                "colsample_bytree",
                "min_child_weight",
                "reg_lambda",
                "reg_alpha",
                "gamma",
            }:
                xgb_params[k] = best_xgb_params[k]
    else:
        xgb_params.update({"n_estimators": 600, "max_depth": 6, "learning_rate": 0.05, "subsample": 0.9, "colsample_bytree": 0.9})

    base_models: Dict[str, object] = {
        "xgb": XGBClassifier(**xgb_params),
        "lgbm": lgb.LGBMClassifier(
            n_estimators=600,
            learning_rate=0.05,
            num_leaves=64,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=os.cpu_count() or 4,
        ),
        "cat": CatBoostClassifier(
            iterations=500,
            learning_rate=0.05,
            depth=8,
            loss_function="Logloss",
            eval_metric="AUC",
            random_seed=RANDOM_STATE,
            verbose=False,
        ),
    }

    meta = XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="auc",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=os.cpu_count() or 4,
    )
    return base_models, meta


def build_stacking_models_lightweight() -> Tuple[Dict[str, object], XGBClassifier]:
    """Cheaper stacking configuration for CV/permutation.

    Keeps the same model families as the paper, but reduces runtime.
    """
    base_models: Dict[str, object] = {
        "xgb": XGBClassifier(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="auc",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=os.cpu_count() or 4,
        ),
        "lgbm": lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.08,
            num_leaves=63,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=RANDOM_STATE,
            n_jobs=os.cpu_count() or 4,
        ),
        "cat": CatBoostClassifier(
            iterations=250,
            learning_rate=0.08,
            depth=7,
            loss_function="Logloss",
            eval_metric="AUC",
            random_seed=RANDOM_STATE,
            verbose=False,
        ),
    }
    meta = XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.15,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="auc",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=os.cpu_count() or 4,
    )
    return base_models, meta


def fit_stacking(
    base_models: Dict[str, object],
    meta_model: XGBClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_valid: np.ndarray | None = None,
) -> Tuple[Dict[str, object], XGBClassifier]:
    """Simple stacking fit: train bases, then train meta on base probs.

    We keep it explicit rather than using sklearn's StackingClassifier so
    we can control how predictions are generated (and to keep alignment with
    paper narrative).

    For meta-training, we use out-of-fold predictions using 5-fold CV within
    training data (reduces leakage and overfitting).
    """
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof = {name: np.zeros(X_train.shape[0], dtype=float) for name in base_models}

    for fold, (tr, va) in enumerate(skf.split(X_train, y_train), start=1):
        X_tr, y_tr = X_train[tr], y_train[tr]
        X_va = X_train[va]
        for name, model in base_models.items():
            # CatBoost prefers to fit on dense; we already have dense np arrays.
            model.fit(X_tr, y_tr)
            oof[name][va] = model.predict_proba(X_va)[:, 1]

    X_meta = np.column_stack([oof[name] for name in base_models.keys()])
    meta_model.fit(X_meta, y_train)

    # Refit base models on full training data for final use
    for name, model in base_models.items():
        model.fit(X_train, y_train)

    return base_models, meta_model


def predict_stacking(base_models: Dict[str, object], meta_model: XGBClassifier, X: np.ndarray) -> np.ndarray:
    base_probs = np.column_stack([m.predict_proba(X)[:, 1] for m in base_models.values()])
    return meta_model.predict_proba(base_probs)[:, 1]


def threshold_optimize_f1(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Find threshold that maximizes F1 using PR curve."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve returns thresholds length = len(precision)-1
    f1 = (2 * precision * recall) / (precision + recall + 1e-12)
    best_idx = int(np.nanargmax(f1))
    # Map idx to threshold; for best_idx==len(thresholds), threshold undefined; clamp.
    thr = float(thresholds[min(best_idx, len(thresholds) - 1)]) if len(thresholds) else 0.5
    return {
        "best_threshold": thr,
        "best_f1": float(f1[best_idx]),
        "precision_at_best": float(precision[best_idx]),
        "recall_at_best": float(recall[best_idx]),
    }


def evaluate(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5, prefix: str = "test") -> Dict[str, object]:
    y_pred = (y_prob >= threshold).astype(int)
    rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_prob)
    pr_p, pr_r, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(pr_r, pr_p)

    # Save confusion matrix plot
    plt.figure(figsize=(4.5, 4))
    plt.imshow(cm, cmap="Blues")
    plt.title(f"Confusion matrix ({prefix})")
    plt.xlabel("pred")
    plt.ylabel("true")
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(ARTIFACTS / f"confusion_matrix_{prefix}.png", dpi=150)
    plt.close()

    # ROC curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC={roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.title(f"ROC ({prefix})")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.legend()
    plt.tight_layout()
    plt.savefig(ARTIFACTS / f"roc_{prefix}.png", dpi=150)
    plt.close()

    # PR curve
    plt.figure(figsize=(5, 4))
    plt.plot(pr_r, pr_p, label=f"AUC={pr_auc:.4f}")
    plt.title(f"Precision-Recall ({prefix})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.tight_layout()
    plt.savefig(ARTIFACTS / f"pr_{prefix}.png", dpi=150)
    plt.close()

    out = {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "classification_report": rep,
        "confusion_matrix": cm.tolist(),
    }
    _save_json(out, ARTIFACTS / f"metrics_{prefix}.json")
    return out


def main() -> None:
    df = load_data()
    prof = profile_dataset(df)
    run_eda(df, prof)

    # Prepare features/target
    df_m = sentinel_to_nan(df, prof.sentinel_minus_one_cols)
    X = df_m.drop(columns=[TARGET_COL])
    y = df_m[TARGET_COL].astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    # Preprocessing to numeric matrix
    pre = build_preprocessor(prof.numeric_cols, prof.categorical_cols, prof.sentinel_minus_one_cols)
    pre.fit(X_train)
    feat_names = list(pre.get_feature_names_out())

    X_train_p = pre.transform(X_train)
    X_test_p = pre.transform(X_test)

    # Handle class imbalance: apply SMOTE on training only
    smote = SMOTE(random_state=RANDOM_STATE)

    # To keep compute bounded on 1M rows, we optionally subsample the training
    # set for the core model-building steps. We keep test set untouched.
    if X_train_p.shape[0] > STACK_TRAIN_MAX_ROWS:
        rng = np.random.default_rng(RANDOM_STATE)
        idx = rng.choice(X_train_p.shape[0], size=STACK_TRAIN_MAX_ROWS, replace=False)
        X_train_core = X_train_p[idx]
        y_train_core = y_train[idx]
    else:
        X_train_core = X_train_p
        y_train_core = y_train

    X_train_bal, y_train_bal = smote.fit_resample(X_train_core, y_train_core)

    # Hyperparameter optimization for XGBoost as per paper
    best_xgb = tune_xgb_with_optuna(X_train_bal, y_train_bal, n_trials=TUNE_TRIALS)

    # SHAP feature selection: train XGBoost on balanced training data
    fs_model = XGBClassifier(
        n_estimators=int(best_xgb.get("n_estimators", 600)),
        max_depth=int(best_xgb.get("max_depth", 6)),
        learning_rate=float(best_xgb.get("learning_rate", 0.05)),
        subsample=float(best_xgb.get("subsample", 0.9)),
        colsample_bytree=float(best_xgb.get("colsample_bytree", 0.9)),
        min_child_weight=int(best_xgb.get("min_child_weight", 1)),
        reg_lambda=float(best_xgb.get("reg_lambda", 1.0)),
        reg_alpha=float(best_xgb.get("reg_alpha", 0.0)),
        gamma=float(best_xgb.get("gamma", 0.0)),
        objective="binary:logistic",
        eval_metric="auc",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=os.cpu_count() or 4,
    )
    fs_model.fit(X_train_bal, y_train_bal)
    selected = compute_shap_topk_features(fs_model, X_train_bal, feat_names, k=30)

    # Restrict matrices to selected features
    sel_idx = [feat_names.index(c) for c in selected]
    X_train_sel = X_train_bal[:, sel_idx]
    X_test_sel = X_test_p[:, sel_idx]

    # Build and fit stacking
    base_models, meta = build_stacking_models(best_xgb)
    fit_stacking(base_models, meta, X_train_sel, y_train_bal)

    # Predict on test set
    y_prob = predict_stacking(base_models, meta, X_test_sel)

    # Threshold optimization on a split from training (paper optimizes threshold via PR curve)
    # We use a held-out slice of the original (imbalanced) training set for calibration.
    X_cal, X_hold, y_cal, y_hold = train_test_split(
        X_train_p[:, sel_idx],
        y_train,
        test_size=0.5,
        stratify=y_train,
        random_state=RANDOM_STATE,
    )
    # Fit stack quickly on balanced calibration subset
    X_cal_bal, y_cal_bal = smote.fit_resample(X_cal, y_cal)
    base_c, meta_c = build_stacking_models(best_xgb)
    fit_stacking(base_c, meta_c, X_cal_bal, y_cal_bal)
    y_hold_prob = predict_stacking(base_c, meta_c, X_hold)
    thr_info = threshold_optimize_f1(y_hold, y_hold_prob)
    _save_json(thr_info, ARTIFACTS / "threshold_optimization.json")
    best_thr = float(thr_info["best_threshold"])

    # Evaluate with default and optimized threshold
    evaluate(y_test, y_prob, threshold=0.5, prefix="test_thr_0p5")
    evaluate(y_test, y_prob, threshold=best_thr, prefix="test_thr_optimized")

    if not SKIP_CV:
        # Cross-validation AUC (5-fold) on training (original distribution), applying SMOTE inside folds.
        # Runtime is bounded via CV_MAX_ROWS.
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        fold_aucs: List[float] = []

        # CV on a capped slice for runtime (still stratified, same methodology).
        X_train_orig = X_train_p[:, sel_idx]
        y_train_orig = y_train
        if X_train_orig.shape[0] > CV_MAX_ROWS:
            rng = np.random.default_rng(RANDOM_STATE)
            idx = rng.choice(X_train_orig.shape[0], size=CV_MAX_ROWS, replace=False)
            X_train_orig = X_train_orig[idx]
            y_train_orig = y_train_orig[idx]

        for tr, va in cv.split(X_train_orig, y_train_orig):
            X_tr, y_tr = X_train_orig[tr], y_train_orig[tr]
            X_va, y_va = X_train_orig[va], y_train_orig[va]
            X_trb, y_trb = smote.fit_resample(X_tr, y_tr)

            # Lightweight stacking for CV to keep runtime feasible.
            bm, mm = build_stacking_models_lightweight()
            fit_stacking(bm, mm, X_trb, y_trb)
            p = predict_stacking(bm, mm, X_va)
            fold_aucs.append(float(roc_auc_score(y_va, p)))

        _save_json(
            {"fold_roc_auc": fold_aucs, "mean": float(np.mean(fold_aucs)), "std": float(np.std(fold_aucs))},
            ARTIFACTS / "cv_auc.json",
        )

    if not SKIP_PERM:
        # Minimal permutation importance for selected features using test set
        # (Expensive on 1M rows; we subsample.)
        rng = np.random.default_rng(RANDOM_STATE)
        n_test = X_test_sel.shape[0]
        sample_n = min(PERM_MAX_SAMPLES, n_test)
        idx = rng.choice(n_test, size=sample_n, replace=False)
        X_sub = X_test_sel[idx].copy()
        y_sub = y_test[idx]
        base_auc = roc_auc_score(y_sub, predict_stacking(base_models, meta, X_sub))
        importances = []
        for j, fname in enumerate(selected):
            X_perm = X_sub.copy()
            rng.shuffle(X_perm[:, j])
            auc_j = roc_auc_score(y_sub, predict_stacking(base_models, meta, X_perm))
            importances.append({"feature": fname, "auc_drop": float(base_auc - auc_j)})
        imp_df = pd.DataFrame(importances).sort_values("auc_drop", ascending=False)
        imp_df.to_csv(ARTIFACTS / "permutation_importance.csv", index=False)

        plt.figure(figsize=(8, 6))
        top = imp_df.head(20)[::-1]
        plt.barh(top["feature"], top["auc_drop"])
        plt.title("Permutation importance (AUC drop) - top 20")
        plt.xlabel("AUC drop (higher = more important)")
        plt.tight_layout()
        plt.savefig(ARTIFACTS / "permutation_importance_top20.png", dpi=150)
        plt.close()


if __name__ == "__main__":
    main()
