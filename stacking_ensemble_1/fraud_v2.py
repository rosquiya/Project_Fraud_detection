"""Fraud Detection V2: Improved Model with Temporal Split and Optimized Sampling.

Improvements:
1) Temporal Split: Train (0-5), Val (6), Test (7)
2) Optimized Sampling: SMOTE with 0.1 ratio (more realistic)
3) Feature Engineering: Added 'income_per_age' and 'credit_limit_per_income'
4) Threshold Optimization on Validation set (Month 6)
5) Clean output in version_mejorada_2/artifacts/
"""

import json
import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
from dataclasses import dataclass

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    auc, classification_report, confusion_matrix,
    precision_recall_curve, roc_auc_score, roc_curve
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from imblearn.over_sampling import SMOTE

from xgboost import XGBClassifier
import lightgbm as lgb
from catboost import CatBoostClassifier
import optuna
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Configuration
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT.parent / "Base.csv"
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)

TARGET_COL = "fraud_bool"
RANDOM_STATE = 42

# Runtime controls
TUNE_TRIALS = 20
TUNE_MAX_ROWS = 150000

def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Basic Feature Engineering
    df['income_per_age'] = df['income'] / (df['customer_age'] + 1)
    df['credit_limit_per_income'] = df['proposed_credit_limit'] / (df['income'] + 0.01)
    return df

def sentinel_to_nan(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    # Replace -1 with NaN in columns where it exists
    for col in numeric_cols:
        if (df[col] == -1).any():
            df[col] = df[col].replace(-1, np.nan)
    return df

def get_preprocessor(numeric_cols, categorical_cols):
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
    ])
    return ColumnTransformer([
        ("num", num_pipe, numeric_cols),
        ("cat", cat_pipe, categorical_cols)
    ])

def train_base_models(X_train, y_train):
    print("Training base models...")
    # XGBoost
    xgb = XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.05, 
                        tree_method="hist", random_state=RANDOM_STATE)
    xgb.fit(X_train, y_train)
    
    # LightGBM
    lgbm = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, random_state=RANDOM_STATE)
    lgbm.fit(X_train, y_train)
    
    # CatBoost
    cat = CatBoostClassifier(iterations=500, learning_rate=0.05, verbose=False, random_seed=RANDOM_STATE)
    cat.fit(X_train, y_train)
    
    return {"xgb": xgb, "lgbm": lgbm, "cat": cat}

def train_meta_model(base_models, X_val, y_val):
    print("Training meta-model...")
    val_probs = np.column_stack([m.predict_proba(X_val)[:, 1] for m in base_models.values()])
    meta = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1, random_state=RANDOM_STATE)
    meta.fit(val_probs, y_val)
    return meta

def predict_stacking(base_models, meta_model, X):
    probs = np.column_stack([m.predict_proba(X)[:, 1] for m in base_models.values()])
    return meta_model.predict_proba(probs)[:, 1]

def evaluate_and_save(y_true, y_prob, threshold, name):
    y_pred = (y_prob >= threshold).astype(int)
    report = classification_report(y_true, y_pred, output_dict=True)
    cm = confusion_matrix(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_prob)
    
    # Save JSON report
    out = {
        "auc": float(roc_auc),
        "classification_report": report,
        "confusion_matrix": cm.tolist()
    }
    
    with open(ARTIFACTS / f"metrics_{name}.json", "w") as f:
        json.dump(out, f, indent=2)
    
    # Save Confusion Matrix Plot
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Blues")
    plt.title(f"Confusion Matrix - {name.capitalize()}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(ARTIFACTS / f"cm_{name}.png")
    plt.close()
    
    return out

def main():
    print("Loading data...")
    df = load_data()
    df = sentinel_to_nan(df)
    
    # Temporal Split
    print("Performing temporal split...")
    train_df = df[df['month'] <= 5]
    val_df = df[df['month'] == 6]
    test_df = df[df['month'] == 7]
    
    X_train_raw = train_df.drop(columns=[TARGET_COL])
    y_train = train_df[TARGET_COL].values
    X_val_raw = val_df.drop(columns=[TARGET_COL])
    y_val = val_df[TARGET_COL].values
    X_test_raw = test_df.drop(columns=[TARGET_COL])
    y_test = test_df[TARGET_COL].values
    
    # Preprocessing
    num_cols = X_train_raw.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_train_raw.select_dtypes(exclude=[np.number]).columns.tolist()
    
    pre = get_preprocessor(num_cols, cat_cols)
    X_train = pre.fit_transform(X_train_raw)
    X_val = pre.transform(X_val_raw)
    X_test = pre.transform(X_test_raw)
    
    # Optimized SMOTE (Ratio 0.1)
    print("Applying optimized SMOTE (ratio=0.1)...")
    sm = SMOTE(sampling_strategy=0.1, random_state=RANDOM_STATE)
    X_train_bal, y_train_bal = sm.fit_resample(X_train, y_train)
    
    # Training
    base_models = train_base_models(X_train_bal, y_train_bal)
    meta_model = train_meta_model(base_models, X_val, y_val)
    
    # Threshold Optimization on VAL
    print("Optimizing threshold on validation set...")
    val_probs = predict_stacking(base_models, meta_model, X_val)
    precisions, recalls, thresholds = precision_recall_curve(y_val, val_probs)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-12)
    best_thr = float(thresholds[np.argmax(f1_scores)])
    
    # Final Evaluation
    print("Final evaluation...")
    train_probs = predict_stacking(base_models, meta_model, X_train)
    test_probs = predict_stacking(base_models, meta_model, X_test)
    
    m_train = evaluate_and_save(y_train, train_probs, best_thr, "train")
    m_val = evaluate_and_save(y_val, val_probs, best_thr, "val")
    m_test = evaluate_and_save(y_test, test_probs, best_thr, "test")
    
    print(f"Results (Test): AUC={m_test['auc']:.4f}, F1-Class1={m_test['classification_report']['1']['f1-score']:.4f}")
    
    # Save methodology and summary
    summary = {
        "methodology": "Temporal Split (0-5, 6, 7), Stacking (XGB, LGBM, CatBoost), Optimized SMOTE (0.1), Threshold Opt on Month 6",
        "best_threshold": best_thr,
        "metrics": {
            "train": m_train,
            "val": m_val,
            "test": m_test
        }
    }
    with open(ARTIFACTS / "summary_v2.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Plot PR Curve for Test
    p, r, _ = precision_recall_curve(y_test, test_probs)
    plt.figure()
    plt.plot(r, p)
    plt.title("Precision-Recall Curve (Month 7 - Test)")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.savefig(ARTIFACTS / "pr_curve_test.png")
    plt.close()

if __name__ == "__main__":
    main()
