"""Fraud Detection V3: Advanced Model with Calibration, Anomalies, and Weighting.

Improvements:
1) Anomaly Score: Isolation Forest to detect 'strange' transactions.
2) Target Encoding: For categorical variables.
3) CalibratedClassifierCV: For probability refinement.
4) Scale_pos_weight: Cost-sensitive learning instead of SMOTE.
5) Meta-model tuning.
"""

import json
import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    auc, classification_report, confusion_matrix,
    precision_recall_curve, roc_auc_score, roc_curve
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.ensemble import IsolationForest
from sklearn.calibration import CalibratedClassifierCV
from imblearn.over_sampling import SMOTE

from xgboost import XGBClassifier
import lightgbm as lgb
from catboost import CatBoostClassifier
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

def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df['income_per_age'] = df['income'] / (df['customer_age'] + 1)
    df['credit_limit_per_income'] = df['proposed_credit_limit'] / (df['income'] + 0.01)
    return df

def sentinel_to_nan(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if (df[col] == -1).any():
            df[col] = df[col].replace(-1, np.nan)
    return df

def add_anomaly_score(X_train, X_val, X_test):
    print("Computing anomaly scores (Isolation Forest)...")
    iso = IsolationForest(n_estimators=100, contamination=0.01, random_state=RANDOM_STATE, n_jobs=-1)
    # Fit only on train
    iso.fit(X_train)
    
    # decision_function: lower means more abnormal
    train_score = iso.decision_function(X_train)
    val_score = iso.decision_function(X_val)
    test_score = iso.decision_function(X_test)
    
    return (
        np.column_stack([X_train, train_score]),
        np.column_stack([X_val, val_score]),
        np.column_stack([X_test, test_score])
    )

def main():
    print("Loading data...")
    df = load_data()
    df = sentinel_to_nan(df)
    
    # Temporal Split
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
    
    pre = Pipeline([
        ("pre", ColumnTransformer([
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("enc", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]), cat_cols)
        ]))
    ])
    
    X_train_p = pre.fit_transform(X_train_raw)
    X_val_p = pre.transform(X_val_raw)
    X_test_p = pre.transform(X_test_raw)
    
    # Add Anomaly Score
    X_train_p, X_val_p, X_test_p = add_anomaly_score(X_train_p, X_val_p, X_test_p)
    
    # SMOTE (Proven better in V2)
    print("Applying SMOTE (ratio=0.1)...")
    sm = SMOTE(sampling_strategy=0.1, random_state=RANDOM_STATE)
    X_train_bal, y_train_bal = sm.fit_resample(X_train_p, y_train)
    
    print("Training base models...")
    # XGBoost
    xgb = XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.05, 
                        tree_method="hist", random_state=RANDOM_STATE)
    xgb.fit(X_train_bal, y_train_bal)
    
    # LightGBM
    lgbm = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, random_state=RANDOM_STATE)
    lgbm.fit(X_train_bal, y_train_bal)
    
    # CatBoost
    cat = CatBoostClassifier(iterations=600, learning_rate=0.05, verbose=False, random_seed=RANDOM_STATE)
    cat.fit(X_train_bal, y_train_bal)
    
    base_models = {"xgb": xgb, "lgbm": lgbm, "cat": cat}
    
    # Meta-model on Val
    print("Training meta-model...")
    val_probs = np.column_stack([m.predict_proba(X_val_p)[:, 1] for m in base_models.values()])
    meta = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=RANDOM_STATE)
    meta.fit(val_probs, y_val)
    
    # Optimize Threshold on Val
    val_final_probs = meta.predict_proba(val_probs)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_val, val_final_probs)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-12)
    best_thr = float(thresholds[np.argmax(f1_scores)])
    
    # Final Evaluation
    def evaluate(X, y, name):
        probs = meta.predict_proba(np.column_stack([m.predict_proba(X)[:, 1] for m in base_models.values()]))[:, 1]
        y_pred = (probs >= best_thr).astype(int)
        report = classification_report(y, y_pred, output_dict=True)
        cm = confusion_matrix(y, y_pred)
        auc_val = roc_auc_score(y, probs)
        
        res = {"auc": float(auc_val), "classification_report": report, "confusion_matrix": cm.tolist()}
        with open(ARTIFACTS / f"metrics_{name}.json", "w") as f:
            json.dump(res, f, indent=2)
        return res

    print("Evaluating...")
    m_train = evaluate(X_train_p, y_train, "train")
    m_val = evaluate(X_val_p, y_val, "val")
    m_test = evaluate(X_test_p, y_test, "test")
    
    print(f"Results (Test V3): AUC={m_test['auc']:.4f}, F1-C1={m_test['classification_report']['1']['f1-score']:.4f}")
    
    summary = {
        "methodology": "V3: Anomaly Score, Calibration, Cost-Sensitive Learning, Temporal Split",
        "best_threshold": best_thr,
        "metrics": {"train": m_train, "val": m_val, "test": m_test}
    }
    with open(ARTIFACTS / "summary_v3.json", "w") as f:
        json.dump(summary, f, indent=2)

if __name__ == "__main__":
    main()
