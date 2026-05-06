"""Feature engineering V5 for fraud detection.

Goals (vs V3):
1) Remove low-signal/leaky-ish `device_fraud_count`.
2) Reduce bias from `device_os` using out-of-fold target encoding.
3) Add a set of high-signal derived features (velocity, financial, behavior, device, history).

This module is designed to be used from `fraud_v5.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


DEVICE_OS_COL = "device_os"


def _safe_div(a: pd.Series, b: pd.Series, eps: float = 1e-9) -> pd.Series:
    return a / (b.replace(0, np.nan) + eps)


@dataclass
class DeviceOsTargetEncoder:
    """Simple target encoder for a single categorical column.

    - Fits OOF encodings on train to avoid leakage.
    - Stores full mapping (fit on all train) for inference.
    """

    n_splits: int = 5
    random_state: int = 42
    smoothing: float = 20.0  # higher => closer to global mean for rare categories

    global_mean_: float = 0.0
    mapping_: Optional[pd.Series] = None

    def fit_transform_oof(self, x: pd.Series, y: np.ndarray) -> pd.Series:
        x = x.astype("object")
        y = pd.Series(y, index=x.index)
        self.global_mean_ = float(y.mean())

        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        oof = pd.Series(index=x.index, dtype=float)

        for tr_idx, va_idx in kf.split(x):
            x_tr = x.iloc[tr_idx]
            y_tr = y.iloc[tr_idx]
            stats = y_tr.groupby(x_tr).agg(["mean", "count"])  # index: category
            # smoothed mean: (mean*count + global*smoothing) / (count + smoothing)
            enc = (stats["mean"] * stats["count"] + self.global_mean_ * self.smoothing) / (
                stats["count"] + self.smoothing
            )
            oof.iloc[va_idx] = x.iloc[va_idx].map(enc).fillna(self.global_mean_).astype(float)

        # Full mapping for inference
        stats_full = y.groupby(x).agg(["mean", "count"])
        self.mapping_ = (
            (stats_full["mean"] * stats_full["count"] + self.global_mean_ * self.smoothing)
            / (stats_full["count"] + self.smoothing)
        )
        return oof

    def transform(self, x: pd.Series) -> pd.Series:
        if self.mapping_ is None:
            raise RuntimeError("DeviceOsTargetEncoder not fitted")
        x = x.astype("object")
        return x.map(self.mapping_).fillna(self.global_mean_).astype(float)


def engineer_features_v4(
    df: pd.DataFrame,
    y: Optional[np.ndarray] = None,
    fit: bool = False,
    state: Optional[Dict] = None,
) -> Tuple[pd.DataFrame, Dict]:
    """Add derived features and (optionally) fit encoders.

    Returns (df_new, state)
    - state contains fitted encoders / mappings needed for inference.
    """

    if state is None:
        state = {}

    out = df.copy()

    # 1) Remove device_fraud_count (documented range [0,1]; often near-constant).
    if "device_fraud_count" in out.columns:
        out = out.drop(columns=["device_fraud_count"])

    # 2) Target encoding for device_os (replace raw categorical with numeric encoding).
    if DEVICE_OS_COL in out.columns:
        if fit:
            if y is None:
                raise ValueError("y is required when fit=True")
            te = DeviceOsTargetEncoder(
                n_splits=int(state.get("device_os_te_n_splits", 5)),
                random_state=int(state.get("random_state", 42)),
                smoothing=float(state.get("device_os_te_smoothing", 20.0)),
            )
            out["device_os_te"] = te.fit_transform_oof(out[DEVICE_OS_COL], y)
            state["device_os_te"] = te
        else:
            te = state.get("device_os_te")
            if te is not None:
                out["device_os_te"] = te.transform(out[DEVICE_OS_COL])
            else:
                # Fallback: keep a neutral value if state not provided.
                out["device_os_te"] = 0.0

        # Drop raw categorical to avoid ordinal bias.
        out = out.drop(columns=[DEVICE_OS_COL])

    # 3) Derived features (all robust to NaN).
    # Velocity dynamics
    for col in ["velocity_6h", "velocity_24h", "velocity_4w", "zip_count_4w", "bank_branch_count_8w"]:
        if col in out.columns:
            # Some velocity-like columns can have negative values; log1p requires >= -1.
            x = pd.to_numeric(out[col], errors="coerce")
            out[f"log1p_{col}"] = np.log1p(x.clip(lower=0))

    if all(c in out.columns for c in ["velocity_6h", "velocity_24h"]):
        v6 = pd.to_numeric(out["velocity_6h"], errors="coerce")
        v24 = pd.to_numeric(out["velocity_24h"], errors="coerce")
        out["velocity_ratio_6h_24h"] = _safe_div(v6, v24)
        out["velocity_diff_6h_24h"] = v6 - v24
        out["extreme_velocity_6h"] = (v6 > v6.quantile(0.99)).astype(int)
        out["sudden_spike_6h"] = (out["velocity_ratio_6h_24h"] > 1.5).astype(int)

    if all(c in out.columns for c in ["velocity_24h", "velocity_4w"]):
        v24 = pd.to_numeric(out["velocity_24h"], errors="coerce")
        v4w = pd.to_numeric(out["velocity_4w"], errors="coerce")
        out["velocity_ratio_24h_4w"] = _safe_div(v24, v4w)
        out["velocity_diff_24h_4w"] = v24 - v4w
        out["concentrated_requests"] = (out["velocity_ratio_24h_4w"] > 1.2).astype(int)

    # Financial
    if all(c in out.columns for c in ["proposed_credit_limit", "income"]):
        pcl = pd.to_numeric(out["proposed_credit_limit"], errors="coerce")
        inc = pd.to_numeric(out["income"], errors="coerce")
        out["credit_limit_per_income"] = _safe_div(pcl, inc + 0.01)
        out["high_limit_low_income"] = ((out["credit_limit_per_income"] > 1500) | (out["credit_limit_per_income"] > out["credit_limit_per_income"].quantile(0.99))).astype(int)

    if all(c in out.columns for c in ["intended_balcon_amount", "income"]):
        amt = pd.to_numeric(out["intended_balcon_amount"], errors="coerce")
        inc = pd.to_numeric(out["income"], errors="coerce")
        out["amount_vs_income"] = _safe_div(amt, inc + 0.01)
        out["high_amount_vs_income"] = (out["amount_vs_income"] > out["amount_vs_income"].quantile(0.99)).astype(int)

    if "credit_risk_score" in out.columns:
        crs = pd.to_numeric(out["credit_risk_score"], errors="coerce")
        out["negative_credit_score"] = (crs < 0).astype(int)
        out["low_credit_score"] = (crs < crs.quantile(0.05)).astype(int)

    # Contact / Identity
    if "name_email_similarity" in out.columns:
        nes = pd.to_numeric(out["name_email_similarity"], errors="coerce")
        out["identity_mismatch"] = (nes < 0.2).astype(int)

    if "date_of_birth_distinct_emails_4w" in out.columns:
        dob = pd.to_numeric(out["date_of_birth_distinct_emails_4w"], errors="coerce")
        out["dob_suspicious"] = (dob >= 3).astype(int)

    for col in ["phone_home_valid", "phone_mobile_valid"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    if all(c in out.columns for c in ["phone_home_valid", "phone_mobile_valid"]):
        out["phone_both_invalid"] = ((out["phone_home_valid"] == 0) & (out["phone_mobile_valid"] == 0)).astype(int)

    if "email_is_free" in out.columns:
        # Often 0/1 already; treat as numeric.
        out["email_is_free"] = pd.to_numeric(out["email_is_free"], errors="coerce")

    # Residence / stability
    if all(c in out.columns for c in ["prev_address_months_count", "current_address_months_count"]):
        prev_m = pd.to_numeric(out["prev_address_months_count"], errors="coerce")
        curr_m = pd.to_numeric(out["current_address_months_count"], errors="coerce")
        out["recent_move"] = ((curr_m < 6) | (prev_m < 6)).astype(int)
        out["address_stability"] = curr_m.fillna(0) - prev_m.fillna(0)

    # Behavior
    if "session_length_in_minutes" in out.columns:
        sl = pd.to_numeric(out["session_length_in_minutes"], errors="coerce")
        out["quick_session"] = (sl <= 1).astype(int)
        out["very_long_session"] = (sl >= 30).astype(int)

    if "keep_alive_session" in out.columns:
        kas = pd.to_numeric(out["keep_alive_session"], errors="coerce")
        out["abandoned_session"] = (kas == 0).astype(int)

    # Device reuse
    if "device_distinct_emails_8w" in out.columns:
        dde = pd.to_numeric(out["device_distinct_emails_8w"], errors="coerce")
        out["device_email_reuse"] = (dde >= 2).astype(int)
        out["high_device_distinct_emails"] = (dde >= 3).astype(int)

    # History
    if "bank_months_count" in out.columns:
        bmc = pd.to_numeric(out["bank_months_count"], errors="coerce")
        out["new_customer"] = (bmc <= 1).astype(int)

    if "has_other_cards" in out.columns:
        out["has_other_cards"] = pd.to_numeric(out["has_other_cards"], errors="coerce")
        out["no_other_cards"] = (out["has_other_cards"] == 0).astype(int)

    # Composite risk score (weighted sum of binary flags)
    risk_flags = [
        c
        for c in [
            "extreme_velocity_6h",
            "sudden_spike_6h",
            "concentrated_requests",
            "high_amount_vs_income",
            "negative_credit_score",
            "low_credit_score",
            "identity_mismatch",
            "dob_suspicious",
            "phone_both_invalid",
            "quick_session",
            "abandoned_session",
            "device_email_reuse",
            "new_customer",
            "foreign_request",
        ]
        if c in out.columns
    ]
    if risk_flags:
        # Heuristic weights: prioritize high-precision identity signals.
        weights = {
            "identity_mismatch": 3.0,
            "dob_suspicious": 2.0,
            "phone_both_invalid": 2.0,
            "device_email_reuse": 2.0,
            "concentrated_requests": 1.5,
            "sudden_spike_6h": 1.5,
            "extreme_velocity_6h": 1.5,
            "high_amount_vs_income": 1.5,
            "negative_credit_score": 1.0,
            "low_credit_score": 1.0,
            "quick_session": 0.5,
            "abandoned_session": 0.5,
            "new_customer": 1.0,
            "foreign_request": 1.0,
        }
        w = np.array([weights.get(c, 1.0) for c in risk_flags], dtype=float)
        out["risk_score"] = (out[risk_flags].values * w).sum(axis=1).astype(float)
    else:
        out["risk_score"] = 0.0

    return out, state
