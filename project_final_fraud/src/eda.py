"""Lightweight EDA generator for the fraud dataset.

Outputs:
- reports/EDA_REPORT.md
- reports/figures/*.png

Designed to be reproducible and non-interactive (GitHub-friendly).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Base.csv"
REPORTS = PROJECT_ROOT / "reports"
FIGURES = REPORTS / "figures"
REPORTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

TARGET = "fraud_bool"


def _save_fig(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def main() -> None:
    df = pd.read_csv(DATA_PATH)

    # Basic dataset summary
    n = len(df)
    fraud_rate = float(df[TARGET].mean())
    n_fraud = int(df[TARGET].sum())
    n_legit = n - n_fraud

    # Missingness (including sentinel -1 in numeric fields)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    sentinel_cols = []
    for c in numeric_cols:
        if c == TARGET:
            continue
        if (df[c] == -1).any():
            sentinel_cols.append(c)

    missing_na = df.isna().mean().sort_values(ascending=False)
    missing_sentinel = pd.Series(
        {c: float((df[c] == -1).mean()) for c in sentinel_cols}, name="sentinel_-1_rate"
    ).sort_values(ascending=False)

    # Target rate by month (to justify temporal split)
    by_month = df.groupby("month")[TARGET].agg(["mean", "count", "sum"]).reset_index()
    by_month.rename(columns={"mean": "fraud_rate", "sum": "n_fraud", "count": "n_rows"}, inplace=True)

    plt.figure(figsize=(7, 4.5))
    plt.plot(by_month["month"], by_month["fraud_rate"], marker="o")
    plt.title("Fraud rate by month")
    plt.xlabel("month")
    plt.ylabel("fraud_rate")
    plt.grid(True, alpha=0.3)
    _save_fig(FIGURES / "fraud_rate_by_month.png")

    # Distributions for top few continuous fields
    cont = [
        "income",
        "name_email_similarity",
        "velocity_6h",
        "velocity_24h",
        "velocity_4w",
        "credit_risk_score",
        "proposed_credit_limit",
        "session_length_in_minutes",
    ]
    cont = [c for c in cont if c in df.columns]
    for c in cont:
        x = df[c]
        # treat -1 as missing for plotting
        if (x == -1).any():
            x = x.replace(-1, np.nan)
        plt.figure(figsize=(7, 4.5))
        plt.hist(x.dropna().values, bins=80, alpha=0.85)
        plt.title(f"Distribution: {c}")
        plt.xlabel(c)
        plt.ylabel("count")
        plt.grid(True, alpha=0.25)
        _save_fig(FIGURES / f"dist_{c}.png")

    # Simple univariate separation: difference in means (numeric)
    num = [c for c in numeric_cols if c not in [TARGET]]
    tmp = df[num + [TARGET]].copy()
    for c in num:
        if (tmp[c] == -1).any():
            tmp[c] = tmp[c].replace(-1, np.nan)
    grp = tmp.groupby(TARGET)
    mean0 = grp.mean(numeric_only=True).loc[0]
    mean1 = grp.mean(numeric_only=True).loc[1]
    diff = (mean1 - mean0).sort_values(key=lambda s: s.abs(), ascending=False)
    top_diff = diff.head(15)

    plt.figure(figsize=(7.5, 5.5))
    plt.barh(top_diff.index[::-1], top_diff.values[::-1])
    plt.title("Top numeric mean differences (fraud=1 minus fraud=0)")
    plt.xlabel("mean difference")
    plt.grid(True, alpha=0.25)
    _save_fig(FIGURES / "top_mean_differences.png")

    # Write markdown report
    lines = []
    lines.append("# EDA Report\n")
    lines.append(f"Dataset: `data/raw/Base.csv`\n")
    lines.append(f"Rows: **{n:,}** | Fraud(1): **{n_fraud:,}** | Legit(0): **{n_legit:,}** | Fraud rate: **{fraud_rate*100:.3f}%**\n")

    lines.append("## Temporal Behavior\n")
    lines.append("The project uses a strict temporal split: train months 0-5, validation month 6, test month 7.\n")
    lines.append("Figure: `reports/figures/fraud_rate_by_month.png`\n")
    lines.append("\nMonth table:\n")
    lines.append(by_month.to_markdown(index=False))
    lines.append("\n")

    lines.append("## Missingness\n")
    lines.append("Some fields use `-1` as a sentinel for missing. Below are the rates.\n")
    if len(missing_sentinel) > 0:
        lines.append("### Sentinel (-1) rates\n")
        lines.append(missing_sentinel.to_frame().to_markdown())
        lines.append("\n")
    lines.append("### NA rates\n")
    lines.append(missing_na.head(20).to_frame("na_rate").to_markdown())
    lines.append("\n")

    lines.append("## Quick Univariate Signals\n")
    lines.append("Top numeric fields by absolute mean difference between fraud=1 and fraud=0.\n")
    lines.append("Figure: `reports/figures/top_mean_differences.png`\n")
    lines.append(top_diff.to_frame("mean_diff").to_markdown())
    lines.append("\n")

    lines.append("## Feature Distributions\n")
    for c in cont:
        lines.append(f"- `reports/figures/dist_{c}.png`")

    (REPORTS / "EDA_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
