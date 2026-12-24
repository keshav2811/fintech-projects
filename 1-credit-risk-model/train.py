"""Credit risk model: predict loan default with logistic regression.

Run:  python train.py      (writes reports/ and model.joblib)
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "credit_risk_dataset.csv"
REPORTS = HERE / "reports"
TARGET = "loan_status"  # 1 = default
SEED = 42

# Known when the customer applies.
NUMERIC = ["person_age", "log_income", "person_emp_length", "log_loan_amnt",
           "loan_percent_income", "cb_person_cred_hist_length"]
CATEGORICAL = ["person_home_ownership", "loan_intent", "cb_person_default_on_file"]

# Set by the lender AFTER assessing the borrower. Using them means copying an
# existing risk model, so they are only used for the comparison in the report.
LENDER_NUMERIC = ["loan_int_rate"]
LENDER_CATEGORICAL = ["loan_grade"]

# Scorecard scaling: 600 points = 20:1 good:bad odds, 20 points doubles the odds.
BASE_SCORE, BASE_ODDS, PDO = 600, 20, 20


def clean(df):
    """Drop exact duplicates and impossible ages; blank impossible job lengths."""
    df = df.drop_duplicates()
    df = df[df["person_age"] <= 100].copy()
    impossible = df["person_emp_length"] > df["person_age"] - 14
    df.loc[impossible, "person_emp_length"] = np.nan
    return df.reset_index(drop=True)


def add_features(df):
    df = df.copy()
    df["log_income"] = np.log(df["person_income"])
    df["log_loan_amnt"] = np.log(df["loan_amnt"])
    return df


def build_model(numeric=NUMERIC, categorical=CATEGORICAL):
    # No class_weight here: reweighting would inflate the predicted
    # probabilities, and a lender needs them to be real default rates.
    return make_pipeline(
        ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                  StandardScaler()), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ], verbose_feature_names_out=False),
        LogisticRegression(max_iter=2000),
    )


def ks_statistic(y, p):
    """Largest gap between the cumulative bad and good curves, and where it is."""
    fpr, tpr, thresholds = roc_curve(y, p, drop_intermediate=False)
    i = int(np.argmax(tpr - fpr))
    return float(tpr[i] - fpr[i]), float(thresholds[i])


def to_score(pd_):
    """Turn a default probability into a credit score (higher = safer)."""
    pd_ = np.clip(pd_, 1e-6, 1 - 1e-6)
    factor = PDO / np.log(2)
    return BASE_SCORE + factor * (np.log((1 - pd_) / pd_) - np.log(BASE_ODDS))


def decile_table(y, p):
    t = pd.DataFrame({"y": np.asarray(y), "p": p})
    t["decile"] = pd.qcut(t["p"].rank(method="first", ascending=False), 10, labels=range(1, 11))
    out = t.groupby("decile", observed=True).agg(
        loans=("y", "size"), defaults=("y", "sum"),
        predicted_rate=("p", "mean"), actual_rate=("y", "mean"))
    out["share_of_defaults_captured"] = out["defaults"].cumsum() / out["defaults"].sum()
    return out


def plot(y, p, ks, ks_at, path):
    ink, muted, grid = "#0b0b0b", "#52514e", "#e1e0d9"
    blue, orange = "#257de0", "#f47230"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": muted, "axes.edgecolor": grid})
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8), facecolor="#fcfcfb")
    fpr, tpr, _ = roc_curve(y, p)
    ax[0].plot(fpr, tpr, color=blue, lw=2)
    ax[0].plot([0, 1], [0, 1], color=muted, lw=1, ls="--")
    ax[0].set(title=f"ROC curve (AUC {roc_auc_score(y, p):.3f})",
              xlabel="Good loans wrongly flagged", ylabel="Defaults caught")

    y = np.asarray(y)
    x = np.linspace(0, 1, 400)
    bad = np.searchsorted(np.sort(p[y == 1]), x, side="right") / (y == 1).sum()
    good = np.searchsorted(np.sort(p[y == 0]), x, side="right") / (y == 0).sum()
    ax[1].plot(x, good, color=blue, lw=2, label="Repaid")
    ax[1].plot(x, bad, color=orange, lw=2, label="Defaulted")
    ax[1].vlines(ks_at, np.interp(ks_at, x, bad), np.interp(ks_at, x, good), color=ink, lw=1.5)
    ax[1].set(title=f"KS statistic ({ks:.3f})", xlabel="Predicted default probability",
              ylabel="Cumulative share of loans")
    ax[1].legend(frameon=False, loc="lower right")

    actual, predicted = calibration_curve(y, p, n_bins=10, strategy="quantile")
    ax[2].plot([0, 1], [0, 1], color=muted, lw=1, ls="--", label="Perfect")
    ax[2].plot(predicted, actual, color=blue, lw=2, marker="o", ms=8, label="Model")
    ax[2].set(title="Calibration", xlabel="Predicted default rate", ylabel="Actual default rate")
    ax[2].legend(frameon=False, loc="lower right")
    for a in ax:
        a.set_facecolor("#fcfcfb")
        a.grid(color=grid, lw=0.8)
        a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)
        a.title.set_color(ink)
    fig.tight_layout(w_pad=3)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    REPORTS.mkdir(exist_ok=True)
    raw = pd.read_csv(DATA)
    df = add_features(clean(raw))
    train, test = train_test_split(df, test_size=0.25, stratify=df[TARGET], random_state=SEED)

    model = build_model()
    cv = cross_val_score(model, train, train[TARGET], scoring="roc_auc",
                         cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    model.fit(train, train[TARGET])
    p = model.predict_proba(test)[:, 1]
    y = test[TARGET].to_numpy()
    ks, ks_at = ks_statistic(y, p)

    leaky = build_model(NUMERIC + LENDER_NUMERIC, CATEGORICAL + LENDER_CATEGORICAL)
    leaky.fit(train, train[TARGET])
    p_leaky = leaky.predict_proba(test)[:, 1]

    metrics = {
        "rows_raw": len(raw), "rows_clean": len(df),
        "train_rows": len(train), "test_rows": len(test),
        "test_default_rate": float(y.mean()),
        "cv_auc_mean": float(cv.mean()), "cv_auc_std": float(cv.std()),
        "test_auc": float(roc_auc_score(y, p)),
        "test_gini": float(2 * roc_auc_score(y, p) - 1),
        "test_ks": ks,
        "test_brier": float(brier_score_loss(y, p)),
        "mean_predicted_pd": float(p.mean()),
        "with_lender_fields_auc": float(roc_auc_score(y, p_leaky)),
        "with_lender_fields_ks": ks_statistic(y, p_leaky)[0],
    }
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    deciles = decile_table(y, p)
    deciles.round(4).to_csv(REPORTS / "deciles.csv")
    coefs = pd.Series(model[-1].coef_[0], model[0].get_feature_names_out(), name="coefficient")
    coefs.sort_values(ascending=False).round(4).to_csv(REPORTS / "coefficients.csv",
                                                       index_label="feature")
    plot(y, p, ks, ks_at, REPORTS / "charts.png")
    joblib.dump(model, HERE / "model.joblib")

    print(json.dumps(metrics, indent=2))
    print(deciles.round(3).to_string())
    print(coefs.sort_values().round(3).to_string())


if __name__ == "__main__":
    main()
