"""Fraud detection on highly imbalanced card data (about 1 fraud in 600).

The split is by time: train on the past, choose the model and threshold on the
next slice, and touch the final slice once.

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
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "creditcard.csv"
REPORTS = HERE / "reports"
SEED = 42

# Business assumptions: change these to fit your case.
REVIEW_COST = 5.0      # cost of an analyst checking one alert
RECOVERY_RATE = 1.0    # share of the amount saved when a fraud is caught


def load(path=DATA):
    df = pd.read_csv(path).drop_duplicates().sort_values("Time", kind="stable")
    return df.reset_index(drop=True)


def features(df):
    """V1-V28 plus log amount. Raw Time is only a row clock, so it is left out."""
    X = df[[f"V{i}" for i in range(1, 29)]].copy()
    X["log_amount"] = np.log1p(df["Amount"])
    return X


def time_split(df, train=0.6, val=0.2):
    a, b = int(len(df) * train), int(len(df) * (train + val))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def candidates():
    return {
        "Logistic, no weights": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)),
        "Logistic, class weights": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
        "Random forest, class weights": RandomForestClassifier(
            200, min_samples_leaf=3, class_weight="balanced_subsample",
            n_jobs=-1, random_state=SEED),
        "Gradient boosting, class weights": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=200, l2_regularization=1.0,
            class_weight="balanced", early_stopping=False, random_state=SEED),
    }


def total_cost(y, amount, flagged):
    """Missed fraud amounts, plus a review for every alert."""
    y, amount, flagged = np.asarray(y), np.asarray(amount), np.asarray(flagged)
    missed = amount[(y == 1) & ~flagged].sum()
    unrecovered = (1 - RECOVERY_RATE) * amount[(y == 1) & flagged].sum()
    return float(missed + unrecovered + REVIEW_COST * flagged.sum())


def cost_curve(y, amount, p):
    """Cost of every possible threshold (flag when p >= threshold), in one pass."""
    y, amount, p = np.asarray(y), np.asarray(amount), np.asarray(p)
    order = np.argsort(-p, kind="stable")
    ps, fraud_amount = p[order], (amount * (y == 1))[order]
    caught = np.cumsum(fraud_amount)
    cost = fraud_amount.sum() - RECOVERY_RATE * caught + REVIEW_COST * np.arange(1, len(p) + 1)
    last = np.r_[ps[1:] != ps[:-1], True]   # equal scores are flagged together
    # inf = flag nothing
    return np.r_[np.inf, ps[last]], np.r_[fraud_amount.sum(), cost[last]]


def best_threshold(y, amount, p):
    thresholds, cost = cost_curve(y, amount, p)
    return float(thresholds[np.argmin(cost)])


def evaluate(y, amount, p, threshold):
    y, flagged = np.asarray(y), np.asarray(p) >= threshold
    tp = int((flagged & (y == 1)).sum())
    return {
        "threshold": float(threshold), "alerts": int(flagged.sum()), "frauds": int(y.sum()),
        "caught": tp, "false_alarms": int(flagged.sum()) - tp,
        "precision": tp / max(int(flagged.sum()), 1), "recall": tp / max(int(y.sum()), 1),
        "cost": total_cost(y, amount, flagged),
    }


def plot(y, amount, p, threshold, path):
    ink, muted, grid, blue, orange = "#0b0b0b", "#52514e", "#e1e0d9", "#257de0", "#f47230"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": muted, "axes.edgecolor": grid})
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), facecolor="#fcfcfb")
    prec, rec, _ = precision_recall_curve(y, p)
    r = evaluate(y, amount, p, threshold)
    ax[0].plot(rec, prec, color=blue, lw=2)
    ax[0].plot(r["recall"], r["precision"], "o", ms=10, color=orange, mec="#fcfcfb", mew=2)
    ax[0].annotate("Chosen threshold", (r["recall"], r["precision"]),
                   xytext=(-12, -18), textcoords="offset points", ha="right")
    ax[0].set(title=f"Precision-recall, test set (AP {average_precision_score(y, p):.3f})",
              xlabel="Recall: share of frauds caught",
              ylabel="Precision: share of alerts that are fraud", ylim=(0, 1.04))
    flagged_counts = np.unique(np.geomspace(1, 5000, 300).astype(int))
    order = np.argsort(-np.asarray(p), kind="stable")
    fraud_amount = (np.asarray(amount) * (np.asarray(y) == 1))[order]
    cost = fraud_amount.sum() - RECOVERY_RATE * np.cumsum(fraud_amount)[flagged_counts - 1] \
        + REVIEW_COST * flagged_counts
    ax[1].plot(flagged_counts, cost, color=blue, lw=2)
    ax[1].axhline(fraud_amount.sum(), color=muted, lw=1, ls="--")
    ax[1].annotate("No model", (1, fraud_amount.sum()), xytext=(0, 5),
                   textcoords="offset points", color=muted)
    ax[1].plot(r["alerts"], r["cost"], "o", ms=10, color=orange, mec="#fcfcfb", mew=2)
    ax[1].annotate("Chosen threshold", (r["alerts"], r["cost"]), xytext=(0, -20),
                   textcoords="offset points", ha="center")
    ax[1].set(title="Total cost by number of alerts, test set", xscale="log",
              xlabel="Transactions flagged (log scale)", ylabel="Missed fraud + review cost")
    ax[1].set_ylim(0, max(cost.max(), fraud_amount.sum()) * 1.08)
    for a in ax:
        a.set_facecolor("#fcfcfb")
        a.grid(color=grid, lw=0.8)
        a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=3)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    REPORTS.mkdir(exist_ok=True)
    train, val, test = time_split(load())
    print({n: (len(d), int(d.Class.sum())) for n, d in
           [("train", train), ("val", val), ("test", test)]})

    comparison, fitted = {}, {}
    for name, model in candidates().items():
        model.fit(features(train), train["Class"])
        p = model.predict_proba(features(val))[:, 1]
        t = best_threshold(val["Class"], val["Amount"], p)
        comparison[name] = {
            "val_average_precision": float(average_precision_score(val["Class"], p)),
            "val_cost_at_0.5": evaluate(val["Class"], val["Amount"], p, 0.5)["cost"],
            "val_cost_at_best": evaluate(val["Class"], val["Amount"], p, t)["cost"],
        }
        fitted[name] = (model, t)
        print(f"{name:34s}", {k: round(v, 3) for k, v in comparison[name].items()})

    # Model and threshold are both fixed here, before the test set is scored.
    winner = max(comparison, key=lambda n: comparison[n]["val_average_precision"])
    model, threshold = fitted[winner]
    y, amount = test["Class"], test["Amount"]
    p = model.predict_proba(features(test))[:, 1]
    results = {
        "assumptions": {"review_cost": REVIEW_COST, "recovery_rate": RECOVERY_RATE},
        "validation": comparison, "chosen_model": winner,
        "test": {
            "rows": len(test),
            "average_precision": float(average_precision_score(y, p)),
            "random_baseline_average_precision": float(y.mean()),
            "cost_with_no_model": total_cost(y, amount, np.zeros(len(y), bool)),
            "default_threshold": evaluate(y, amount, p, 0.5),
            "cost_based_threshold": evaluate(y, amount, p, threshold),
        },
    }
    (REPORTS / "metrics.json").write_text(json.dumps(results, indent=2))
    plot(y, amount, p, threshold, REPORTS / "charts.png")
    joblib.dump({"model": model, "threshold": threshold}, HERE / "model.joblib")
    # Small files for the web app: test-set scores, and some transactions to try.
    np.savez_compressed(HERE / "test_scores.npz", y=y.to_numpy(np.int8),
                        amount=amount.to_numpy(np.float64), p=p)
    pd.concat([test[test.Class == 1].sample(25, random_state=SEED),
               test[test.Class == 0].sample(75, random_state=SEED)]).to_csv(
        HERE / "sample_transactions.csv", index=False)
    print(json.dumps({"chosen_model": winner, "test": results["test"]}, indent=2))


if __name__ == "__main__":
    main()
