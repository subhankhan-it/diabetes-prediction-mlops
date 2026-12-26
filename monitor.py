"""Monitoring report: prediction statistics, data drift and (when labels exist) model performance."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import recall_score, roc_auc_score

ROOT = Path(__file__).parent
FEATURES = ["Gender", "Age", "BMI", "BPSysAve", "BPDiaAve", "TotChol", "DirectChol", "PhysActive", "Smoke100"]
MIN_ROWS = 100      # fewer rows than this give unreliable drift scores
DRIFT_LIMIT = 0.2   # common rule of thumb: PSI above 0.2 means a large change


def psi(train, live):
    """Population Stability Index: 0 = same distribution, bigger = more different."""
    train, live = train.dropna(), live.dropna()
    if live.empty:
        return np.nan
    if train.nunique() <= 2:
        edges = [-np.inf, 0.5, np.inf]
    else:
        edges = [-np.inf, *np.unique(train.quantile([0.2, 0.4, 0.6, 0.8])), np.inf]
    a = np.histogram(train, edges)[0] / len(train) + 0.001
    b = np.histogram(live, edges)[0] / len(live) + 0.001
    return float(((b - a) * np.log(b / a)).sum())


def report(log_file):
    log = pd.read_csv(log_file)
    ok = log[log["status"] == "ok"]
    print(f"Requests: {len(log)} | invalid inputs: {(log['status'] != 'ok').sum()}")
    if ok.empty:
        print("No valid predictions yet.")
        return None
    print(f"Higher-risk predictions: {ok['prediction'].mean():.1%} | average probability: {ok['probability'].mean():.1%}")

    if "actual" in ok:
        print(f"Performance with real labels: recall {recall_score(ok['actual'], ok['prediction']):.3f}, "
              f"ROC-AUC {roc_auc_score(ok['actual'], ok['probability']):.3f}")

    if len(ok) < MIN_ROWS:
        print(f"Drift check needs at least {MIN_ROWS} valid predictions, found {len(ok)}.")
        return None
    train = pd.read_csv(ROOT / "data/train.csv")
    drift = pd.Series({c: psi(train[c], ok[c]) for c in FEATURES}).round(3)
    bad = drift[drift > DRIFT_LIMIT]
    print("ALERT, drift found in: " + ", ".join(bad.index) if len(bad) else "No large drift found.")
    return drift


if __name__ == "__main__":
    file = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "logs/predictions.csv"
    if file.exists():
        print(report(file))
    else:
        print("No prediction log yet:", file)
