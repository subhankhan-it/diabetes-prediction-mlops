"""Retrain the three models and accept the new one only if it beats the current model."""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, TunedThresholdClassifierCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).parent
MODEL_FILE = ROOT / "models/best_model.joblib"
INFO_FILE = ROOT / "models/model_info.json"
MIN_AUC = 0.75

CANDIDATES = {
    "Logistic Regression": (LogisticRegression(max_iter=1000), {"model__C": [0.01, 0.1, 1, 10]}),
    "KNN": (KNeighborsClassifier(), {"model__n_neighbors": [5, 11, 21, 31, 51, 75]}),
    "Decision Tree": (DecisionTreeClassifier(random_state=42),
                      {"model__max_depth": [3, 4, 5, 6, 8], "model__min_samples_leaf": [10, 20, 50]}),
}


def train_best(X, y):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    searches = {}
    for name, (model, grid) in CANDIDATES.items():
        pipeline = Pipeline([("imputer", SimpleImputer(strategy="median")),
                             ("scaler", StandardScaler()), ("model", model)])
        searches[name] = GridSearchCV(pipeline, grid, scoring="roc_auc", cv=cv).fit(X, y)
        print(f"{name}: CV ROC-AUC {searches[name].best_score_:.3f}")
    best = max(searches, key=lambda name: searches[name].best_score_)
    return best, TunedThresholdClassifierCV(searches[best].best_estimator_, scoring="f1", cv=cv).fit(X, y)


def evaluate(model, X, y):
    pred, prob = model.predict(X), model.predict_proba(X)[:, 1]
    scores = {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
              "recall": recall_score(y, pred), "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, prob)}
    return {k: round(float(v), 3) for k, v in scores.items()}


def main():
    info = json.loads(INFO_FILE.read_text())
    features = info["features"]
    train, test = pd.read_csv(ROOT / "data/train.csv"), pd.read_csv(ROOT / "data/test.csv")

    name, new_model = train_best(train[features], train["Diabetes"])
    new = evaluate(new_model, test[features], test["Diabetes"])
    old = evaluate(joblib.load(MODEL_FILE), test[features], test["Diabetes"])
    print("Current model:", old)
    print("New model:    ", new)

    if new["roc_auc"] < MIN_AUC or new["roc_auc"] <= old["roc_auc"]:
        print("REJECTED: the new model is not better, so the current model stays.")
        return
    info.update(model_version=str(int(info["model_version"]) + 1), algorithm=name,
                threshold=round(float(new_model.best_threshold_), 3), test_metrics=new)
    joblib.dump(new_model, MODEL_FILE)
    INFO_FILE.write_text(json.dumps(info, indent=2))
    print("ACCEPTED: model version", info["model_version"])


if __name__ == "__main__":
    main()
