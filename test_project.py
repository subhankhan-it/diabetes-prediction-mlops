import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.metrics import roc_auc_score

import api
from train import evaluate

PERSON = {"Gender": "female", "Age": 62, "BMI": 36, "PhysActive": "No", "Smoke100": "Yes"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "LOG_FILE", tmp_path / "logs" / "predictions.csv")
    return TestClient(api.app)


def test_data_is_clean():
    for name in ["train", "test"]:
        data = pd.read_csv(f"data/{name}.csv")
        assert list(data.columns) == api.FEATURES + ["Diabetes"]
        assert set(data["Diabetes"]) == {0, 1}
        assert set(data["Gender"]) == {0, 1}
        assert data["Age"].min() >= 20


def test_model_quality():
    test = pd.read_csv("data/test.csv")
    model = joblib.load("models/best_model.joblib")
    assert roc_auc_score(test["Diabetes"], model.predict_proba(test[api.FEATURES])[:, 1]) >= 0.75
    assert evaluate(model, test[api.FEATURES], test["Diabetes"])["recall"] > 0


def test_api_predicts_and_logs(client):
    assert client.get("/health").json()["status"] == "ok"
    answer = client.post("/predict", json=PERSON).json()
    assert answer["prediction"] in (0, 1)
    assert 0 <= answer["probability"] <= 1
    assert api.LOG_FILE.read_text().count("\n") == 2


@pytest.mark.parametrize("bad", [{"Age": 5}, {"BMI": -1}, {"Gender": "abc"}, {"BPSysAve": 80, "BPDiaAve": 120}])
def test_api_rejects_bad_input(client, bad):
    assert client.post("/predict", json={**PERSON, **bad}).status_code == 422
