"""API contract tests. Trains a tiny model on synthetic data so CI needs no PhysioNet download."""
import importlib
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pytest

from sepsis_ews import features as F
from sepsis_ews import labels as L
from sepsis_ews.synthetic import make_cohort

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("deploy")
    fe = F.build_features(L.add_onset(make_cohort(80, seed=4)))
    cols = F.feature_columns(fe)
    X = fe.select(cols).to_numpy().astype(np.float32); y = fe["SepsisLabel"].to_numpy()
    b = lgb.train(dict(objective="binary", verbose=-1, num_leaves=7, min_data_in_leaf=5), lgb.Dataset(X, y, feature_name=cols), 20)
    b.save_model(str(tmp / "m.txt"))
    meta = {"model_file": str(tmp / "m.txt"), "threshold": 0.3, "version": "test"}
    (tmp / "deploy.json").write_text(json.dumps(meta))
    import os
    os.environ["SEPSIS_DEPLOY_JSON"] = str(tmp / "deploy.json")
    sys.path.insert(0, str(ROOT))
    import api.main as m
    importlib.reload(m)
    from fastapi.testclient import TestClient
    return TestClient(m.app)


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_score_shapes_and_causality(client):
    recs = [{"HR": 80 + i, "Resp": 18 + i * 0.5, "SBP": 120 - i, "Age": 70, "Gender": 1} for i in range(12)]
    r = client.post("/score", json={"patient_id": "x", "records": recs}).json()
    assert len(r["risk"]) == 12 and len(r["alert"]) == 12
    assert all(0 <= v <= 1 for v in r["risk"])
    # scoring a prefix must reproduce the earlier hours exactly (no look-ahead in the service)
    r6 = client.post("/score", json={"patient_id": "x", "records": recs[:6]}).json()
    assert np.allclose(r6["risk"], r["risk"][:6])
    assert len(r["top_contributions_latest"]) == 5


def test_rejects_unknown_fields_and_empty(client):
    assert client.post("/score", json={"records": [{"HeartRate": 80}]}).status_code == 422
    assert client.post("/score", json={"records": []}).status_code == 422
