import pytest
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from opinia.api import create_app
from opinia.config import Settings


def test_health():
    client = TestClient(create_app(Settings()))
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["labels"] == ["negatif", "netral", "positif"]


def test_labels_validation():
    with pytest.raises(ValueError):
        Settings.from_env({"OPINIA_LABELS": "satu"})
    with pytest.raises(ValueError):
        Settings.from_env({"OPINIA_LABELS": "a,a"})


def test_env_override():
    assert Settings.from_env({"OPINIA_SEED": "7"}).seed == 7


def test_classical_stack_smoke():
    texts = ["bagus sekali", "jelek sekali", "bagus banget", "jelek banget"]
    y = [1, 0, 1, 0]
    vec = TfidfVectorizer()
    clf = LogisticRegression().fit(vec.fit_transform(texts), y)
    assert clf.predict(vec.transform(["bagus"]))[0] == 1
