import pytest

fastapi_testclient = pytest.importorskip("fastapi.testclient")

from bench.store import Store
from bench.web import create_app


@pytest.fixture()
def client(tmp_path):
    store = Store(tmp_path / "bench.db").init()
    store.save_run(
        model="kmer_logreg", dataset="promoter", seed=0, auroc=0.91, auprc=0.9,
        n_params=341, seconds=0.4, cmd="python -m bench.run --one --model kmer_logreg --dataset promoter --seed 0",
        folds=[{"fold": i, "auroc": 0.9} for i in range(5)],
        buckets=[{"bucket": "<=160", "auroc": 0.93, "n": 20}],
        confusion={"tp": 10, "fp": 2, "tn": 8, "fn": 1},
    )
    store.save_run(
        model="numpy_cnn", dataset="splice", seed=0, auroc=0.85, auprc=0.84,
        n_params=273, seconds=0.9, cmd="python -m bench.run --one --model numpy_cnn --dataset splice --seed 0",
        folds=[{"fold": i, "auroc": 0.84} for i in range(5)],
        buckets=[{"bucket": "<=160", "auroc": 0.85, "n": 200}],
        confusion={"tp": 40, "fp": 10, "tn": 40, "fn": 10},
    )
    app = create_app(tmp_path / "bench.db")
    return fastapi_testclient.TestClient(app)


def test_index_page_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "seq-bench" in response.text
    assert "/static/app.js" in response.text


def test_leaderboard_endpoint_orders_by_auroc(client):
    payload = client.get("/api/leaderboard").json()
    assert payload["count"] == 2
    assert payload["runs"][0]["auroc"] >= payload["runs"][1]["auroc"]
    assert payload["datasets"]["promoter"]["kind"] == "synthetic"
    assert payload["datasets"]["splice"]["kind"] in {"real", "synthetic-fallback"}


def test_run_detail_endpoint(client):
    payload = client.get("/api/leaderboard").json()
    run_id = payload["runs"][0]["id"]
    detail = client.get(f"/api/runs/{run_id}").json()
    assert len(detail["folds"]) == 5
    assert detail["buckets"][0]["bucket"] == "<=160"
    assert detail["confusion"]["tp"] in {10, 40}


def test_missing_run_returns_404(client):
    assert client.get("/api/runs/9999").status_code == 404


def test_health_endpoint(client):
    payload = client.get("/api/health").json()
    assert payload["ok"] is True


def test_summaries_endpoint_exposes_mean_and_ci(tmp_path):
    store = Store(tmp_path / "bench.db").init()
    for seed, value in enumerate([0.80, 0.82, 0.84]):
        store.save_run(
            model="numpy_cnn", dataset="splice", seed=seed, auroc=value, auprc=value - 0.03,
            n_params=273, seconds=0.5, cmd="cmd",
            folds=[{"fold": i, "auroc": value} for i in range(5)],
        )
    store.recompute_summaries()
    client = fastapi_testclient.TestClient(create_app(tmp_path / "bench.db"))
    payload = client.get("/api/summaries").json()
    assert payload["count"] == 1
    row = payload["summaries"][0]
    assert row["model"] == "numpy_cnn" and row["dataset"] == "splice"
    assert row["n_seeds"] == 3
    assert row["auroc_mean"] == pytest.approx(0.82)
    assert row["auroc_ci95"] == pytest.approx(1.96 * 0.02 / 3 ** 0.5)
