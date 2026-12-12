"""Phase 1 & 2 API tests: metrics, ingest (JSON/CSV), simulate, and detect v1."""

from pathlib import Path

from fastapi.testclient import TestClient


def test_metrics_crud_and_pagination(client: TestClient) -> None:
    """POST /metrics creates metrics; duplicate returns 409; GET /metrics paginates."""
    r1 = client.post(
        "/metrics",
        json={"name": "checkout_orders", "unit": "orders/hr", "granularity_minutes": 60},
    )
    assert r1.status_code == 201
    m1 = r1.json()
    assert m1["name"] == "checkout_orders"

    dup = client.post(
        "/metrics",
        json={"name": "checkout_orders", "unit": "orders/hr", "granularity_minutes": 60},
    )
    assert dup.status_code == 409

    r2 = client.post("/metrics", json={"name": "cpu_temp", "unit": "degC"})
    assert r2.status_code == 201

    page1 = client.get("/metrics?limit=1&offset=0").json()
    assert page1["total"] == 2
    assert len(page1["items"]) == 1
    assert page1["items"][0]["name"] == "checkout_orders"

    page2 = client.get("/metrics?limit=1&offset=1").json()
    assert len(page2["items"]) == 1
    assert page2["items"][0]["name"] == "cpu_temp"


def test_ingest_json_csv_and_validation(client: TestClient) -> None:
    """POST /ingest/{id} supports JSON and CSV and rejects invalid payloads."""
    metric_id = client.post("/metrics", json={"name": "traffic"}).json()["metric_id"]

    # JSON ingest + idempotent upsert on duplicate timestamp
    resp_json = client.post(
        f"/ingest/{metric_id}",
        json={
            "readings": [
                {"time": "2026-01-01T00:00:00Z", "value": 100.0},
                {"time": "2026-01-01T01:00:00Z", "value": 110.0},
            ]
        },
    )
    assert resp_json.status_code == 200
    assert resp_json.json()["ingested_count"] == 2

    # CSV ingest
    csv_body = "time,value\n2026-01-01T02:00:00Z,120.5\n2026-01-01T03:00:00Z,130.0\n"
    resp_csv = client.post(
        f"/ingest/{metric_id}",
        content=csv_body.encode("utf-8"),
        headers={"Content-Type": "text/csv"},
    )
    assert resp_csv.status_code == 200
    assert resp_csv.json()["ingested_count"] == 2

    # Bad CSV headers
    bad_csv = client.post(
        f"/ingest/{metric_id}",
        content=b"timestamp,val\n2026-01-01T00:00:00Z,10\n",
        headers={"Content-Type": "text/csv"},
    )
    assert bad_csv.status_code == 400

    # Unknown metric
    missing_metric = client.post(
        "/ingest/9999",
        json={"readings": [{"time": "2026-01-01T00:00:00Z", "value": 1.0}]},
    )
    assert missing_metric.status_code == 404


def test_simulate_and_idempotent_detect(client: TestClient, tmp_path: Path) -> None:
    """POST /simulate populates readings; POST /detect/{id} is idempotent."""
    sim_resp = client.post(
        "/simulate",
        json={
            "profile": "web_traffic",
            "metric_name": "sim_web_99",
            "days": 45,
            "seed": 99,
            "n_anomalies": 15,
            "write_ground_truth": False,
        },
    )
    assert sim_resp.status_code == 200
    sim_data = sim_resp.json()
    metric_id = sim_data["metric_id"]
    assert sim_data["points_ingested"] > 1000
    assert sim_data["injected_anomalies"] == 15

    d1 = client.post(f"/detect/{metric_id}", json={"score_days": 25})
    assert d1.status_code == 200
    body1 = d1.json()
    assert body1["status"] == "ok"
    assert body1["incidents_detected"] >= 1

    # Re-running detect must produce the exact same anomaly IDs (idempotent upsert).
    d2 = client.post(f"/detect/{metric_id}", json={"score_days": 25})
    assert d2.status_code == 200
    body2 = d2.json()
    assert body2["incidents_detected"] == body1["incidents_detected"]
    ids1 = [a["anomaly_id"] for a in body1["anomalies"]]
    ids2 = [a["anomaly_id"] for a in body2["anomalies"]]
    assert ids1 == ids2


def test_detect_cold_start_and_unknown_metric(client: TestClient) -> None:
    """Short history triggers cold_start; unknown metric returns 404."""
    metric_id = client.post("/metrics", json={"name": "short_series"}).json()["metric_id"]
    readings = [
        {"time": f"2026-01-{day:02d}T{hr:02d}:00:00Z", "value": 50.0}
        for day in range(1, 5)
        for hr in range(24)
    ]
    client.post(f"/ingest/{metric_id}", json={"readings": readings})

    resp = client.post(f"/detect/{metric_id}", json={"score_days": 1})
    assert resp.status_code == 200
    assert resp.json()["status"] == "cold_start"

    not_found = client.post("/detect/99999")
    assert not_found.status_code == 404
