"""Tests for Phase 4 & 5 endpoints, HTMX UI, forecast, Telegram notifier, Prometheus, scheduler."""

import httpx
from fastapi.testclient import TestClient

from app.config import Settings
from app.notify.telegram import send_telegram_alert
from app.scheduler import create_scheduler


def test_full_api_flow_anomalies_feedback_forecast_ui_and_prom(client: TestClient) -> None:
    """End-to-end test: simulate -> detect -> anomalies -> feedback -> UI -> forecast -> prom."""
    sim = client.post(
        "/simulate",
        json={
            "profile": "orders",
            "metric_name": "orders_e2e",
            "days": 45,
            "seed": 17,
            "n_anomalies": 15,
            "write_ground_truth": False,
        },
    ).json()
    metric_id = sim["metric_id"]

    detect = client.post(f"/detect/{metric_id}", json={"score_days": 25})
    assert detect.status_code == 200
    d_body = detect.json()
    assert d_body["status"] == "ok"
    assert d_body["incidents_detected"] >= 1

    # GET /anomalies with filters & pagination
    anoms_resp = client.get(f"/anomalies?metric_id={metric_id}&status=open&limit=5&offset=0")
    assert anoms_resp.status_code == 200
    anoms_body = anoms_resp.json()
    assert anoms_body["total"] >= 1
    first_anomaly = anoms_body["items"][0]
    anomaly_id = first_anomaly["anomaly_id"]

    # GET /anomalies/{id}
    single = client.get(f"/anomalies/{anomaly_id}")
    assert single.status_code == 200
    assert single.json()["anomaly_id"] == anomaly_id
    assert client.get("/anomalies/999999").status_code == 404

    # GET /metrics/{id}/baseline & /health & /forecast
    baseline_resp = client.get(f"/metrics/{metric_id}/baseline")
    assert baseline_resp.status_code == 200
    assert len(baseline_resp.json()) == 168

    health_resp = client.get(f"/metrics/{metric_id}/health")
    assert health_resp.status_code == 200
    h_body = health_resp.json()
    assert h_body["cold_start_ready"] is True
    assert h_body["open_anomalies"] >= 1

    forecast_resp = client.get(f"/metrics/{metric_id}/forecast")
    assert forecast_resp.status_code == 200
    fc_items = forecast_resp.json()
    assert len(fc_items) == 24
    assert all(p["lower"] <= p["yhat"] <= p["upper"] for p in fc_items)

    # POST /anomalies/{id}/feedback
    fb_resp = client.post(
        f"/anomalies/{anomaly_id}/feedback",
        json={"label": "confirmed", "comment": "Verified flash sale"},
    )
    assert fb_resp.status_code == 201
    assert fb_resp.json()["label"] == "confirmed"
    assert client.get(f"/anomalies/{anomaly_id}").json()["status"] == "confirmed"

    # HTMX UI GET /ui/alerts & POST /ui/alerts/{id}/feedback
    ui_page = client.get("/ui/alerts")
    assert ui_page.status_code == 200
    assert "orders_e2e" in ui_page.text

    # Firebase Dashboard UI & new chart/audit endpoints
    root_resp = client.get("/", follow_redirects=False)
    assert root_resp.status_code == 307
    assert root_resp.headers["location"] == "/ui/dashboard"

    dash_resp = client.get("/ui/dashboard")
    assert dash_resp.status_code == 200
    assert "anamoly-a830a" in dash_resp.text
    assert "AIzaSyCUa6o_l64ZjKbijDZ1RxzKtAKj-qGjExo" in dash_resp.text
    assert "orders_e2e" in dash_resp.text

    readings_resp = client.get(f"/metrics/{metric_id}/readings?days=14&limit=100")
    assert readings_resp.status_code == 200
    assert len(readings_resp.json()) == 100

    logs_resp = client.get(f"/metrics/{metric_id}/threshold-logs")
    assert logs_resp.status_code == 200
    assert isinstance(logs_resp.json(), list)

    ui_fb = client.post(
        f"/ui/alerts/{anomaly_id}/feedback",
        data={"label": "false_positive"},
    )
    assert ui_fb.status_code == 200
    assert "false_positive" in ui_fb.text

    # Prometheus metrics endpoint
    prom = client.get("/metrics-prom")
    assert prom.status_code == 200
    assert "anomaly_platform_detection_runs_total" in prom.text
    assert "anomaly_platform_feedback_total" in prom.text


def test_telegram_notifier_disabled_and_mocked() -> None:
    """Telegram notifier skips when unconfigured and posts when configured."""
    assert (
        send_telegram_alert("hello", settings=Settings(telegram_bot_token="", telegram_chat_id=""))
        is False
    )

    seen: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append({"url": str(request.url)})
        return httpx.Response(200, json={"ok": True})

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as mock_client:
        ok = send_telegram_alert(
            "Alert fired",
            settings=Settings(telegram_bot_token="tok123", telegram_chat_id="chat456"),
            client=mock_client,
        )
    assert ok is True
    assert len(seen) == 1
    assert "bot" in str(seen[0]["url"])


def test_scheduler_configuration() -> None:
    """Scheduler configures jobs with max_instances=1 and coalesce=True."""
    scheduler = create_scheduler(Settings(detection_interval_minutes=30, tuner_cron_hour=3))
    jobs = {j.id: j for j in scheduler.get_jobs()}
    assert "periodic_detection" in jobs
    assert "nightly_feedback_tuner" in jobs
    assert jobs["periodic_detection"].max_instances == 1
    assert jobs["periodic_detection"].coalesce is True
    assert jobs["nightly_feedback_tuner"].max_instances == 1
    assert jobs["nightly_feedback_tuner"].coalesce is True
