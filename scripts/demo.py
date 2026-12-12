"""End-to-end interactive demo script for the Time-Series Anomaly Platform.

Usage:
    python scripts/demo.py                              # Isolated in-memory Firestore + TestClient
    python scripts/demo.py --url http://localhost:8000  # Runs against live FastAPI/Firebase server
"""

import argparse

import httpx
from fastapi.testclient import TestClient

from app.config import Settings
from app.db import InMemoryFirestoreClient, get_db
from app.main import create_app


def _run_with_client(post_fn, get_fn) -> None:
    """Execute full platform workflow against either HTTPX or FastAPI TestClient."""
    print("1. Checking /healthz...")
    health = get_fn("/healthz")
    print("   Health:", health)

    print("\n2. Simulating 45-day hourly 'web_traffic' metric (seed=42, 16 injected anomalies)...")
    sim = post_fn(
        "/simulate",
        json={
            "profile": "web_traffic",
            "metric_name": "demo_web_traffic",
            "days": 45,
            "seed": 42,
            "n_anomalies": 16,
            "write_ground_truth": False,
        },
    )
    metric_id = sim["metric_id"]
    print(f"   Ingested {sim['points_ingested']} points for metric_id={metric_id}")

    print("\n3. Running pure ensemble detection + Layer-1 explanations + 24h Holt-Winters...")
    det = post_fn(f"/detect/{metric_id}", json={"score_days": 27, "seed": 42})
    print(
        f"   Status: {det['status']} | Scored: {det['points_scored']} | "
        f"Incidents: {det['incidents_detected']}"
    )

    print("\n4. Sample Explainable Alerts:")
    for alert in det["anomalies"][:4]:
        print(f"   - [{alert['severity'].upper()} | {alert['kind']}] {alert['explanation']}")

    if det["anomalies"]:
        first_id = det["anomalies"][0]["anomaly_id"]
        print(f"\n5. Submitting operator feedback ('confirmed') for anomaly_id={first_id}...")
        fb = post_fn(
            f"/anomalies/{first_id}/feedback",
            json={"label": "confirmed", "comment": "Verified via demo script"},
        )
        print(f"   Feedback recorded: id={fb['feedback_id']}, label={fb['label']}")

    print("\n6. Checking 24-hour Holt-Winters forecast band...")
    fc = get_fn(f"/metrics/{metric_id}/forecast")
    print(
        f"   Forecast points: {len(fc)} "
        f"(first yhat={fc[0]['yhat']}, band=[{fc[0]['lower']}, {fc[0]['upper']}])"
    )

    print("\n7. Checking metric health summary...")
    m_health = get_fn(f"/metrics/{metric_id}/health")
    print("   Health:", m_health)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Anomaly Platform end-to-end demo.")
    parser.add_argument("--url", type=str, default=None, help="Base URL of running API server.")
    args = parser.parse_args()

    if args.url:
        base = args.url.rstrip("/")
        with httpx.Client(base_url=base, timeout=30.0) as client:
            _run_with_client(
                post_fn=lambda path, **kw: client.post(path, **kw).json(),
                get_fn=lambda path: client.get(path).json(),
            )
        return

    store = InMemoryFirestoreClient()
    app = create_app(Settings(firebase_use_in_memory=True, log_level="WARNING"))

    def override_get_db():
        yield store

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as tc:
        _run_with_client(
            post_fn=lambda path, **kw: tc.post(path, **kw).json(),
            get_fn=lambda path: tc.get(path).json(),
        )


if __name__ == "__main__":
    main()
