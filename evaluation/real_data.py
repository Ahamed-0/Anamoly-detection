"""Real-world dataset validation using Numenta Anomaly Benchmark (NAB) NYC Taxi."""

import json
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import httpx
import pandas as pd

from app.detection.pipeline import run_detection_pipeline
from evaluation.matching import EvaluationMetrics, EventWindow, evaluate_events

NAB_TAXI_CSV_URL = (
    "https://raw.githubusercontent.com/numenta/NAB/master/data/realKnownCause/nyc_taxi.csv"
)
NAB_WINDOWS_URL = (
    "https://raw.githubusercontent.com/numenta/NAB/master/labels/combined_windows.json"
)
NAB_KEY = "realKnownCause/nyc_taxi.csv"

CACHE_DIR = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True)
class RealDataResult:
    """Evaluation output and metadata for NAB NYC Taxi real-world check."""

    dataset_name: str
    total_raw_rows: int
    hourly_rows: int
    warmup_days: int
    eval_days: float
    ground_truth_events: int
    detected_incidents: int
    metrics: EvaluationMetrics
    caveats: list[str]


def fetch_nab_nyc_taxi(
    cache_dir: Path = CACHE_DIR,
    timeout_seconds: float = 20.0,
) -> tuple[pd.DataFrame, list[EventWindow]]:
    """Fetch (or load cached) NAB NYC Taxi series and labelled anomaly windows."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cache_dir / "nyc_taxi.csv"
    win_path = cache_dir / "nyc_taxi_windows.json"

    if not csv_path.exists():
        with httpx.Client(timeout=timeout_seconds, follow_redirects=True) as client:
            resp = client.get(NAB_TAXI_CSV_URL)
            resp.raise_for_status()
            csv_path.write_bytes(resp.content)

    if not win_path.exists():
        with httpx.Client(timeout=timeout_seconds, follow_redirects=True) as client:
            resp = client.get(NAB_WINDOWS_URL)
            resp.raise_for_status()
            all_windows = resp.json()
            taxi_windows = all_windows[NAB_KEY]
            win_path.write_text(json.dumps(taxi_windows, indent=2), encoding="utf-8")

    raw_df = pd.read_csv(csv_path)
    raw_windows = json.loads(win_path.read_text(encoding="utf-8"))
    gt_windows = [
        EventWindow(
            start_time=pd.Timestamp(pair[0], tz="UTC").to_pydatetime(),
            end_time=pd.Timestamp(pair[1], tz="UTC").to_pydatetime(),
            kind="nab_window",
        )
        for pair in raw_windows
    ]
    return raw_df, gt_windows


def run_real_data_evaluation(
    k: float = 3.5,
    warmup_days: int = 21,
) -> RealDataResult:
    """Evaluate the full ensemble pipeline on NAB NYC Taxi (resampled to hourly)."""
    raw_df, gt_windows = fetch_nab_nyc_taxi()

    df = raw_df.rename(columns={"timestamp": "time"}).copy()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.set_index("time")["value"].resample("1h").mean().dropna().reset_index()

    start_ts = pd.Timestamp(df["time"].min())
    score_start = start_ts + timedelta(days=warmup_days)
    end_ts = pd.Timestamp(df["time"].max())
    eval_days = float((end_ts - score_start).total_seconds() / 86400.0)

    # Filter GT windows to those inside scoring period.
    eval_gt = [w for w in gt_windows if pd.Timestamp(w.end_time) >= score_start]

    pipe_res = run_detection_pipeline(
        readings_df=df,
        k=k,
        min_duration_points=1,
        granularity_minutes=60,
        score_start_time=score_start.to_pydatetime(),
        cold_start_min_days=14,
        rolling_chunk_days=7,
        seed=42,
    )
    preds = [
        EventWindow(start_time=i.start_time, end_time=i.end_time, kind=i.kind)
        for i in pipe_res.incidents
    ]
    metrics = evaluate_events(
        predicted=preds,
        ground_truth=eval_gt,
        eval_days=eval_days,
        granularity_minutes=60,
        tolerance_points=1,
    )

    caveats = [
        (
            "NAB nyc_taxi raw data is 30-minute granularity; resampled to 1-hour mean "
            "to match hourly detector configuration."
        ),
        (
            "NAB combined_windows.json defines broad multi-day ground-truth windows around "
            "holidays/events; multiple distinct spikes inside one broad window penalize "
            "precision under strict 1-to-1 matching."
        ),
        (
            "Public holidays (e.g., Thanksgiving, Christmas, New Year's) behave as calendar "
            "outliers relative to standard weekday-hour baselines because holiday calendars "
            "are not explicitly modeled."
        ),
    ]

    return RealDataResult(
        dataset_name="NAB realKnownCause/nyc_taxi.csv",
        total_raw_rows=len(raw_df),
        hourly_rows=len(df),
        warmup_days=warmup_days,
        eval_days=round(eval_days, 2),
        ground_truth_events=len(eval_gt),
        detected_incidents=len(preds),
        metrics=metrics,
        caveats=caveats,
    )


if __name__ == "__main__":
    res = run_real_data_evaluation()
    print(f"Dataset: {res.dataset_name} (raw={res.total_raw_rows}, hourly={res.hourly_rows})")
    print(f"GT events={res.ground_truth_events}, Detected={res.detected_incidents}")
    print(res.metrics)
