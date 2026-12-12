# Evaluation Results

All results below were produced by running the reproducible evaluation scripts in `evaluation/` across three fixed random seeds (`42`, `101`, `202`) on 90-day hourly `web_traffic` series (18-day warm-up, 72-day scoring window, 16 injected anomalies per seed across `spike`, `drop`, `level_shift`, and `missing`) and on the real-world Numenta Anomaly Benchmark (`realKnownCause/nyc_taxi.csv`).

Matching protocol: event-level greedy 1-to-1 matching (`evaluation/matching.py`) with 1-point (`1 hour`) boundary tolerance on each side.

---

## 1. Benchmark Comparison (3 Seeds: 42, 101, 202 — Mean ± Std)

| Method | Precision | Recall | F1 | Mean Delay (h) | Alerts / Day |
|---|---:|---:|---:|---:|---:|
| Fixed Baseline (`mean ± 3 std`) | 1.000 ± 0.000 | 0.104 ± 0.029 | 0.187 ± 0.049 | 0.000 | 0.023 |
| Detector A: Robust Z-Score | 0.790 ± 0.059 | 0.708 ± 0.059 | 0.747 ± 0.058 | 1.111 | 0.199 |
| Detector B: STL Residual | 0.866 ± 0.047 | 0.542 ± 0.059 | 0.665 ± 0.054 | 0.167 | 0.139 |
| Detector C: Isolation Forest | 0.487 ± 0.125 | 0.583 ± 0.029 | 0.523 ± 0.089 | 0.200 | 0.287 |
| Detector D: Level Shift | 0.282 ± 0.109 | 0.167 ± 0.078 | 0.201 ± 0.078 | 0.000 | 0.134 |
| Detector E: Missing Gap | 1.000 ± 0.000 | 0.250 ± 0.000 | 0.400 ± 0.000 | 0.000 | 0.056 |
| **Full Ensemble (4 value + missing)** | **0.805 ± 0.077** | **0.917 ± 0.029** | **0.856 ± 0.057** | **0.627** | **0.255** |
| Ensemble (over-sensitive `k=2.6`, before feedback) | 0.623 ± 0.033 | 0.958 ± 0.030 | 0.755 ± 0.029 | — | — |
| **Ensemble (`k=2.6`, after feedback tuning)** | **0.735 ± 0.059** | **0.958 ± 0.030** | **0.830 ± 0.043** | **—** | **—** |

### Key Takeaways
- **Why Fixed Global Threshold Fails (`F1 = 0.187`)**: Daily and weekend-to-weekday swings inflate the global standard deviation, masking genuine anomalies during off-peak hours (`Recall = 0.104`).
- **Why the Ensemble Outperforms Every Single Detector (`F1 = 0.856`, `Recall = 0.917`)**: Each detector covers distinct failure modes (sharp spikes/drops via Robust Z-Score and STL Residual, multivariate context via Isolation Forest, sustained shifts via Level Shift, and pipeline outages via Missing Gap), while requiring `>= 2` votes (or extreme `|z| > 2k`) controls false positives.

---

## 2. Leave-One-Out Detector Ablation (3 Seeds: 42, 101, 202)

| Configuration | Precision | Recall | F1 | Δ F1 vs Full |
|---|---:|---:|---:|---:|
| Full Ensemble | 0.805 | 0.917 | 0.856 | 0.000 |
| Without `z-score` | 0.852 | 0.792 | 0.818 | -0.038 |
| Without `stl-residual` | 0.803 | 0.896 | 0.845 | -0.011 |
| Without `isolation-forest` | 0.860 | 0.875 | 0.867 | +0.010 |
| Without `level-shift` | 1.000 | 0.875 | 0.933 | +0.076 |
| Without `missing` | 0.752 | 0.667 | 0.706 | -0.151 |

### Honest Ablation Interpretation
- Removing `missing` causes the largest F1 drop (`-0.151`), confirming that gap detection is essential since value-only detectors cannot flag absent timestamps.
- Removing `z-score` drops Recall from `0.917` to `0.792` (`Δ F1 = -0.038`), and removing `stl-residual` drops Recall to `0.896` (`Δ F1 = -0.011`).
- Removing `level-shift` increases Precision (`0.805 -> 1.000`) at the cost of Recall (`0.917 -> 0.875`), raising F1 to `0.933`. Why? Because `levelshift.py` checks `6`-point rolling means at `2 * robust_sigma`, which occasionally co-fires with Isolation Forest's `rolling_mean_6` feature on benign local variance. Keeping `level-shift` favors high Recall (`0.917`) for sustained drifts, while operators preferring maximum Precision can tune `sigma_multiplier` upward or rely on feedback tuning.

---

## 3. Adaptive Feedback Loop Experiment (`evaluation/feedback_experiment.py`)

Scenario: an initially over-sensitive detector (`k = 2.60`) with recurring benign Tuesday 3 AM batch-job spikes is evaluated before and after simulating operator feedback (`confirmed` vs `false_positive` from ground truth) and running the nightly tuner (`app/feedback/tuner.py`).

| Seed | Initial `k` -> Tuned `k` | Suppressed Slots | FP Rate Before -> After | F1 Before -> After |
|---:|---:|---:|---:|---:|
| 42 | 2.60 -> 2.60 | 1 | 0.423 -> 0.348 | 0.714 -> 0.769 |
| 101 | 2.60 -> 2.60 | 1 | 0.348 -> 0.210 | 0.769 -> 0.857 |
| 202 | 2.60 -> 2.60 | 1 | 0.360 -> 0.238 | 0.780 -> 0.865 |
| **Mean ± Std** | — | **1.0** | **0.377 ± 0.033 -> 0.265 ± 0.059** | **0.755 ± 0.029 -> 0.830 ± 0.043** |

Result: Slot suppression reduced the false-positive rate by **11.2 percentage points (29.6% relative reduction)** while preserving Recall at **0.958**.

---

## 4. Real-World Dataset Check (`evaluation/real_data.py`)

- **Dataset**: Numenta Anomaly Benchmark (NAB) `realKnownCause/nyc_taxi.csv`
- **Raw points**: 10,320 (30-min intervals) -> **Hourly resampled**: 5,160 points (21-day warm-up, 194.0 eval days)
- **Ground-truth windows**: 5 labelled macro events (NYC Marathon, Thanksgiving, Christmas, New Year's Day, and North American blizzard)
- **Measured Result**:
  - `TP = 5`, `FP = 53`, `FN = 0`
  - **Recall**: `1.000` (all 5 real-world events caught)
  - **Precision**: `0.086` (`F1 = 0.159`, `Mean Delay = 22.2h`, `Alerts/day = 0.299`)

### Caveats & Analysis
1. **Granularity resampling**: Raw 30-minute taxi counts were averaged to 1-hour intervals to match the platform's default hourly STL (`period=24`) configuration.
2. **Coarse multi-day NAB windows vs strict 1-to-1 matching**: NAB labels only 5 multi-day windows across 7 months. When multiple distinct hourly incidents occur inside a single holiday period or during other unlabelled NYC civic events/weather days, strict 1-to-1 matching counts each extra incident as a false positive.
3. **Calendar holidays**: Standard `(weekday, hour)` baselines treat Thanksgiving, Christmas, and New Year's Eve as anomalous relative to ordinary Thursdays/Fridays because public holiday calendars are not explicitly encoded.
