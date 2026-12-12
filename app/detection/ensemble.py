"""Ensemble voter combining the four value-based detectors."""

import pandas as pd

VALUE_DETECTORS = ("z-score", "stl-residual", "isolation-forest", "level-shift")


def combine_ensemble(
    df: pd.DataFrame,
    k: float = 3.5,
    suppressed_slots: set[tuple[int, int]] | None = None,
    enabled_detectors: set[str] | None = None,
    min_votes: int = 2,
) -> pd.DataFrame:
    """Combine z-score, STL residual, Isolation Forest, and level-shift flags.

    A point is flagged if >= ``min_votes`` enabled value detectors agree OR a single
    z-based detector is extremely confident (|z| > 2 * k). Suppressed slots ignore
    alerts unless extreme confidence holds.
    """
    out = df.copy()
    if out.empty:
        out["is_flagged"] = pd.Series(dtype=bool)
        out["ensemble_score"] = pd.Series(dtype=float)
        out["detectors_triggered"] = pd.Series(dtype=object)
        out["kind"] = pd.Series(dtype=str)
        return out

    active = enabled_detectors if enabled_detectors is not None else set(VALUE_DETECTORS)
    suppressed = suppressed_slots or set()

    is_flagged: list[bool] = []
    scores: list[float] = []
    detectors_col: list[list[str]] = []
    kinds: list[str] = []

    for _, row in out.iterrows():
        triggered: list[str] = []
        z_abs = float(row.get("zscore_abs", 0.0))
        stl_abs = float(row.get("stl_zscore_abs", 0.0))
        ls_score = float(row.get("levelshift_score", 0.0))
        if_score = float(row.get("iforest_score", 0.0))

        if "z-score" in active and bool(row.get("zscore_flag", False)):
            triggered.append("z-score")
        if "stl-residual" in active and bool(row.get("stl_flag", False)):
            triggered.append("stl-residual")
        if "isolation-forest" in active and bool(row.get("iforest_flag", False)):
            triggered.append("isolation-forest")
        if "level-shift" in active and bool(row.get("levelshift_flag", False)):
            triggered.append("level-shift")

        extreme_z = "z-score" in active and z_abs > 2.0 * k
        extreme_stl = "stl-residual" in active and stl_abs > 2.0 * k
        is_extreme = extreme_z or extreme_stl

        # When evaluating a single detector alone (len(active) == 1), allow single vote.
        req_votes = 1 if len(active) == 1 else min_votes
        flagged = len(triggered) >= req_votes or is_extreme

        slot = (int(row["weekday"]), int(row["hour"]))
        if flagged and slot in suppressed and not is_extreme:
            flagged = False

        if flagged and not triggered:
            if extreme_z:
                triggered.append("z-score")
            elif extreme_stl:
                triggered.append("stl-residual")

        # Scale continuous score in z-equivalent units for consistent severity thresholds.
        if_equiv = k + max(0.0, if_score) * k if ("isolation-forest" in triggered) else 0.0
        point_score = max(
            z_abs if "z-score" in active else 0.0,
            stl_abs if "stl-residual" in active else 0.0,
            ls_score if "level-shift" in active else 0.0,
            if_equiv,
        )

        residual = float(row.get("residual", 0.0))
        if "level-shift" in triggered:
            kind = "level_shift"
        elif residual >= 0.0:
            kind = "spike"
        else:
            kind = "drop"

        is_flagged.append(flagged)
        scores.append(round(point_score, 4))
        detectors_col.append(triggered)
        kinds.append(kind)

    out["is_flagged"] = is_flagged
    out["ensemble_score"] = scores
    out["detectors_triggered"] = detectors_col
    out["kind"] = kinds
    return out
