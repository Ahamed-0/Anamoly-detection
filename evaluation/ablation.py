"""Leave-one-out detector ablation study across multiple seeds."""

from dataclasses import dataclass

from app.detection.pipeline import ALL_DETECTORS
from evaluation.run_benchmark import DEFAULT_SEEDS, MethodSummary, evaluate_configuration


@dataclass(frozen=True)
class AblationRow:
    """Ablation result comparing full ensemble against dropping one detector."""

    removed_detector: str
    summary: MethodSummary
    delta_f1: float


def run_ablation_study(
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
) -> tuple[MethodSummary, list[AblationRow]]:
    """Run full ensemble and leave-one-out variants, reporting F1 deltas."""
    full_summary = evaluate_configuration(
        name="Full Ensemble",
        enabled_detectors=set(ALL_DETECTORS),
        seeds=seeds,
    )

    rows: list[AblationRow] = []
    for det in ALL_DETECTORS:
        subset = set(ALL_DETECTORS) - {det}
        ablated = evaluate_configuration(
            name=f"Without {det}",
            enabled_detectors=subset,
            seeds=seeds,
        )
        rows.append(
            AblationRow(
                removed_detector=det,
                summary=ablated,
                delta_f1=round(ablated.f1_mean - full_summary.f1_mean, 4),
            )
        )
    return full_summary, rows


if __name__ == "__main__":
    full, ablations = run_ablation_study()
    print(f"Full Ensemble F1 = {full.f1_mean:.4f} +- {full.f1_std:.4f}")
    for r in ablations:
        print(
            f"  Without {r.removed_detector:18s}: "
            f"F1={r.summary.f1_mean:.4f} (delta={r.delta_f1:+.4f}) "
            f"P={r.summary.precision_mean:.4f} R={r.summary.recall_mean:.4f}"
        )
