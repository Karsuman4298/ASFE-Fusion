# G0.2 verification package

## Current status: analysis blocked on missing run artifacts

This folder separates calculations possible from the aggregate G0 values supplied in the project discussion from analyses that require the actual G0 run directory. The current checkout contains only the pilot audit/selection CSVs; it does not contain the reported run's `experiment.csv`, `observer_scores.csv`, NPY arrays, raw fused outputs, or trained checkpoint. Consequently, no per-image metrics, residual maps, checkpoint compatibility claims, or new observer results are fabricated here.

The aggregate arithmetic and limitations are recorded in `averaging_analysis.md`. The remaining requested deliverables are explicit blockers with machine-readable status records. To complete G0.2, copy the complete server directory `experiments/preliminary_observability_output/` (including `trials/`, images/controls, all CSVs, and `audit.json`) into this checkout and provide the checkpoint path. Preserve original files and hashes.

## Package files

- `checkpoint_verification.md`: source-level construction/loading audit and unavailable runtime checks.
- `averaging_analysis.md`: reproducible arithmetic from the user-supplied aggregate results.
- `conventional_metrics.csv`: schema/status; per-output rows require source/fused arrays.
- `observer_results.csv`: schema/status; AUC summaries supplied by the user are recorded separately from unavailable score-level analyses.
- `dataset_independence.md`: filename/split evidence and limits.
- `limitations_and_recommendation.md`: scientific limits and provisional gate decision.
- `artifact_status.csv`: inventory of required G0.2 input artifact classes.

All existing conclusions are exploratory. There are no verified patient-level identifiers and no basis for patient-level confidence intervals or significance tests.
