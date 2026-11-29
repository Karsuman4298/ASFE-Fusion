# G0.2 verification package

## Current status: partial analysis; checkpoint present, run arrays supplied

This folder separates reproducible analyses from work still requiring further implementation or case metadata. The supplied ZIP includes `experiment.csv`, `observer_scores.csv`, the trial NPY arrays, raw fused outputs, controls, and audit metadata. The checkpoint is now supplied locally and its hash matches the G0 run.

The aggregate arithmetic and response-map agreement are recorded in `averaging_analysis.md` and `response_vs_average.csv`. Conventional comparator metrics, residual maps, and stronger observer evaluation remain to be implemented. Preserve the supplied source archive and its hashes.

## Package files

- `checkpoint_verification.md`: source-level construction/loading audit and unavailable runtime checks.
- `averaging_analysis.md`: reproducible arithmetic from the user-supplied aggregate results.
- `response_vs_average.csv`: response-map projections against the expected 0.5 arithmetic-average response, derived from the supplied ZIP.
- `conventional_metrics.csv`: schema/status; per-output rows require source/fused arrays.
- `observer_results.csv`: schema/status; AUC summaries supplied by the user are recorded separately from unavailable score-level analyses.
- `dataset_independence.md`: filename/split evidence and limits.
- `limitations_and_recommendation.md`: scientific limits and provisional gate decision.
- `artifact_status.csv`: inventory of required G0.2 input artifact classes.

All existing conclusions are exploratory. There are no verified patient-level identifiers and no basis for patient-level confidence intervals or significance tests.
