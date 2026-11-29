# Exploratory protocol status

G0 and G0.2 were completed on 12 seeded test image pairs using the supplied frozen checkpoint. Their input archive and analysis records are preserved under `experiments/G0_2_verification/`.

## Current supported claims

- The checkpoint hash matches the G0 audit and strict local loading succeeds.
- A CPU repeat inference is exactly deterministic for one paired image under eval/inference mode; this is not a CUDA determinism audit.
- Under the tested synthetic Gaussian perturbations, transfer and response maps are close to the arithmetic-average prediction.
- Fixed observer performance for ASFE is close to pixel averaging in this pilot.

## Not a confirmatory split

Current `train`/`test` directories are inherited from the dataset packaging and have no verified case membership. G0 selected 12 pairs from the packaged test directory, but this is not a locked patient-disjoint test set. The same pilot events cannot be reused to fit, tune, calibrate, and evaluate a predictor.

## Stop conditions

No learned failure predictor, feature ablation, CRC calibration, risk-control guarantee, or pathology/reader claim until verified independent case IDs and case-disjoint partitions exist. First new experiment after case recovery should be a preregistered confirmatory EIG/EVO replication with frozen observers and matched source/average/ASFE tasks.
