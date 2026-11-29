# EVO v2 runner

This runner executes new frozen-ASFE forward passes. It does not train or modify ASFE. Strict checkpoint loading is required. Interventions outside [0,1] are recorded invalid and are never clipped/rescaled. CSV rows are appended and flushed after each item; completed trial IDs and original fused outputs are reused after restart.

## Current fixed development design

Four pairs of amplitude/sigma: (0.05, 3), (0.10, 3), (0.05, 7), (0.10, 7); both polarities; both modalities; 16 points sampled by a deterministic 4×4 spatial grid and snapped to the nearest non-background CT pixel. This is 256 attempted combinations per pair before invalid-range exclusions. Evaluation can use the reserved elliptical signal option. The shape-specific evaluation protocol should be frozen before reading its outputs. Image IDs are image-disjoint only; Harvard case identity is unverified.

The runner implements the existing ROI-annulus observer and fixed high-pass non-prewhitening matched filter. It logs present and absent scores for each individual source/fusion output. It does not yet fit CHO channels/covariance or development-only operating thresholds; those must be completed before claiming observer ROC/FPR performance. The configuration and logs make this explicit.

## Server commands

Run from repository root. Use the CUDA-enabled environment that imports `torch`, `cv2`, `numpy`, `timm`, `einops`, and `antialiased_cnns`:

```bash
python experiments/evo_v2/evo_v2_runner.py \
  --dataset HMIFDatasets/CT-MRI \
  --checkpoint /absolute/path/2000_ASFEFusion.pth \
  --pilot-dir experiments/preliminary_observability_output \
  --split development --device cuda --batch-size 4 \
  --out experiments/evo_v2/development
```

After inspecting/finalizing the development configuration, run the previously unused test image IDs and reserved ellipse family. Pilot pair IDs are excluded automatically:

```bash
python experiments/evo_v2/evo_v2_runner.py \
  --dataset HMIFDatasets/CT-MRI \
  --checkpoint /absolute/path/2000_ASFEFusion.pth \
  --pilot-dir experiments/preliminary_observability_output \
  --split evaluation --shape ellipse --device cuda --batch-size 4 \
  --out experiments/evo_v2/evaluation_ellipse
```

The evaluation IDs are the sorted remaining paired files and are recorded in `config.json` before inference. Do not change thresholds/design after seeing held-out output. The sorted filename rule does not guarantee case independence.

Resume is automatic by reusing the same `--out`: existing trial IDs are skipped, and cached originals are retained. `--max-interventions 2` limits the first smoke run. CPU smoke command:

```bash
python experiments/evo_v2/evo_v2_runner.py \
  --dataset HMIFDatasets/CT-MRI --checkpoint /absolute/path/2000_ASFEFusion.pth \
  --pilot-dir experiments/preliminary_observability_output \
  --split development --device cpu --pairs 1 --max-interventions 2 \
  --batch-size 1 --out /tmp/evo_v2_smoke
```

## Outputs

- `config.json`: image IDs, seed, shape, design, checkpoint hash, strict-load and runtime settings.
- `original/<id>.npz`: unmodified paired source arrays and cached raw ASFE output.
- `counterfactual/<trial>.npz`: modified source, raw ASFE output, arithmetic-average output, exact signal mask, corresponding original source/fusion arrays.
- `interventions.csv`: attempted/valid status, observer scores, ROI transfer/residual measurements, runtime and peak CUDA allocation.

This code has passed a one-intervention CPU smoke run on local pair 16010 with the supplied checkpoint (strict 380-key load; valid trial output produced). No CUDA-server execution or CHO ROC is claimed in this delivery. The 196-row old archive discrepancy is 134 included + 58 clipping exclusions + 4 `observer_summary` rows; the four are aggregate summaries, not interventions.
