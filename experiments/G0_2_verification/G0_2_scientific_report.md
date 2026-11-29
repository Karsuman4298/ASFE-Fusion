# G0.2 — Fusion Evidence Suppression and Averaging-Bias Verification

## Executive result

**Provisional NO-GO for TRACE-Fusion or architectural changes.** The supplied G0 run supports an averaging-like response: the actual ASFE response maps nearly match the expected one-half arithmetic-average response. In the fixed matched-filter task, ASFE and pixel averaging have almost identical AUCs (CT 0.646 vs 0.641; MRI 0.643 vs 0.643). The lower performance relative to the signal-bearing source is therefore not evidence of an ASFE-specific deficit; it is also present with arithmetic averaging. This is a synthetic, small, exploratory result over 12 image pairs, not a lesion or safety finding.

## Provenance and checkpoint

G0 audit records CUDA inference, 12 selected pairs, 134 included trials, 58 clipping exclusions, and checkpoint SHA-256 `5ad223537b06471b18c05b2933759f208b828d1226d7b4a6f28860542626f9f2`. The supplied checkpoint hash matches. It is a raw state dict with 380 tensor entries; strict loading matched every key. A CPU repeat test on pair 34008 was bitwise identical in eval/inference mode. Hooks confirmed four-scale CASF, AFF, SFEF and decoder execution. CUDA bitwise determinism was not independently tested.

## Averaging response

For each included intervention, expected arithmetic-average response was defined as half the source intervention difference. Across 134 trials, the projection coefficient actual-vs-expected was mean 1.00009 / median 0.99778 over full images and mean 0.99886 / median 0.99557 in the signal ROI. Median map correlation was 0.99853 globally and 0.96845 in the ROI; median relative L2 error was 0.05906 globally and 0.04347 in the ROI. The lower ROI correlation shows that global image similarity can overstate local map agreement. See `response_vs_average.csv`.

## Matched-filter detection

A fixed known-location Gaussian matched filter scores each individual present and absent image after a fixed Gaussian high-pass (`sigma=4 px`). The score is polarity-corrected; the detector receives no counterfactual difference map and no image-specific fitted weights. AUC and d-prime use pooled repeated interventions; operating thresholds are empirical absent-score quantiles on the same exploratory sample, not held-out thresholds. Values below are descriptive and optimistic as operating-point estimates.

| Modality | Method | AUC | d′ | Sensitivity at 5% FPR |
|---|---|---:|---:|---:|
| CT | CT identity source | .766 | .927 | .344 |
| CT | ASFE | .646 | .482 | .094 |
| CT | Pixel average | .641 | .465 | .078 |
| CT | Pixel maximum | .621 | .245 | .063 |
| CT | Local contrast weighted | .632 | .311 | .063 |
| CT | Gradient winner | .604 | .288 | .031 |
| MRI | MRI identity source | .670 | .478 | .071 |
| MRI | ASFE | .643 | .384 | .057 |
| MRI | Pixel average | .643 | .389 | .057 |
| MRI | Pixel maximum | .566 | .141 | .057 |
| MRI | Local contrast weighted | .647 | .373 | .071 |
| MRI | Gradient winner | .612 | .341 | .086 |

The opposite-modality identity controls were at AUC 0.5 (CT task: MRI identity; MRI task: CT identity), as expected when that image does not contain the injected signal. All methods use the same fixed observer and task, but the present/absent events repeat the same 12 cases and are not independent. The score CSV and full ROC figure are provided.

## Seven-method conventional comparisons

The seven methods are ASFE, pixel average, pixel maximum, local-contrast-weighted pixel fusion, gradient winner-take-pixel, CT identity, and MRI identity. These are **mathematical/control baselines**, not independently trained neural fusion architectures. Local contrast uses 9×9 local standard deviations as weights; gradient winner selects the source with larger 3×3 Sobel magnitude at each pixel. Metrics are recomputed for each included modified output and once per original image pair in `recomputed/per_output_metrics.csv` (3,066 method/region rows).

Across intervention outputs, full-image mean CC (CT/MRI) was ASFE `.8876/.7742`, average `.8853/.7781`, maximum `.9011/.6706`, local contrast `.8558/.7337`, gradient winner `.6226/.7484`. In the intervention ROI, mean SSIM to CT/MRI was ASFE `.5636/.6864`, average `.5630/.6934`, maximum `.5179/.6525`, local contrast `.4359/.7505`, gradient winner `.2075/.4642`. These results vary by reference and region; no baseline uniformly dominates.

## Global quality versus localized detection

Across 134 repeated intervention events, Pearson correlations between full-image entropy, MI, CC, SSIM, gradient mean and the matched-filter present-minus-absent score difference were small (absolute `r <= .10` for the reported method/metric combinations). For ASFE specifically, correlations ranged from `-.023` to `.015`; for pixel averaging they ranged from `-.027` to `.021`. Thus these global metrics did not track local matched-filter separation in this sample. This is descriptive, non-independent correlation analysis, not evidence that global quality metrics are generally useless.

Metric definitions and foreground proxy details are in `recomputed/metrics_notes.md`. Entropy uses 256-bin intensity histograms; MI uses 64-bin joint histograms; `FMI_MI_sum_bits` is an explicitly named MI-sum surrogate, not a canonical published FMI implementation. PSNR uses fixed range 1; SSIM uses local SSIM maps with `data_range=1`; CC is Pearson correlation; gradient measure is mean finite-difference magnitude. Foreground proxy is original CT or MRI intensity `> .02`, not a validated anatomical mask. The signal ROI is exact from the synthetic intervention mask.

## Exclusions and strata

Of 192 attempted conditions, 58 were excluded for input range/clipping risk and 134 were included. Exclusions were more frequent for 7-pixel sigma conditions (42 of 96 such attempts) than 3-pixel sigma conditions (16 of 96); per-modality/polarity counts are in `excluded_trials.csv` within the G0 input archive. This changes the evaluated condition mix and must be considered in any interpretation. Full stratification by modality, size, amplitude and sign is in `matched_filter_stratified.csv`; each cell has very few repeated case events.

## Harvard case independence

The packaged dataset repository README says only that images come from AANLIB; it supplies no numeric filename-to-case/slice manifest ([dataset repository](https://github.com/xianming-gu/Havard-Medical-Image-Fusion-Datasets)). CT and MRI have matching basenames within each split, and there is no exact basename overlap between train and test. Two-digit filename prefixes do overlap between splits, which is a possible grouping signal but cannot be asserted as a patient identifier. Harvard's SPL description says the Brain Atlas is based on an MRI scan of a single individual and separately describes the head/neck atlas CT, but does not map these PNG names to source cases ([Harvard SPL](https://spl.harvard.edu/software-and-data-sets)). Case-level train/test leakage therefore cannot be resolved from the available files. No patient-level confidence intervals, p-values, or CHO fitting/evaluation split are reported.

## Limitations and gate

- No verified case IDs; all results exploratory, and repeated trials are clustered within 12 images.
- No expert anatomical segmentation. The nonzero foreground mask is only a rough proxy; signal ROI results are task-defined.
- The matched filter is a simple fixed observer, and FPR thresholds are not calibrated on held-out cases. No independent data support a CHO.
- Human or clinical lesion detection was not tested. Signals are synthetic Gaussians in selected 2D slices.
- Fusion controls are simple mathematical rules; no competing trained neural fusion architecture was run.
- Checkpoint hash, strict state load and local CPU deterministic repeat were verified, but checkpoint training provenance and CUDA determinism were not.

**Decision: NO-GO for TRACE-Fusion and architectural modifications at this stage.** The pilot indicates ASFE is averaging-like and that averaging itself has comparable detection performance. A confirmatory study should first use verified case-disjoint splits, prespecified observer fitting/threshold calibration, anatomical masks or expert ROIs, and a larger signal/task design. This G0.2 analysis does not establish actual lesion suppression or clinical safety.
