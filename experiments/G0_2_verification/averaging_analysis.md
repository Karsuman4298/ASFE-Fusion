# Averaging-behaviour analysis from supplied G0 aggregates

These calculations use only the aggregate values supplied by the user; they are not recomputed from individual images.

| Quantity | Supplied result | Comparison |
|---|---:|---:|
| Mean source-normalized transfer | 0.499415 | 0.000585 below the 0.5 response expected when one input is perturbed and pixel averaging is used |
| CT source AUC | 0.826660 | — |
| CT ASFE AUC | 0.691406 | 0.135254 below CT source |
| CT pixel-average AUC | 0.691406 | exactly the reported ASFE AUC at supplied precision |
| MRI source AUC | 0.720408 | — |
| MRI ASFE AUC | 0.682041 | 0.038367 below MRI source |
| MRI pixel-average AUC | 0.683673 | ASFE is 0.001632 lower at supplied precision |
| Raw ASFE vs arithmetic average | all 12 Pearson r > 0.9995 | Strong similarity in these images; does not establish equality or cause |

The transfer estimate is remarkably close to the expected half-amplitude response of arithmetic averaging. The reported AUC pattern is also consistent with the pixel-average control, especially for CT. These observations support an averaging-like description of this pilot output. They do not show that ASFE is uniquely suppressing evidence: the simple average has the same reported CT AUC, and nearly the same MRI AUC. An observer AUC decline relative to a source image can be an expected consequence of combining an altered modality with an unaltered modality by averaging.

The aggregates are insufficient to compute pixel-level residuals, anatomical-region correlations, MAE/RMSE/SSIM, alternative fusion baselines, response-vs-average regression, uncertainty intervals, or stratified results. Pearson correlation above 0.9995 can coexist with meaningful absolute residuals, especially when shared anatomy/background dominates variance. Residual scale and ROI-level agreement are required.

## Response-map comparison from the supplied ZIP

I loaded every included trial's `source_difference.npy`, `fused_difference.npy`, `mask.npy`, and computed expected arithmetic-average response as `0.5 * source_difference`. The response projection is `(actual · expected) / (expected · expected)`. Response-map Pearson correlation and relative L2 error were computed directly, across the full image and the intervention ROI (`mask >= exp(-0.5)`). This does not pass counterfactual maps to the observer; it is an outcome-map analysis.

Across 134 interventions, full-image projection coefficient mean was 1.00009 (median 0.99778), median response-map correlation was 0.99853, and median relative L2 error was 0.05906. Within the signal ROI, projection coefficient mean was 0.99886 (median 0.99557), median correlation was 0.96845, and median relative L2 error was 0.04347. Thus the response magnitude and shape are close to the arithmetic-average prediction in this pilot. ROI correlation is lower than global correlation, showing why full-image correlation alone can overstate local agreement.

All trial-level response comparisons are in `response_vs_average.csv`. These 134 repeated interventions are not independent cases and no patient-level inference is made.

Provisional interpretation: **averaging-like behavior is supported descriptively; modality evidence attenuation relative to source identity is also suggested; a fusion-specific detectability deficit beyond arithmetic averaging is not shown.** No patient-level inference is justified.
