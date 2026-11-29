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

Provisional interpretation: **averaging-like behavior is supported descriptively; modality evidence attenuation relative to source identity is also suggested; a fusion-specific detectability deficit beyond arithmetic averaging is not shown.** No patient-level inference is justified.
