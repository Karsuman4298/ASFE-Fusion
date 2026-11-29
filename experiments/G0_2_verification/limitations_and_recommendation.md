# Limitations and provisional GO/NO-GO

## Findings available now

The user-supplied G0 aggregates show mean transfer 0.499415, close to the 0.5 perturbation response expected from arithmetic averaging. CT ASFE and pixel-average AUCs are identical at the supplied precision; MRI values differ by 0.001632. ASFE AUC is lower than source AUC for both modalities. This is compatible with ordinary averaging reducing a single-modality signal relative to source identity and does not establish a uniquely harmful ASFE effect.

## Missing evidence

The server-generated G0 run directory and checkpoint are not synchronized into this checkout. Therefore checkpoint provenance/strict-load details, module hooks, repeat determinism, alternative fusion comparisons, anatomy-masked metrics, per-output conventional metrics, response maps, observer fitting/evaluation separation, clipping-stratified analysis, and confidence intervals remain unverified. The existing G0 code appears to repeat baseline conventional metrics on every intervention row; those repeated fields are baseline pair metrics, not metrics recomputed on modified fused outputs. This is a reporting/implementation limitation, not evidence that all modified images have identical quality.

The ROI observer used in G0 is a simple fixed score. No case-independent fitting data are documented for a CHO, so CHO results must not be produced by fitting/evaluating on the same cases. Matched-filter evaluation is also pending the actual individual present/absent images and task metadata.

## Provisional gate

**NO-GO for proceeding to TRACE-Fusion or architectural work.** This is a data-readiness decision, not a conclusion that suppression is proven. The present aggregates favor an averaging-like explanation over a demonstrated ASFE-specific suppression effect. First retrieve and hash the full G0 output directory and exact checkpoint, then complete per-image residual/ROI comparisons, fair source/control observers, and verified case-independence analysis. If no independent cases can be identified, report the work as exploratory and plan a properly case-disjoint confirmatory study.

No claim of real lesion suppression, clinical risk, or safety follows from these synthetic interventions.
