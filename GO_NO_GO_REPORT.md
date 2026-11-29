# Initial TRACE-Fusion feasibility gate

**Decision: NO-GO for predictor training and conformal calibration now; GO for provenance recovery and a prespecified confirmatory G0.3 study.**

Evidence available: the G0.2 report, per-intervention source/fusion arrays, strict checkpoint load/hash verification, and one exact CPU deterministic repeat. Mean source-normalized transfer is 0.499415 and response-map projection is near 1 relative to the expected half-amplitude average response. Matched-filter AUCs (pooled exploratory events) are CT source .766, ASFE .646, pixel mean .641; MRI source .670, ASFE .643, pixel mean .643. This pattern is compatible with attenuation from mixing one perturbed and one unperturbed image, and does not show a meaningful ASFE-specific loss over averaging.

Blocking evidence gap: no authoritative numeric filename-to-case/slice mapping or checkpoint training manifest is available. There are 160 train and 24 test exact pairs, no exact basename overlap, but candidate two-digit prefixes occur across both splits. Those prefixes are not verified patient IDs. The 12 G0 pairs cannot establish independent case replication or calibrate a patient-level risk guarantee.

The next warranted work is to recover source case/series metadata and checkpoint provenance. If not recoverable, use a new independent cohort with explicit subject IDs. Then pre-register a case-disjoint confirmatory intervention/observer protocol. The present 12-pair exploratory data are not enough to train, tune and evaluate a regional risk predictor or CRC without case reuse. No synthetic result supports clinical safety or pathology claims.
