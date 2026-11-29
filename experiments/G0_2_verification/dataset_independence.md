# Dataset independence audit

The local HMIF CT-MRI tree contains 160 exact-basename train pairs and 24 exact-basename test pairs. Names are numeric PNG filenames. The first two characters occur in both splits (for example, `16`, `20`, `21`, `28`, `32`, `33`, `34`, `37`, `41`), which may indicate shared series/case groupings across splits. This prefix interpretation is unverified and must not be treated as a patient identifier.

The repository has no case manifest, Atlas-to-filename mapping, acquisition metadata, or subject-level split file. The original Harvard Atlas series/slice relationship cannot be reliably inferred from the numeric stems alone. Exact filename overlap between splits and image-content duplicate analysis also require raw split inventory/hash comparison; those are not patient-level leakage checks.

Conclusion: independent train/test cases are **not established**. Keep the study exploratory; do not calculate patient-level confidence intervals or significance. Before a confirmatory study, obtain the dataset's authoritative case/slice mapping and audit all train/test membership by verified case.
