# Current limitations

- Case and slice identifiers are not verified; 184 image pairs must not be treated as 184 patients.
- Training-case membership for the checkpoint is unknown.
- Only 12 image pairs and 134 non-clipped synthetic interventions support G0/G0.2; repeated interventions are not independent.
- The matched-filter thresholds/AUCs are exploratory and were not calibrated on held-out cases.
- The foreground proxy is nonzero intensity, not anatomical segmentation; no clinical ROI or expert reader labels exist.
- Baselines are deterministic mathematical fusion rules; no independent neural baseline was evaluated.
- Signals are synthetic 2D Gaussian patterns and do not represent validated pathology.
- Checkpoint origin is not established by the filename or hash; hash only confirms identity with the G0 run.
- No formal conformal risk control or trained TRACE model exists; the scientific gate currently blocks these stages.
