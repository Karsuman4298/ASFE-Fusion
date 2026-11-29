# TRACE-Fusion exploratory engineering milestone

## Implemented and executed

- Frozen ASFE checkpoint loads strictly; original ASFE architecture/weights remain unchanged.
- Actual feature shapes verified: encoder/CASF/AFF/SFEF scale channels `(112,160,208,256)` at spatial sizes `(256,128,64,32)`; SFEF feature scales have `2*C` channels.
- Added 16×16 regional oracle targets. Under fixed 5% empirical absent-score thresholds, a trial is eligible only if source identity detects it; a failure is source detected and ASFE missed. Only intervention-covered cells with eligible events are valid; other cells are masked, not zero-labelled.
- Generated 24 pair×modality target files: 27 eligible intervention trials, 22 oracle failures, and 32 valid grid cells. The thresholds were estimated on the same 12-pair pilot and are exploratory.
- Cached actual ASFE features for all 12 pairs, pooled to the 16×16 grid.
- Implemented an SFRA-style compact spatial-frequency aggregator, modality-specific heads, BCE/dual losses, CRC finite-grid calibration, fixed observer target builder, exploratory feature ablation trainer, inference utility, and a separate downstream classification interface (untrained).
- Aggregator smoke test: 205,186 trainable parameters; CT/MRI outputs each `(1,1,16,16)` and finite; nonzero gradient norm 4011.6 through the risk head.
- Four unit tests passed for masked loss/gradients, empty masks, nested review monotonicity, CRC selection, and full-review fallback.
- Trained six 20-epoch pilot configurations on eight image IDs and evaluated on four image IDs. This is image-disjoint only, not patient-disjoint. Validation had 9 valid regions, all positive, so AUPRC is undefined. Recall at threshold .5 ranged .778–1.0 and is not evidence of discrimination. Dual-loss recall was .889 vs full BCE 1.0 on this tiny single-class validation set; no benefit is demonstrated.

## Current blockers and interpretation

The oracle yields very few valid cells and a high failure rate under its exploratory thresholds. The four-image validation set contains no negative target cells. Therefore the pilot cannot establish whether learned risk maps rank failures better than random, gradient, contrast, or source-discrepancy baselines; AUPRC/risk-review curves would be misleading here. The engineering prototype runs and checkpoints are exploratory only.

The standalone inference utility is implemented but still needs a run with a trained full-feature checkpoint and arbitrary input paths. The downstream classification interface has no disease labels and was not trained. No CRC calibration from medical data is claimed. Case IDs remain unverified; no patient-level results or guarantees.

## Next engineering actions

1. Expand spatially distributed signal locations and eligible negative outcomes while preserving the same frozen observer definition.
2. Add comparable baseline risk rankings and review-area curves, explicitly marking the current single-class validation as unevaluable.
3. Verify arbitrary-pair inference and ASFE output identity after risk integration.
4. Revisit model fitting only after targets include both failure and non-failure regions across enough images; patient-level inference remains blocked until case provenance is recovered.
