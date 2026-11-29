# TRACE-Fusion research plan (staged, falsifiable)

## Current decision

Do not train a regional risk predictor, perform CRC calibration, or claim patient-level performance yet. G0.2 finds that ASFE's response to injected signals closely follows the arithmetic-average response; ASFE and mean-fusion matched-filter AUCs are similar. This does not establish an ASFE-specific defect. The data lack verified case/slice mappings, so independent case calibration/test partitions cannot be demonstrated. This is a feasibility gate, not a rejection of the scientific question.

## Stages

1. **A — Audit (done locally to available evidence):** source/checkpoint inspection, 184-pair inventory, G0/G0.2 artifact provenance, and case manifest with unresolved case/slice IDs explicitly blank.
2. **B/C — Evidence generator and oracle (exploratory evidence available):** controlled interventions and fixed observers ran on 12 selected pairs; response/metric/observer outputs are retained. Improve observer calibration and define a prespecified signal-family protocol before confirmatory use.
3. **Case identity recovery (blocking):** recover authoritative AANLIB image/series mapping and checkpoint training membership. Do not infer case IDs from numeric stems.
4. **Confirmatory design gate:** only after cases are verified, create group-disjoint train/development/calibration/locked-test partitions and repeat EIG/EVO. Establish enough source-detectable/fusion-missed events on independent cases to support risk prediction.
5. **Predictor feasibility:** if Stage 4 passes, test simple image-derived risk-ranking baselines first; cache frozen ASFE features; compare identical case-level splits and review budgets.
6. **CRC:** only after predictor freezing and independent calibration cases are available. Verify bounded, monotone case loss and report marginal-risk assumptions and full-review fallback. No guarantee is claimed under the present split uncertainty.

## Prespecified stop rule

Do not advance to learned risk prediction or CRC unless (a) verified case-disjoint evaluation exists, (b) an independent pilot confirms source-detectable/fusion-missed events beyond the arithmetic-average baseline or motivates a general fusion concern, and (c) the number of failure-positive cases supports fitting and evaluation without case reuse. Reassess after dataset provenance recovery; no outcome threshold is chosen from a locked test set.
