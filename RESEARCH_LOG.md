# Research log

## 2026-11-29 — G0.2 supplied-artifact verification

- Received complete G0 output archive and checkpoint.
- Verified checkpoint SHA-256 against G0 audit; strict state loading matched all entries.
- Verified modules execute and repeated CPU eval inference is bitwise identical for one pair.
- Recomputed pixelwise metrics and fixed matched-filter observer comparisons on seven ASFE/control methods.
- Found averaging-like response; ASFE observer results close to average fusion. No verified case IDs; exploratory only.

## 2026-11-29 — TRACE feasibility audit

- Created image-pair manifest for 160 train and 24 test pairs. Exact filename overlap is zero; two-character prefixes overlap, but prefixes are not identifiers.
- No official source mapping from filenames to AANLIB case/slice IDs was found in available repository documentation.
- Decision: no-go for risk-predictor training or CRC until independent case provenance is established. Proceed only with provenance recovery and protocol design.
