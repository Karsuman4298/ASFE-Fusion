# Preliminary observability pilot: audit and execution status

## Findings from repository inspection

- Existing split audit and exact-name pairing are recorded in `split_audit.csv` and `pair_audit.csv`; selected test pairs are listed in `selection.csv` (n=12), sampled without replacement using seed 2701.
- The stock loader sorts each modality directory separately and pairs by index. This pilot uses exact basename matches and records unmatched names.
- Inputs are 256×256 grayscale PNGs. The stock test transform is `ToTensor`, hence uint8/255 without per-image min–max normalization. The stock test script min–max rescales each fused image for display, so those PNG values are unsuitable for quantitative transfer measurements.
- No checkpoint file is present under `modelsave` or elsewhere in the repository. Only `modelsave/CT-MRI/loss.png` is present.
- Filename-derived independent case identifiers are not documented. Results must be exploratory unless independent cases can be established.

## Blocker

ASFE outputs, intervention metrics, known-location observer results, and source-versus-fusion comparisons cannot be generated without the existing trained checkpoint. No model results are imputed. Supply it using `--checkpoint`; the script will then run the frozen model on the selected pairs.
