# TRACE exploratory pilot: reproducibility

All labels and model fits in this pilot are exploratory. Numeric image filenames are not verified patient identifiers; the split is image-disjoint only.

## Environment

Use the project environment that successfully imports this repository's ASFE dependencies (`torch`, `timm`, `einops`, `antialiased-cnns`, OpenCV and NumPy). On the CUDA server, first verify `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`. If the existing CUDA PyTorch build is incompatible with the server's driver, install a matching PyTorch build in a separate environment before running. Do not alter the frozen ASFE architecture.

## Commands

From the repository root, set the paths to the extracted G0 archive and the strict-compatible ASFE checkpoint:

```bash
G0=/path/to/preliminary_observability_output
ASFE=/path/to/2000_ASFEFusion.pth
DEVICE=cuda

python trace/build_oracle_targets.py --g0 "$G0" --out trace_outputs/oracle
python trace/cache_features.py --checkpoint "$ASFE" --g0 "$G0" --out trace_outputs/features --device "$DEVICE"
python trace/train_exploratory.py --features trace_outputs/features --targets trace_outputs/oracle --out trace_outputs/train --epochs 20 --device "$DEVICE"
python trace/train_sfra.py --features trace_outputs/features --targets trace_outputs/oracle --out trace_outputs/train_sfra --epochs 20 --device "$DEVICE"
python trace/evaluate_exploratory.py --features trace_outputs/features --targets trace_outputs/oracle --checkpoint trace_outputs/train_sfra/sfra_bce.pt --out trace_outputs/evaluation --device "$DEVICE"
python trace/make_figures.py
python -m unittest discover -s tests -v
```

Feature caching invokes frozen ASFE and is the most memory-intensive step. The risk-head trainers use 16×16 cached tensors and should need substantially less memory. Set `DEVICE=cpu` if CUDA is unavailable; this does not change model definitions.

## Inference

```bash
python trace/inference.py --ct /path/to/ct.png --mri /path/to/mri.png \
  --asfe-checkpoint "$ASFE" --risk-checkpoint trace_outputs/train_sfra/sfra_bce.pt \
  --out trace_outputs/inference_example --device cuda --threshold 0.5
```

Inputs may be 256×256 grayscale images or `.npy` arrays already in the model's normalized `[0,1]` scale. The threshold is an experimental display setting, not a calibrated review policy. Upsampled risk PNGs are visualizations; regional outputs are the saved 16×16 arrays.

## Interpretation

The current validation set has 9 valid regions and all are positive. AUPRC and discrimination against negative regions are therefore unavailable. Do not infer generalization, clinical validity, patient-level performance or formal real-data conformal guarantees from these runs. The SFRA checkpoints from this laptop run are CPU-fit smoke artifacts; rerun on the server when reproducing the exploratory fit.
