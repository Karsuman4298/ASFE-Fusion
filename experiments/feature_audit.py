#!/usr/bin/env python3
"""Label-free multiscale feature audit for the ASFE-Fusion model.

This script records descriptive statistics for the two encoder streams,
CASF spatial features, AFF frequency features, and SFEF fused features.
It does not use diagnosis labels and does not identify clinical failures.

Run from the ASFE-Fusion repository root, for example:
    python experiments/feature_audit.py \
        --checkpoint ./modelsave/<task>/<checkpoint>.pth \
        --output-dir ./experiments/feature_audit_run1 \
        --max-samples 16 --batch-size 1 --device mps
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.transforms as transforms

# Ensure imports work when this file is launched as
# `python experiments/feature_audit.py` from the repository root.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataloader_HMIF import TrainData  # noqa: E402
from network import ASFEFusion  # noqa: E402


METRIC_COLUMNS = [
    "modality_cosine",
    "modality_symmetric_rel_l2",
    "modality_1_rms",
    "modality_2_rms",
    "frequency_modality_cosine",
    "frequency_modality_symmetric_rel_l2",
    "spatial_frequency_cosine",
    "spatial_frequency_symmetric_rel_l2",
    "spatial_rms",
    "frequency_rms",
    "spatial_to_frequency_rms_ratio",
    "fused_rms",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit ASFE-Fusion multiscale feature statistics without labels."
    )
    parser.add_argument(
        "--checkpoint", type=Path, required=True,
        help="Path to a trained ASFEFusion state_dict checkpoint.",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=REPO_ROOT / "experiments" / "feature_audit_output",
        help="Directory for CSV and JSON outputs.",
    )
    parser.add_argument(
        "--device", choices=("auto", "mps", "cuda", "cpu"), default="auto",
        help="Inference device. 'auto' prefers MPS, then CUDA, then CPU.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=1,
        help="Keep this at 1 initially to limit feature-map memory use.",
    )
    parser.add_argument(
        "--max-samples", type=int, default=16,
        help="Maximum number of paired samples to audit; use 0 for the full dataset.",
    )
    parser.add_argument(
        "--num-workers", type=int, default=0,
        help="DataLoader workers. 0 is the safest setting on macOS.",
    )
    parser.add_argument(
        "--normalization", choices=("none", "batch", "sample"), default="batch",
        help=(
            "Input scaling: none preserves TrainData output; batch applies one min-max "
            "range per modality across the current batch; sample applies min-max per image."
        ),
    )
    return parser.parse_args()


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    if requested == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS was requested, but this PyTorch installation reports MPS unavailable.")
    elif requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
    return torch.device(requested)


def load_state_dict(checkpoint_path: Path) -> dict[str, torch.Tensor]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    try:
        checkpoint: Any = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:  # Compatibility with older PyTorch versions.
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

    # Accept a raw state_dict or common training-checkpoint wrappers.
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            candidate = checkpoint.get(key)
            if isinstance(candidate, dict) and candidate:
                checkpoint = candidate
                break

    if not isinstance(checkpoint, dict) or not checkpoint:
        raise TypeError("The checkpoint does not contain a non-empty model state_dict.")

    # Handle checkpoints saved from nn.DataParallel.
    if all(isinstance(key, str) and key.startswith("module.") for key in checkpoint):
        checkpoint = {key[len("module."):]: value for key, value in checkpoint.items()}

    return checkpoint


def normalize_inputs(
    image: torch.Tensor, mode: str, eps: float = 1e-8
) -> torch.Tensor:
    """Apply optional min-max scaling independently to each modality tensor."""
    if mode == "none":
        return image

    if mode == "batch":
        lower = image.amin()
        upper = image.amax()
    elif mode == "sample":
        reduce_dims = tuple(range(1, image.ndim))
        lower = image.amin(dim=reduce_dims, keepdim=True)
        upper = image.amax(dim=reduce_dims, keepdim=True)
    else:  # Defensive guard; argparse already constrains the choices.
        raise ValueError(f"Unsupported normalization mode: {mode}")

    span = upper - lower
    return torch.where(span > eps, (image - lower) / span.clamp_min(eps), torch.zeros_like(image))


def _flatten_finite(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    flat = tensor.float().flatten(start_dim=1)
    finite_per_sample = torch.isfinite(flat).all(dim=1)
    # Keep the audit running while explicitly recording non-finite features.
    safe = torch.nan_to_num(flat, nan=0.0, posinf=0.0, neginf=0.0)
    return safe, finite_per_sample


def _rms(flat: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.mean(flat.square(), dim=1).clamp_min(0.0))


def _pair_metrics(
    first: torch.Tensor, second: torch.Tensor, eps: float = 1e-8
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cosine, symmetric relative L2, both feature RMS values, and finite mask."""
    first_flat, first_finite = _flatten_finite(first)
    second_flat, second_finite = _flatten_finite(second)
    if first_flat.shape != second_flat.shape:
        raise ValueError(
            f"Compared feature tensors must have matching shapes; got "
            f"{tuple(first.shape)} and {tuple(second.shape)}."
        )

    cosine = F.cosine_similarity(first_flat, second_flat, dim=1, eps=eps)
    first_norm = torch.linalg.vector_norm(first_flat, dim=1)
    second_norm = torch.linalg.vector_norm(second_flat, dim=1)
    difference_norm = torch.linalg.vector_norm(first_flat - second_flat, dim=1)
    symmetric_rel_l2 = difference_norm / (0.5 * (first_norm + second_norm) + eps)
    return cosine, symmetric_rel_l2, _rms(first_flat), _rms(second_flat), first_finite & second_finite


def _single_rms(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    flat, finite = _flatten_finite(tensor)
    return _rms(flat), finite


def _to_float_list(tensor: torch.Tensor) -> list[float]:
    return [float(value) for value in tensor.detach().cpu().tolist()]


def _to_bool_list(tensor: torch.Tensor) -> list[bool]:
    return [bool(value) for value in tensor.detach().cpu().tolist()]


def audit_scale(
    features: dict[str, Any], scale_index: int, sample_indices: list[int]
) -> list[dict[str, Any]]:
    """Compute scalar audit metrics for one scale; do not save feature maps."""
    required = (
        "modality_1", "modality_2", "spatial", "frequency",
        "frequency_modality_1", "frequency_modality_2", "fused_scales",
    )
    missing = [key for key in required if key not in features]
    if missing:
        raise KeyError(
            "return_features=True did not return the expected feature keys: "
            + ", ".join(missing)
        )

    tensors = {
        "modality_1": features["modality_1"][scale_index],
        "modality_2": features["modality_2"][scale_index],
        "spatial": features["spatial"][scale_index],
        "frequency": features["frequency"][scale_index],
        "frequency_modality_1": features["frequency_modality_1"][scale_index],
        "frequency_modality_2": features["frequency_modality_2"][scale_index],
        "fused": features["fused_scales"][scale_index],
    }

    modality_cos, modality_rel, m1_rms, m2_rms, modality_finite = _pair_metrics(
        tensors["modality_1"], tensors["modality_2"]
    )
    freq_mod_cos, freq_mod_rel, _, _, freq_mod_finite = _pair_metrics(
        tensors["frequency_modality_1"], tensors["frequency_modality_2"]
    )
    spatial_freq_cos, spatial_freq_rel, spatial_rms, frequency_rms, spatial_freq_finite = _pair_metrics(
        tensors["spatial"], tensors["frequency"]
    )
    fused_rms, fused_finite = _single_rms(tensors["fused"])

    finite = modality_finite & freq_mod_finite & spatial_freq_finite & fused_finite
    ratio = spatial_rms / (frequency_rms + 1e-8)

    batch_size, channels, height, width = tensors["spatial"].shape
    columns = {
        "modality_cosine": _to_float_list(modality_cos),
        "modality_symmetric_rel_l2": _to_float_list(modality_rel),
        "modality_1_rms": _to_float_list(m1_rms),
        "modality_2_rms": _to_float_list(m2_rms),
        "frequency_modality_cosine": _to_float_list(freq_mod_cos),
        "frequency_modality_symmetric_rel_l2": _to_float_list(freq_mod_rel),
        "spatial_frequency_cosine": _to_float_list(spatial_freq_cos),
        "spatial_frequency_symmetric_rel_l2": _to_float_list(spatial_freq_rel),
        "spatial_rms": _to_float_list(spatial_rms),
        "frequency_rms": _to_float_list(frequency_rms),
        "spatial_to_frequency_rms_ratio": _to_float_list(ratio),
        "fused_rms": _to_float_list(fused_rms),
        "all_features_finite": _to_bool_list(finite),
    }

    rows: list[dict[str, Any]] = []
    for batch_index in range(batch_size):
        row: dict[str, Any] = {
            "sample_index": sample_indices[batch_index],
            "scale": scale_index + 1,
            "channels": channels,
            "height": height,
            "width": width,
        }
        for name, values in columns.items():
            row[name] = values[batch_index]
        rows.append(row)
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_scale: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_scale[int(row["scale"])].append(row)

    summary: dict[str, Any] = {
        "number_of_samples": len({int(row["sample_index"]) for row in rows}),
        "number_of_scale_sample_rows": len(rows),
        "scales": {},
        "interpretation_note": (
            "These are label-free representation statistics. Modality or expert "
            "disagreement is not, by itself, evidence of clinical error or fusion-induced failure."
        ),
    }
    for scale, scale_rows in sorted(by_scale.items()):
        scale_summary: dict[str, Any] = {
            "feature_shape": [
                int(scale_rows[0]["channels"]),
                int(scale_rows[0]["height"]),
                int(scale_rows[0]["width"]),
            ],
            "metrics": {},
        }
        for metric in METRIC_COLUMNS:
            values = [float(row[metric]) for row in scale_rows if math.isfinite(float(row[metric]))]
            scale_summary["metrics"][metric] = {
                "mean": mean(values) if values else None,
                "std": pstdev(values) if len(values) > 1 else (0.0 if values else None),
                "n_valid": len(values),
            }
        scale_summary["non_finite_sample_count"] = sum(
            not bool(row["all_features_finite"]) for row in scale_rows
        )
        summary["scales"][f"scale_{scale}"] = scale_summary
    return summary


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1.")
    if args.max_samples < 0:
        raise ValueError("--max-samples must be >= 0 (0 means all samples).")

    device = choose_device(args.device)
    checkpoint = load_state_dict(args.checkpoint)

    model = ASFEFusion()
    incompatible = model.load_state_dict(checkpoint, strict=True)
    # With strict=True, this should be empty; retain a defensive check.
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Checkpoint mismatch: {incompatible}")
    model.to(device)
    model.eval()

    dataset = TrainData(transform=transforms.Compose([transforms.ToTensor()]))
    if len(dataset) == 0:
        raise RuntimeError("TrainData is empty; no samples are available for auditing.")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=False,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    samples_seen = 0

    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Dataset samples: {len(dataset)}")
    print(f"Audit limit: {'all' if args.max_samples == 0 else args.max_samples}")
    print(f"Batch size: {args.batch_size}; input normalization: {args.normalization}")

    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            if not isinstance(batch, (tuple, list)) or len(batch) < 2:
                raise TypeError(
                    "TrainData must return at least (image_modality_1, image_modality_2); "
                    f"got {type(batch).__name__}."
                )

            image_1, image_2 = batch[0], batch[1]
            if not isinstance(image_1, torch.Tensor) or not isinstance(image_2, torch.Tensor):
                raise TypeError("The first two TrainData outputs must be image tensors.")

            remaining = args.max_samples - samples_seen if args.max_samples else image_1.shape[0]
            if args.max_samples and remaining <= 0:
                break
            if args.max_samples and image_1.shape[0] > remaining:
                image_1 = image_1[:remaining]
                image_2 = image_2[:remaining]

            current_batch_size = int(image_1.shape[0])
            sample_indices = list(range(samples_seen, samples_seen + current_batch_size))

            image_1 = normalize_inputs(image_1.to(device=device, dtype=torch.float32), args.normalization)
            image_2 = normalize_inputs(image_2.to(device=device, dtype=torch.float32), args.normalization)

            feature_output = model(image_1, image_2, return_features=True)
            if not isinstance(feature_output, dict):
                raise RuntimeError(
                    "ASFEFusion did not return a feature dictionary. Confirm that the "
                    "updated network.py implements forward(..., return_features=True)."
                )

            for scale_index in range(4):
                rows.extend(audit_scale(feature_output, scale_index, sample_indices))

            samples_seen += current_batch_size
            print(f"Audited {samples_seen} sample(s)", flush=True)

            # Release the large multiscale feature dictionary before the next batch.
            del feature_output, image_1, image_2
            if device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
            elif device.type == "cuda":
                torch.cuda.empty_cache()

            if args.max_samples and samples_seen >= args.max_samples:
                break

    if not rows:
        raise RuntimeError("No feature rows were generated.")

    csv_path = args.output_dir / "feature_audit.csv"
    json_path = args.output_dir / "feature_audit_summary.json"
    fieldnames = [
        "sample_index", "scale", "channels", "height", "width",
        *METRIC_COLUMNS, "all_features_finite",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize(rows)
    summary["metadata"] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(args.checkpoint.resolve()),
        "device": str(device),
        "normalization": args.normalization,
        "batch_size": args.batch_size,
        "dataset_class": type(dataset).__name__,
        "dataset_length": len(dataset),
        "audited_samples": samples_seen,
    }
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\nFeature audit completed.")
    print(f"CSV:  {csv_path.resolve()}")
    print(f"JSON: {json_path.resolve()}")
    print("Reminder: feature disagreement is descriptive, not a diagnosis of fusion failure.")


if __name__ == "__main__":
    main()
