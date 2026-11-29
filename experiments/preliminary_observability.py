#!/usr/bin/env python3
"""Small, reproducible CT-MRI signal-transfer pilot for a frozen ASFE checkpoint.

Run from the repository root:
  python experiments/preliminary_observability.py --checkpoint /path/to/ASFE.pth

The script never trains or changes the model. It uses the existing test split,
draws 12 exact filename matches without replacement using a fixed seed, and records every
generated or excluded trial. CUDA is optional; CPU and Apple MPS are supported.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import random
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT_DEFAULT = ROOT / "experiments" / "preliminary_observability_output"
SEED = 2701
N_PAIRS = 12


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("status\nno_rows\n")
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def save_float(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr.astype(np.float32))


def save_png(path: Path, arr: np.ndarray) -> None:
    """Save a display rendering; quantitative arrays are separately stored as NPY."""
    a = np.asarray(arr, dtype=np.float32)
    lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
    if hi - lo < 1e-12:
        vis = np.zeros(a.shape, np.uint8)
    else:
        vis = np.clip((a - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), vis)


def save_input_png(path: Path, arr: np.ndarray) -> None:
    """Write normalized source pixels back to uint8 without display rescaling."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.rint(np.clip(arr, 0, 1) * 255).astype(np.uint8))


def load_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    if image.shape != (256, 256):
        raise ValueError(f"Expected 256x256 grayscale image, got {image.shape}: {path}")
    return image.astype(np.float32) / 255.0  # mirrors ToTensor; no per-image scaling


def gaussian(shape: tuple[int, int], x: int, y: int, sigma: float) -> np.ndarray:
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    r2 = (xx - x) ** 2 + (yy - y) ** 2
    result = np.exp(-r2 / (2 * sigma * sigma)).astype(np.float32)
    result[r2 > (3 * sigma) ** 2] = 0  # finite support makes no-change pixels exact
    return result


def regional_score(image: np.ndarray, roi: np.ndarray, annulus: np.ndarray) -> float:
    # Fixed known-location observer. It sees one image and one predeclared ROI;
    # no present/absent difference image is supplied to it.
    signal = float(image[roi].mean())
    background = image[annulus]
    return (signal - float(background.mean())) / (float(background.std()) + 1e-6)


def entropy(image: np.ndarray) -> float:
    hist, _ = np.histogram(np.clip(image, 0, 1), bins=256, range=(0, 1))
    p = hist.astype(float) / max(int(hist.sum()), 1)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def mutual_information(a: np.ndarray, b: np.ndarray) -> float:
    joint, _, _ = np.histogram2d(np.clip(a, 0, 1).ravel(), np.clip(b, 0, 1).ravel(),
                                 bins=64, range=((0, 1), (0, 1)))
    pxy = joint / max(joint.sum(), 1)
    px, py = pxy.sum(1, keepdims=True), pxy.sum(0, keepdims=True)
    nz = pxy > 0
    expected = px @ py
    return float((pxy[nz] * np.log2(pxy[nz] / expected[nz])).sum())


def quality_metrics(fused: np.ndarray, ct: np.ndarray, mri: np.ndarray) -> dict:
    gy, gx = np.gradient(fused)
    return {
        "fusion_entropy_bits": entropy(fused),
        "fusion_std": float(fused.std()),
        "fusion_mean_gradient": float(np.hypot(gx, gy).mean()),
        "mutual_information_ct_bits": mutual_information(fused, ct),
        "mutual_information_mri_bits": mutual_information(fused, mri),
    }


def load_model(checkpoint: Path, device: torch.device):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from network import ASFEFusion
    try:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(checkpoint, map_location="cpu")
    if isinstance(state, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if isinstance(state.get(key), dict):
                state = state[key]
                break
    if not isinstance(state, dict):
        raise TypeError("Checkpoint must contain an ASFE state_dict")
    if state and all(str(k).startswith("module.") for k in state):
        state = {str(k)[7:]: v for k, v in state.items()}
    model = ASFEFusion().to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def infer(model, device: torch.device, ct: np.ndarray, mri: np.ndarray) -> np.ndarray:
    a = torch.from_numpy(ct[None, None].astype(np.float32)).to(device)
    b = torch.from_numpy(mri[None, None].astype(np.float32)).to(device)
    with torch.inference_mode():
        y = model(a, b)
    return y.detach().float().cpu().numpy().squeeze()


def auc_rank(positive: list[float], negative: list[float]) -> float | None:
    if not positive or not negative:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in positive for n in negative)
    return float(wins / (len(positive) * len(negative)))


def run_experiment(args, out: Path, selected: list[str], device: torch.device) -> tuple[list[dict], list[dict]]:
    model = load_model(args.checkpoint.resolve(), device)
    rng = random.Random(SEED)
    rows, observer_rows, excluded_trials = [], [], []
    original_scores = {name: {"CT": [], "MRI": [], "average": [], "identity_CT": [], "identity_MRI": []}
                       for name in selected}
    present_scores = {k: [] for k in ("CT", "MRI", "average", "identity_CT", "identity_MRI")}
    absent_scores = {k: [] for k in present_scores}

    for case_i, name in enumerate(selected):
        ct_path, mri_path = args.dataset / "test" / "CT" / name, args.dataset / "test" / "MRI" / name
        ct, mri = load_gray(ct_path), load_gray(mri_path)
        fused = infer(model, device, ct, mri)
        cid = Path(name).stem
        for folder, arr in (("original/CT", ct), ("original/MRI", mri), ("original/fused_raw", fused),
                            ("controls/identity_CT", ct), ("controls/identity_MRI", mri),
                            ("controls/pixel_average", (ct + mri) / 2)):
            save_float(out / folder / f"{cid}.npy", arr)
            (save_input_png if folder in ("original/CT", "original/MRI", "controls/identity_CT", "controls/identity_MRI") else save_png)(out / folder / f"{cid}.png", arr)
        qm = quality_metrics(fused, ct, mri)
        # A seeded, predeclared location per case; all intervention conditions share it.
        x, y = rng.randint(64, 191), rng.randint(64, 191)
        base_metrics = dict(qm)
        for label, image in (("CT", ct), ("MRI", mri), ("average", (ct + mri) / 2),
                             ("identity_CT", ct), ("identity_MRI", mri)):
            roi0 = gaussian(image.shape, x, y, 7) >= math.exp(-0.5)
            ann0 = (gaussian(image.shape, x, y, 7) < math.exp(-2)) & (gaussian(image.shape, x, y, 7) >= math.exp(-4.5))
            original_scores[name][label].append(regional_score(image, roi0, ann0))

        for modality, sigma, amp, sign in ((m, s, a, z) for m in ("CT", "MRI")
                                           for s in (3.0, 7.0) for a in (0.05, 0.10) for z in (-1, 1)):
            source = ct if modality == "CT" else mri
            untouched = mri if modality == "CT" else ct
            g = gaussian(source.shape, x, y, sigma)
            # Gaussian is tapered at image edges; no input clipping or renormalizing.
            changed = source + sign * amp * g
            trial = f"{cid}_{modality}_{'bright' if sign > 0 else 'dark'}_s{int(sigma)}_a{int(amp*100):02d}"
            if changed.min() < -1e-7 or changed.max() > 1 + 1e-7:
                excluded_trials.append({"pair": name, "trial": trial, "status": "excluded_clipping_risk",
                                       "min_after": float(changed.min()), "max_after": float(changed.max())})
                rows.append({"pair": name, "trial": trial, "status": "excluded_clipping_risk"})
                continue
            delta = changed - source
            roi = g >= math.exp(-0.5)
            annulus = (g < math.exp(-2)) & (g >= math.exp(-4.5))
            ct_mod = changed if modality == "CT" else ct
            mri_mod = changed if modality == "MRI" else mri
            fused_mod = infer(model, device, ct_mod, mri_mod)
            avg0, avg1 = (ct + mri) / 2, (ct_mod + mri_mod) / 2
            ident0, ident1 = source, changed
            # Difference maps are outcomes only; observer receives single images.
            fused_delta = fused_mod - fused
            input_delta = changed - source
            support = g >= 0.01
            leakage_den = float(np.abs(fused_delta).sum()) + 1e-12
            scores = {
                "fusion": sign * regional_score(fused_mod, roi, annulus),
                "average": sign * regional_score(avg1, roi, annulus),
                "identity_source": sign * regional_score(ident1, roi, annulus),
            }
            absent = {
                "fusion": sign * regional_score(fused, roi, annulus),
                "average": sign * regional_score(avg0, roi, annulus),
                "identity_source": sign * regional_score(ident0, roi, annulus),
            }
            for k, v in scores.items():
                obs_key = "identity_CT" if k == "identity_source" and modality == "CT" else "identity_MRI" if k == "identity_source" else k
                present_scores[obs_key].append(v)
                absent_scores[obs_key].append(absent[k])
                observer_rows.append({"pair": name, "trial": trial, "modality": modality, "observer": obs_key,
                                      "condition": "present", "score": v, "polarity_corrected": True, "input_image": trial})
                observer_rows.append({"pair": name, "trial": trial, "modality": modality, "observer": obs_key,
                                      "condition": "absent", "score": absent[k], "polarity_corrected": True, "input_image": f"original/{cid}"})
            transfer_roi = float(fused_delta[roi].mean() / (delta[roi].mean() + 1e-12))
            leakage = float(np.abs(fused_delta[~support]).sum() / leakage_den)
            transfer = {
                "source_delta_mean_roi": float(delta[roi].mean()),
                "fused_delta_mean_roi": float(fused_delta[roi].mean()),
                "signal_transfer_ratio": transfer_roi,
                "spatial_leakage_abs_fraction_outside_1pct_support": leakage,
                "fusion_present_cnr": scores["fusion"],
                "fusion_absent_cnr": absent["fusion"],
                "source_present_cnr": scores["identity_source"],
                "source_absent_cnr": absent["identity_source"],
                "average_present_cnr": scores["average"],
                "average_absent_cnr": absent["average"],
                "preprocessing_delta_min": float(delta.min()), "preprocessing_delta_max": float(delta.max()),
                "modified_input_min": float(changed.min()), "modified_input_max": float(changed.max()),
                "input_clipped": False,
            }
            run_id = out / "trials" / trial
            for folder, arr in (("source_original", source), ("source_modified", changed),
                                ("source_difference", delta), ("mask", g),
                                ("fused_original", fused), ("fused_modified", fused_mod),
                                ("fused_difference", fused_delta),
                                ("average_original", avg0), ("average_modified", avg1),
                                ("identity_original", ident0), ("identity_modified", ident1)):
                save_float(run_id / f"{folder}.npy", arr)
                (save_input_png if folder in ("source_original", "source_modified", "identity_original", "identity_modified") else save_png)(run_id / f"{folder}.png", arr)
            rows.append({"pair": name, "trial": trial, "status": "included", "seed": SEED,
                         "center_x": x, "center_y": y, "modality": modality,
                         "sign": "bright" if sign > 0 else "dark", "sigma_px": sigma,
                         "peak_amplitude_0to1": amp, "mask_rule": "Gaussian exp(-r^2/(2 sigma^2)); ROI >= exp(-0.5)",
                         **transfer, **base_metrics})

    for observer in present_scores:
        value = auc_rank(present_scores[observer], absent_scores[observer])
        rows.append({"pair": "ALL_SELECTED", "trial": f"observer_auc_{observer}", "status": "observer_summary",
                     "observer": observer, "observer_auc_present_vs_absent": value,
                     "observer_n_present": len(present_scores[observer]), "observer_n_absent": len(absent_scores[observer]),
                     "exploratory_only": True})
    write_csv(out / "experiment.csv", rows)
    write_csv(out / "observer_scores.csv", observer_rows)
    write_csv(out / "excluded_trials.csv", excluded_trials)
    return rows, observer_rows


def device_for(requested: str) -> torch.device:
    if requested != "auto":
        device = torch.device(requested)
        if device.type == "cuda":
            torch.cuda.init()
        return device
    if torch.cuda.is_available():
        try:
            # is_available() may be true even when lazy CUDA initialization fails.
            torch.cuda.init()
            return torch.device("cuda")
        except Exception as exc:
            warnings.warn(f"CUDA initialization failed ({exc}); falling back to CPU.", RuntimeWarning)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, help="Existing frozen ASFE state_dict")
    ap.add_argument("--dataset", type=Path, default=ROOT / "HMIFDatasets" / "CT-MRI")
    ap.add_argument("--output", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = ap.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    device = device_for(args.device)

    split_rows, selected, pair_rows = [], [], []
    for split in ("train", "test"):
        ct_dir, mr_dir = args.dataset / split / "CT", args.dataset / split / "MRI"
        ct_names = sorted(p.name for p in ct_dir.glob("*.png"))
        mr_names = sorted(p.name for p in mr_dir.glob("*.png"))
        exact = sorted(set(ct_names) & set(mr_names))
        split_rows.append({"split": split, "ct_count": len(ct_names), "mri_count": len(mr_names),
                           "exact_filename_pairs": len(exact), "ct_only": ";".join(sorted(set(ct_names)-set(mr_names))),
                           "mri_only": ";".join(sorted(set(mr_names)-set(ct_names))),
                           "pair_rule": "exact basename match; stock loader instead sorts and indexes"})
        for name in exact:
            c, m = ct_dir / name, mr_dir / name
            ca, ma = load_gray(c), load_gray(m)
            if ca.shape != ma.shape:
                pair_rows.append({"split": split, "pair": name, "status": "excluded_shape_mismatch",
                                  "ct_shape": str(ca.shape), "mri_shape": str(ma.shape)})
                continue
            pair_rows.append({"split": split, "pair": name, "status": "paired",
                              "ct_sha256": digest(c), "mri_sha256": digest(m),
                              "ct_shape": str(ca.shape), "mri_shape": str(ma.shape),
                              "ct_input_min": float(ca.min()), "ct_input_max": float(ca.max()),
                              "mri_input_min": float(ma.min()), "mri_input_max": float(ma.max()),
                              "normalization": "uint8/255 via ToTensor; intervention applied after conversion; no post-intervention normalization"})
        if split == "test":
            # Reproducible random sample across the complete exact-pair list.
            selected = random.Random(SEED).sample(exact, min(N_PAIRS, len(exact)))

    write_csv(out / "split_audit.csv", split_rows)
    write_csv(out / "pair_audit.csv", pair_rows)
    selected_set = set(selected)
    exclusions = [{"split": "test", "pair": name, "status": "not_selected",
                   "reason": "not drawn by seeded sample without replacement"}
                  for name in sorted((args.dataset / "test" / "CT").glob("*.png"))
                  if name.name not in selected_set]
    write_csv(out / "selection.csv", [{"selection_seed": SEED, "selection_rule": "12 pairs sampled without replacement from lexically sorted exact-basename test pairs using Python random.Random(seed); no outcome-based choice",
                                      "index": i, "pair": name} for i, name in enumerate(selected)])
    write_csv(out / "excluded_samples.csv", exclusions)

    checkpoint = args.checkpoint.resolve() if args.checkpoint else None
    cp_exists = bool(checkpoint and checkpoint.is_file())
    audit = {
        "project": "ASFE-Fusion CT-MRI preliminary signal observability pilot",
        "seed": SEED, "selection_n": len(selected), "selection_rule": "random.Random(seed).sample over lexically sorted exact filename matches in existing test split",
        "dataset_root": str(args.dataset.resolve()), "independent_case_ids": "not established from repository metadata; classify all findings as exploratory",
        "checkpoint_path": str(checkpoint) if checkpoint else None,
        "checkpoint_present": cp_exists,
        "checkpoint_sha256": digest(checkpoint) if cp_exists else None,
        "device_requested": args.device, "device_selected": str(device),
        "host": platform.platform(), "python": sys.version,
        "preprocessing": "grayscale OpenCV read, 256x256 uint8, divide by 255 (PyTorch ToTensor equivalent); no resize or intensity normalization",
        "stock_test_behavior": "fused output independently min-max scaled per image to 0..255 for PNG display",
        "status": "ready_to_run" if cp_exists else "blocked_no_checkpoint",
        "blocker": None if cp_exists else "No trained checkpoint is present in this repository; pass the existing checkpoint path with --checkpoint.",
        "note": "This script does not train or alter ASFE. Synthetic findings cannot establish clinical lesion suppression or safety."
    }
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")

    if not cp_exists:
        (out / "REPORT.md").write_text(
            "# Preliminary observability pilot: audit and execution status\n\n"
            "## Findings from repository inspection\n\n"
            f"- Existing split audit and exact-name pairing are recorded in `split_audit.csv` and `pair_audit.csv`; selected test pairs are listed in `selection.csv` (n={len(selected)}), sampled without replacement using seed {SEED}.\n"
            "- The stock loader sorts each modality directory separately and pairs by index. This pilot uses exact basename matches and records unmatched names.\n"
            "- Inputs are 256×256 grayscale PNGs. The stock test transform is `ToTensor`, hence uint8/255 without per-image min–max normalization. The stock test script min–max rescales each fused image for display, so those PNG values are unsuitable for quantitative transfer measurements.\n"
            "- No checkpoint file is present under `modelsave` or elsewhere in the repository. Only `modelsave/CT-MRI/loss.png` is present.\n"
            "- Filename-derived independent case identifiers are not documented. Results must be exploratory unless independent cases can be established.\n\n"
            "## Blocker\n\n"
            "ASFE outputs, intervention metrics, known-location observer results, and source-versus-fusion comparisons cannot be generated without the existing trained checkpoint. No model results are imputed. Supply it using `--checkpoint`; the script will then run the frozen model on the selected pairs.\n"
        )
        print(f"Audit saved to {out}; model experiment blocked because checkpoint is missing.")
        return 2
    try:
        rows, observer_rows = run_experiment(args, out, selected, device)
    except Exception as exc:
        audit["status"] = "checkpoint_or_inference_error"
        audit["inference_error"] = f"{type(exc).__name__}: {exc}"
        (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        (out / "REPORT.md").write_text(
            "# Preliminary observability pilot\n\n"
            "Checkpoint was supplied, but strict checkpoint loading or inference failed. No successful model results are reported. "
            f"Recorded error: `{type(exc).__name__}: {exc}`. Checkpoint inventory and dataset selection artifacts remain available.\n"
        )
        raise

    included = [r for r in rows if r.get("status") == "included"]
    auc_rows = [r for r in rows if r.get("status") == "observer_summary"]
    transfers = np.array([r["signal_transfer_ratio"] for r in included], dtype=float)
    dist = [{"metric": "signal_transfer_ratio", "n": len(transfers),
             "mean": float(transfers.mean()) if len(transfers) else None,
             "median": float(np.median(transfers)) if len(transfers) else None,
             "q05": float(np.quantile(transfers, .05)) if len(transfers) else None,
             "q25": float(np.quantile(transfers, .25)) if len(transfers) else None,
             "q75": float(np.quantile(transfers, .75)) if len(transfers) else None,
             "q95": float(np.quantile(transfers, .95)) if len(transfers) else None}]
    write_csv(out / "signal_transfer_distribution.csv", dist)
    # Predeclared representative rule: lowest transfer and highest transfer;
    # both are selected mechanically and both are retained.
    representatives = []
    if included:
        for label, row in (("lowest_transfer", min(included, key=lambda r: r["signal_transfer_ratio"])),
                           ("highest_transfer", max(included, key=lambda r: r["signal_transfer_ratio"]))):
            representatives.append({"rule": label, "pair": row["pair"], "trial": row["trial"],
                                    "signal_transfer_ratio": row["signal_transfer_ratio"]})
    write_csv(out / "representative_examples.csv", representatives)
    audit.update({"status": "completed", "device_used": str(device), "included_trials": len(included),
                  "excluded_trials": sum(r.get("status", "").startswith("excluded") for r in rows),
                  "observer": "fixed known-location ROI versus annular background z-score on each individual image; no counterfactual maps are provided",
                  "observer_case_split": "not possible because independent case identifiers are unavailable; all findings exploratory"})
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    auc_text = "\n".join(f"- {r['observer']}: AUC={r['observer_auc_present_vs_absent']}, n_present={r['observer_n_present']}, n_absent={r['observer_n_absent']}" for r in auc_rows)
    transfer_text = (f"median {np.median(transfers):.4g}, IQR [{np.quantile(transfers,.25):.4g}, {np.quantile(transfers,.75):.4g}], "
                     f"5th–95th percentile [{np.quantile(transfers,.05):.4g}, {np.quantile(transfers,.95):.4g}], n={len(transfers)}") if len(transfers) else "no included signal trials"
    (out / "REPORT.md").write_text(
        "# Preliminary observability pilot: findings\n\n"
        "## Scope and audit\n\n"
        f"Frozen checkpoint SHA-256: `{audit['checkpoint_sha256']}`. Inference device: `{device}`. Selected {len(selected)} exact-basename test pairs by seeded sampling. "
        "No independent case identifiers are established, so all results are exploratory.\n\n"
        "Inputs use grayscale PNG values divided by 255, matching `ToTensor`; interventions are additive and are excluded if they would clip. "
        "No post-intervention normalization is applied. ASFE architecture and weights are unchanged.\n\n"
        "## Results\n\n"
        f"Included signal trials: {len(included)}. Signal-transfer ratio distribution: {transfer_text}. See `signal_transfer_distribution.csv` and `experiment.csv` for all observations, including exclusions.\n\n"
        f"Observer AUCs compare polarity-corrected present and absent individual images using a fixed known-location ROI score. The observer does not receive paired difference maps. "
        f"These values are exploratory and not case-independent estimates.\n\n{auc_text}\n\n"
        "Attenuation is described by signal-transfer ratios. It is not equivalent to loss of detectability: observer comparisons are reported separately. "
        "The synthetic signals do not establish lesion suppression, clinical risk, or safety. The purpose is only to judge whether a larger confirmatory study is warranted.\n\n"
        "Representative trials are selected mechanically as the lowest and highest transfer examples; both are retained. Conventional metrics are recorded per trial alongside signal measures.\n"
    )
    print(f"Completed exploratory pilot in {out} on {device}: {len(included)} included intervention trials.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
