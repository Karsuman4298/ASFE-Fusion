# Checkpoint and implementation verification

## What source inspection establishes

- `network.py` constructs `ASFEFusion` with an encoder, four `FusionModule` scales, and decoder blocks `conv_up4` through `conv_up1` plus `outlayer`.
- Each `FusionModule` calls both `AdaFreFusion` branches (AFF), `CroAttSpaFusion` (CASF), and `SpaFreExpFusion` (SFEF) in its ordinary forward path. The decoder is then executed to form the image.
- The G0 runner loads a raw state dictionary or common wrappers, strips a uniform `module.` prefix, and calls `load_state_dict(..., strict=True)`. A successful completed G0 run therefore indicates keys and tensor shapes were accepted for that run, but does not by itself prove provenance or completeness against the intended training checkpoint.
- Inference uses `model.eval()` and `torch.inference_mode()`.
- Training source records seed 3407, cudnn deterministic true and benchmark false, AdamW, default learning rate 0.0002, 2000 epochs, batch size 4, 256 patches, and the `compute_loss` implementation in `lossfn_asfe.py`. These are repository defaults; no checkpoint metadata was available here to prove they match the supplied checkpoint.
- Loss includes an L2 penalty toward the arithmetic mean of inputs by default (`put_type='mean'`), a structure-tensor loss, and SSIM terms against both sources. This is a plausible training incentive toward averaging-like output, not proof that the output is pixel averaging.

## Runtime verification performed on supplied checkpoint

The supplied `2000_ASFEFusion.pth` is available at the repository root. Its SHA-256 is `5ad223537b06471b18c05b2933759f208b828d1226d7b4a6f28860542626f9f2`, exactly matching the completed G0 `audit.json`.

- It is a raw `OrderedDict` with 380 tensor entries and 175,735,665 total tensor elements.
- `ASFEFusion().load_state_dict(state, strict=True)` returned `<All keys matched successfully>`; the instantiated model has 175,717,545 parameters and 18,124 buffers. No missing or unexpected keys.
- Two identical CPU forward passes on pair `34008.png` in eval/inference mode produced a `(1,1,256,256)` tensor and were bitwise identical (maximum absolute difference 0).
- Forward hooks confirmed each of four scales executed `CASFusion`, both `AFFusion1/2`, and `SFEFusion`; decoder blocks `conv_up4/3/2/1` and `outlayer` also executed.
- The repeat check used CPU with deterministic algorithms enabled. It does not establish bitwise determinism on CUDA across kernels/devices.

## Still not verified

The checkpoint has no embedded training metadata, so exact correspondence to the repository's claimed 2000-epoch run cannot be established beyond its filename and matching run hash. No separate official author checkpoint was available for a bytewise comparison. The local training implementation appears to have been edited; equivalence to the upstream release is not established. Training defaults and loss source are not proof of this checkpoint's training provenance.

## Official implementation comparison

The authors' GitHub repository identifies the official implementation and exposes `network.py`, `lossfn_asfe.py`, `train_asfe.py`, and `test_asfe.py` ([official repository](https://github.com/xianming-gu/ASFE-Fusion)). At the design level, the local encoder/four fusion scales/decoder and CASF/AFF/SFEF correspond to the paper and official repository description. The local `network.py` is 398 lines and adds `return_features`/feature-component returns used for research audits; its default `forward(img1,img2)` path still returns the fused tensor. This extra optional path does not alter state-dict keys, as strict loading confirms. The local train/test scripts also include edits not documented by the upstream README, so exact source parity is not asserted. No separate official author checkpoint was available for bytewise or output parity comparison.
