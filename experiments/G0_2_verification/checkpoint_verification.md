# Checkpoint and implementation verification

## What source inspection establishes

- `network.py` constructs `ASFEFusion` with an encoder, four `FusionModule` scales, and decoder blocks `conv_up4` through `conv_up1` plus `outlayer`.
- Each `FusionModule` calls both `AdaFreFusion` branches (AFF), `CroAttSpaFusion` (CASF), and `SpaFreExpFusion` (SFEF) in its ordinary forward path. The decoder is then executed to form the image.
- The G0 runner loads a raw state dictionary or common wrappers, strips a uniform `module.` prefix, and calls `load_state_dict(..., strict=True)`. A successful completed G0 run therefore indicates keys and tensor shapes were accepted for that run, but does not by itself prove provenance or completeness against the intended training checkpoint.
- Inference uses `model.eval()` and `torch.inference_mode()`.
- Training source records seed 3407, cudnn deterministic true and benchmark false, AdamW, default learning rate 0.0002, 2000 epochs, batch size 4, 256 patches, and the `compute_loss` implementation in `lossfn_asfe.py`. These are repository defaults; no checkpoint metadata was available here to prove they match the supplied checkpoint.
- Loss includes an L2 penalty toward the arithmetic mean of inputs by default (`put_type='mean'`), a structure-tensor loss, and SSIM terms against both sources. This is a plausible training incentive toward averaging-like output, not proof that the output is pixel averaging.

## Not verified

The checkpoint is absent from this checkout (`modelsave/CT-MRI` contains only `loss.png`). The server's checkpoint hash, state-dictionary key/shape comparison, missing/unexpected key list, loaded parameter count, module execution hooks, and deterministic repeat-inference comparison cannot be independently checked. No official author checkpoint was found locally. Strict loading is reported in the G0 runner code, but exact runtime evidence is not present in the shared artifacts.

## Official implementation comparison

The repository identifies the 2024 ASFE-Fusion paper and contains the implementation under review. The checkpoint path hard-coded in `test_asfe.py` is an author-machine path and is not available here. The local training implementation appears to have been edited (the active history includes changes to training/testing scripts); equivalence to an upstream release/checkpoint is therefore not established. No claim of official checkpoint parity is made.
