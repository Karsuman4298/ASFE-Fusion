
import os
import random

import numpy as np
import torch
import torch.utils.data as data
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

from tqdm import tqdm

from lossfn_asfe import compute_loss
from dataloader_HMIF import TrainData
from args_setting import args
from network import ASFEFusion

def setup_seed(seed=3407):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():

    device = torch.device(args.DEVICE)

    if device.type == "cuda":

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested but CUDA is unavailable."
            )

        if device.index is not None:
            if device.index >= torch.cuda.device_count():
                raise RuntimeError(
                    f"Invalid CUDA device: {device}"
                )

    return device


def load_pretrained_weights(model, checkpoint_path, device):

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict, strict=True)

    print(f"Loaded pretrained weights: {checkpoint_path}")


# ---------------------------------------------------------
# 4. Main training function
# ---------------------------------------------------------

def Mytrain(model_pretrain=None):

    setup_seed()

    device = get_device()

    # Directories
    model_path = os.path.join(
        "./modelsave",
        args.task
    )

    temp_dir = os.path.join(
        "./temp",
        args.task
    )

    os.makedirs(model_path, exist_ok=True)
    os.makedirs(temp_dir, exist_ok=True)

    # -----------------------------------------------------
    # Dataset
    # -----------------------------------------------------

    transform = transforms.Compose([
        transforms.ToTensor()
    ])

    train_set = TrainData(
        transform=transform
    )

    train_loader = data.DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=1,
        pin_memory=(device.type == "cuda")
    )

    if len(train_loader) == 0:
        raise RuntimeError(
            "Training DataLoader is empty. "
            "Check dataset size and batch_size."
        )

    print("Training samples:", len(train_set))
    print("Training batches:", len(train_loader))
    print("Device:", device)

    # -----------------------------------------------------
    # Model
    # -----------------------------------------------------

    model = ASFEFusion().to(device)

    if model_pretrain is not None:
        load_pretrained_weights(
            model,
            model_pretrain,
            device
        )

    # -----------------------------------------------------
    # IMPORTANT: Initialize optimizer only ONCE
    # -----------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr
    )

    # Loss logging
    loss_history = []

    loss_log_path = os.path.join(
        temp_dir,
        "temp_loss.txt"
    )

    # Periodic checkpoint interval
    save_interval = 200

    # -----------------------------------------------------
    # Training
    # -----------------------------------------------------

    with open(loss_log_path, "w") as log_file:

        for epoch in range(args.epoch):

            model.train()

            running_loss = 0.0
            processed_samples = 0

            progress = tqdm(
                train_loader,
                desc=f"Epoch [{epoch + 1}/{args.epoch}]"
            )

            for batch_idx, datas in enumerate(progress):

                img1, img2 = datas

                # Move inputs to device
                img1 = img1.to(
                    device,
                    non_blocking=True
                ).float()

                img2 = img2.to(
                    device,
                    non_blocking=True
                ).float()

                # Inspect input range once
                if epoch == 0 and batch_idx == 0:

                    print("\nInput inspection")

                    print(
                        "Modality 1:",
                        img1.shape,
                        img1.dtype,
                        img1.min().item(),
                        img1.max().item()
                    )

                    print(
                        "Modality 2:",
                        img2.shape,
                        img2.dtype,
                        img2.min().item(),
                        img2.max().item()
                    )

                if not torch.isfinite(img1).all():
                    raise ValueError(
                        "Non-finite values in modality 1"
                    )

                if not torch.isfinite(img2).all():
                    raise ValueError(
                        "Non-finite values in modality 2"
                    )

                # -------------------------------------------------
                # Forward + backward + optimizer update
                # -------------------------------------------------

                optimizer.zero_grad(set_to_none=True)

                img_fusion = model(img1, img2)

                img_cat = torch.cat(
                    [img1, img2],
                    dim=1
                )

                loss_total = compute_loss(
                    img_fusion,
                    img_cat,
                    img1,
                    img2
                )

                if not torch.isfinite(loss_total):
                    raise RuntimeError(
                        f"Invalid loss at epoch {epoch + 1}, "
                        f"batch {batch_idx}"
                    )

                loss_total.backward()

                optimizer.step()

                # -------------------------------------------------
                # Logging
                # -------------------------------------------------

                batch_size = img1.size(0)

                loss_value = loss_total.detach().item()

                running_loss += loss_value * batch_size
                processed_samples += batch_size

                progress.set_postfix(
                    loss=f"{loss_value:.5f}"
                )

            # -----------------------------------------------------
            # Epoch average loss
            # -----------------------------------------------------

            epoch_loss = (
                running_loss / processed_samples
            )

            loss_history.append(epoch_loss)

            print(
                f"Epoch [{epoch + 1}/{args.epoch}] "
                f"Loss: {epoch_loss:.6f}"
            )

            log_file.write(
                f"Epoch: {epoch + 1}\t"
                f"Loss: {epoch_loss:.6f}\n"
            )

            log_file.flush()

            # -----------------------------------------------------
            # Periodic checkpoint
            # -----------------------------------------------------

            if (
                (epoch + 1) % save_interval == 0
                or epoch + 1 == args.epoch
            ):

                checkpoint = {
                    "epoch": epoch + 1,

                    "model_state_dict": model.state_dict(),

                    "optimizer_state_dict": optimizer.state_dict(),

                    "loss": epoch_loss,

                    "config": {
                        "lr": args.lr,
                        "batch_size": args.batch_size,
                        "epochs": args.epoch
                    }
                }

                checkpoint_path = os.path.join(
                    model_path,
                    f"epoch_{epoch + 1}_ASFEFusion_checkpoint.pth"
                )

                torch.save(
                    checkpoint,
                    checkpoint_path
                )

                print(
                    f"Checkpoint saved: {checkpoint_path}"
                )

    # ---------------------------------------------------------
    # Save final compatible model weights
    # ---------------------------------------------------------

    weights_path = os.path.join(
        model_path,
        "ASFEFusion_latest_weights.pth"
    )

    torch.save(
        model.state_dict(),
        weights_path
    )

    print("Final model weights:", weights_path)

    plt.figure(figsize=(8, 5))
    plt.plot(
        range(1, len(loss_history) + 1),
        loss_history,
        label="Training Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("ASFE-Fusion Training Loss")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        os.path.join(model_path, "loss.png"),
        dpi=300
    )

    plt.close()

    return model


if __name__ == "__main__":

    Mytrain(model_pretrain=None)
