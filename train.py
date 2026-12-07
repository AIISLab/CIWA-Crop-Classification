from utils.engine import train_model, evaluate_model
from utils.dataset import CIWADataset
from models import create_model

import numpy as np
import torch
from torch.utils.data import DataLoader
from pathlib import Path
import math
from time import perf_counter

from matplotlib.figure import Figure

import hydra
from omegaconf import DictConfig, OmegaConf

def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)

@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))

    seed_everything(cfg.seed)

    train_loader = DataLoader(
        CIWADataset(split="train"), batch_size=cfg.batch_size, shuffle=True,
        num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        CIWADataset(split="valid"), batch_size=cfg.batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    # set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # create model
    model = create_model(cfg.model, cfg.model_params).to(device)
    
    # create loss function
    criterion = torch.nn.CrossEntropyLoss()
    
    # create optimizer
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        eps=1e-8
    )

    checkpoint_dir = Path("checkpoints") / f"{cfg.model}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"{cfg.model}_best_val_loss.pt"

    best_val_loss = float("inf")
    best_epoch = None
    epochs_without_improvement = 0
    history = {"train_loss": [], "val_loss": []}

    # train loop
    for epoch in range(1, cfg.epochs + 1):
        if device.type == "cuda":
            torch.cuda.synchronize()
        epoch_start = perf_counter()
        train_loss = train_model(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_accuracy, _ = evaluate_model(
            model, val_loader, criterion, device, cfg.model_params.num_classes
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        epoch_seconds = perf_counter() - epoch_start

        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise RuntimeError(f"Non-finite loss at epoch {epoch}.")

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        print(
            f"Epoch {epoch:03d}/{cfg.epochs} | "
            f"train_loss={train_loss:.6f} | val_loss={val_loss:.6f} | "
            f"val_accuracy={val_accuracy:.2f}% | time={epoch_seconds:.2f}s"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_loss": best_val_loss,
                    "config": OmegaConf.to_container(cfg, resolve=True),
                    "history": history,
                },
                checkpoint_path,
            )
            print(f"Saved best checkpoint: {checkpoint_path}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.patience:
                print(
                    f"Early stopping: validation loss has not improved for "
                    f"{cfg.patience} consecutive epochs."
                )
                break

    # create and save training and validation loss curve
    figure = Figure(figsize=(8, 5))
    axes = figure.subplots()
    epochs = range(1, len(history["train_loss"]) + 1)
    axes.plot(epochs, history["train_loss"], label="Training loss")
    axes.plot(epochs, history["val_loss"], label="Validation loss")
    axes.axvline(best_epoch, color="gray", linestyle="--", label="Best checkpoint")
    axes.set(
        title="Training and validation loss",
        xlabel="Epoch",
        ylabel="Cross-entropy loss",
    )
    axes.legend()
    figure.tight_layout()
    plot_path = checkpoint_dir / "loss_curve.png"
    figure.savefig(plot_path, dpi=150)
    print(f"Saved loss curve: {plot_path}")
    print(f"Best validation loss: {best_val_loss:.6f} at epoch {best_epoch}")

if __name__ == "__main__":
    main()