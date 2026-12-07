from utils.engine import predict
from utils.dataset import CIWADataset
from models import create_model

import csv
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, ConfusionMatrixDisplay,
)
from pathlib import Path

from matplotlib.figure import Figure

import hydra
from omegaconf import DictConfig, OmegaConf

@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # outputs directory will contain metrics and confusion matrix
    project_dir = Path(hydra.utils.get_original_cwd())
    output_dir = project_dir / "outputs" / cfg.model
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = project_dir / "checkpoints" / cfg.model / f"{cfg.model}_best_val_loss.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    # load model from checkpoint
    model = create_model(cfg.model, checkpoint["config"]["model_params"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    dataset = CIWADataset(split="test")
    test_loader = DataLoader(
        dataset, batch_size=cfg.batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    # test model predictions on testing set and
    # find metrics: accuracy, precision, recall, f1 score
    probabilities, labels = predict(model, test_loader, device)
    y_true = labels.cpu().numpy()
    y_pred = probabilities.argmax(dim=1).cpu().numpy()
    class_ids = np.arange(len(dataset.classes))

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=class_ids, zero_division=0,
    )
    overall_precision, overall_recall, overall_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=class_ids, average="macro", zero_division=0,
    )
    accuracy = accuracy_score(y_true, y_pred)

    # save metrics
    metrics_path = output_dir / "test_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["class", "accuracy", "f1", "recall", "precision"])
        # Scores are fractions; overall precision/recall/F1 are macro averages.
        writer.writerow(["overall", accuracy, overall_f1, overall_recall, overall_precision])
        for index, name in enumerate(dataset.classes):
            # Class accuracy is the fraction of that class correctly classified.
            writer.writerow([name, recall[index], f1[index], recall[index], precision[index]])

    # save confusion matrix
    matrix = confusion_matrix(y_true, y_pred, labels=class_ids, normalize="true") * 100
    figure = Figure(figsize=(10, 8))
    axes = figure.subplots()
    display = ConfusionMatrixDisplay(matrix, display_labels=dataset.classes)
    display.plot(ax=axes, cmap="Blues", values_format=".1f", xticks_rotation=45)
    display.im_.set_clim(0, 100)
    for text in display.text_.flat:
        text.set_text(text.get_text() + "%")
    axes.set_title("Test confusion matrix (% of each true class)")
    figure.tight_layout()
    matrix_path = output_dir / "confusion_matrix.png"
    figure.savefig(matrix_path, dpi=150)

    print(f"Test accuracy: {accuracy:.2%} | Macro F1: {overall_f1:.4f}")
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved confusion matrix: {matrix_path}")


if __name__ == "__main__":
    main()
