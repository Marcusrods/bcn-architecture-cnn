"""Plotting helpers: learning curves, confusion matrix, confidently-wrong grid."""

from __future__ import annotations
from typing import Dict, List, Sequence
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix
from torchvision.utils import make_grid
from .dataset import denormalize


def plot_learning_curves(
    history: Dict[str, List[float]],
    title: str = "Training curves",
) -> None:
    """Plot loss and accuracy curves from a history dict.

    Expected keys: ``train_loss``, ``val_loss``, ``train_acc``, ``val_acc``.
    Missing keys are skipped gracefully.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for key in ("train_loss", "val_loss"):
        if key in history and history[key]:
            axes[0].plot(history[key], label=key)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    for key in ("train_acc", "val_acc"):
        if key in history and history[key]:
            axes[1].plot(history[key], label=key)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy [%]")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()


def plot_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
    normalize: bool = True,
    title: str = "Confusion matrix",
) -> np.ndarray:
    """Plot a confusion matrix heatmap. Returns the matrix array."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    if normalize:
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
        display = cm_norm
        fmt = ".2f"
    else:
        display = cm
        fmt = "d"

    plt.figure(figsize=(7, 6))
    sns.heatmap(
        display, annot=True, fmt=fmt, cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        cbar=False, square=True,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    return cm


@torch.no_grad()
def collect_predictions(model, loader, device):
    """Run the model over a loader and return (y_true, y_pred, probs, images).

    ``images`` is the raw normalized tensor (pre-denormalize) so you can plot
    the exact inputs that the model saw.
    """
    model.eval()
    all_true: List[int] = []
    all_pred: List[int] = []
    all_probs: List[torch.Tensor] = []
    all_imgs: List[torch.Tensor] = []

    for imgs, labels in loader:
        imgs = imgs.to(device)
        logits = model(imgs)
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)

        all_true.extend(labels.cpu().tolist())
        all_pred.extend(preds.cpu().tolist())
        all_probs.append(probs.cpu())
        all_imgs.append(imgs.cpu())

    probs_t = torch.cat(all_probs, dim=0)
    imgs_t = torch.cat(all_imgs, dim=0)
    return (
        np.array(all_true),
        np.array(all_pred),
        probs_t.numpy(),
        imgs_t,
    )


def plot_confidently_wrong(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    images: torch.Tensor,
    class_names: Sequence[str],
    top_k: int = 10,
) -> None:
    """Show the ``top_k`` most confidently wrong predictions.

    Confidence = predicted probability of the wrong class.
    """
    wrong_mask = y_true != y_pred
    if not wrong_mask.any():
        print("No misclassifications - nothing to plot.")
        return

    wrong_idxs = np.where(wrong_mask)[0]
    confidences = probs[wrong_idxs, y_pred[wrong_idxs]]
    order = np.argsort(-confidences)
    picked = wrong_idxs[order][:top_k]

    n = len(picked)
    cols = min(5, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    axes = np.atleast_2d(axes)

    for ax in axes.flat:
        ax.set_axis_off()

    for i, idx in enumerate(picked):
        r, c = divmod(i, cols)
        img = denormalize(images[idx]).squeeze(0).permute(1, 2, 0).numpy()
        conf = probs[idx, y_pred[idx]]
        axes[r, c].imshow(img)
        axes[r, c].set_title(
            f"true: {class_names[y_true[idx]]}\n"
            f"pred: {class_names[y_pred[idx]]} ({conf:.2f})",
            fontsize=9,
        )

    fig.suptitle(f"Top {n} confidently wrong predictions", y=1.02)
    fig.tight_layout()


def show_batch(
    images: torch.Tensor,
    labels: torch.Tensor | None = None,
    class_names: Sequence[str] | None = None,
    nrow: int = 8,
    title: str = "Batch preview",
) -> None:
    """Display a grid of normalized tensors, denormalizing for visualization."""
    imgs = denormalize(images)
    grid = make_grid(imgs, nrow=nrow, padding=2)
    plt.figure(figsize=(12, 6))
    plt.imshow(grid.permute(1, 2, 0).numpy())
    plt.axis("off")
    if labels is not None and class_names is not None:
        label_txt = "  ".join(class_names[int(l)] for l in labels[:nrow])
        title = f"{title}\nfirst row: {label_txt}"
    plt.title(title)
    plt.tight_layout()
