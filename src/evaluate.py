"""
evaluate.py

Produces the visuals that actually communicate whether this model
works: a confusion matrix (where does it get confused?), per-category
F1 scores (which ticket types is it weak on?), and a head-to-head
bar chart of the two models tested in train.py.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, f1_score


def plot_confusion_matrix(y_test, preds, labels=None, save_path=None):
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(
        y_test, preds, labels=labels, xticks_rotation=45, ax=ax, colorbar=False, cmap="Blues"
    )
    ax.set_title("Ticket Category — Confusion Matrix")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_f1_by_category(y_test, preds, save_path=None):
    labels = sorted(set(y_test))
    scores = f1_score(y_test, preds, labels=labels, average=None)
    order = np.argsort(scores)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh([labels[i] for i in order], [scores[i] for i in order], color="#4C72B0")
    ax.set_xlabel("F1 score")
    ax.set_title("Per-Category F1 — where the model is strong vs. weak")
    ax.set_xlim(0, 1)
    for i, o in enumerate(order):
        ax.text(scores[o] + 0.01, i, f"{scores[o]:.2f}", va="center", fontsize=9)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_model_comparison(results: dict, save_path=None):
    names = list(results.keys())
    acc = [results[n]["accuracy"] for n in names]
    f1 = [results[n]["macro_f1"] for n in names]

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(x - 0.18, acc, width=0.36, label="Accuracy", color="#4C72B0")
    ax.bar(x + 0.18, f1, width=0.36, label="Macro F1", color="#DD8452")
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_", " ").title() for n in names])
    ax.set_ylim(0, 1)
    ax.set_title("Logistic Regression vs. Neural Network")
    ax.legend()
    for i, v in enumerate(acc):
        ax.text(i - 0.18, v + 0.015, f"{v:.1%}", ha="center", fontsize=9)
    for i, v in enumerate(f1):
        ax.text(i + 0.18, v + 0.015, f"{v:.1%}", ha="center", fontsize=9)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
