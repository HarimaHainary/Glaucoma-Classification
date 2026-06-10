"""Shared utilities for glaucoma classification project."""

import json
import os
from pathlib import Path

import numpy as np


CLASS_LABELS = {"NRG": 0, "RG": 1}
CLASS_NAMES = ["NRG (No Glaucoma)", "RG (Glaucoma)"]


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def results_dir() -> Path:
    path = project_root() / "results"
    path.mkdir(parents=True, exist_ok=True)
    return path


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute accuracy and error rate."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    accuracy = float(np.mean(y_true == y_pred))
    error_rate = 1.0 - accuracy
    return {
        "accuracy": round(accuracy, 4),
        "error_rate": round(error_rate, 4),
        "correct": int(np.sum(y_true == y_pred)),
        "total": int(len(y_true)),
    }


def save_results(name: str, metrics: dict, extra=None) -> Path:
    payload = {"model": name, **metrics}
    if extra:
        payload.update(extra)
    out_path = results_dir() / f"{name.replace(' ', '_').lower()}_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return out_path


def print_metrics(title: str, metrics: dict) -> None:
    print(f"\n{'=' * 50}")
    print(title)
    print(f"{'=' * 50}")
    print(f"Accuracy   : {metrics['accuracy']:.2%}")
    print(f"Error Rate : {metrics['error_rate']:.2%}")
    print(f"Correct    : {metrics['correct']} / {metrics['total']}")
