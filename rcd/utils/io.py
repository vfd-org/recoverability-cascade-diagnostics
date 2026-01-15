"""I/O utilities for saving and loading arrays and JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def save_arrays(path: str | Path, **arrays: np.ndarray) -> None:
    """Save numpy arrays to .npz file.

    Handles complex arrays correctly.
    """
    np.savez(path, **arrays)


def load_arrays(path: str | Path) -> dict[str, np.ndarray]:
    """Load numpy arrays from .npz file."""
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def save_json(path: str | Path, data: dict[str, Any]) -> None:
    """Save dictionary to JSON file."""

    def convert(obj):
        """Convert numpy types to Python types."""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        if isinstance(obj, complex):
            return {"real": obj.real, "imag": obj.imag}
        if isinstance(obj, np.complexfloating):
            return {"real": float(obj.real), "imag": float(obj.imag)}
        return obj

    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=convert)


def load_json(path: str | Path) -> dict[str, Any]:
    """Load dictionary from JSON file."""
    with open(path) as f:
        return json.load(f)
