#!/usr/bin/env python
"""Create RGB training progression figures with consistent HSI color stretching."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


DATASETS = {
    "pavia": {
        "data_dir": Path("datasets/pavia_centre/pavia"),
        "patch": "pavia_04",
        "bands": (60, 30, 10),
        "title": "Pavia",
        "stages": [
            ("Stage 1", Path("Experiments/HSIT_PRE/pavia_dataset/N_modules(4)/final_prediction.mat")),
            ("Stage 2", Path("Experiments/HSIT/pavia_dataset/N_modules(4)/final_prediction.mat")),
        ],
    },
    "botswana": {
        "data_dir": Path("datasets/botswana4/botswana4"),
        "patch": "botswana4_004",
        "bands": (29, 20, 12),
        "title": "Botswana",
        "stages": [
            ("Stage 1", Path("outputs/inputs/botswana_stage1_final_prediction.mat")),
            ("Stage 2 v3", Path("Experiments/HSIT_v3/botswana4_dataset/N_modules(8)/final_prediction.mat")),
            ("Stage 3 v4", Path("Experiments/HSIT_v4/botswana4_dataset/N_modules(8)/final_prediction.mat")),
        ],
    },
    "chikusei": {
        "data_dir": Path("datasets/chikusei/chikusei"),
        "patch": "chikusei_0214",
        "bands": (29, 20, 12),
        "title": "Chikusei",
        "stages": [
            ("Stage 1", Path("Experiments/HSIT_PRE_chikusei/chikusei_dataset/N_modules(4)/final_prediction_pre.mat")),
            ("Stage 2", Path("서버/Hist_chikuseichikusei_datasetN_modules(8)/final_prediction.mat")),
            ("Stage 3", Path("서버/N_modules(8)/final_prediction.mat")),
        ],
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/figures/training_progression_rgb"))
    parser.add_argument("--percentiles", type=float, nargs=2, default=(2.0, 98.0))
    parser.add_argument("--gamma", type=float, default=0.9)
    return parser.parse_args()


def load_patch(data_dir: Path, patch_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import scipy.io

    mat_path = data_dir / patch_name / f"{patch_name}.mat"
    data = scipy.io.loadmat(mat_path)
    return (
        data["ref"].astype(np.float64),
        data["y"].astype(np.float64),
        data["pan"].astype(np.float64),
    )


def load_prediction(path: Path, patch_name: str) -> np.ndarray:
    import scipy.io

    key = f"{patch_name}_pred"
    data = scipy.io.loadmat(path, variable_names=[key])
    if key not in data:
        available = [name.removesuffix("_pred") for name in scipy.io.loadmat(path).keys() if name.endswith("_pred")]
        raise KeyError(f"{key} not found in {path}. Available examples: {available[:5]}")
    return data[key].astype(np.float64)


def resize_hsi(img: np.ndarray, height: int, width: int) -> np.ndarray:
    from PIL import Image

    channels = [
        np.array(Image.fromarray(img[:, :, channel].astype(np.float32)).resize((width, height), Image.BICUBIC))
        for channel in range(img.shape[2])
    ]
    return np.stack(channels, axis=2)


def reference_limits(ref: np.ndarray, bands: tuple[int, int, int], percentiles: tuple[float, float]) -> list[tuple[float, float]]:
    limits = []
    for band in bands:
        idx = min(max(int(band), 0), ref.shape[2] - 1)
        lo, hi = np.percentile(ref[:, :, idx], percentiles)
        limits.append((float(lo), float(hi)))
    return limits


def hsi_to_rgb(img: np.ndarray, bands: tuple[int, int, int], limits: list[tuple[float, float]], gamma: float) -> np.ndarray:
    channels = []
    for band, (lo, hi) in zip(bands, limits):
        idx = min(max(int(band), 0), img.shape[2] - 1)
        if hi <= lo:
            channel = np.zeros(img.shape[:2], dtype=np.float64)
        else:
            channel = np.clip((img[:, :, idx] - lo) / (hi - lo), 0, 1)
        channels.append(channel**gamma)
    return np.clip(np.stack(channels, axis=2), 0, 1)


def gray_to_rgb(img: np.ndarray, percentiles: tuple[float, float], gamma: float) -> np.ndarray:
    lo, hi = np.percentile(img, percentiles)
    gray = np.zeros_like(img, dtype=np.float64) if hi <= lo else np.clip((img - lo) / (hi - lo), 0, 1)
    gray = gray**gamma
    return np.repeat(gray[:, :, None], 3, axis=2)


def save_progression(
    output_dir: Path,
    key: str,
    cfg: dict[str, object],
    percentiles: tuple[float, float],
    gamma: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    patch_name = str(cfg["patch"])
    bands = cfg["bands"]
    ref, y, pan = load_patch(cfg["data_dir"], patch_name)
    y_up = resize_hsi(y, ref.shape[0], ref.shape[1])
    limits = reference_limits(ref, bands, percentiles)

    panels: list[tuple[str, np.ndarray, str]] = [
        ("HR-HSI\nreference", hsi_to_rgb(ref, bands, limits, gamma), "hsi"),
        ("LR-HSI input\nupsampled", hsi_to_rgb(y_up, bands, limits, gamma), "hsi"),
        ("PAN\ninput", gray_to_rgb(pan, percentiles, gamma), "pan"),
    ]

    for label, pred_path in cfg["stages"]:
        pred = load_prediction(pred_path, patch_name)
        panels.append((label, hsi_to_rgb(pred, bands, limits, gamma), "hsi"))

    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.8))
    if len(panels) == 1:
        axes = [axes]
    for ax, (title, image, _) in zip(axes, panels):
        ax.imshow(image)
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    fig.suptitle(f"{cfg['title']} RGB Progression", fontsize=15, fontweight="bold")
    fig.text(0.5, 0.03, f"Patch: {patch_name} | false-color RGB bands: {bands} | reference-based percentile stretch", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 0.92))

    dataset_dir = output_dir / key
    dataset_dir.mkdir(parents=True, exist_ok=True)
    out = dataset_dir / "rgb_training_progression.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"- {out}")


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("Wrote:")
    for key, cfg in DATASETS.items():
        save_progression(args.output_dir, key, cfg, tuple(args.percentiles), args.gamma)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
