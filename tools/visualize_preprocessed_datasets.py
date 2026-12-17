#!/usr/bin/env python
"""Create presentation figures for preprocessed HSI dataset patches."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


DATASETS = {
    "pavia": {
        "data_dir": Path("datasets/pavia_centre/pavia"),
        "patch": "pavia_10",
        "bands": (60, 30, 10),
        "title": "Pavia",
        "note": "non-overlapping tiles, 102 bands, 40->160",
    },
    "botswana": {
        "data_dir": Path("datasets/botswana4/botswana4"),
        "patch": "botswana4_004",
        "bands": (29, 20, 12),
        "title": "Botswana",
        "note": "sliding-window patches, 145 bands, 30->120",
    },
    "chikusei": {
        "data_dir": Path("datasets/chikusei/chikusei"),
        "patch": "chikusei_0214",
        "bands": (29, 20, 12),
        "title": "Chikusei",
        "note": "stride-based patches, weighted PAN, 128 bands, 64->256",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/figures/preprocessed_datasets"))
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


def resize_hsi(img: np.ndarray, height: int, width: int) -> np.ndarray:
    from PIL import Image

    channels = [
        np.array(Image.fromarray(img[:, :, channel].astype(np.float32)).resize((width, height), Image.BICUBIC))
        for channel in range(img.shape[2])
    ]
    return np.stack(channels, axis=2)


def stretch_channel(channel: np.ndarray, low: float, high: float, gamma: float) -> np.ndarray:
    lo, hi = np.percentile(channel, [low, high])
    if hi <= lo:
        return np.zeros_like(channel, dtype=np.float64)
    out = np.clip((channel - lo) / (hi - lo), 0, 1)
    return out ** gamma


def hsi_to_rgb(img: np.ndarray, bands: tuple[int, int, int], percentiles: tuple[float, float], gamma: float) -> np.ndarray:
    channels = []
    for band in bands:
        idx = min(max(int(band), 0), img.shape[2] - 1)
        channels.append(stretch_channel(img[:, :, idx], percentiles[0], percentiles[1], gamma))
    rgb = np.stack(channels, axis=2)
    return np.clip(rgb, 0, 1)


def gray_to_rgb(img: np.ndarray, percentiles: tuple[float, float], gamma: float) -> np.ndarray:
    gray = stretch_channel(img, percentiles[0], percentiles[1], gamma)
    return np.repeat(gray[:, :, None], 3, axis=2)


def save_dataset_overview(
    output_dir: Path,
    key: str,
    cfg: dict[str, object],
    percentiles: tuple[float, float],
    gamma: float,
) -> dict[str, np.ndarray]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ref, y, pan = load_patch(cfg["data_dir"], cfg["patch"])
    y_up = resize_hsi(y, ref.shape[0], ref.shape[1])
    bands = cfg["bands"]

    panels = [
        ("HR-HSI reference\nfalse-color RGB", hsi_to_rgb(ref, bands, percentiles, gamma)),
        ("LR-HSI input\nbicubic upsampled", hsi_to_rgb(y_up, bands, percentiles, gamma)),
        ("PAN input", gray_to_rgb(pan, percentiles, gamma)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    for ax, (title, image) in zip(axes, panels):
        ax.imshow(image)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.suptitle(f"{cfg['title']} Preprocessed Inputs", fontsize=14, fontweight="bold")
    fig.text(0.5, 0.02, f"{cfg['note']} | RGB bands: {bands}", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))

    out = output_dir / key / "preprocessed_inputs.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)

    return {
        "ref": panels[0][1],
        "lr": panels[1][1],
        "pan": panels[2][1],
    }


def save_combined_overview(output_dir: Path, rendered: dict[str, dict[str, np.ndarray]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = [("ref", "HR-HSI reference"), ("lr", "LR-HSI input"), ("pan", "PAN input")]
    rows = [("pavia", "Pavia"), ("botswana", "Botswana"), ("chikusei", "Chikusei")]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(11, 10))
    for row_idx, (key, row_title) in enumerate(rows):
        for col_idx, (image_key, col_title) in enumerate(cols):
            ax = axes[row_idx, col_idx]
            ax.imshow(rendered[key][image_key])
            ax.axis("off")
            if row_idx == 0:
                ax.set_title(col_title, fontsize=12, fontweight="bold")
            if col_idx == 0:
                ax.text(-0.08, 0.5, row_title, transform=ax.transAxes, rotation=90, va="center", ha="right", fontsize=12)
    fig.suptitle("Preprocessed Dataset Inputs", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_dir / "preprocessed_datasets_overview.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rendered = {}
    for key, cfg in DATASETS.items():
        rendered[key] = save_dataset_overview(args.output_dir, key, cfg, tuple(args.percentiles), args.gamma)
    save_combined_overview(args.output_dir, rendered)

    print("Wrote:")
    print(f"- {args.output_dir / 'preprocessed_datasets_overview.png'}")
    for key in DATASETS:
        print(f"- {args.output_dir / key / 'preprocessed_inputs.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
