#!/usr/bin/env python
"""Create presentation figures for HyperTransformer pansharpening results."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np


DATASET_KEYS = {
    "pavia": "pavia_dataset",
    "pavia_dataset": "pavia_dataset",
    "botswana": "botswana4_dataset",
    "botswana4": "botswana4_dataset",
    "botswana4_dataset": "botswana4_dataset",
    "chikusei": "chikusei_dataset",
    "chikusei_dataset": "chikusei_dataset",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=sorted(DATASET_KEYS))
    parser.add_argument("--stage1-config", required=True, type=Path)
    parser.add_argument("--stage1-model", type=Path)
    parser.add_argument("--stage2-config", required=True, type=Path)
    parser.add_argument("--stage2-model", type=Path)
    parser.add_argument("--stage1-predictions", type=Path, help="Optional .mat predictions for the first comparison model.")
    parser.add_argument("--stage2-predictions", type=Path, help="Optional .mat predictions for the second comparison model.")
    parser.add_argument("--stage3-predictions", type=Path, help="Optional .mat predictions for a third comparison model.")
    parser.add_argument("--stage1-label", default="1단계")
    parser.add_argument("--stage2-label", default="2단계")
    parser.add_argument("--stage3-label", default="3단계")
    parser.add_argument("--data-dir", type=Path, help="패치가 있는 디렉터리")
    parser.add_argument("--patch", help="비교할 패치 ID")
    parser.add_argument("--font", type=Path, help="한글 폰트 파일")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-patches", type=int, default=4)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--rgb-scale", type=float, default=1.0)
    return parser.parse_args()


def require_file(path: Path, label: str) -> bool:
    if not path.exists():
        print(f"[skip] {label} missing: {path}")
        return False
    if path.is_file() and path.stat().st_size == 0:
        print(f"[skip] {label} is zero-byte: {path}")
        return False
    return True


def load_config(path: Path, dataset_key: str) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    config["train_dataset"] = dataset_key
    return config


def load_patch(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import scipy.io

    mat_path = path / f"{path.name}.mat"
    if not mat_path.exists():
        mats = sorted(path.glob("*.mat"))
        if not mats:
            raise FileNotFoundError(f"No .mat file found in {path}")
        mat_path = mats[0]
    data = scipy.io.loadmat(mat_path)
    return (
        data["ref"].astype(np.float64),
        data["y"].astype(np.float64),
        data["pan"].astype(np.float64),
    )


def prediction_names(path: Path) -> set[str]:
    from scipy.io import whosmat

    return {name.removesuffix("_pred") for name, _, _ in whosmat(path) if name.endswith("_pred")}


def load_prediction_mat(path: Path, names: list[str]) -> dict[str, np.ndarray]:
    from scipy.io import loadmat

    data = loadmat(path, variable_names=[f"{name}_pred" for name in names])
    return {name: data[f"{name}_pred"] for name in names}


def import_model_factory(project_root: Path):
    sys.path.insert(0, str(project_root))
    from models.models import MODELS  # pylint: disable=import-outside-toplevel

    return MODELS


def load_model(project_root: Path, config: dict[str, Any], model_path: Path, device: str):
    import torch

    models = import_model_factory(project_root)
    config["vgg_feature_pretrained"] = False
    model = models[config["model"]](config)
    from utils.checkpoints import apply_checkpoint, read_checkpoint

    apply_checkpoint(model, read_checkpoint(model_path))
    model.to(device)
    model.eval()
    return model


def choose_device(requested: str) -> str:
    if requested == "cpu":
        return "cpu"
    if requested == "cuda":
        return "cuda"
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def infer(model, y: np.ndarray, pan: np.ndarray, max_value: float, device: str) -> np.ndarray:
    import torch

    ms = torch.from_numpy((y / max_value).transpose(2, 0, 1)).float().unsqueeze(0).to(device)
    pan_tensor = torch.from_numpy(pan / max_value).float().unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(ms, pan_tensor)
        pred = out["pred"].squeeze(0).detach().cpu().permute(1, 2, 0).numpy()
    return np.clip(pred, 0, 1) * max_value


def bicubic_up(y: np.ndarray, height: int, width: int) -> np.ndarray:
    from PIL import Image

    channels = [
        np.array(Image.fromarray(y[:, :, channel].astype(np.float32)).resize((width, height), Image.BICUBIC))
        for channel in range(y.shape[2])
    ]
    return np.stack(channels, axis=2)


def make_mosaic(patches: list[np.ndarray]) -> np.ndarray:
    rows = int(math.ceil(math.sqrt(len(patches))))
    cols = int(math.ceil(len(patches) / rows))
    height, width = patches[0].shape[:2]
    if patches[0].ndim == 3:
        channels = patches[0].shape[2]
        canvas = np.zeros((rows * height, cols * width, channels), dtype=patches[0].dtype)
    else:
        canvas = np.zeros((rows * height, cols * width), dtype=patches[0].dtype)
    for idx, patch in enumerate(patches):
        row, col = divmod(idx, cols)
        canvas[row * height : (row + 1) * height, col * width : (col + 1) * width, ...] = patch
    return canvas


def to_rgb(img: np.ndarray, dataset_config: dict[str, Any], scale: float) -> np.ndarray:
    r, g, b = int(dataset_config["R"]), int(dataset_config["G"]), int(dataset_config["B"])
    bands = img.shape[2]
    indices = (r, g, b)
    if any(not 0 <= index < bands for index in indices):
        raise ValueError("RGB 밴드 인덱스가 범위를 벗어났습니다.")
    rgb = np.stack([img[:, :, idx] for idx in indices], axis=2)
    low, high = dataset_config["display_limits"]
    rgb = (rgb - low) / np.maximum(high - low, 1e-8) * scale
    return np.clip(rgb, 0, 1)


def normalize_gray(img: np.ndarray) -> np.ndarray:
    return (img - img.min()) / (img.max() - img.min() + 1e-8)


def save_rgb_comparison(
    output_dir: Path,
    data: dict[str, np.ndarray],
    cfg: dict[str, Any],
    scale: float,
    label1: str,
    label2: str,
    label3: str | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("참조 HR-HSI", data["ref"]),
        ("입력 LR-HSI", data["lr"]),
        ("바이큐빅 확대", data["bicubic"]),
        (label1, data["stage1"]),
        (label2, data["stage2"]),
    ]
    if "stage3" in data:
        panels.append((label3 or "Stage 3", data["stage3"]))
    panels.append(("PAN", data["pan"]))
    fig, axes = plt.subplots(1, len(panels), figsize=(20, 4.8))
    for ax, (title, image) in zip(axes, panels):
        if image.ndim == 3:
            ax.imshow(to_rgb(image, cfg, scale))
        else:
            ax.imshow(normalize_gray(image), cmap="gray")
        ax.set_title(title, fontsize=12)
        ax.axis("off")
    fig.suptitle(f"RGB 복원 비교 · {cfg['display_patches']}", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "rgb_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_mae_maps(
    output_dir: Path,
    data: dict[str, np.ndarray],
    label1: str,
    label2: str,
    label3: str | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mae_bic = np.abs(data["ref"] - data["bicubic"]).mean(axis=2)
    mae_s1 = np.abs(data["ref"] - data["stage1"]).mean(axis=2)
    mae_s2 = np.abs(data["ref"] - data["stage2"]).mean(axis=2)
    vmax = max(float(np.percentile(mae_bic, 97)), 1e-8)

    panels = [
        ("바이큐빅 MAE", mae_bic, "hot", 0, vmax),
        (f"{label1} MAE", mae_s1, "hot", 0, vmax),
        (f"{label2} MAE", mae_s2, "hot", 0, vmax),
    ]
    if "stage3" in data:
        mae_s3 = np.abs(data["ref"] - data["stage3"]).mean(axis=2)
        diff = mae_s2 - mae_s3
        panels.append((f"{label3 or 'Stage 3'} MAE", mae_s3, "hot", 0, vmax))
        panels.append((f"{label2} - {label3 or 'Stage 3'}", diff, "RdBu", -max(float(np.abs(diff).max()), 1e-8), max(float(np.abs(diff).max()), 1e-8)))
    else:
        diff = mae_s1 - mae_s2
        panels.append((f"{label1} - {label2}", diff, "RdBu", -max(float(np.abs(diff).max()), 1e-8), max(float(np.abs(diff).max()), 1e-8)))
    fig, axes = plt.subplots(1, len(panels), figsize=(18, 4.8))
    for ax, (title, image, cmap, vmin, panel_vmax) in zip(axes, panels):
        im = ax.imshow(image, cmap=cmap, vmin=vmin, vmax=panel_vmax)
        ax.set_title(title, fontsize=12)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("평균 절대 오차와 변화량", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "mae_maps.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_band_mae(
    output_dir: Path,
    data: dict[str, np.ndarray],
    label1: str,
    label2: str,
    label3: str | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mae_bic = np.abs(data["ref"] - data["bicubic"]).mean(axis=(0, 1))
    mae_s1 = np.abs(data["ref"] - data["stage1"]).mean(axis=(0, 1))
    mae_s2 = np.abs(data["ref"] - data["stage2"]).mean(axis=(0, 1))
    bands = np.arange(data["ref"].shape[2])

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(bands, mae_bic, label="바이큐빅", linewidth=1.4, alpha=0.75)
    ax.plot(bands, mae_s1, label=label1, linewidth=1.6)
    ax.plot(bands, mae_s2, label=label2, linewidth=1.8)
    if "stage3" in data:
        mae_s3 = np.abs(data["ref"] - data["stage3"]).mean(axis=(0, 1))
        ax.plot(bands, mae_s3, label=label3 or "Stage 3", linewidth=1.8)
        ax.fill_between(bands, mae_s2, mae_s3, where=mae_s3 < mae_s2, alpha=0.14, label=f"{label3 or 'Stage 3'} 의 오차가 더 작은 구간 · 비교 {label2}")
    else:
        ax.fill_between(bands, mae_s1, mae_s2, where=mae_s2 < mae_s1, alpha=0.14, label=f"{label2} 의 오차가 더 작은 구간")
    ax.set_title("밴드별 평균 절대 오차", fontsize=14, fontweight="bold")
    ax.set_xlabel("밴드 인덱스")
    ax.set_ylabel("MAE")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "band_mae.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def center_crop(img: np.ndarray, size: int) -> np.ndarray:
    height, width = img.shape[:2]
    crop = min(size, height, width)
    top = (height - crop) // 2
    left = (width - crop) // 2
    return img[top : top + crop, left : left + crop, ...]


def save_crop_comparison(
    output_dir: Path,
    data: dict[str, np.ndarray],
    cfg: dict[str, Any],
    scale: float,
    label1: str,
    label2: str,
    label3: str | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    crop_size = min(96, data["ref"].shape[0], data["ref"].shape[1])
    panels = [
        ("GT", center_crop(data["ref"], crop_size)),
        ("Bicubic", center_crop(data["bicubic"], crop_size)),
        (label1, center_crop(data["stage1"], crop_size)),
        (label2, center_crop(data["stage2"], crop_size)),
    ]
    if "stage3" in data:
        panels.append((label3 or "Stage 3", center_crop(data["stage3"], crop_size)))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.5 * len(panels), 4))
    for ax, (title, image) in zip(axes, panels):
        ax.imshow(to_rgb(image, cfg, scale), interpolation="nearest")
        ax.set_title(title, fontsize=12)
        ax.axis("off")
    fig.suptitle("중앙 영역 확대", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "crop_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def run() -> int:
    args = parse_args()
    project_root = Path.cwd().resolve()
    dataset_key = DATASET_KEYS[args.dataset]

    paths = {
        "stage1 config": args.stage1_config,
        "stage2 config": args.stage2_config,
    }
    if args.stage1_predictions is None:
        if args.stage1_model is None:
            print("[skip] provide --stage1-model or --stage1-predictions")
            return 2
        paths["stage1 model"] = args.stage1_model
    else:
        paths["stage1 predictions"] = args.stage1_predictions
    if args.stage2_predictions is None:
        if args.stage2_model is None:
            print("[skip] provide --stage2-model or --stage2-predictions")
            return 2
        paths["stage2 model"] = args.stage2_model
    else:
        paths["stage2 predictions"] = args.stage2_predictions
    if args.stage3_predictions is not None:
        paths["stage3 predictions"] = args.stage3_predictions
    if not all(require_file(path, label) for label, path in paths.items()):
        return 2

    stage1_config = load_config(args.stage1_config, dataset_key)
    stage2_config = load_config(args.stage2_config, dataset_key)
    dataset_config = stage2_config[dataset_key]
    data_dir = args.data_dir
    if data_dir is None:
        data_dir = args.stage2_config.resolve().parent / dataset_config["data_dir"]
    if args.max_patches < 1 or args.rgb_scale <= 0:
        raise ValueError("패치 수와 RGB 표시 배율은 양수여야 합니다.")

    names = {path.name for path in data_dir.iterdir() if path.is_dir()}
    if args.patch:
        names &= {args.patch}
    for path in (args.stage1_predictions, args.stage2_predictions, args.stage3_predictions):
        if path:
            names &= prediction_names(path)
    selected = sorted(names)[:args.max_patches]
    if not selected:
        raise ValueError("모든 입력의 공통 패치를 찾을 수 없습니다.")
    patch_dirs = [data_dir / name for name in selected]

    def predictions(path):
        return load_prediction_mat(path, selected) if path else None

    pred1_by_name = predictions(args.stage1_predictions)
    pred2_by_name = predictions(args.stage2_predictions)
    pred3_by_name = predictions(args.stage3_predictions)
    device = choose_device(args.device)
    model1 = None if pred1_by_name is not None else load_model(project_root, stage1_config, args.stage1_model, device)
    model2 = None if pred2_by_name is not None else load_model(project_root, stage2_config, args.stage2_model, device)
    max_value = float(dataset_config["max_value"])
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from tools.plot_results import korean_font
    korean_font(args.font)

    lrs: list[np.ndarray] = []
    refs: list[np.ndarray] = []
    bics: list[np.ndarray] = []
    s1s: list[np.ndarray] = []
    s2s: list[np.ndarray] = []
    s3s: list[np.ndarray] = []
    pans: list[np.ndarray] = []

    for index, patch_dir in enumerate(patch_dirs, start=1):
        ref, y, pan = load_patch(patch_dir)
        bicubic = bicubic_up(y, ref.shape[0], ref.shape[1])
        print(f"[{index}/{len(patch_dirs)}] {patch_dir.name}")
        pred1 = pred1_by_name[patch_dir.name] if pred1_by_name is not None else infer(model1, y, pan, stage1_config[dataset_key]["max_value"], device)
        pred2 = pred2_by_name[patch_dir.name] if pred2_by_name is not None else infer(model2, y, pan, max_value, device)
        pred3 = pred3_by_name[patch_dir.name] if pred3_by_name is not None else None
        for prediction in (pred1, pred2, pred3):
            if prediction is not None and prediction.shape != ref.shape:
                raise ValueError(f"{patch_dir.name} 예측 shape가 참조와 일치하지 않습니다.")
        lrs.append(y)
        refs.append(ref)
        bics.append(bicubic)
        s1s.append(pred1)
        s2s.append(pred2)
        if pred3 is not None:
            s3s.append(pred3)
        pans.append(pan)

    data = {
        "ref": make_mosaic(refs),
        "lr": make_mosaic(lrs),
        "bicubic": make_mosaic(bics),
        "stage1": make_mosaic(s1s),
        "stage2": make_mosaic(s2s),
        "pan": make_mosaic(pans),
    }
    if s3s:
        data["stage3"] = make_mosaic(s3s)

    rgb_indices = [dataset_config[key] for key in ("R", "G", "B")]
    dataset_config["display_limits"] = np.percentile(data["ref"][:, :, rgb_indices], (2, 98), axis=(0, 1))
    dataset_config["display_patches"] = ", ".join(selected)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    save_rgb_comparison(output_dir, data, dataset_config, args.rgb_scale, args.stage1_label, args.stage2_label, args.stage3_label)
    save_mae_maps(output_dir, data, args.stage1_label, args.stage2_label, args.stage3_label)
    save_band_mae(output_dir, data, args.stage1_label, args.stage2_label, args.stage3_label)
    save_crop_comparison(output_dir, data, dataset_config, args.rgb_scale, args.stage1_label, args.stage2_label, args.stage3_label)
    print("Wrote:")
    for name in ("rgb_comparison.png", "mae_maps.png", "band_mae.png", "crop_comparison.png"):
        print(f"- {output_dir / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
