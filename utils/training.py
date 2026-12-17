"""학습 버전에서 공유하는 입력 검증과 손실 계산입니다."""

from pathlib import Path
import json
import math

import torch


DATASET_BANDS = {"pavia_dataset": 102, "botswana4_dataset": 145,
                 "botswana_dataset": 145, "chikusei_dataset": 128, "la_dataset": 140}


def rgb_ranges(dataset):
    """기존 VGG 채널 합성의 세 구간을 검사합니다."""
    red, green, blue, channels = (dataset[key] for key in ("R", "G", "B", "spectral_bands"))
    if not all(type(value) is int for value in (red, green, blue, channels)):
        raise ValueError("VGG RGB 밴드 경계는 정수여야 합니다.")
    if not (0 < green < channels and 0 <= blue < red <= channels):
        raise ValueError(f"빈 VGG RGB 구간입니다. B={blue}, R={red}, G={green}, bands={channels}")
    return (slice(0, green), slice(blue, red), slice(green, channels))


def validate_vgg_slices(config, dataset_key):
    if config[dataset_key].get("VGG_Loss", False):
        rgb_ranges(config[dataset_key])


def vgg_rgb(hsi, dataset):
    """유효한 NCHW HSI에서 세 구간의 밴드 평균을 구합니다."""
    ranges = rgb_ranges(dataset)
    if hsi.ndim != 4 or hsi.shape[1] != dataset["spectral_bands"]:
        raise ValueError("VGG RGB 입력의 NCHW shape 또는 밴드 수가 설정과 일치하지 않습니다.")
    return torch.cat([hsi[:, interval].mean(dim=1, keepdim=True) for interval in ranges], dim=1)


def normalized_reconstruction(criterion, prediction, reference):
    """참조가 0인 밴드에서는 원래 스케일로 손실을 계산합니다."""
    peak = reference.amax(dim=(2, 3), keepdim=True)
    scale = torch.where(peak == 0, 1, peak)
    return criterion(prediction / scale, reference / scale)


def require_finite_loss(loss, epoch, batch):
    if not torch.isfinite(loss).all().item():
        raise FloatingPointError(f"유한하지 않은 손실입니다. epoch={epoch}, batch={batch}")


def load_config(path, data_dir=None):
    """설정의 데이터 차원, 배율, 정규화 및 RGB 구간을 검사합니다."""
    with Path(path).open(encoding="utf-8-sig") as stream:
        config = json.load(stream)
    key = config.get("train_dataset")
    if key not in DATASET_BANDS or config.get("model") not in ("HSIT", "HSIT_PRE") or key not in config:
        raise ValueError("model 또는 train_dataset 설정이 올바르지 않습니다.")
    dataset = config[key]
    lr, hr, scale = (dataset[field] for field in ("LR_size", "HR_size", "factor"))
    if any(type(value) is not int or value <= 0 for value in (lr, hr, scale)):
        raise ValueError("LR_size, HR_size, factor는 양의 정수여야 합니다.")
    if hr != lr * scale or dataset["spectral_bands"] != DATASET_BANDS[key]:
        raise ValueError("HSI 패치 배율이나 밴드 수가 설정과 일치하지 않습니다.")
    if not math.isfinite(dataset["max_value"]) or dataset["max_value"] <= 0:
        raise ValueError("max_value는 유한한 양수여야 합니다.")
    if config["trainer"]["iter_size"] < 1 or config["val_batch_size"] != 1:
        raise ValueError("iter_size는 양수여야 하며 기존 검증 루프의 val_batch_size는 1입니다.")
    validate_vgg_slices(config, key)
    directory = Path(data_dir if data_dir is not None else dataset["data_dir"])
    if data_dir is None and not directory.is_absolute():
        directory = Path(path).resolve().parent / directory
    dataset["data_dir"] = directory.as_posix().rstrip("/") + "/"
    return config
