"""Wald 방식으로 세 장면의 학습용 MAT 패치를 생성합니다."""

import argparse
from contextlib import contextmanager
import csv
from itertools import product
from pathlib import Path
import random

import h5py
import numpy as np
from scipy.io import loadmat, savemat
from scipy.ndimage import convolve1d

# 패치 크기, 밴드 수, 기본 stride, MAT 변수
DATASETS = {
    "pavia": (160, 102, 160, "pavia"),
    "botswana": (120, 145, 40, "Botswana"),
    "chikusei": (256, 128, 128, "chikusei"),
}
SCALE = 4
SIGMA = (SCALE**2 / (2 * 2.7725887)) ** 0.5


def gaussian_kernel_2d(kernel_size, sigma):
    """짝수 커널도 지정한 크기로 만들고 합을 1로 맞춥니다."""
    if not np.isfinite(sigma) or sigma <= 0 or any(n <= 0 for n in kernel_size):
        raise ValueError("커널 크기와 sigma는 유한한 양수여야 합니다.")
    axes = []
    for size in kernel_size:
        distances = np.arange(size) - (size - 1) / 2
        exponent = -(distances**2 - (distances**2).min()) / (2 * sigma**2)
        weights = np.exp(exponent)
        axes.append(weights / weights.sum())
    return np.outer(*axes)


def apply_blur_and_downsample(hsi, ratio=SCALE, kernel_size=(8, 8),
                              sigma=SIGMA, start_pos=(0, 0)):
    """HWC 패치를 순환 경계에서 흐리고 일정 간격으로 샘플링합니다."""
    hsi = np.asarray(hsi, dtype=np.float64)
    if hsi.ndim != 3 or not all(hsi.shape) or not np.isfinite(hsi).all():
        raise ValueError("HSI는 비어 있지 않은 유한 HWC 배열이어야 합니다.")
    if ratio < 1 or any(n % ratio for n in hsi.shape[:2]):
        raise ValueError("두 공간 차원은 다운샘플 배율의 배수여야 합니다.")
    if any(offset < 0 or offset >= ratio for offset in start_pos):
        raise ValueError("샘플링 오프셋은 [0, ratio) 범위여야 합니다.")
    kernel = gaussian_kernel_2d(kernel_size, sigma)
    # MATLAB imfilter의 기본 correlation은 짝수 커널에서 왼쪽 중심을 사용합니다.
    for axis, weights in enumerate((kernel.sum(axis=1), kernel.sum(axis=0))):
        hsi = convolve1d(hsi, weights, axis=axis, mode="wrap", origin=0)
    return hsi[start_pos[0]::ratio, start_pos[1]::ratio, :]


def pan_weights(bands, band_range=None):
    """전체 밴드 평균 또는 지정한 0-based 반열림 구간의 Hanning 가중치입니다."""
    if bands < 1:
        raise ValueError("밴드 수는 양수여야 합니다.")
    if band_range is None:
        return np.full(bands, 1 / bands)
    start, end = band_range
    if not 0 <= start < end <= bands or end - start < 3:
        raise ValueError("Hanning 구간에는 범위 안의 밴드가 3개 이상 필요합니다.")
    weights = np.zeros(bands)
    weights[start:end] = np.hanning(end - start)
    return weights / weights.sum()


def patch_coordinates(shape, patch_size, stride):
    """장면 안에 온전히 포함되는 패치 좌표를 행 우선으로 반환합니다."""
    height, width = shape
    if not 0 < patch_size <= min(shape) or stride < 1:
        raise ValueError("패치 크기나 stride가 올바르지 않습니다.")
    return list(product(range(0, height - patch_size + 1, stride),
                        range(0, width - patch_size + 1, stride)))


def split_names(names, train_ratio=0.8, seed=42):
    """전역 난수 상태에 영향을 주지 않고 패치 목록을 섞습니다."""
    names = list(names)
    split = int(len(names) * train_ratio)
    if not 0 < train_ratio < 1 or not 0 < split < len(names):
        raise ValueError("Train과 Validation에 각각 패치가 한 개 이상 필요합니다.")
    random.Random(seed).shuffle(names)
    return names[:split], names[split:]


@contextmanager
def open_scene(path, key, bands):
    """MAT v7.3에서는 CHW 순서의 HDF5 배열에서 패치만 읽습니다."""
    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as source:
            cube = source[key]
            if cube.ndim != 3 or cube.shape[0] != bands:
                raise ValueError(f"{key}의 HDF5 축은 (bands, width, height)여야 합니다.")
            yield cube.shape[:0:-1], lambda r, c, n: cube[:, c:c+n, r:r+n].transpose(2, 1, 0)
    else:
        cube = loadmat(path, variable_names=[key])[key]
        if cube.ndim != 3 or cube.shape[2] != bands:
            raise ValueError(f"{key}의 배열은 (height, width, {bands})여야 합니다.")
        yield cube.shape[:2], lambda r, c, n: cube[r:r+n, c:c+n, :]


def prepare_data(dataset, source, output, *, stride=None, seed=42, key=None):
    """새 출력 디렉터리에 MAT 파일, 분할 목록 및 원본 좌표를 기록합니다."""
    patch_size, bands, default_stride, default_key = DATASETS[dataset]
    prefix = "botswana4" if dataset == "botswana" else dataset
    digits = {"pavia": 2, "botswana": 3, "chikusei": 4}[dataset]
    if dataset == "pavia":
        # MATLAB 전처리의 1-based 1:100 평균을 유지합니다.
        weights = np.pad(pan_weights(100), (0, bands - 100))
    else:
        weights = pan_weights(bands, (7, 68) if dataset == "chikusei" else None)
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    with open_scene(source, key or default_key, bands) as (shape, read_patch):
        coordinates = patch_coordinates(shape, patch_size, default_stride if stride is None else stride)
        names = [f"{prefix}_{i:0{digits}d}" for i in range(1, len(coordinates)+1)]
        train, val = split_names(names, seed=seed)
        output.mkdir(parents=True, exist_ok=False)
        for name, (row, col) in zip(names, coordinates):
            ref = read_patch(row, col, patch_size)
            lr = apply_blur_and_downsample(ref)
            pan = ref @ weights
            folder = output / name
            folder.mkdir()
            savemat(folder / f"{name}.mat", {"ref": ref, "y": lr, "pan": pan})
        with (output / "coordinates.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["patch", "row", "col", "size", "split"])
            train_set = set(train)
            writer.writerows((name, row, col, patch_size, "train" if name in train_set else "val")
                             for name, (row, col) in zip(names, coordinates))
        for split, entries in (("train", train), ("val", val)):
            (output / f"{split}.txt").write_text("\n".join(entries) + "\n", encoding="utf-8")
    return len(train), len(val)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--key", help="MAT 배열명")
    parser.add_argument("--stride", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        train, val = prepare_data(args.dataset, args.input, args.output,
                                  stride=args.stride, seed=args.seed, key=args.key)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Train {train}개, Validation {val}개")


if __name__ == "__main__":
    main()
