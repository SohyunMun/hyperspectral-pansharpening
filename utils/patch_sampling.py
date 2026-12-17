"""한 장면의 원본 패치 좌표를 기준으로 공간 중복을 집계합니다."""

import argparse
import csv
import json

import numpy as np


def spatial_overlap(train, val):
    """(row, col, size) 목록 사이에서 교차하는 원본 픽셀과 패치를 셉니다."""
    groups = [list(train), list(val)]
    all_patches = groups[0] + groups[1]
    if not all_patches or any(min(r, c) < 0 or n <= 0 for r, c, n in all_patches):
        raise ValueError("0-based 좌표와 양의 패치 크기가 필요합니다.")
    rows = sorted({edge for r, _, n in all_patches for edge in (r, r + n)})
    cols = sorted({edge for _, c, n in all_patches for edge in (c, c + n)})
    row_index = {coord: i for i, coord in enumerate(rows)}
    col_index = {coord: i for i, coord in enumerate(cols)}

    def slices(patch):
        row, col, size = patch
        return (slice(row_index[row], row_index[row + size]),
                slice(col_index[col], col_index[col + size]))

    masks = []
    for patches in groups:
        cover = np.zeros((len(rows) - 1, len(cols) - 1), dtype=bool)
        for patch in patches:
            cover[slices(patch)] = True
        masks.append(cover)
    overlap = masks[0] & masks[1]
    pixel_area = np.multiply.outer(np.diff(rows), np.diff(cols))
    result = {
        "identical_coordinates": len(set(groups[0]) & set(groups[1])),
        "overlap_pixels": int(pixel_area[overlap].sum()),
    }
    for split, patches in zip(("train", "val"), groups):
        affected = sum(bool(overlap[slices(patch)].any()) for patch in patches)
        result[f"{split}_count"] = len(patches)
        result[f"{split}_overlap_count"] = affected
        result[f"{split}_overlap_ratio"] = affected / len(patches) if patches else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coordinates")
    args = parser.parse_args()
    groups = {"train": [], "val": []}
    with open(args.coordinates, encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            groups[row["split"]].append(tuple(int(row[key]) for key in ("row", "col", "size")))
    print(json.dumps(spatial_overlap(groups["train"], groups["val"]), indent=2))


if __name__ == "__main__":
    main()
