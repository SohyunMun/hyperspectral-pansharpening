"""출처가 확인된 실험 기록에서 전체 정밀도의 CSV를 생성합니다."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


RESULTS = Path(__file__).resolve().parents[1] / "results"
KEYS = ("loss", "cc", "sam", "rmse", "ergas", "psnr", "mae")
COLUMNS = ("id", "dataset", "stage", "version", *KEYS, "ergas_version", "source_type", "source")


def collect_rows(metadata, scores, source_root=None):
    """실험 ID를 유일하게 유지하고 요청 시 원본의 값과 해시도 대조합니다."""
    identifiers = [entry["id"] for entry in metadata]
    if len(set(identifiers)) != len(identifiers) or set(identifiers) != scores.keys():
        raise ValueError("메타데이터 ID가 중복되었거나 지표의 ID와 일치하지 않습니다.")
    rows = []
    for entry in metadata:
        values = scores[entry["id"]]
        if any(type(value) not in (int, float) or not math.isfinite(value)
               for value in values.values()):
            raise ValueError(f"유한하지 않은 지표가 있습니다. {entry['id']}")
        if source_root is not None and entry["source_type"] == "original_json":
            raw = (source_root / entry["source"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != entry["source_sha256"] or json.loads(raw) != values:
                raise ValueError(f"원본 지표가 보존 값과 다릅니다. {entry['id']}")
            alias = entry.get("duplicate_metrics_source")
            if alias and json.loads((source_root / alias).read_bytes()) != values:
                raise ValueError(f"동일 실험의 복제 지표가 원본과 다릅니다. {entry['id']}")
        rows.append({field: values.get(field, entry.get(field)) for field in COLUMNS})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, help="선택 사항. 원본 연구 코드의 루트")
    parser.add_argument("--csv", type=Path, default=RESULTS / "experiment_metrics.csv")
    args = parser.parse_args()
    metadata = json.loads((RESULTS / "experiment_metadata.json").read_text(encoding="utf-8"))
    values = json.loads((RESULTS / "recorded_metrics.json").read_text(encoding="utf-8"))
    rows = collect_rows(metadata, values, args.source_root)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)}개 실험 → {args.csv}")


if __name__ == "__main__":
    main()
