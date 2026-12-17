"""기존 체크포인트로 한 분할 또는 지정한 개수의 패치를 평가합니다."""

import argparse
from itertools import islice
import json
import math
from pathlib import Path
import sys

# 도구를 파일 경로로 직접 실행할 때도 같은 모듈을 사용합니다.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from train import __dataset__
from models.models import MODELS
from utils.checkpoints import apply_checkpoint, read_checkpoint
from utils.metrics import evaluate_pair, historical_metrics
from utils.training import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", help="train.txt 및 val.txt를 포함하는 디렉터리")
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--protocol", choices=("standard", "historical", "legacy"), default="standard")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit는 양수여야 합니다.")
    config = load_config(args.config, args.data_dir)
    config["vgg_feature_pretrained"] = False
    key = config["train_dataset"]
    dataset_cfg = config[key]
    data = __dataset__[key](config, is_train=args.split == "train",
                            want_DHP_MS_HR=config["is_DHP_MS"])
    data.augmentation = False
    if not len(data):
        parser.error("분할 목록에 패치가 없습니다.")
    model = MODELS[config["model"]](config)
    checkpoint = read_checkpoint(args.checkpoint)
    apply_checkpoint(model, checkpoint)
    model = model.to(args.device).eval()
    loader = torch.utils.data.DataLoader(data, batch_size=1, num_workers=0)
    rows = []
    with torch.inference_mode():
        for _, lr, pan, reference in islice(loader, args.limit):
            pred = model(lr.float().to(args.device), pan.float().to(args.device))["pred"].cpu()
            pred = pred.clamp(0, 1)
            reference = reference.float()
            if args.protocol == "standard":
                scores = evaluate_pair(pred, reference, data_range=1, beta=dataset_cfg["factor"])
            else:
                scale = dataset_cfg["max_value"]
                scores = historical_metrics((pred * scale).round(), (reference * scale).round(),
                                            beta=dataset_cfg["factor"],
                                            legacy=args.protocol == "legacy")
            rows.append({key: float(value) for key, value in scores.items()})
    summary = {}
    for metric in rows[0]:
        values = [row[metric] for row in rows if not math.isnan(row[metric])]
        mean = sum(values) / len(values) if values else None
        summary[metric] = {"value": "Infinity" if mean == math.inf else
                           "-Infinity" if mean == -math.inf else mean,
                           "defined_patches": len(values)}
    print(json.dumps({"protocol": args.protocol, "split": args.split, "patches": len(rows),
                      "checkpoint_epoch": checkpoint.get("epoch"), "metrics": summary},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
