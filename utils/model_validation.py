"""실제 가중치 없이 모델의 입력과 출력 계약을 확인합니다."""

import torch

from models.models import MODELS


def small_forward(model_name, bands=8):
    """작은 LR-HSI와 PAN으로 연구 모델의 출력 shape를 확인합니다."""
    config = {
        "train_dataset": "example", "is_DHP_MS": False, "N_modules": 4,
        "vgg_feature_pretrained": False,
        "example": {"spectral_bands": bands, "factor": 4, "LR_size": 4, "HR_size": 16,
                    "feature_sum": False},
    }
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = MODELS[model_name](config).eval()
        with torch.inference_mode():
            output = model(torch.rand(1, bands, 4, 4), torch.rand(1, 16, 16))["pred"]
    return tuple(output.shape), torch.isfinite(output).all().item()
