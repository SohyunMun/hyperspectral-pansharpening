"""기존 전체 체크포인트와 state_dict를 같은 방식으로 읽습니다."""

from collections.abc import Mapping
from pathlib import Path
from zipfile import is_zipfile

import torch


def read_checkpoint(path):
    path = Path(path)
    return torch.load(path, map_location="cpu", weights_only=True, mmap=is_zipfile(path))


def apply_checkpoint(model, checkpoint, *, stage1_transfer=False):
    """DataParallel 접두사를 정리하고 일치하지 않는 가중치를 검사합니다."""
    state = checkpoint.get("model_state_dict", checkpoint)
    if not isinstance(state, Mapping) or not state:
        raise ValueError("체크포인트에 model_state_dict 또는 가중치가 필요합니다.")
    target = model.module if isinstance(model, torch.nn.DataParallel) else model
    normalized = {key.removeprefix("module."): value for key, value in state.items()}
    if len(normalized) != len(state):
        raise ValueError("DataParallel 접두사를 제거한 뒤 가중치 키가 중복됩니다.")
    if not stage1_transfer:
        return target.load_state_dict(normalized, strict=True)

    # HSIT_PRE에서 HSIT로 전달할 때만 추가 레이어의 누락을 허용합니다.
    target_state = target.state_dict()
    backbone = {key for key in target_state if key.split(".")[0] in ("SFE", "LFE_HSI", "LFE_PAN")}
    unexpected = normalized.keys() - target_state.keys()
    missing_backbone = backbone - normalized.keys()
    if unexpected or missing_backbone or not backbone:
        raise ValueError(f"Stage 1 전이 실패. 예상 외 키 {len(unexpected)}개, "
                         f"누락된 백본 키 {len(missing_backbone)}개")
    return target.load_state_dict(normalized, strict=False)


def load_for_training(model, checkpoint, config, *, reset_epoch=False):
    state = checkpoint.get("model_state_dict", checkpoint)
    is_pretrained_backbone = not any(key.removeprefix("module.").startswith("VGG_LFE_")
                                    for key in state)
    return apply_checkpoint(model, checkpoint, stage1_transfer=(
        reset_epoch and config["model"] == "HSIT" and is_pretrained_backbone
    ))


def restore_training_state(checkpoint, optimizer, scheduler, epoch):
    """저장된 옵티마이저와 스케줄러의 진행 위치를 함께 복원합니다."""
    if "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    state = checkpoint.get("scheduler_state_dict")
    if state:
        is_plateau = isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)
        if is_plateau != ("mode" in state):
            raise ValueError("재개 스케줄러 설정이 체크포인트와 일치하지 않습니다.")
        scheduler.load_state_dict(state)
    elif isinstance(scheduler, torch.optim.lr_scheduler.StepLR):
        # 오래된 저장 형식에서만 closed-form StepLR 위치를 복원합니다.
        scheduler.last_epoch = epoch
        rates = [base * scheduler.gamma ** (epoch // scheduler.step_size)
                 for base in scheduler.base_lrs]
        for group, rate in zip(optimizer.param_groups, rates):
            group["lr"] = rate
        scheduler._last_lr = rates
