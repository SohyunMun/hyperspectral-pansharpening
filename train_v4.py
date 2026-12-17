"""
HyperTransformer 통합 학습 스크립트 v4  (Stage 3 Fine-tuning)
변경 사항 (v3 대비):
  - --finetune 플래그: epoch 리셋 + best_psnr 유지 (Stage3 진입용)
  - SWA (Stochastic Weight Averaging): swa_start epoch부터 weight 평균 누적,
    학습 완료 후 BN 통계 갱신 및 최종 검증 -> best_model_swa.pth 저장
  - iter_size 증가(config): effective batch size 확대

사용법:
  # Stage 3 진입 (Stage 2 best_model.pth에서 fine-tuning)
  python train_v4.py --config configs/config_HIST_v4.json
      --resume Experiments/HSIT_v3/botswana4_dataset/N_modules(8)/best_model.pth
      --finetune

  # 중단 후 재개
  python train_v4.py --config configs/config_HIST_v4.json
      --resume Experiments/HSIT_v4/botswana4_dataset/N_modules(8)/checkpoint_latest.pth
"""

import os
import sys
import argparse
import json
import shutil
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import torchvision
import torch.nn.functional as F
from torch.autograd import Variable
from torch.optim.swa_utils import AveragedModel
from torch.utils.tensorboard import SummaryWriter
from scipy.io import savemat

from dataloaders.HSI_datasets import *
from utils.helpers import initialize_weights_new, make_patches
from models.models import MODELS
from utils.metrics import cross_correlation, SAM, RMSE, ERGAS, PSNR
from utils.vgg_perceptual_loss import VGGPerceptualLoss, VGG19
from utils.spatial_loss import Spatial_Loss
from utils.checkpoints import load_for_training, read_checkpoint, restore_training_state
from utils.training import (load_config, normalized_reconstruction, require_finite_loss,
                            validate_vgg_slices, vgg_rgb)

warnings.filterwarnings('ignore', message="reduction='elementwise_mean' is deprecated")
warnings.filterwarnings('ignore', category=UserWarning, module='torch.optim.lr_scheduler')

__dataset__ = {
    "pavia_dataset":     pavia_dataset,
    "botswana_dataset":  botswana_dataset,
    "chikusei_dataset":  chikusei_dataset,
    "botswana4_dataset": botswana4_dataset,
}


# ──────────────────────────────────────────────
# 유틸
# ──────────────────────────────────────────────

def ensure_dir(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)


def fmt_time(seconds):
    if seconds < 60:    return f"{int(seconds)}s"
    if seconds < 3600:  return f"{int(seconds//60)}m {int(seconds%60)}s"
    if seconds < 86400: return f"{int(seconds//3600)}h {int((seconds%3600)//60)}m"
    return f"{int(seconds//86400)}d {int((seconds%86400)//3600)}h {int((seconds%3600)//60)}m"


# ──────────────────────────────────────────────
# ERGAS 버그 수정 버전 (1/beta, v2의 1/beta^2 수정)
# ──────────────────────────────────────────────

# ──────────────────────────────────────────────
# Backbone freeze / unfreeze
# ──────────────────────────────────────────────

BACKBONE_KEYS = ('SFE', 'LFE_HSI', 'LFE_PAN')


def set_backbone_grad(model, requires_grad: bool):
    frozen = unfrozen = 0
    for name, param in model.named_parameters():
        if name.removeprefix("module.").split(".")[0] in BACKBONE_KEYS:
            param.requires_grad = requires_grad
            if requires_grad: unfrozen += 1
            else:             frozen   += 1
    if requires_grad:
        print(f"  backbone 동결 해제: {unfrozen}개 파라미터 학습 재개")
    else:
        print(f"  backbone 동결: {frozen}개 파라미터 고정")


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ──────────────────────────────────────────────
# SWA: BN 통계 수동 갱신
# torch.optim.swa_utils.update_bn은 단일 텐서 입력을 가정하므로
# (MS, PAN) 쌍을 받는 모델에 맞게 직접 구현
# ──────────────────────────────────────────────

def update_bn_custom(train_loader, swa_model, device):
    swa_model.train()
    for m in swa_model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.running_mean.zero_()
            m.running_var.fill_(1)
            m.num_batches_tracked.zero_()
    with torch.no_grad():
        for _, MS, PAN, _ in train_loader:
            MS  = MS.float().to(device)
            PAN = PAN.float().to(device)
            swa_model(MS, PAN)


# ──────────────────────────────────────────────
# 체크포인트 저장
# ──────────────────────────────────────────────

def save_checkpoint(epoch, model, optimizer, scheduler, best_psnr, is_best, path,
                    swa_model=None, swa_best_psnr=None):
    ckpt = {
        'epoch':                epoch,
        'model_state_dict':     model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_psnr':            best_psnr,
    }
    torch.save(ckpt, os.path.join(path, 'checkpoint_latest.pth'))

    if is_best:
        best_path = os.path.join(path, 'best_model.pth')
        torch.save(ckpt, best_path)
        print(f"  [OK] Best model 저장 (PSNR: {best_psnr:.4f} dB) -> {best_path}")

    # SWA 모델 중간 체크포인트 (module.state_dict로 내부 파라미터 저장)
    if swa_model is not None:
        swa_ckpt = {
            'epoch':            epoch,
            'model_state_dict': swa_model.module.state_dict(),
            'best_psnr':        swa_best_psnr if swa_best_psnr is not None else 0.0,
        }
        torch.save(swa_ckpt, os.path.join(path, 'checkpoint_swa.pth'))


# ──────────────────────────────────────────────
# 체크포인트 로드
# ──────────────────────────────────────────────

def load_checkpoint(resume_path, model, optimizer, scheduler, config,
                    reset_epoch=False, finetune=False):
    print(f"\n체크포인트 로드: {resume_path}")
    raw = read_checkpoint(resume_path)

    if isinstance(raw, dict) and 'model_state_dict' in raw:
        start_epoch = raw.get('epoch', 0) + 1
        best_psnr   = raw.get('best_psnr', 0.0)
        resume_type = 'full'
    else:
        start_epoch = 1
        best_psnr   = 0.0
        resume_type = 'weights_only'

    missing, unexpected = load_for_training(model, raw, config, reset_epoch=reset_epoch)
    print(f"  로드 완료: missing={len(missing)}개, unexpected={len(unexpected)}개")

    if finetune:
        # Stage 3 진입: epoch 리셋, best_psnr 유지, optimizer는 새로 시작
        print(f"  --finetune: epoch -> 1, best_psnr 유지 ({best_psnr:.4f}), optimizer 새로 시작")
        start_epoch = 1
        # best_psnr은 이전 stage best를 그대로 유지 (이 값을 넘어야 저장)
    elif reset_epoch:
        start_epoch, best_psnr = 1, 0.0
    elif resume_type == "full":
        restore_training_state(raw, optimizer, scheduler, start_epoch - 1)

    print(f"  재개 epoch: {start_epoch}  |  Best PSNR: {best_psnr:.4f}")
    return start_epoch, best_psnr


# ──────────────────────────────────────────────
# 학습 루프
# ──────────────────────────────────────────────

def train_one_epoch(epoch, model, train_loader, optimizer, criterion,
                    config, vggnet, Spatial_loss, writer):
    ds_cfg = config[config["train_dataset"]]
    model.train()
    optimizer.zero_grad()
    total_loss = 0.0
    t0 = time.time()

    for i, batch in enumerate(train_loader):
        _, MS, PAN, ref = batch

        if config["trainer"]["is_small_patch_train"]:
            MS,  _ = make_patches(MS,  patch_size=config["trainer"]["patch_size"])
            PAN, _ = make_patches(PAN, patch_size=config["trainer"]["patch_size"])
            ref, _ = make_patches(ref, patch_size=config["trainer"]["patch_size"])

        MS  = Variable(MS.float().cuda())
        PAN = Variable(PAN.float().cuda())
        out     = model(MS, PAN)
        outputs = out["pred"]

        target = ref.to(device=outputs.device, dtype=outputs.dtype)
        if ds_cfg["Normalized_L1"]:
            loss = normalized_reconstruction(criterion, outputs, target)
        else:
            loss = criterion(outputs, target)

        if ds_cfg["VGG_Loss"]:
            pred_rgb = vgg_rgb(outputs, ds_cfg)
            ref_rgb = vgg_rgb(target, ds_cfg)
            loss += ds_cfg["VGG_Loss_F"] * VGGPerceptualLoss(pred_rgb, ref_rgb, vggnet)

        if ds_cfg["Transfer_Periferal_Loss"]:
            loss += ds_cfg["Transfer_Periferal_Loss_F"] * out["tp_loss"].mean()

        if ds_cfg["Spatial_Loss"]:
            loss += ds_cfg["Spatial_Loss_F"] * Spatial_loss(target, outputs)

        if ds_cfg["multi_scale_loss"]:
            f = ds_cfg["multi_scale_loss_F"]
            loss += f     * criterion(target, out["x13"])
            loss += 2 * f * criterion(target, out["x23"])

        require_finite_loss(loss, epoch, i + 1)
        loss.backward()

        if (i + 1) % config["trainer"]["iter_size"] == 0 or i == len(train_loader) - 1:
            optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item()

        n = len(train_loader)
        if (i + 1) % max(1, n // 4) == 0 or i == n - 1:
            elapsed = time.time() - t0
            eta = elapsed / (i + 1) * (n - i - 1)
            print(f"  [{i+1:3d}/{n}] Loss: {loss.item():.5f} | "
                  f"경과: {fmt_time(elapsed)} | ETA: {fmt_time(eta)}")

    avg_loss = total_loss / len(train_loader)
    writer.add_scalar('Loss/train', avg_loss, epoch)
    return avg_loss, time.time() - t0


# ──────────────────────────────────────────────
# 검증 루프
# ──────────────────────────────────────────────

def validate(epoch, model, test_loader, criterion, config, writer, tag='Test'):
    ds_cfg = config[config["train_dataset"]]
    model.eval()
    cc = sam = rmse = ergas = psnr = test_loss = 0.0
    pred_dic = {}
    t0 = time.time()

    with torch.no_grad():
        for batch in test_loader:
            img_dict, MS, PAN, ref = batch

            if config["trainer"]["is_small_patch_train"]:
                MS,  uf = make_patches(MS,  patch_size=config["trainer"]["patch_size"])
                PAN, _  = make_patches(PAN, patch_size=config["trainer"]["patch_size"])
                ref, _  = make_patches(ref, patch_size=config["trainer"]["patch_size"])

            MS  = MS.float().cuda()
            PAN = PAN.float().cuda()
            ref = ref.float().cuda()

            out     = model(MS, PAN)
            outputs = out["pred"]

            test_loss += criterion(outputs, ref).item()
            outputs = torch.clamp(outputs, 0, 1)
            outputs = torch.round(outputs * ds_cfg["max_value"])
            ref_r   = torch.round(ref * ds_cfg["max_value"])

            key = img_dict["imgs"][0].split("/")[-1][:-4] + "_pred"
            pred_dic[key] = outputs.squeeze(0).permute(1, 2, 0).cpu().numpy()

            cc    += cross_correlation(outputs, ref_r)
            sam   += SAM(outputs, ref_r)
            rmse  += RMSE(outputs / torch.max(ref_r), ref_r / torch.max(ref_r))

            beta   = torch.tensor(ds_cfg["HR_size"] / ds_cfg["LR_size"]).cuda()
            ergas += ERGAS(outputs, ref_r, beta)
            psnr  += PSNR(outputs, ref_r)

    n = len(test_loader)
    metrics = {
        "loss":  float(test_loss / n),
        "cc":    float(cc / n),
        "sam":   float(sam / n),
        "rmse":  float(rmse / n),
        "ergas": float(ergas / n),
        "psnr":  float(psnr / n),
    }

    for k, v in metrics.items():
        if k != "loss":
            writer.add_scalar(f'{tag}/{k.upper()}', v, epoch)
    writer.add_scalar(f'{tag}/Loss', metrics["loss"], epoch)

    return metrics, pred_dic, time.time() - t0


# ──────────────────────────────────────────────
# 메인
# ──────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='HyperTransformer Stage3 Fine-tuning v4')
    parser.add_argument('-c', '--config',  default='configs/config_HIST_v4.json', type=str)
    parser.add_argument('-r', '--resume',  default=None, type=str)
    parser.add_argument('--reset_epoch', action='store_true',
                        help='Stage1->Stage2 전환: epoch=1, best_psnr=0')
    parser.add_argument('--finetune', action='store_true',
                        help='Stage3 진입: epoch=1, best_psnr 유지, optimizer 새로 시작')
    parser.add_argument("--data-dir", help="train.txt / val.txt가 있는 데이터 경로")
    parser.add_argument("--output-dir", help="기본 Experiments 경로 대신 사용할 실행 경로")
    args = parser.parse_args()

    config = load_config(args.config, args.data_dir)
    torch.backends.cudnn.benchmark = True
    np.random.seed(42)
    torch.manual_seed(42)

    ds_key = config["train_dataset"]
    ds_cfg = config[ds_key]

    FREEZE_EPOCHS = config["trainer"].get("freeze_backbone_epochs", 0)
    SWA_START     = config["trainer"].get("swa_start", None)
    SWA_LR        = config["trainer"].get("swa_lr", 1e-6)

    print("\n설정 검증 중...")
    validate_vgg_slices(config, ds_key)

    if not torch.cuda.is_available():
        raise RuntimeError("이 학습 스크립트는 CUDA 장치가 필요합니다.")
    model = MODELS[config["model"]](config)
    n_gpu = torch.cuda.device_count()
    if n_gpu > 1:
        print(f"Multi-GPU ({n_gpu}개)")
        model = nn.DataParallel(model).cuda()
    else:
        print("Single GPU")
        model.cuda()

    optimizer = optim.Adam(
        model.parameters(),
        lr=config["optimizer"]["args"]["lr"],
        weight_decay=config["optimizer"]["args"]["weight_decay"]
    )

    sched_type = config["optimizer"].get("scheduler", "StepLR")
    if sched_type == "ReduceLROnPlateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max',
            factor=config["optimizer"].get("factor", 0.5),
            patience=config["optimizer"].get("patience", 50),
            min_lr=config["optimizer"].get("min_lr", 1e-8),
        )
    else:
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=config["optimizer"]["step_size"],
            gamma=config["optimizer"]["gamma"]
        )

    # SWA 모델 초기화 (swa_start가 설정된 경우)
    swa_model      = None
    swa_best_psnr  = 0.0
    if SWA_START is not None:
        swa_model = AveragedModel(model)
        print(f"  SWA 활성화: epoch {SWA_START}부터 weight 평균 누적 (swa_lr={SWA_LR:.0e})")

    if args.resume:
        start_epoch, best_psnr = load_checkpoint(
            args.resume, model, optimizer, scheduler, config,
            reset_epoch=args.reset_epoch, finetune=args.finetune
        )
        if args.reset_epoch:
            start_epoch = 1
            best_psnr   = 0.0
            if FREEZE_EPOCHS > 0:
                print(f"\n  처음 {FREEZE_EPOCHS} epoch: backbone 동결")
                set_backbone_grad(model, False)
                print(f"  학습 파라미터 수: {count_trainable(model):,}개")
        else:
            if FREEZE_EPOCHS > 0 and start_epoch <= FREEZE_EPOCHS:
                set_backbone_grad(model, False)
    else:
        initialize_weights_new(model)
        start_epoch = 1
        best_psnr   = 0.0
        print("가중치 랜덤 초기화")

    train_loader = data.DataLoader(
        __dataset__[ds_key](config, is_train=True, want_DHP_MS_HR=config["is_DHP_MS"]),
        batch_size=config["train_batch_size"],
        num_workers=config["num_workers"],
        shuffle=True,
        pin_memory=True,
    )
    test_loader = data.DataLoader(
        __dataset__[ds_key](config, is_train=False, want_DHP_MS_HR=config["is_DHP_MS"]),
        batch_size=config["val_batch_size"],
        num_workers=config["num_workers"],
        shuffle=False,
        pin_memory=True,
    )

    criterion = torch.nn.L1Loss(reduction='mean') \
                if ds_cfg["loss_type"] == "L1" \
                else torch.nn.MSELoss(reduction='mean')

    vggnet = None
    if ds_cfg["VGG_Loss"]:
        vggnet = torch.nn.DataParallel(VGG19()).cuda()

    Spatial_loss = None
    if ds_cfg["Spatial_Loss"]:
        Spatial_loss = Spatial_Loss(in_channels=ds_cfg["spectral_bands"]).cuda()

    PATH = args.output_dir or f"./Experiments/{config['experim_name']}/{ds_key}/N_modules({config['N_modules']})"
    os.makedirs(PATH, exist_ok=True)
    writer = SummaryWriter(log_dir=PATH)
    shutil.copy2(args.config, PATH)

    with open(os.path.join(PATH, "model_summary.txt"), 'w') as f:
        f.write(str(model))

    total_epochs = config["trainer"]["total_epochs"]

    print(f"\n{'='*65}")
    print(f"학습 시작: {config['model']} / {ds_key}  [v4 - Stage3 Fine-tuning]")
    print(f"  Epoch: {start_epoch} ~ {total_epochs}")
    print(f"  Train: {len(train_loader.dataset)}개  Val: {len(test_loader.dataset)}개")
    print(f"  LR: {optimizer.param_groups[0]['lr']:.2e}  Batch: {config['train_batch_size']}"
          f"  iter_size: {config['trainer']['iter_size']} (effective batch: "
          f"{config['train_batch_size'] * config['trainer']['iter_size']})")
    print(f"  Augmentation: {ds_cfg['augmentation']}")
    print(f"  Backbone freeze: {FREEZE_EPOCHS} epoch")
    print(f"  Scheduler: {sched_type}" +
          (f"  (patience={config['optimizer'].get('patience',50)}, "
           f"min_lr={config['optimizer'].get('min_lr',1e-8):.0e})"
           if sched_type == "ReduceLROnPlateau" else
           f"  (step={config['optimizer']['step_size']}, gamma={config['optimizer']['gamma']})"))
    if SWA_START:
        print(f"  SWA: epoch {SWA_START}부터 시작, 학습 완료 후 BN 갱신 및 최종 검증")
    print(f"  ERGAS: 1/beta 수정 버전")
    print(f"  저장 경로: {PATH}")
    print(f"{'='*65}\n")

    recent_times = []

    for epoch in range(start_epoch, total_epochs + 1):

        if FREEZE_EPOCHS > 0 and epoch == FREEZE_EPOCHS + 1:
            print(f"\n{'='*65}")
            print(f"  Epoch {epoch}: backbone 동결 해제 -> 전체 파라미터 학습")
            set_backbone_grad(model, True)
            print(f"  학습 파라미터 수: {count_trainable(model):,}개")
            print(f"{'='*65}")

        swa_active = SWA_START is not None and epoch >= SWA_START
        swa_tag    = "  [SWA 누적 중]" if swa_active else ""

        print(f"\n{'='*65}")
        print(f"Epoch [{epoch}/{total_epochs}]  LR: {optimizer.param_groups[0]['lr']:.2e}{swa_tag}"
              + (f"  [backbone 동결]" if FREEZE_EPOCHS > 0 and epoch <= FREEZE_EPOCHS else ""))
        print(f"{'='*65}")

        t_epoch = time.time()

        avg_loss, train_time = train_one_epoch(
            epoch, model, train_loader, optimizer, criterion,
            config, vggnet, Spatial_loss, writer
        )

        # SWA: 지정 epoch부터 averaged model에 파라미터 누적
        if swa_active:
            swa_model.update_parameters(model)

        if sched_type != "ReduceLROnPlateau":
            scheduler.step()

        test_time = 0
        if epoch % config["trainer"]["test_freq"] == 0:
            print(f"\n  검증 중...")
            metrics, pred_dic, test_time = validate(
                epoch, model, test_loader, criterion, config, writer
            )
            print(f"  CC={metrics['cc']:.4f}  SAM={metrics['sam']:.4f}  "
                  f"RMSE={metrics['rmse']:.5f}  ERGAS={metrics['ergas']:.4f}  "
                  f"PSNR={metrics['psnr']:.4f} dB")

            if sched_type == "ReduceLROnPlateau":
                prev_lr = optimizer.param_groups[0]['lr']
                scheduler.step(metrics["psnr"])
                new_lr = optimizer.param_groups[0]['lr']
                if new_lr < prev_lr:
                    print(f"  ReduceLROnPlateau: LR {prev_lr:.2e} -> {new_lr:.2e}")

            is_best = metrics["psnr"] > best_psnr
            if is_best:
                best_psnr = metrics["psnr"]
                with open(os.path.join(PATH, "best_metrics.json"), "w") as f:
                    json.dump(metrics, f, indent=2)
                savemat(os.path.join(PATH, "final_prediction.mat"), pred_dic)

            save_checkpoint(epoch, model, optimizer, scheduler, best_psnr, is_best, PATH,
                            swa_model=swa_model if swa_active else None,
                            swa_best_psnr=swa_best_psnr)
        else:
            save_checkpoint(epoch, model, optimizer, scheduler, best_psnr, False, PATH,
                            swa_model=swa_model if swa_active else None,
                            swa_best_psnr=swa_best_psnr)

        epoch_time = time.time() - t_epoch
        recent_times.append(epoch_time)
        avg_t = np.mean(recent_times[-20:])
        eta   = avg_t * (total_epochs - epoch)

        print(f"\n  Epoch 시간: {fmt_time(epoch_time)} "
              f"(학습: {fmt_time(train_time)}, 검증: {fmt_time(test_time)})")
        print(f"  진행: {epoch}/{total_epochs} ({epoch/total_epochs*100:.1f}%)  "
              f"ETA: {fmt_time(eta)}")
        print(f"  Best PSNR: {best_psnr:.4f} dB")

    # ──────────────────────────────────────────────
    # SWA 최종 처리: BN 갱신 + 검증 + 저장
    # ──────────────────────────────────────────────
    if swa_model is not None:
        print(f"\n{'='*65}")
        print(f"SWA 최종 처리")
        print(f"  BN 통계 갱신 중 (train set 전체 forward pass)...")
        update_bn_custom(train_loader, swa_model, device=torch.device('cuda'))

        print(f"  SWA 모델 검증 중...")
        swa_metrics, swa_pred_dic, _ = validate(
            total_epochs, swa_model, test_loader, criterion, config, writer, tag='SWA'
        )
        print(f"  [SWA] CC={swa_metrics['cc']:.4f}  SAM={swa_metrics['sam']:.4f}  "
              f"RMSE={swa_metrics['rmse']:.5f}  ERGAS={swa_metrics['ergas']:.4f}  "
              f"PSNR={swa_metrics['psnr']:.4f} dB")

        swa_psnr = swa_metrics['psnr']
        swa_path = os.path.join(PATH, 'best_model_swa.pth')
        swa_ckpt = {
            'epoch':            total_epochs,
            'model_state_dict': swa_model.module.state_dict(),
            'best_psnr':        swa_psnr,
        }
        torch.save(swa_ckpt, swa_path)
        print(f"  SWA 모델 저장 -> {swa_path}")

        if swa_psnr > best_psnr:
            best_psnr = swa_psnr
            with open(os.path.join(PATH, "best_metrics.json"), "w") as f:
                json.dump(swa_metrics, f, indent=2)
            savemat(os.path.join(PATH, "final_prediction_swa.mat"), swa_pred_dic)
            print(f"  [OK] SWA 모델이 base 모델을 능가 -> best_metrics.json 갱신")
        else:
            print(f"  Base 모델 PSNR({best_psnr:.4f}) ≥ SWA PSNR({swa_psnr:.4f})")
        print(f"{'='*65}")

    print(f"\n{'='*65}")
    print(f"학습 완료! Best PSNR: {best_psnr:.4f} dB")
    print(f"{'='*65}\n")
    writer.close()
