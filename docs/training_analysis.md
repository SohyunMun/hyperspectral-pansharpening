# 학습 안정화와 미세조정

기존 보고서의 환경은 Windows, RTX 3060 Laptop GPU 6 GB, PyTorch 2.4.0+cu124, Torchvision 0.19.0+cu124, Kornia 0.5.2였다. 이번 검증은 독립 환경의 Python 3.12.10, PyTorch 2.4.1+cu124, Torchvision 0.19.1+cu124, Kornia 0.5.2, NumPy 1.26.4, SciPy 1.17.1 및 h5py 3.16.0에서 실행했다. 2.4.0의 Windows DLL 로딩 오류는 2.4.1 패치 릴리스로 해결했다. [PyTorch 2.4.1 변경 사항](https://github.com/pytorch/pytorch/releases/tag/v2.4.1)

`train.py`는 보존된 v3 구현이다. `train_v2.py`는 Botswana 초기 조건이며 `train_v4.py`는 SWA를 포함한 미세조정 구현이다. 기존 gradient accumulation은 배치별 gradient를 합산하고 `iter_size` 또는 마지막 배치에서 optimizer를 갱신한다. 실험 설정과 실제 체크포인트는 [실험 메타데이터](../results/experiment_metadata.json)에 연결했다.

- Stage 1 Pavia 백본은 `python train.py --config configs/config_HSIT_PRE.json --data-dir DATA_DIR`로 설정한다.
- Stage 2 Botswana 전이는 `python train.py --config configs/config_HIST_v3.json --resume STAGE1_CHECKPOINT --reset_epoch --data-dir DATA_DIR`를 사용한다.
- Stage 3은 `python train_v4.py --config configs/config_HIST_v4.json --resume STAGE2_CHECKPOINT --finetune --data-dir DATA_DIR`를 사용한다. 로컬 v4 구현은 이전 best PSNR을 기준점으로 유지한다. Chikusei 서버 로그에는 best PSNR을 0으로 초기화한 동작이 남아 있다.
- 동일 모델을 재개할 때는 `--resume`만 사용한다. `--output-dir`로 결과 경로를 지정할 수 있다. 전체 학습 경로는 CUDA가 필요하다.

일반 체크포인트는 모델, optimizer, scheduler 상태를 저장하고 동일한 StepLR·ReduceLROnPlateau 상태를 복원한다. scheduler 정보가 없는 과거 체크포인트는 epoch에서 StepLR 학습률을 계산한다. 과거 ReduceLROnPlateau 체크포인트는 검증 손실 이력이 없으므로 스케줄러가 새 상태로 시작한다. 작은 CPU 모델의 저장·재개 결과는 연속 학습 결과와 일치하도록 회귀 검증했다. 이는 전체 HyperTransformer 학습의 재현 검증은 아니다.

SWA는 이력 전체를 재개할 수 있는 형식으로 저장되지 않는다. SWA 체크포인트에는 평균된 모델 파라미터와 best PSNR만 있고 평균 누적 수, SWA scheduler 상태는 없다. 학습 재개 경로도 base 체크포인트에서 새 `AveragedModel`을 초기화하므로 중단 시점까지 누적된 SWA 평균을 그대로 이어서 복원하지 못한다. 기존 실험에서 Chikusei SWA 검증은 BN 갱신 중 PAN 입력 누락으로 실패했으며, SWA 성능 개선을 확인하지 못했다.

VGG RGB 입력은 `[0:G]`, `[B:R]`, `[G:C]`의 밴드 평균이다. `B >= R`이면 두 번째 평균이 NaN이 된다. 학습 경로의 범위·밴드 수 검증이 이를 거부한다. NaN·Inf 손실은 epoch와 batch를 포함한 예외로 보고하며, 참조 최대값이 0인 normalized L1 밴드에서는 원래 스케일을 사용한다.

## Botswana 2단계 v2 → v3

| 설정 | v2 | v3 |
| --- | --- | --- |
| 학습률 | 5×10⁻⁶ | 1×10⁻⁵ |
| 스케줄러 | StepLR, 2,000 epoch, γ=0.5 | ReduceLROnPlateau, patience 100 평가 |
| Transfer Perceptual Loss 가중치 | 0.05 | 0.01 |
| 백본 동결 | 0 | 500 epoch |
| 검증 PSNR | 31.82 dB | 32.9498 dB |

v3 초기 보고서는 완만한 StepLR 계획을 서술하며 보존된 실행 Config에는 ReduceLROnPlateau가 있다. 여러 설정을 동시에 바꿨으므로 1.13 dB는 조합의 관찰 결과다. ERGAS 수정은 평가 보고에 적용된 변화다.

## 미세조정 결과

- **Botswana**는 Stage 2 v3에서 Stage 3 v4로 0.1116 dB 증가했다. 보존 가중치에는 best epoch 40, latest epoch 1741이 기록됐다. 주간보고서는 6과 1742를 기록한다. 불일치의 원인은 확인하지 못했다. 보존된 SWA 시작 설정은 3000이다. 보고서에서 별도로 언급한 augmentation 실험과 best 가중치의 대응도 확인하지 못했다.
- **Chikusei** Stage 3은 5000 epoch 계획에서 3000까지 진행됐다. best 34.6096 dB는 2980 epoch의 base 모델이다. 시작 가중치 경로는 Stage 2 best였으나 누락 292개와 예상 외 키 310개가 기록돼 실제 전이 성공 여부는 확인할 수 없다. 3000 epoch에서 SWA 경로에 진입한 뒤 서버의 단일 입력 `update_bn` 호출이 `X_PAN` 누락으로 실패했다. 로컬 v4의 두 입력 배치 정규화 갱신 함수는 유지했다. SWA 평가 성능은 확보되지 않았다.

![Chikusei Stage 3 검증 곡선](../results/figures/chikusei_stage3_validation.png)

논문 Table 1의 Botswana PSNR은 46.97 dB다. 논문은 120×120×145 참조 패치와 ×4 프로토콜을 기술한다. 개인 연구와 논문의 분할, 정규화, PAN 생성, 패치 추출, 지표 및 학습 조건을 일치시킨 실험은 확인되지 않았다. [CVPR 논문 Table 1](https://openaccess.thecvf.com/content/CVPR2022/papers/Bandara_HyperTransformer_A_Textural_and_Spectral_Feature_Fusion_Transformer_for_Pansharpening_CVPR_2022_paper.pdf#page=7)
