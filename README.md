# 하이퍼스펙트럴 이미지 팬샤프닝

[![검증](https://github.com/SohyunMun/hyperspectral-pansharpening/actions/workflows/validate.yml/badge.svg?branch=main)](https://github.com/SohyunMun/hyperspectral-pansharpening/actions/workflows/validate.yml)

**Hyperspectral Image Pansharpening with HyperTransformer**

2026년 1학기 전공 개별연구 프로젝트

낮은 공간 해상도의 하이퍼스펙트럴 영상(LR-HSI)과 높은 공간 해상도의 전정색 영상(PAN)을 융합해 고해상도 하이퍼스펙트럴 영상(HR-HSI)을 복원한다. CVPR 2022 HyperTransformer 구현을 기반으로 Pavia Center, Botswana, Chikusei의 Python 전처리, 단계별 학습, 학습 안정화 및 복원 평가를 수행했다.

**기술 스택** · Python, PyTorch, Torchvision, CUDA, NumPy, SciPy, h5py, Matplotlib, TensorBoard, Cross-Attention

```mermaid
flowchart LR
    A[원본 HSI] --> B[Python 패치 생성 및 Wald 전처리]
    B --> C[LR-HSI 및 PAN]
    B --> H[HR-HSI 참조]
    C --> D[1단계 백본]
    D --> E[2단계 HyperTransformer]
    E --> F[3단계 선택적 미세조정]
    E --> G[HR-HSI 복원]
    F --> G
    H --> I[검증 지표 및 영상 비교]
    G --> I
```

## 데이터 및 전처리

| 데이터셋 | 밴드 수 | HR → LR 패치 | 보존된 분할 |
| --- | ---: | --- | ---: |
| Pavia Center | 102 | 160² → 40² | 19 / 5 |
| Botswana | 145 | 120² → 30² | 108 / 28 |
| Chikusei | 128 | 256² → 64² | 244 / 62 |

MATLAB 전처리를 Python으로 옮겨 Gaussian blur, 4배 다운샘플링, PAN 합성 및 패치 분할을 구성했다. Botswana는 stride 40, Chikusei는 stride 128의 sliding window를 사용했다. Chikusei PAN은 밴드 `[7:68]`에 정규화한 Hanning 가중치를 적용한 합성 영상이다. [데이터 입력 및 이용 조건](data/README.md) · [전처리 및 지표 정의](docs/methodology.md)

## 모델 학습 및 개선

- **1단계**에서 `HSIT_PRE` 백본을 학습하고 **2단계**에서 가중치를 전달해 `HSIT`의 다중 헤드 특징 융합을 학습했다. **3단계**는 2단계 가중치에서 시작하는 미세조정 실험이다.
- Windows에서는 DataLoader worker를 0으로 설정하고 gradient accumulation을 사용했다. VGG 손실의 RGB 합성에서 `B > R`이면 빈 슬라이스 평균이 NaN이 됐다. 유효 구간 검사와 손실 유한성 검사를 추가했다.
- Botswana v3는 백본 초기 동결, Transfer Perceptual Loss 가중치 감소, 학습률과 스케줄러 변경을 함께 적용했다. ERGAS의 선형 배율 계수를 검증하고 기존 기록의 값을 보존했다. [모델 구조](docs/architecture.md) · [학습 분석](docs/training_analysis.md)

## 실험 결과

| 데이터셋 | 단계 | CC ↑ | SAM (°) ↓ | RMSE ↓ | ERGAS ↓ | PSNR (dB) ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Pavia | 1 | 0.97097 | 6.59490 | 0.01889 | 1.01503 | 34.2377 |
| Pavia | 2 | 0.97392 | 6.76625 | 0.01780 | 0.97047 | 34.5178 |
| Botswana | 1 | 0.96079 | 2.18888 | 0.01248 | 0.44802 | 31.1633 |
| Botswana | 2 v2¹ | 0.9638 | 2.0194 | 0.01158 | 0.455 | 31.82 |
| Botswana | 2 v3 | 0.97179 | 1.77596 | 0.01001 | 1.55438 | 32.9498 |
| Botswana | 3 v4 | 0.97207 | 1.76200 | 0.00991 | 1.52609 | 33.0614 |
| Chikusei | 1 | 0.96614 | 2.58683 | 0.02208 | 3.43866 | 34.9623 |
| Chikusei | 2 | 0.96829 | 2.30003 | 0.02248 | 3.03907 | 35.9843 |
| Chikusei | 3 v4 | 0.95693 | 2.68008 | 0.02647 | 3.44455 | 34.6096 |

¹ 주간보고서와 기존 정리 수치. 나머지 8개 행은 원본 검증 JSON에서 확인했다. ERGAS는 적용 공식이 다른 행이 있으므로 [실험별 메타데이터](results/experiment_metadata.json)를 함께 확인한다.

Botswana 2단계 v2 → v3에서 PSNR은 약 1.13 dB 증가했고 3단계에서 추가로 0.11 dB 증가했다. Pavia 2단계에서는 SAM이 0.17° 증가했고 Chikusei 2단계에서는 RMSE가 0.00039 증가했다. Chikusei 3단계의 검증 PSNR은 2단계보다 1.37 dB 낮았다. 서버 로그에는 시작 가중치의 키 불일치 및 SWA 후처리 오류가 확인된다.

![데이터셋별 단계와 검증 PSNR. Botswana Stage 2 v2는 주간보고서 수치로 빈 마커 표시](results/figures/stage_psnr_supplemented.png)

![Botswana 단계별 PSNR, SAM 및 RMSE](results/figures/botswana_metrics_supplemented.png)

검증 표의 PSNR은 기존 실험에 기록된 지표다. 별도의 표준 평가 함수는 `[0,1]` 정규화 출력에 `data_range=1`을 적용하고 패치의 제곱 오차로 PSNR을 계산한다. 기존 평가는 설정의 정수 스케일에서 반올림한 뒤 밴드별 참조 최대값 기준 PSNR을 평균하므로 두 정의의 수치를 직접 섞어 비교하지 않는다.

Botswana의 Stage 2 v2 값은 주간보고서 기반이며 그래프에서 빈 마커로 구분했다. v2에서 v3로 약 1.13 dB 증가했고 v3에서 Stage 3로는 약 0.11 dB의 추가 증가에 그쳤다. v3에서는 여러 학습 설정을 함께 바꾸었으므로 개별 요인의 효과를 분리한 결과는 아니다.

기존 체크포인트를 사용한 대표 패치 단위의 `standard` 평가 결과는 다음과 같다. 각 행은 패치 한 장의 추론 결과이며 전체 검증 성능이나 이번 저장소 정리 과정의 신규 학습 결과가 아니다.

| 데이터셋 | 체크포인트 | 대표 패치 | 표준 PSNR (dB) |
| --- | --- | --- | ---: |
| Pavia | Stage 1 | `pavia_08` | 40.5314 |
| Botswana | Stage 2 v3 | `botswana4_131` | 42.0522 |

두 수치는 `[0,1]` 정규화와 `data_range=1`을 사용한다. 기존 전체 실험표와 평가 정의 및 단위가 다르다. 상세 메타데이터는 [대표 패치 평가 기록](results/representative_evaluation.json)에 있다.

## 영상 복원 결과

저장 예측 비교 도구는 같은 패치의 LR-HSI, 바이큐빅 확대, PAN, 단계별 복원 및 HR-HSI 참조를 나란히 표시한다. 아래 Chikusei 그림은 기존 패치 `chikusei_0214`에서 생성했다. 각 RGB 패널은 같은 0-based 밴드 `(29, 20, 12)`와 HR 참조의 채널별 2–98 백분위 표시 범위를 사용한다. Chikusei 공식 배포처가 데이터에 CC BY 3.0을 명시하고 있어 출처와 변경 사항을 표시해 포함했다. Pavia와 Botswana는 확인한 공식 안내에 파생 영상 재배포 조건이 명시되지 않아 이미지를 게시하지 않는다. [데이터 재사용 조건](data/README.md#데이터-재사용-조건) · [결과와 시각화](results/README.md)

![Chikusei 패치 chikusei_0214의 HR 참조, LR 입력, 바이큐빅 확대, Stage 1·2·3 복원 및 PAN 비교](results/figures/chikusei_reconstruction.png)

그림 출처: Yokoya와 Iwasaki의 Chikusei 자료(CC BY 3.0). 이 프로젝트가 동일 패치의 RGB 밴드 `(29, 20, 12)`를 합성·정규화하고 복원 비교 패널로 편집했다. 데이터 제공자 감사 문구와 인용은 [데이터 안내](data/README.md)에 기재했다.

## 실행

Python 3.12의 별도 가상환경에서 다음을 실행한다. Windows에서 GPU를 사용할 때는 첫 설치 명령의 인덱스를 `https://download.pytorch.org/whl/cu124`로 지정한다.

```console
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
```

Notebook은 추가 의존성을 설치한 뒤 데이터나 체크포인트 없이 임시 작업 경로에서 실행할 수 있다.

```console
python -m pip install -r requirements-notebook.txt
python -m tools.run_notebooks --timeout 120
```

```console
python preprocess.py --help
python train.py --help
python train_v2.py --help
python train_v4.py --help
python -m tools.evaluate --help
python -m tools.visualize_pansharpening_results --help
python -m tools.summarize_experiment_metrics
python -m tools.plot_results
```

전처리는 `--input`으로 장면 MAT, `--output`으로 새 패치 폴더를 받는다. 학습에는 CUDA와 분할 파일이 필요하고 VGG 옵션을 적용하면 Torchvision 가중치를 사용한다. 기존 체크포인트를 표준 정의로 평가할 때는 전처리된 분할 경로를 지정한다.

```console
python -m tools.evaluate --config configs/config_HIST_v3.json --checkpoint PATH_TO_CHECKPOINT --data-dir PATH_TO_BOTSWANA_SPLIT --split val --device cuda --limit 1 --protocol standard
```

이 명령은 지정한 체크포인트와 검증 패치 한 개를 평가한다. 실제 전체 검증 결과나 위의 기존 대표 패치 지표와 혼동하지 않도록 평가 조건과 분할을 함께 기록한다. [데이터 레이아웃](data/README.md) · [단계별 실행과 체크포인트](docs/training_analysis.md) · [Notebook](notebooks/)

## 연구의 한계

결과는 보존된 실험의 검증 성능이다. Botswana 및 Chikusei 분할에서는 검증 패치 전부가 학습 패치와 공간적으로 교차한다. 논문의 Botswana PSNR 46.97 dB와 연구의 검증 성능은 분할, PAN 합성, 집계 정의, 학습 조건을 일치시킨 비교가 아니다. [공간 중복 분석](docs/methodology.md) · [CVPR 2022 논문](https://openaccess.thecvf.com/content/CVPR2022/html/Bandara_HyperTransformer_A_Textural_and_Spectral_Feature_Fusion_Transformer_for_Pansharpening_CVPR_2022_paper.html)

## 코드와 라이선스

`models/`, `dataloaders/`, `utils/`는 공식 모델 코드와 보완된 평가·학습 유틸리티를 제공한다. `configs/`, `tools/`, `results/`는 단계별 설정과 평가·시각화 경로를 담는다. 모델 저작권과 MIT 라이선스 전문을 유지한다. [외부 코드와 연구 기여 범위](THIRD_PARTY.md) · [MIT License](LICENSE) · [공식 HyperTransformer 저장소](https://github.com/wgcban/HyperTransformer)
