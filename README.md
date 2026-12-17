# 하이퍼스펙트럴 이미지 팬샤프닝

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

![데이터셋별 단계와 검증 PSNR](results/figures/stage_psnr.png)

![Botswana 단계별 SAM 및 RMSE](results/figures/botswana_metrics.png)

## 영상 복원 결과

저장 예측 비교 도구는 같은 패치의 LR-HSI, 바이큐빅 확대, PAN, 단계별 복원 및 HR-HSI 참조를 나란히 표시한다. 모든 RGB 패널은 동일한 밴드와 참조 기준 표시 범위를 사용한다. 예측에서 공통 패치 ID를 찾은 뒤 비교하며 MAE 지도에 공통 색상 범위를 적용한다. Pavia `pavia_04`, Botswana `botswana4_004`, Chikusei `chikusei_0214`는 기존 시각화 설정이 사용한 패치다. 원본 영상에서 파생된 복원 그림은 재배포 조건 확인이 필요해 로컬 분석에 사용한다. [결과와 시각화](results/README.md)

## 실행

Python 3.12의 별도 가상환경에서 다음을 실행한다. Windows에서 GPU를 사용할 때는 첫 설치 명령의 인덱스를 `https://download.pytorch.org/whl/cu124`로 지정한다.

```console
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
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

전처리는 `--input`으로 장면 MAT, `--output`으로 새 패치 폴더를 받는다. 학습에는 CUDA와 분할 파일이 필요하고 VGG 옵션을 적용하면 Torchvision 가중치를 사용한다. 기존 모델 평가는 `--config`, `--checkpoint`, `--data-dir`을 지정하며 `--limit 1`로 대표 패치의 경로를 확인할 수 있다. [데이터 레이아웃](data/README.md) · [단계별 실행과 체크포인트](docs/training_analysis.md) · [Notebook](notebooks/)

## 연구의 한계

결과는 보존된 실험의 검증 성능이다. Botswana 및 Chikusei 분할에서는 검증 패치 전부가 학습 패치와 공간적으로 교차한다. 논문의 Botswana PSNR 46.97 dB와 연구의 검증 성능은 분할, PAN 합성, 집계 정의, 학습 조건을 일치시킨 비교가 아니다. [공간 중복 분석](docs/methodology.md) · [CVPR 2022 논문](https://openaccess.thecvf.com/content/CVPR2022/html/Bandara_HyperTransformer_A_Textural_and_Spectral_Feature_Fusion_Transformer_for_Pansharpening_CVPR_2022_paper.html)

## 코드와 라이선스

`models/`, `dataloaders/`, `utils/`는 공식 모델 코드와 보완된 평가·학습 유틸리티를 제공한다. `configs/`, `tools/`, `results/`는 단계별 설정과 평가·시각화 경로를 담는다. 모델 저작권과 MIT 라이선스 전문을 유지한다. [외부 코드와 연구 기여 범위](THIRD_PARTY.md) · [MIT License](LICENSE) · [공식 HyperTransformer 저장소](https://github.com/wgcban/HyperTransformer)
