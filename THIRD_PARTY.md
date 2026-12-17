# 외부 코드 및 연구 변경 범위

HyperTransformer는 Wele Gedara Chaminda Bandara와 Vishal M. Patel의 CVPR 2022 논문 및 공식 구현을 기반으로 한다. 기존 연구 폴더의 Git HEAD는 `99fd58ddc4b20d16d5c72baf3f6c0194e626aa47`이고 origin은 `SohyunMun/Hypertransformer`였다. 별도 upstream remote 및 공식 이력과의 조상 관계는 확인되지 않았다. 공식 코드 비교 기준은 `b12f712cbf8e7c0e68008f9af01a5e5a6413c137`이다. [공식 코드 기준점](https://github.com/wgcban/HyperTransformer/tree/b12f712cbf8e7c0e68008f9af01a5e5a6413c137)

- 기존 연구와 공식 코드에서 줄바꿈을 제외하고 일치한 범위에는 `models/`, `dataloaders/HSI_datasets.py`, `utils/`의 지표 모듈 외 유틸리티, MATLAB 전처리가 포함된다.
- 기존 연구에서 작성하거나 수정한 범위는 Python 전처리, stride와 PAN 합성, v2/v3/v4 학습과 실험 설정, Stage 2 안정화 로직, ERGAS 계수 수정 및 시각화·집계 도구다. 원본 `preprocess.py`와 `preprocess_v2.py`, `train.py`와 `train_v3.py`는 각각 파일 내용이 일치한다.
- 이번 정리에서는 VGG 특징 레이어 키를 유지하며 체크포인트 평가에서 사전학습 가중치 다운로드를 생략할 수 있도록 했다. Python 전처리, 설정·체크포인트 검사, 지표 집계, Notebook 및 CPU 테스트를 보완했다.
- VGG19 가중치는 런타임의 Torchvision 제공물이다. Python 패키지와 데이터는 각각의 이용 조건을 따른다. [MIT License](LICENSE) · [데이터 이용 조건](data/README.md)

`results/figures/chikusei_reconstruction.png`는 Naoto Yokoya와 Akira Iwasaki가 CC BY 3.0으로 배포한 Chikusei 자료에서 만든 그림이다. 사용한 패치는 `chikusei_0214`이며, 밴드 29·20·12를 RGB로 합성하고 참조 패치의 채널별 표시 범위로 정규화한 다음 비교 패널로 편집했다. 데이터 출처와 필요한 감사 문구는 [`data/README.md`](data/README.md)에 기록했다.

Bandara, W. G. C. and Patel, V. M. *HyperTransformer: A Textural and Spectral Feature Fusion Transformer for Pansharpening*. IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2022. DOI 10.1109/CVPR52688.2022.00181. [IEEE Xplore](https://ieeexplore.ieee.org/document/9880014)
