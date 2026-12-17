# HyperTransformer 구조

입력은 `LR-HSI [N,C,h,w]`와 같은 장면의 `PAN [N,H,W]`이다. 연구 설정은 `H=4h`, `W=4w`이며 모델 출력 `pred`는 `[N,C,H,W]`다. 밴드 수와 multi-head attention의 공간 차원은 Config가 결정한다.

- **SFE 및 FE-HSI/FE-PAN**은 LR-HSI의 스펙트럼과 PAN 특징을 추출한다.
- **MHFSA**의 Q는 업샘플 LR-HSI 특징, K는 저해상도에서 다시 업샘플한 PAN 특징, V는 원래 PAN 특징이다. Q와 K의 유사도를 이용해 V에서 전달할 PAN 특징을 가중한다.
- **TSFF 및 다중 스케일 융합**은 ×1·×2·×4 스케일에서 PAN 특징과 스펙트럼 백본 특징을 결합한다. PixelShuffle과 합성곱이 공간 해상도를 높이고 출력 밴드를 재구성한다.
- **Stage 1**은 `HSIT_PRE` 백본 학습이며 **Stage 2**는 가중치를 `HSIT`로 전달해 다중 헤드 융합을 학습한다. **Stage 3**는 같은 모델 구조에서 가중치를 미세조정한다.

[모델 소스](../models/HyperTransformer.py) · [학습 분석](training_analysis.md) · [CVPR 논문](https://openaccess.thecvf.com/content/CVPR2022/html/Bandara_HyperTransformer_A_Textural_and_Spectral_Feature_Fusion_Transformer_for_Pansharpening_CVPR_2022_paper.html)
