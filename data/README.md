# 데이터와 체크포인트

Pavia Center(ROSIS)와 Botswana(EO-1 Hyperion)는 [Hyperspectral Remote Sensing Scenes](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes) 및 [공식 코드의 데이터 안내](https://github.com/wgcban/HyperTransformer)를 참조한다. Chikusei 항공 장면과 관련 문서는 [Yokoya 연구실 자료 페이지](https://naotoyokoya.com/Download.html)에 있다.

원본 배포처의 조건에 따라 확보한 데이터를 사용한다. 저장소의 MIT 라이선스는 코드에 적용된다. 데이터, 모델 가중치, 전체 예측 및 파생 영상은 별도 이용 조건을 따른다.

## 데이터 재사용 조건

Chikusei 공식 배포 페이지는 자료 이용 시 감사 문구, 기술 보고서 인용, 그리고 하이퍼스펙트럴 데이터에 대한 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) 라이선스를 요구한다. 저장소의 `results/figures/chikusei_reconstruction.png`는 이 자료의 패치 `chikusei_0214`에서 만든 RGB 비교 그림이다. 원본 데이터 자체는 포함하지 않으며, 그림은 연구 결과를 비교할 수 있도록 색상 합성·정규화하고 여러 패널을 배치한 변경본이다. 정확한 감사 문구와 서지 정보는 공식 [배포 안내](https://naotoyokoya.com/Download.html)를 따른다.

> The authors gratefully acknowledge Space Application Laboratory, Department of Advanced Interdisciplinary Studies, the University of Tokyo for providing the hyperspectral data.

N. Yokoya and A. Iwasaki, “Airborne hyperspectral data over Chikusei,” Space Appl. Lab., Univ. Tokyo, Japan, Tech. Rep. SAL-2016-05-27, May 2016.

Pavia와 Botswana의 참조 페이지는 데이터 다운로드를 안내하지만 현재 확인한 안내에서 데이터 또는 파생 영상의 명시적 재배포 라이선스를 찾지 못했다. 이 데이터셋에서 파생된 그림은 저장소에 포함하지 않는다.

일반 MATLAB에서 HWC, v7.3 HDF5에서 CWH 순서를 사용한다. 배열 이름은 Pavia `pavia`, Botswana `Botswana`, Chikusei `chikusei`이며 `--key`로 지정할 수 있다.

```text
DATA_DIR/
├── train.txt
├── val.txt
├── coordinates.csv
└── botswana4_001/
    └── botswana4_001.mat
```

MAT에 `ref`(HR-HSI HWC), `y`(LR-HSI HWC), `pan`(HR 해상도 HW)을 저장한다. 분할 목록에는 패치 폴더 이름을 줄마다 한 개씩 기록한다. 좌표 CSV는 0-based 상단·좌측과 패치 크기를 기록한다. 로더의 기본 정규화는 Config의 `max_value`로 나누는 방식이다. 기존 분할을 사용하려면 `--data-dir`로 폴더를 참조한다.

```console
python preprocess.py --dataset botswana --input Botswana.mat --output datasets/botswana4/botswana4 --stride 40 --seed 42
python -m utils.patch_sampling datasets/botswana4/botswana4/coordinates.csv
```
