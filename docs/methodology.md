# 전처리 및 복원 평가

## Wald 방식의 입력 합성

원본 HSI에서 HR-HSI 패치를 자르고 Gaussian blur와 4배 decimation으로 LR-HSI를 만든다. MATLAB은 8×8 Gaussian과 순환 경계를 사용한다. 보존된 Python의 좌표식은 크기 8에서 9×9 커널을 만들었다. 현재 함수는 반픽셀 중심의 8×8 커널과 MATLAB 순환 상관 연산의 짝수 커널 위치를 사용한다. 보존된 학습 패치의 데이터와 지표도 그대로 유지했다.

Pavia PAN은 MATLAB의 첫 100개 밴드 평균, Botswana는 모든 밴드 평균을 따른다. Chikusei는 0-based `[7:68]`에 Hanning 창을 적용해 합이 1이 되도록 정규화한다. 구간 끝점 7과 67은 가중치 0이고 비영 가중치는 8~66번이다. 128개 밴드가 약 363~1018 nm를 덮는다는 자료를 바탕으로 가시광 인덱스를 근사했다. 실측 PAN 센서 응답은 확보되지 않았다. [Chikusei 데이터 출처](https://naotoyokoya.com/Download.html)

## 공간 중복

원본 장면 크기와 보존 분할의 패치 ID를 행 우선 추출 코드 및 stride에 대응했다. Botswana와 Chikusei는 대표 가로·세로 이웃 패치의 경계 값도 대조했다. Chikusei 상위 폴더의 422/106 목록은 stride 96 기록이고 아래는 학습 Config가 가리키는 244/62 목록이다.

| 장면 | Train / Validation | 동일 좌표 | 교차 원본 픽셀 | 교차 Train | 교차 Validation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pavia | 19 / 5 | 0 | 0 | 0 / 19 | 0 / 5 |
| Botswana | 108 / 28 | 0 | 217,600 | 103 / 108 | 28 / 28 |
| Chikusei | 244 / 62 | 0 | 3,162,112 | 205 / 244 | 62 / 62 |

픽셀 수는 두 분할의 패치 합집합이 겹친 영역을 한 번씩 센 값이다. [공간 중복 결과](../results/spatial_overlap.json)

## 지표와 집계

`standard` 평가 모드는 유한한 `NCHW` 예측·참조에서 패치별 지표를 구한 뒤 정의된 패치 값을 평균한다.

| 지표 | 구현 |
| --- | --- |
| CC | 밴드별 공간 Pearson 상관의 평균. 상수 밴드는 제외한다. |
| SAM | 픽셀별 스펙트럼 코사인을 [-1,1]로 제한해 각도를 도 단위로 평균한다. 영벡터는 제외한다. |
| RMSE / MAE | 픽셀과 밴드 전체의 MSE 제곱근 / 평균 절대 오차. 입력 스케일을 따른다. |
| PSNR | `10 log10(data_range²/MSE)`. 정규화 평가에서 범위는 1이고, 완전 일치에서는 +∞다. |
| ERGAS | `100/beta × sqrt(mean((RMSE_band/mean_ref_band)²))`. `beta=HR_size/LR_size`. 참조 평균과 오차가 모두 0이면 해당 항은 0, 오차만 0이 아니면 +∞다. |

기존 방식은 [0,1]로 제한한 예측과 참조를 Config 최대값으로 곱해 정수 반올림한다. PSNR은 패치·밴드별 참조 최대값과 밴드 PSNR 평균을 사용한다. RMSE는 패치의 참조 전역 최대값으로 추가 정규화한다. CC에서 상수 밴드는 NaN을 전파할 수 있으며 SAM의 정의되지 않는 픽셀은 분자에서 빠지지만 분모의 픽셀 수에 남는다. 기존 MAE는 영상 오차 분석에 사용됐다.

공식 upstream ERGAS는 `100/beta²`, 보존된 연구 지표 모듈과 v3/v4 인라인 구현은 `100/beta`를 사용한다. beta=4에 제곱근 항과 집계가 같으면 선형 계수가 적용된 값이 네 배다. 실행 코드와 지표 구현의 대응이 제한된 행은 원본 수치를 보존했다. `historical`과 `legacy`는 각각 두 계수로 기존 반올림 스케일의 지표를 계산한다. [ERGAS 및 Wald 평가 문헌](https://openremotesensing.net/wp-content/uploads/2015/02/IEEE_TGRS_2015_vivone_pansharpening.pdf)
