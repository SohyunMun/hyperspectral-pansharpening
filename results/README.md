# 실험 결과

- [experiment_metrics.csv](experiment_metrics.csv)는 9개 검증 결과다. 원본 JSON 8개를 사용했다. Botswana Stage 2 v2는 7회차 보고서와 기존 정리 수치다. 이 행에서 ERGAS는 보고서에서 약 0.45로 확인되며 추가 자릿수 0.455는 기존 정리 수치를 보존했다.
- [recorded_metrics.json](recorded_metrics.json)과 [experiment_metadata.json](experiment_metadata.json)은 지표, 출처 해시, 설정과 실행 근거를 담는다. `null`은 확인 범위 밖의 값이다. Chikusei Stage 2 로컬·서버 지표와 Botswana Stage 1 원본·입력 지표는 각각 동일하여 한 번씩 집계했다.
- [checkpoint_inventory.json](checkpoint_inventory.json)은 가중치 16개의 크기와 검사한 ZIP 메타데이터를 담는다. Pavia Stage 1의 best와 backup은 SHA-256이 같다. Chikusei 서버 4개 파일은 ZIP을 열 수 없어 체크포인트 로딩에 사용하지 않았다.
- [spatial_overlap.json](spatial_overlap.json)은 보존 분할의 교차 영역이다. [chikusei_stage3_validation.csv](chikusei_stage3_validation.csv)는 서버 로그의 검증 PSNR·학습률과 같은 epoch의 TensorBoard 학습·검증 손실을 담는다. 로그와 TensorBoard의 300개 PSNR이 로그 반올림 오차 내에서 일치함을 확인했다. 논문의 수치와 합성 입력의 테스트 결과는 검증 성능 집계에서 제외한다.
- [stage_psnr_supplemented.png](figures/stage_psnr_supplemented.png)와 [botswana_metrics_supplemented.png](figures/botswana_metrics_supplemented.png)는 기존 CSV 수치로 만든 보완 그래프다. 초기 그래프 파일은 그대로 보존했다. [chikusei_stage3_validation.png](figures/chikusei_stage3_validation.png)와 300개 로그 기록도 수정하지 않았다.
- [chikusei_reconstruction.png](figures/chikusei_reconstruction.png)은 CC BY 3.0 조건에 따라 출처·변경 정보를 표시한 실제 패치 시각화다. 데이터 이용 조건은 [data/README.md](../data/README.md)에 기록했다.

```console
python -m tools.summarize_experiment_metrics
python -m tools.plot_results
```

집계의 `--source-root`는 주어진 원본 연구 폴더에서 JSON의 값과 SHA-256, 알려진 중복 지표를 확인한다. 한국어 그림은 맑은 고딕, Noto Sans CJK KR, NanumGothic 또는 `--font`로 지정한 폰트를 사용한다. [지표 및 ERGAS 정의](../docs/methodology.md)

## 저장 예측으로 그림 만들기

다음 예시는 같은 Botswana 검증 패치 `botswana4_131`에서 세 단계의 저장 결과를 비교한다. MAT와 분할 폴더는 기존 원본 경로를 지정한다.

```console
python -m tools.visualize_pansharpening_results --dataset botswana --data-dir DATA_DIR --stage1-config configs/config_HSIT_PRE_v2.json --stage2-config configs/config_HIST_v3.json --stage1-predictions STAGE1_MAT --stage2-predictions STAGE2_MAT --stage3-predictions STAGE3_MAT --patch botswana4_131 --output-dir outputs/botswana_compare
```

RGB 비교, 중앙 확대, MAE 지도 및 밴드별 MAE를 생성한다. 저장 예측 대신 `--stage1-model`, `--stage2-model`로 해당 단계의 체크포인트를 지정할 수 있다. 데이터에서 파생된 그림은 로컬 결과 경로에 보존한다.

## 대표 패치 추론

[대표 검증 결과](representative_evaluation.json)는 RTX 3060 Laptop GPU에서 실제 체크포인트를 엄격 로딩한 두 건이다. Pavia Stage 1의 `pavia_08`과 Botswana Stage 2 v3의 `botswana4_131`에 각각 정규화 범위 1과 배율 4를 사용했다. 저장 예측과 비교한 반올림 DN의 MAE는 각각 0.1170, 0.1466이었다. 패치별 재계산 값과 전체 분할에서 선정했던 결과는 각 파일에 기록되어 있다.
