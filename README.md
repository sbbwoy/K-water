# K-water

## Dev 평가 실행

저장소 루트에서 Python 3.10 이상을 사용한다. 제공 자료를 `kwater-train/`, `kwater-baseline/assets/`, `kwater-local-kit/kit/`에 배치한다. 평가기는 로컬 키트의 `prediction.schema.json`을 직접 읽는다. CPU 평가에 필요한 패키지는 다음과 같다.

```sh
python -m pip install "jsonschema>=4.18,<5" numpy Pillow
python -m unittest discover -s kwater-baseline/tests -v
python kwater-baseline/scripts/dev_data.py --out evaluation-private
python kwater-baseline/scripts/evaluate.py --out reports/dev
```

마지막 명령은 정답 텍스트 기반 법령 검색을 실행하고 `evaluation.json`과 `classes.csv`를 쓴다. 예측이 없으면 모델 지표는 JSON에서 null, CSV에서 빈칸이다. `split-hashes.jsonl`에는 소속 분할, 원본 sample_id, 로컬 평가 image_id, 사진 경로와 두 해시가 들어간다. 로컬 평가 image_id는 sample_id의 UTF-8 SHA-256 앞 32자리다. 대회 실행에서는 입력 manifest의 원래 ID를 사용한다.

### 실제 사진 예측 평가

제공 베이스 모델, 베이스라인 추론 의존성과 BF16 CUDA GPU가 있는 환경에서 아래 명령을 실행한다. Dev 모드는 기본적으로 베이스 모델을 사용한다. 학습 이력이 검증된 Train 전용 어댑터가 있다면 `KW_ADAPTER`에 경로를 지정한다. 제공 어댑터는 Dev 사진 학습 가능성이 있어 독립 성능 비교에 부적합하다. 이 명령은 모델을 학습하지 않는다.

```sh
python kwater-baseline/main.py --dev-source kwater-train --output-dir evaluation-private/run01/output --audit evaluation-private/run01/attempts.jsonl
python kwater-baseline/scripts/evaluate.py --submission evaluation-private/run01/output/submission.jsonl --audit evaluation-private/run01/attempts.jsonl --out evaluation-private/run01/metrics
```

실행마다 새 디렉터리를 사용한다. 출력 디렉터리에는 `submission.jsonl` 한 개만 둔다. 시도별 원문·실패 원인은 그 밖의 audit 파일에 저장한다. GPU 없이 기존 Dev 제출 파일을 평가할 수도 있다. audit가 없으면 추론 실패율은 null이다. 공식 입력은 기존 `--input-dir` 경로를 사용한다.

### 지표 읽기

- 클래스 TP·FP·FN을 전체 이미지에서 누적하고, 분모가 양수인 코드의 F1만 평균한다. 예측에만 등장한 코드는 0으로 포함한다. 전체 합집합이 비면 공식 예외값이 주어지지 않아 Macro F1 및 환산 점수는 null로 둔다.
- 누락·중복·무효 예측은 정답 위험을 FN으로 남기고 이미지 집합 완전일치에서 실패로 센다. JSON 유효율은 비어 있지 않은 전체 줄, 제출 유효율은 기대 이미지 수, 추론 실패율은 완료된 전수 audit의 이미지 수를 분모로 쓴다. 실행 전체 무효 조건이면 순위 제외와 환산 0점을 기록한다.
- 가능성·중대성·위험도 MAE와 점수 일치율은 이미지 ID와 위험 코드가 모두 맞은 항목에서 계산한다. `matched_gold_fraction`은 전체 정답 위험 항목 중 매칭된 비율이다.
- `gold_text_rag`와 `model_text_rag`는 동일한 Train 사례 인덱스에 근거·예방수칙을 질의한다. 조문 ID를 중복 제거한 뒤 인용 정답이 있는 위험 항목 전체에서 Hit@1·3을 계산한다. 모델이 해당 위험을 놓치면 미적중이다. `submitted_citations`는 최종 제출에 실제로 기록한 조문 순서를 채점한다.
- 리더보드 정량 배점은 Macro F1 × 70이다. 근거 12점·예방수칙 12점·출처 6점은 공식 LLM 채점 대상이다. 로컬 검색 적중률과 위험도 점수는 이 배점에 더하지 않는다.

[데이터 품질 보고서](reports/data-quality.md) · [개발 및 검증 보고서](reports/development.md)
