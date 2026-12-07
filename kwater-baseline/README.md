# K-water 해커톤 베이스라인 (Qwen3-VL-4B + LoRA)

현장 사진 한 장을 보고 상태, 위험 유형, 판단 근거, 예방수칙, 가능성·중대성 점수를 JSON으로 출력하는 비전 언어 모델 베이스라인입니다. Qwen3-VL-4B-Instruct에 학습 데이터로 LoRA를 학습했고(배포 데이터 1,045장. 학습 시점 1,071장 중 1,070장을 썼고, 그중 출처 미확인 외부 사진 26장은 배포 데이터에서 빠졌습니다), 학습된 어댑터와 기반 모델이 함께 들어 있어 인터넷 없이 바로 실행됩니다.

## 구성

- `main.py` : 대회 진입점. `python main.py --input-dir /input --output-dir /output` → `/output/submission.jsonl`
- `run.py`, `scripts/` : 학습(`scripts/train.py`)과 추론(`scripts/infer.py`), 법령 검색(`scripts/rag.py`), 학습 데이터 변환(`scripts/prepare_dataset.py`) 코드
- `system_prompt.txt`, `risk_schema.py`, `label_schema.py`, `submission.py` : 프롬프트, 출력 검사, 제출 행 만들기
- `base_model/` : Qwen3-VL-4B-Instruct(rev ebb281ec70b05090aa6165b016eac8ec08e71b17, Apache-2.0)
- `adapter/` : 학습된 LoRA 어댑터(3에폭)
- `assets/laws.jsonl`, `assets/train.jsonl` : 법령 조문과 학습 라벨(법령 검색에 쓰는 유사 학습 사례)
- `assets.json` : 모델·데이터·라이브러리 출처, 라이선스, 시드
- `requirements.lock`, `wheelhouse/` : 대회 실행 환경에 없는 패키지(transformers 4.57.1, peft 0.17.1, accelerate 1.10.1, huggingface-hub 0.36.0, tokenizers 0.22.1). 채점 때 인터넷 없이 자동 설치됩니다.

## 추론

```bash
python main.py --input-dir /input --output-dir /output
```

- `/input/manifest.jsonl`의 사진을 16장씩 묶어 생성합니다(do_sample=False, 시드 42, 최대 900토큰). 모델, 어댑터, 프롬프트, 이미지 크기는 `scripts/infer.py`와 같습니다.
- 출력은 `/output/submission.jsonl` 한 파일이며 한 줄에 사진 하나입니다.
  `{"schema_version":"1.0","image_id":"…","status":"hazard","hazards":{"slip_trip":{"evidence":"…","prevention":"…","risk_level":{…},"references":[{"kind":"law","id":"OSH-3"}]}}}`
- 위험 유형: 모델의 8개 유형을 대회 코드로 바꿉니다(struck_crushed → struck_by_lifting, collision_contact → other, fire_thermal → fire_explosion, hazardous_exposure → chemical_exposure). 사진당 최대 3개.
- risk_level: 모델이 낸 가능성(1~5)·중대성(1~4) 점수로 계산합니다. 위험성 = 가능성 × 중대성, 등급 6단계(1~3 매우낮음, 4~6 낮음, 7~8 보통, 9~12 약간높음, 13~15 높음, 16~20 매우높음).
- references: `scripts/rag.py`가 판단 근거·예방수칙 문장과 조문의 희소 벡터 코사인 유사도에 유사 학습 사례의 조문 가산점을 더해 조문 1개를 고릅니다. 조문 번호는 `OSH-n`(제n조), 가지번호 조문은 `OSH-n-m`(제n조의m)으로 씁니다.

## 학습

`kwater-train.zip`은 대회 제출 형식의 라벨(최상위 `train.jsonl`, `images/`)이고, `run.py`는 모델 학습용 형식을 받습니다. 아래 순서로 변환한 뒤 학습합니다.

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
hf download Qwen/Qwen3-VL-4B-Instruct --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 --local-dir base_model

# 1. 대회 형식 → 학습 형식 (data/train/train.jsonl, data/train/images/, data/laws.jsonl)
python scripts/prepare_dataset.py --train-zip kwater-train.zip --out data
# 2. 학습
python run.py train --dataset-dir data --epochs 3
```

- 변환: 위험 코드를 모델의 8개 학습 코드로 되돌리고(struck_by_lifting → struck_crushed, other → collision_contact, fire_explosion → fire_thermal, chemical_exposure → hazardous_exposure), `risk_level`·`references`(OSH-n)·장면 메모를 학습 형식으로 옮깁니다. 조문 파일은 `assets/laws.jsonl`을 복사합니다. 모델의 8개 코드 밖 위험 항목(confined_space 등)은 빼고, 그래서 위험 항목이 하나도 남지 않는 행은 건너뜁니다. 배포 데이터(1,045장)로는 1,044장, 위험 항목 939개가 학습에 들어갑니다.
- 학습 결과는 `runs/risk_lora/epoch-3`에 저장되며, 이 폴더를 `adapter/`로 바꿔 넣으면 `main.py`가 새 어댑터로 추론합니다. bf16을 지원하는 GPU 한 장(80GB에서 약 42분)을 권장합니다.

## 참고

- `scripts/common.py`의 GPU 점유 검사(`gpu_guard`)는 기본으로 꺼 두었습니다. 컨테이너 안에서는 nvidia-smi가 호스트 쪽 프로세스 번호를 보여 줘서 자기 자신을 다른 작업으로 오인해 멈추기 때문입니다. 내 컴퓨터에서 켜려면 `KW_GPU_GUARD=1`을 설정하세요.
- 시간 상한은 Public 30분, Private 60분(모델 로드 포함)입니다. 모든 텍스트 파일은 UTF-8입니다.
