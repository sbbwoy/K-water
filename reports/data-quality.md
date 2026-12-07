# Dev 분할 데이터 품질

기준 커밋은 `b07188f`다. 기존 개발 실행에서 저장한 Train·Dev의 sample_id 순서와 새 분할을 전수 대조했다. Train 836장, Dev 209장의 소속과 순서가 일치했다. 공식 위험 코드별 사진 수는 다음과 같다.

| 위험 코드 | Train | Dev |
|---|---:|---:|
| slip_trip | 247 | 70 |
| fall_height | 181 | 43 |
| other | 138 | 30 |
| struck_by_lifting | 58 | 14 |
| caught_in_machine | 33 | 15 |
| electrical_energy | 42 | 5 |
| fire_explosion | 31 | 13 |
| chemical_exposure | 18 | 1 |
| confined_space | 1 | 0 |
| drowning_inundation | 1 | 0 |
| thermal_weather | 1 | 0 |

Dev의 위험 항목은 191개다. 마지막 세 유형은 재현율을 검증할 수 없지만 예측하면 FP로 집계된다. 유해물질 노출은 한 사례의 판단만 바뀌어도 Dev 재현율이 0 또는 1이 된다.

| 교차 검증 항목 | 결과 |
|---|---:|
| 중복 sample_id | 0 |
| SHA-256 일치 쌍 | 0 |
| Train × Dev 비교 쌍 | 174,724 |
| pHash 해밍 거리 6 이하 후보 | 0 |
| case_id 제공 사진 | 0 / 1,045 |

pHash는 EXIF 방향 보정 후 32×32 회색조 영상의 저주파 8×8 DCT 계수 중 DC를 제외한 63비트를 사용했다. 거리 6은 이번 감사의 후보 추출 기준이다. 파일명 번호를 10개 단위로 묶은 분할은 재현 가능하지만, 다른 각도·큰 크롭·번호 경계에 걸친 같은 사고를 놓칠 수 있다. 사례 단위 독립성은 원문 사건 식별자가 확보돼야 확인할 수 있다.

분할 및 해시는 `evaluation-private/split-hashes.jsonl`, 후보 쌍과 요약은 같은 폴더의 `candidate-pairs.json`, `quality.json`에 저장된다. 재현 명령은 README에 있다. Dev 검색 인덱스의 사례는 Train 836장으로 제한하고 별도 제공 법령 코퍼스를 사용했다. Public·Private 사진, 외부 데이터, 증강, 오버샘플링은 사용하지 않았다.
