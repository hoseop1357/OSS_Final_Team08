# 베타 진행 현황 (2026-12-02, 이유섭 로컬 베타 통합본)

이 문서는 2026-11-29부터 12-02까지 이유섭이 로컬 브랜치(`beta/local`, 기준 main `de5bccb` = PR #21)에서 진행한 작업을 팀원 검토용으로 정리한 것입니다. 이 PR은 병합 전에 최민규·이시준 두 사람이 최종 검토합니다. 다른 담당자 파일을 고친 곳은 [docs/beta-changes.md](../beta-changes.md)에 파일별로 적어 두었습니다.

## 한눈에 보기

처음 계획(사람 박스 수 세기)으로는 CCTV 영상에서 다중 탑승을 거의 잡지 못했습니다. 그래서 판정 방식을 **추적 단위 인원 분류**로 바꿨고, 학습에 쓰지 않은 촬영 위치의 CCTV 영상 52개 기준으로 다음처럼 나아졌습니다.

| 단계 | 판정 방식 | 맞힌 영상 (52개 중) |
|---|---|---|
| EXP-004 (11-29) | 탑승자 박스 2개 이상인 프레임 비율 | 4 (7.7%) |
| EXP-012 (12-01) | 추적 단위 인원 분류, count-v2 | 29 (55.8%) |
| **EXP-013 (12-02)** | 추적 단위 인원 분류, **count-v5 + 권장 규칙** | **40 (76.9%)** |

시연 서비스(Streamlit 관제 화면)는 count-v5 권장 규칙으로 바꿔 시연 영상 5개를 다시 처리했고, 이벤트 6건이 나옵니다.

## 1. 판정 파이프라인 v2

### 왜 바꿨나

CCTV 영상의 2인 탑승은 대부분 앞사람이 뒷사람을 가립니다. 사람 검출기는 두 사람을 박스 하나로 잡는 경우가 많아, '탑승자 박스가 2개 이상'이라는 규칙으로는 52개 중 4개만 맞혔습니다(EXP-004). 탐지 모델을 CCTV 자동 라벨로 미세조정하자(EXP-005) 박스 품질은 좋아졌습니다. 하지만 자동 라벨 자체가 뒷사람을 빠뜨려 판정은 오히려 나빠졌습니다. 박스 개수를 세는 방식으로는 구조적으로 한계가 있다고 판단했습니다.

### 지금 구조

```
영상 → YOLO26n 탐지(kickboard, person) → ByteTrack 추적 → 발 위치 연관(src/logic 그대로 사용)
     → 후보 추적: 움직이고, 탑승자가 붙은 프레임 15장 이상, 추적 구간 1초 이상
     → 추적 구간을 5등분해 구간마다 대표 프레임 1장(신뢰도 × 크기 점수)
     → 대표 프레임의 탑승자 영역을 잘라 YOLO26n-cls로 '1명 / 2명 이상' 분류
     → 5장 중 2장 이상이 확률 0.8을 넘으면 다중 탑승 의심(빨강)
     → 클립, 캡처, 근거 이미지, 하이라이트 이미지 저장 → outputs/events.json
```

분류기 입력은 탑승자 영역의 위쪽 30%를 모자이크한 정사각형 crop입니다. 얼굴이 화면에 남지 않고, 학습과 추론 입력이 같아집니다. 연관·정차 판정은 이시준 담당 `src/logic/`을 import만 해서 그대로 씁니다.

### 관련 파일 (이유섭 범위)

| 파일 | 내용 |
|---|---|
| `src/train/pipeline_v2.py`, `configs/train_pipeline_v2.yaml` | 위 파이프라인 전체와 서비스 설정 |
| `src/train/count_model.py`, `rider_count_data.py`, `train_count.py`, `count_judge.py` | 인원 분류 데이터 생성, 학습, 추적 단위 판정 |
| `src/train/track_feats.py`, `eval_count_tracks.py` | 추적 단위 평가(정답 추적 매칭, 판정 규칙 sweep) |
| `src/train/sr.py` | 하이라이트 이미지 4배 확대(Real-ESRGAN, 표시 전용) |
| `src/train/pipeline.py`, `eval_events.py` | v1 파이프라인과 영상 단위 이벤트 평가(탐지 캐시) |

## 2. 모델 실험 결과

모든 실험은 실패한 것까지 [docs/experiments.md](../experiments.md)에 EXP-004~013으로 기록했습니다. 분할은 모두 촬영 위치 단위입니다(CCTV: train P6·P5 / val P2·P3 / test P18·P11·P10).

### 탐지 (YOLO26n, imgsz 960)

| 실험 | 데이터 | CCTV test 위치 (자동 라벨 기준) | AI Hub test |
|---|---|---|---|
| EXP-004 | AI Hub 자동 라벨 | mAP50 0.661 | mAP50 0.892 |
| EXP-005 (서비스 사용) | + CCTV 자동 라벨 2배 | mAP50 0.849, mAP50-95 0.478 | mAP50 0.894 |

자동 라벨은 사람이 검수하지 않았으므로 위 mAP는 참고값입니다.

### 인원 분류 (YOLO26n-cls, imgsz 224)

| 모델 | 학습 데이터 | 결과 | 판단 |
|---|---|---|---|
| count-v0, v1 | AI Hub + CCTV(2인만) | CCTV 위치별 Recall 0.17 / 0.93으로 갈림 | 실패. CCTV 장면 자체를 '2명'으로 외움 |
| count-v2 | AI Hub만 | AI Hub F1 0.849 | 지름길 없는 기준 모델 |
| count-v3, v4 | + 저화질 증강 | CCTV Recall 하락 | 실패. 흐린 2인을 1명으로 기울어짐 |
| **count-v5** | AI Hub + 같은 CCTV 장면의 1명·2명 crop을 같은 수(1,322장씩) | AI Hub F1 **0.916** | **채택** |

count-v5의 핵심은 CCTV에서 1명 예시와 2명 예시를 같은 장면, 같은 수로 넣은 데 있습니다. count-v0·v1은 CCTV에서 2인 예시만 넣어 모델이 '킥보드 인원'이 아니라 'CCTV 화면'을 배웠습니다. CCTV crop은 학습 위치(P6·P5) 영상에서만 뽑았고, test 위치는 평가에만 썼습니다.

### 추적 단위 평가 (CCTV test 위치 52개 영상)

EXP-013부터 채점을 더 엄격하게 바꿨습니다. 라벨의 탑승자 박스를 덮은 추적을 빨간색으로 판정해야 '맞힘'입니다. 엉뚱한 킥보드를 빨간색으로 잡으면 맞힘이 아니라 오탐으로 셉니다.

| 모델 · 판정 규칙 | 맞힘 | 오탐 (정답 아닌 후보 추적) | 정밀도 | F1 |
|---|---|---|---|---|
| count-v2 · 이전 서비스 규칙 (5프레임, 0.8, 1표) | 29/52 | 12/30 | 0.707 | 0.624 |
| count-v2 · 가장 좋은 규칙 | 29/52 | 9/24 | 0.763 | 0.645 |
| count-v5 · 이전 서비스 규칙 | 41/52 | 17/30 | 0.707 | 0.745 |
| **count-v5 · 권장 규칙 (15프레임, 1초, 0.8, 2표)** | **40/52** | **11/24** | **0.784** | **0.776** |
| count-v5 · 오탐 최소 규칙 (0.9, 3표) | 34/52 | 6/24 | 0.850 | 0.739 |

52개 중 10개는 탐지·추적 단계에서 정답 킥보드를 아예 놓친 영상입니다. 분류기만 개선해서는 최대 42/52까지만 맞힐 수 있습니다. '정답 아닌 추적'은 사람이 검수하지 않았고, 같은 킥보드의 끊긴 추적 ID 조각도 들어 있으므로 실제 오탐은 표보다 적을 가능성이 있습니다.

## 3. 시연 서비스 (app/)

`app/`은 이시준 담당이라, 고친 곳마다 이유를 [docs/beta-changes.md](../beta-changes.md)에 남겼습니다. 주요 변경은 다음과 같습니다.

- **화면 구성:** 한 페이지 대시보드를 상단 메뉴 2페이지로 나눴습니다. 관제 지도(`app/views/main.py`)는 세종시 지도와 오늘 리포트를 보여 주고, 검출 영상(`app/views/camera.py`)은 하이라이트 클립, 근거 이미지, 추적 영상 탭을 보여 줍니다.
- **카메라 위치:** 가상 좌표가 금강 위에 놓이는 문제가 있어, OpenStreetMap 도로 데이터에서 이름 있는 간선도로 교차로 8곳으로 옮겼습니다. 실제 CCTV 설치 위치가 아니라는 점은 `app/config/cameras.yaml` 주석에 적었습니다.
- **하이라이트 이미지:** 판정 확률이 가장 높은 프레임 대신, 킥보드가 크게 잡힌 프레임 중 가장 선명한 프레임을 씁니다. Real-ESRGAN(BSD-3)으로 4배 확대한 뒤 머리를 모자이크합니다. 확대는 표시용이며, 판정과 인원 분리에는 원본을 씁니다(화면에도 그렇게 안내).
- **대여 기록 조회:** 운영사 데이터가 없어 모의 대여 기록(`app/mock_rentals.py`, `outputs/rentals.json`)으로 화면을 채웠습니다. 번호와 ID는 가짜 형식입니다.
- **접근 제어와 외부 접속:** `?key=<접근 키>` 비밀 링크로만 화면이 열리고(`app/auth.py`), `scripts/start_service.ps1`은 Cloudflare quick tunnel로 외부 주소를 엽니다. 키는 `outputs/access_key.txt`(Git 제외)에 있으며 서비스를 시작할 때마다 새로 발급됩니다.
- **확인·오탐 버튼:** `app/reviews.py`는 이시준의 미병합 브랜치 `feat/dashboard-ui`에서 그대로 가져왔습니다.

### 지금 시연 화면의 이벤트

count-v5 권장 규칙으로 다시 처리한 시연 영상 5개에서 이벤트 6건이 나옵니다.

| 카메라 | 영상 | 추적 | 라벨 정답 추적과 자동 매칭 | 비고 |
|---|---|---|---|---|
| CCTV 01 | st_e4751_c1 | 3.9~17.0초 | 예 | |
| CCTV 02 | st_e4985_c1 | 8.7~30.5초 | 아니오 | 하이라이트에서 두 사람의 발이 보임. 이전 규칙의 스쿠터 오검출(5프레임짜리 추적)은 사라짐 |
| CCTV 03 | st_e5011_c2 | 2.0~26.0초 | 예 | |
| CCTV 04 | st_e4806_c2 | 16.8~20.0초 | 예 | |
| CCTV 05 | st_e4740_c2 | 4.2~18.3초 | 예 | |
| CCTV 05 | st_e4740_c2 | 20.7~26.4초 | 아니오 | 하이라이트에서 두 사람이 보임. 같은 킥보드의 추적 ID가 끊긴 조각일 가능성 |

자동 매칭이 안 된 2건은 눈으로 보면 2인 탑승으로 보이지만, 사람이 검수한 정답은 아닙니다.

## 4. 실행 방법

```powershell
.\.venv\Scripts\python.exe -m pytest -q          # 259개 통과 (2026-12-02)

# 영상 처리 (탐지 캐시가 있으면 --cache, 없으면 --weights <탐지 best.pt>)
.\.venv\Scripts\python.exe -m src.train.pipeline_v2 --cache outputs/eval/cctv_v1/<영상>.json `
    --video <영상.mp4> --camera cam-01 --save-video

# 추적 단위 평가
.\.venv\Scripts\python.exe -m src.train.track_feats --cache outputs/eval/cctv_v1 `
    --count-weights <분류 best.pt> --only C:/kickboard_data/cctv_v0/videos_test.txt --out outputs/eval/tracks_v5_test
.\.venv\Scripts\python.exe -m src.train.eval_count_tracks --feats outputs/eval/tracks_v5_test

# 서비스 시작·중지
powershell -ExecutionPolicy Bypass -File scripts\start_service.ps1 [-NoTunnel]
powershell -ExecutionPolicy Bypass -File scripts\stop_service.ps1
```

가중치(`runs/`), 데이터(`C:/kickboard_data`), 결과(`outputs/`)는 규칙 6.5절에 따라 저장소에 올리지 않았습니다. 다른 PC에서 실행하려면 이 파일들을 팀 공유 위치로 따로 전달해야 합니다. 새 파이썬 패키지는 추가하지 않았습니다(Real-ESRGAN 신경망 구조는 `src/train/sr.py`에 직접 구현, 가중치 파일만 별도).

## 5. 검토 요청

- **이시준 (app/):** `app/` 변경 전체, 특히 `app/streamlit_app.py` 전면 개편과 `app/events.py`의 형식 v2 속성. 기존 샘플 이벤트로도 화면이 도는지(`tests/test_app_events.py`, `tests/test_app_v2.py`) 확인 부탁드립니다.
- **최민규 (src/data/):** `src/data/aihub_autolabel.py`, `src/data/mvcctv_autolabel.py`의 자동 라벨 규칙과 촬영 위치 단위 분할(규칙 4절 교차 리뷰 대상).
- **공통 파일:** `.gitignore`(`.streamlit/secrets.toml`, `/logs/` 추가), `.streamlit/config.toml`.
- **규칙과 다른 점:** 학습은 MX450 대신 RTX 4060 8GB에서 했고 batch 12·128을 썼습니다(규칙 7절은 4 이하). 작업 단위가 커서 기능별 브랜치가 아니라 하나의 PR로 올립니다. 대신 커밋은 영역별로 나눴습니다.

## 6. 남은 일

남은 과제는 오탐을 줄이는 데 있습니다. 정답 아닌 후보 추적 24개를 사람이 검수해 실제 오탐 수를 확정해야 합니다. 그다음으로 끊긴 추적 ID를 잇는 작업(같은 킥보드가 두 이벤트로 나오는 문제), 탐지 단계에서 놓친 10개 영상 분석이 남아 있습니다. AI Hub 데이터로 학습한 가중치를 Release에 첨부해도 되는지도 이용정책 확인이 필요합니다.
