# Double Check: 킥보드 다중 탑승 관제 (Team 8)

<img src="app/assets/logo.svg" alt="Double Check" height="48">

고정 CCTV 영상에서 전동 킥보드의 **2인 이상 탑승(다중 탑승)**을 자동으로 찾아 관제 화면에 보여 주는 프로젝트입니다.
이름 'Double Check'는 두 명 탑승(Double)을 확인(Check)한다는 뜻입니다.
오픈소스SW프로그래밍(AISW2109) 2026년 2학기 기말 프로젝트, 8조.

- **모델:** YOLO26n (Ultralytics) 탐지 + YOLO26n-cls 탑승 인원 분류
- **범위:** 1단계 다중 탑승 판정. 2단계(헬멧 착용 분류)는 진행하지 않았습니다.
- **결과 요약:** 학습에 쓰지 않은 촬영 위치의 CCTV 영상 52개 중 **40개**에서 다중 탑승 킥보드를 찾았습니다(정밀도 0.784, F1 0.776). 자세한 조건과 한계는 아래 [결과](#결과)를 보세요.

## 시스템 구조

```
CCTV 영상
 → [탐지]  YOLO26n: kickboard, person            (src/train/predict.py)
 → [추적]  ByteTrack으로 킥보드·사람에 ID 부여       (configs/tracker_kickboard.yaml)
 → [연관]  사람 박스 하단 중앙(발)이 킥보드 박스 안이면 탑승자   (src/logic/association.py)
 → [후보]  움직이는 킥보드, 탑승자 붙은 프레임 15장 이상·1초 이상 (src/logic/ 정차 기준 + configs/train_pipeline_v2.yaml)
 → [판정]  추적 구간에서 대표 프레임 5장을 골라 탑승자 영역을 YOLO26n-cls로 '1명 / 2명 이상' 분류,
           5장 중 2장 이상이 확률 0.8을 넘으면 다중 탑승 의심   (src/train/count_judge.py, pipeline_v2.py)
 → [출력]  outputs/events.json + 하이라이트 클립·캡처(머리 모자이크)
 → [화면]  Streamlit 관제 화면                     (app/)
```

처음에는 "탑승자 박스가 2개 이상인 프레임 비율"로 판정했지만(`src/logic/violation.py`), CCTV에서는 앞사람이 뒷사람을 가려 사람 박스가 하나로 잡히는 경우가 대부분이라 52개 중 4개만 맞혔습니다(EXP-004). 그래서 박스 개수를 세는 대신 **추적 단위로 인원을 분류**하는 방식으로 바꿨습니다. 과정은 [docs/experiments.md](docs/experiments.md)에 실패한 실험까지 모두 기록했습니다.

## 관제 화면 (app/)

| 페이지 | 내용 |
|---|---|
| 관제 지도 | 세종시 지도 위 CCTV 24곳. 멀리서는 동 단위 묶음(오늘 검출이 없는 동은 비활성)으로, 동을 누르거나 확대하면 도로별 카메라로 보입니다. 오늘(한국 시각) 다중 탑승이 검출된 동·카메라만 빨간색으로 켜지고, 새 검출이 들어오면 알림이 뜹니다. 오른쪽 리포트는 오늘 검출 목록, 동별 검출 비율 원그래프, 최근 7일 추이입니다. |
| 검출 영상 | 하이라이트 클립(빨강 = 다중 탑승 킥보드) · 하이라이트 이미지(영상과 같은 높이) · 검출 정보 3열. 위치·시각, 킥보드·대여 이용자 조회, 운영자 확인(위반 확인 / 오탐 + 판정 사유 입력) |
| 기록·통계 | 기간·CCTV·상태로 거른 검출 목록(킥보드 번호·회원 ID·위반 사유, CSV 내려받기). '위반 사유' 칸을 누르면 운영자가 적은 사유가 열립니다. 시간대별·날짜별·지점별·처리 현황 통계 |

- 접속은 비밀 링크(`?key=<접근 키>`)로만 됩니다. 키는 `outputs/access_key.txt`(Git 제외)에 있습니다.
- `outputs/events.json`(판정 결과)이 없으면 저장소의 샘플 이벤트(`app/sample_data/events.json`, 가짜)를 보여 줍니다.
- 발생 시각이 아직 오지 않은 이벤트는 화면에 보이지 않습니다. 시연에서는 하루에 걸쳐 시각을 배정해 두어 검출이 실시간으로 들어오는 것처럼 보입니다.
- CCTV 위치는 실제 설치 위치가 아니라 OpenStreetMap의 실제 교차로에서 고른 가상 배치입니다. 8곳은 간선도로 교차로, 16곳은 학교·공원·상가 근처의 생활도로 교차로입니다(선정 기준은 `app/config/cameras.yaml` 주석). 대여 기록 조회와 킥보드 번호·회원 ID는 운영사 데이터가 없어 모의 데이터(`app/mock_rentals.py`)로 채웠습니다.

## 설치

Python 3.10 이상(팀 학습 환경 3.11, 앱·테스트는 3.12에서도 확인).

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

GPU 학습·추론용 `torch`는 CUDA 버전에 맞는 명령으로 따로 설치합니다(팀 환경: torch 2.14.1+cu126, Ultralytics 8.4.210).
앱과 테스트만 돌릴 때는 `torch` 없이 `pytest pyyaml opencv-python numpy streamlit folium streamlit-folium`만 있어도 됩니다.

## 실행

```powershell
# 테스트 (모델·데이터 없이 가짜 박스로 동작)
pytest -q

# 관제 화면 (저장소 루트에서). 브라우저에서 http://localhost:8501/?key=<outputs/access_key.txt 내용>
python -m app.auth                      # 접근 키 발급
streamlit run app/streamlit_app.py

# 서비스로 실행: 웹 서버 + Cloudflare 외부 접속 링크 (-NoTunnel: 내부만, -KeepKey: 기존 키 유지)
powershell -ExecutionPolicy Bypass -File scripts\start_service.ps1
powershell -ExecutionPolicy Bypass -File scripts\stop_service.ps1

# 영상 한 개 처리 → outputs/events.json에 이벤트 추가 (탐지·분류 가중치 필요)
python -m src.train.pipeline_v2 --weights <탐지 best.pt> --predict-config configs/train_predict_auto.yaml `
    --video <영상.mp4> --camera cam-01 --start-time 2026-12-02T13:40:00+09:00 --save-video
```

분류 가중치 경로는 `configs/train_pipeline_v2.yaml`의 `count.weights`에 적습니다. 학습 방법은 [docs/experiments.md](docs/experiments.md)와 `configs/train*.yaml`을 보세요.

## 결과

모든 수치는 [docs/experiments.md](docs/experiments.md)와 [docs/progress/beta-status-2026-12-02.md](docs/progress/beta-status-2026-12-02.md)에서 가져왔습니다. 분할은 모두 촬영 위치 단위입니다.

| 단계 | 판정 방식 | 맞힌 영상 (CCTV test 위치 52개 중) |
|---|---|---|
| EXP-004 | 탑승자 박스 2개 이상인 프레임 비율 | 4 (7.7%) |
| EXP-012 | 추적 단위 인원 분류 count-v2 | 29 (55.8%) |
| **EXP-013** | 추적 단위 인원 분류 **count-v5 + 권장 규칙** | **40 (76.9%)**, 정밀도 0.784, F1 0.776 |

- 탐지(EXP-005, imgsz 960): CCTV test 위치 mAP50 0.849, mAP50-95 0.478 / AI Hub test mAP50 0.894. **자동 라벨 기준이라 참고값입니다.**
- 52개 중 10개는 탐지·추적 단계에서 정답 킥보드를 놓쳤습니다(분류기만 개선하면 최대 42/52).

### 개발 과정에서 겪은 문제와 해결

실패한 실험까지 모두 [docs/experiments.md](docs/experiments.md)에 날짜·설정·결과·해석으로 남겼습니다. 아래는 그 요약입니다.

| 문제 | 원인 | 해결 (실험) |
|---|---|---|
| 공개 데이터의 킥보드 박스가 탑승자까지 감싸 사람 수를 셀 수 없음 | Roboflow·AI Hub 라벨이 킥보드+사람 묶음 박스 | 묶음 박스는 이미지만 쓰고 kickboard/person 2클래스 자동 라벨을 새로 만듦 (EXP-001 → EXP-004) |
| 시험 학습 점수가 높게 나왔지만 믿을 수 없음 | 같은 촬영 장소의 영상이 학습과 평가에 함께 들어감 | 영상·촬영 위치 단위 분할로 바꾸고 결과를 실패로 기록 (EXP-002) |
| 2클래스 모델로도 CCTV 2인 탑승을 거의 못 잡음(52개 중 4개) | 카메라가 길 방향으로 내려다봐 앞사람이 뒷사람을 가림. 교사 모델도 사람을 1명만 찾음 | 사람 박스 개수 세기를 버리고 탑승자 영역을 '1명 / 2명 이상'으로 직접 분류 (EXP-003, 004 → EXP-007) |
| CCTV 자동 라벨로 미세조정했더니 판정이 오히려 나빠짐 | 자동 라벨의 약 90%가 가려진 뒷사람을 빠뜨려 '반쯤 보이는 사람은 배경'으로 학습 | 탐지 모델은 박스 품질용으로만 쓰고 판정은 분류기로 넘김 (EXP-005) |
| 인원 분류기가 CCTV 위치에 따라 Recall 0.17 / 0.93으로 갈림 | CCTV에서 2인 예시만 넣어 인원이 아니라 'CCTV 장면'을 외움(지름길) | 머리 모자이크 통일(EXP-008)로는 해결 안 됨 → AI Hub만으로 학습(EXP-009) → 같은 CCTV 장면의 1명·2명 crop을 같은 수로 넣어 해결 (EXP-013, count-v5) |
| 저화질 증강을 넣었더니 CCTV Recall 하락 | 흐린 2인 탑승에서 두 사람 단서가 사라져 '흐리면 1명'으로 기울어짐 | 저화질 증강을 빼고 비교 후 채택하지 않음 (EXP-010, 011) |
| 프레임마다 판정하면 흔들림 | 한 프레임의 분류는 가림·흐림에 약함 | 추적 구간을 5등분해 대표 프레임 5장을 투표(2표 이상)로 판정 (EXP-012, 013) |
| 스쿠터를 짧게 스친 추적이 다중 탑승으로 잡힘(시연 CCTV 02) | 탑승 프레임이 5장뿐인 짧은 추적도 후보였음 | 후보 조건을 탑승 프레임 15장·추적 1초 이상으로 올림 (EXP-013 권장 규칙) |
| 선명한 프레임으로 판정하면 더 나빠짐(31 → 18/52) | 선명도와 인원 단서가 비례하지 않음 | 판정은 신뢰도·크기로 고른 프레임, 선명한 프레임은 화면 표시용으로만 사용 (EXP-013) |
| 하이라이트 클립을 mp4(H.264)로 저장할 수 없음 | pip OpenCV 빌드에 H.264 인코더가 없음 | 브라우저가 재생하는 WebM(VP8)으로 저장 |
| 팀 학습 환경(노트북 MX450, VRAM 2GB)은 imgsz 640·batch 4 이하로 정해 둠(규칙 7절) | VRAM이 작아 960 해상도는 메모리가 허용할 때만 시도하도록 되어 있었음 | 학습을 RTX 4060 8GB에서 imgsz 960, batch 12로 진행. 규칙과 다른 점으로 PR #22에 명시 |

### 한계와 남은 과제

- **직접 촬영 영상 평가를 하지 못했습니다.** 계획한 핵심 지표(직접 촬영 영상의 이벤트 단위 Precision/Recall) 대신 AI Hub 다각도 CCTV 영상의 위반 구간 라벨로 평가했습니다.
- 학습 라벨은 자동 라벨(사람 검수 전)입니다. 정답이 아닌 후보 추적 24개도 사람이 검수하지 않아, 실제 오탐 수는 확정되지 않았습니다.
- 같은 킥보드의 추적 ID가 끊기면 이벤트가 두 건으로 나올 수 있습니다. 잇는 함수(`src/logic/tracker.py`)는 만들었지만 파이프라인에 아직 연결하지 않았습니다.
- 앞사람에 완전히 가려진 뒷사람은 인원 분리 이미지에서 따로 보이지 않을 수 있습니다(판정은 분류 확률로 합니다).
- 학습한 가중치는 AI Hub 이용정책 확인 전이라 공개하지 않았습니다.

## 데이터와 라이선스

| 데이터 | 용도 |
|---|---|
| AI Hub 개인형 이동장치 안전 데이터 | kickboard/person 자동 라벨, 인원 분류 학습 |
| AI Hub 다각도 CCTV '전동킥보드 앞뒤 2인 탑승' | CCTV 자동 라벨, 촬영 위치 단위 평가 |
| Roboflow Universe 킥보드 데이터 | 초기 시험 학습(EXP-001)에만 사용 |

- 데이터, 영상, 라벨, 가중치, 처리 결과(`outputs/`)는 저장소에 올리지 않습니다. AI Hub 데이터는 이용약관에 따라 재배포하지 않습니다.
- 출처별 형식, 확인 내용, 클래스 매핑은 [docs/data-sources.md](docs/data-sources.md), 라벨 기준은 [docs/labeling-guide.md](docs/labeling-guide.md)에 있습니다.
- 코드 라이선스: [AGPL-3.0](LICENSE) (Ultralytics와 같은 라이선스). 하이라이트 확대에 쓴 Real-ESRGAN 신경망 구조는 BSD-3이며 `src/train/sr.py`에 직접 구현했습니다(가중치는 별도).

## 윤리적 고려

- **개인 식별 목적이 아닙니다.** 킥보드 단위로 다중 탑승 여부만 판정하고, 사람이나 얼굴을 알아보는 기능은 없습니다.
- 파이프라인이 저장하는 모든 이미지·영상(클립, 캡처, 근거·하이라이트 이미지)은 **모든 사람 박스의 위쪽 30%(머리 영역)를 먼저 모자이크**하고, 원본 프레임은 저장하지 않습니다. 인원 분류기도 모자이크된 이미지로 학습·추론해 얼굴 정보에 의존하지 않습니다.
- 대여 기록 조회와 기록·통계에 보이는 킥보드 번호와 회원 ID는 **모의 데이터**이며 실제 사람·운영사와 관계없습니다. 실제 운영에서는 영상 판정만으로 처분하지 않고 운영자 확인(위반 확인 / 오탐)을 거치도록 설계했습니다.
- 외부 접속 링크는 비밀 키가 있어야 열리며, 서비스를 시작할 때마다 키가 바뀝니다(`-KeepKey`를 주지 않으면).

## 팀원과 역할

| 이름 | 역할 | 주요 작업 |
|---|---|---|
| 이유섭 | 모델 | YOLO26n 학습·평가, 인원 분류와 파이프라인 v2, 실험 기록, 시연 서비스 통합 |
| 최민규 | 데이터 | AI Hub 색인·분할·이미지 추출, 검수 배치, 라벨링 기준서, 데이터 출처 문서 |
| 이시준 | 로직·앱 | 탑승자 연관·정차·판정 로직, 박스 표시·머리 모자이크, 추적 잇기, 관제 화면(지도·리포트·기록·통계) |

회차별 수행 내용은 [docs/progress/](docs/progress/)에 있습니다.

## 협업 규칙

브랜치, 커밋, PR, 회차 마감 절차는 [Project_Rule.md](Project_Rule.md)에 있습니다. `main`에는 직접 push하지 않고, 모든 변경은 PR과 다른 팀원 1명의 리뷰를 거쳐 Merge commit으로 병합했습니다.

## 저장소 구조

```
app/          Streamlit 관제 화면 (views/: 관제 지도·검출 영상·기록·통계)
configs/      데이터·학습·로직 설정 (logic.yaml: 연관·판정·추적 잇기 임계값)
docs/         데이터 출처, 라벨링 기준서, 실험 기록, 회차별 진행 기록
scripts/      서비스 시작·중지
src/data/     데이터 변환·분할·자동 라벨        (데이터 담당)
src/train/    학습·추론·파이프라인·평가         (모델 담당)
src/logic/    탑승자 연관·판정·추적 잇기        (로직 담당)
src/utils/    박스 표시·머리 모자이크           (로직 담당)
tests/        단위 테스트 (pytest)
```
