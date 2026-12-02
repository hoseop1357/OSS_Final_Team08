# 로컬 베타 변경 노트 (이유섭)

팀 공유 전에 이유섭 PC에서 혼자 진행한 변경을 기록한다. 2026-12-02에 `feat/beta-v2-integration` 브랜치로 push해 PR로 올렸고, 병합 전에 담당자(이시준: app/, 최민규: src/data/)가 이 노트를 보고 검토한다. 전체 진행 요약은 `docs/progress/beta-status-2026-12-02.md`와 그 PDF(`docs/beta-status-2026-12-02.pdf`)에 있다.

- 작업 브랜치: `beta/local` (기준: main `de5bccb`, 2026-11-29) → `feat/beta-v2-integration`
- 실행 환경: RTX 4060 8GB, Python 3.11 `.venv`, torch 2.14.1+cu126, Ultralytics 8.4.210

## 다른 담당자 파일을 고친 곳 (리뷰 필요)

`app/`은 이시준 담당이다(Project_Rule.md 4절). 아래 두 파일만 고쳤고, 기존 동작(샘플 이벤트, 시연용 가짜 캡처)은 그대로 둔다.

| 파일 | 바뀐 곳 | 이유 |
|---|---|---|
| `app/demo_snapshots.py` | `resolve()` 추가. `snapshot_path()`에 `base_dir` 인자(기본 `None`) 추가 | `pipeline.py`는 캡처·클립 경로를 `events.json` 기준 상대 경로로 적는다. 앱을 어느 폴더에서 실행해도 실제 캡처를 찾게 한다 |
| `app/streamlit_app.py` | `load_data()`가 이벤트 파일의 폴더도 돌려준다 | 위 상대 경로의 기준 폴더 |
| `app/streamlit_app.py` | 위반 상세 카드에 하이라이트 클립(`st.video`)과 설명 추가 | 이벤트에 `clip`이 있고 파일이 있을 때만 표시. 샘플 이벤트에는 `clip`이 없어 화면이 바뀌지 않는다 |
| `app/streamlit_app.py` | `time_source`가 `demo`면 '시연용 시각' 안내 | 영상 시작 시각을 모를 때 시각을 지어내지 않았음을 화면에 밝힌다(HANDOFF 9절) |
| `app/reviews.py` (신규, 2026-12-01) | `origin/feat/dashboard-ui`(이시준, 미병합)의 파일을 그대로 가져옴 | 위반 상세의 확인·오탐 버튼. 오탐 목록을 다음 학습의 '1명' 데이터로 쓴다(와이어프레임 메모) |
| `app/streamlit_app.py` (2026-12-01, 전면 개편) | 한 페이지 대시보드를 진입점(라우터)으로 바꾸고 상단 메뉴 2페이지(`app/views/main.py` 관제 지도, `app/views/camera.py` 검출 영상)로 나눔. 로고(`app/assets/logo.svg`), 초록 테마, 공용 모듈 `app/common.py` 추가 | 이유섭 화면 기획(2026-12-01): 좌상단 프로그램 이름, 상단 메뉴, 세종시 지도 + 오늘(한국 시각) 리포트, 활성 CCTV 클릭 시 검출 영상 페이지. '시연용' 문구는 화면에서 뺌(기획 요청) |
| `app/mock_rentals.py` (신규) | 검출 이벤트마다 그 시각·카메라 근처를 지난 모의 대여 기록 생성(`outputs/rentals.json`). 일부는 후보 2대(ambiguous) | 실제 운영사 데이터가 없는 동안 대여 조회 화면을 채움. 번호·ID는 가짜 형식 |
| `app/common.py` | 환경 변수 `KB_EVENTS_FILE`로 이벤트 파일 강제 지정 | 화면 테스트가 `outputs/events.json` 유무와 상관없이 샘플로 돌게 |
| `app/rentals.py` (신규) | 검출 시각·카메라 좌표로 대여 기록(일련번호·이용자 ID·GPS) 조회. matched / ambiguous / not_found | HANDOFF 9절 설계. 지금 기록은 모의 데이터(`outputs/rentals.json`) |
| `app/config/app.yaml`, `app/config/cameras.yaml` | 시간대·새로고침 주기·지도 중심·리뷰/대여 파일 경로·조회 허용값 추가. 카메라 이름 '시연 지점 N' → 'CCTV 0N', location_source를 configured로 | 화면에 '임의 위치' 문구를 내지 않기 위함. 좌표가 가상 배치라는 사실은 파일 주석에 남김 |
| `.streamlit/config.toml` (공통) | 초록 테마, headless, 포트 8501 | 상시 구동용 |
| `app/auth.py` (신규), `app/streamlit_app.py` | 비밀 링크 접근 제어: `?key=<접근 키>`로 들어온 세션만 화면을 봄. 키는 `outputs/access_key.txt`(Git 제외), 서비스 시작마다 새로 발급. 키 파일이 없으면 화면을 열지 않음 | 외부 접속(Cloudflare 터널)을 열되 아이디·비밀번호 입력은 없앰(이유섭 결정, 2026-12-01). 처음 만든 아이디·비밀번호 로그인은 걷어냄 |
| `scripts/start_service.ps1`, `scripts/stop_service.ps1` (신규) | 웹 서버 + Cloudflare quick tunnel 시작·중지. 외부 주소는 `outputs/public_url.txt` | 다른 네트워크에서 접속 |
| `.gitignore` (공통) | `.streamlit/secrets.toml`, `/logs/` 추가 | 계정 해시와 실행 로그가 커밋되지 않게 |
| `tests/test_app_events.py` | 옛 화면 실행 테스트(메트릭·선택 상자)를 새 2페이지 실행 테스트로 교체 | 화면 구조가 바뀜 |
| `app/events.py` (2026-12-01) | `Event`에 형식 v2 속성(`evidence`, `seg_image`, `judge`, `track_span`, `video`) 추가. `Track`, `VideoTracks`, `load_tracks()`, `find_tracks()` 추가 | 추적 단위 인원 분류 판정의 근거와 추적 영상 탭. 새 항목은 모두 선택이라 기존 샘플·테스트는 그대로 동작(`tests/test_app_v2.py` 3개 추가) |
| `app/views/camera.py` (2026-12-01) | 하이라이트 아래 안내를 '다중 탑승 의심 N% · 분리된 사람 N명 · 앞사람에 가려진 탑승자는 따로 분리되지 않을 수 있어요'로 바꿈 | segmentation이 가려진 뒷사람을 분리하지 못하는 경우가 많아, 판정 근거(분류 확률)와 분리 결과를 따로 보여 줌 |
| `app/config/cameras.yaml`, `app/config/app.yaml` (2026-12-02) | 카메라 8곳을 OpenStreetMap 도로 데이터의 실제 교차로(이름 있는 간선도로끼리 만나는 지점, 나성·도담·보람·소담·새롬·다정·종촌·대평동)로 옮기고 `place`(교차로 이름) 추가. 지도 중심을 8곳의 중앙(36.4895, 127.2710)으로 | 기존 가상 좌표가 금강 위에 놓이는 등 비현실적이었음(이유섭 지적). 실제 CCTV 설치 위치는 아님(파일 주석에 명시). 카메라 좌표가 바뀌어 `outputs/rentals.json`을 다시 생성 |
| `app/events.py`, `app/views/main.py`, `app/views/camera.py` (2026-12-02) | `Camera.place`(선택, 기본 빈 문자열) 추가. 지도 툴팁과 검출 영상 머리말·검출 정보에 교차로 이름 표시. `place`가 없으면 예전처럼 좌표만 보임 | 위치를 좌표 대신 사람이 읽는 이름으로 |

| `app/views/camera.py` (2026-12-02, `feat/camera-layout`) | 하이라이트를 한 장만 보이고(근거 이미지 5장 줄 제거) 영상과 세로 길이를 맞춤(열 너비 비를 영상·이미지 세로/가로 비로 계산, `aspect_hw`). 아래쪽에 있던 검출 정보·대여 조회·운영자 확인을 오른쪽 한 열로 옮김. 판정 확률·분리된 사람 수는 검출 정보 카드로 | 하이라이트 이미지가 너무 크게 나옴(이유섭 요청). 화면 한 줄에 영상·하이라이트·정보가 모두 보이게 |

| `app/config/cameras.yaml`, `app/config/app.yaml` (2026-12-02, `feat/live-demo`) | 카메라 16곳 추가(cam-09~24, 총 24곳). 보행이 많지만 순찰이 닿기 어려운 생활도로 교차로(학교·도서관·공원·상가 근처, 간선도로 교차로 제외)를 OSM에서 점수로 골랐다(선정 기준은 파일 주석). 지도 중심을 24곳 범위의 중앙으로 | 지도 카메라 수 확대 요청(이유섭). 카카오 API 키는 쓰지 않기로 해 OSM 도로 데이터 사용 |
| `app/common.py`, `app/views/main.py` (2026-12-02) | `load_all()`이 발생 시각이 아직 오지 않은 이벤트를 숨김. `live_signature()`(파일 변경 + 보이는 이벤트 수)로 지도 화면이 새 검출을 감지하면 다시 그리고 알림(toast)을 띄움 | 시연 이벤트를 하루에 걸쳐 미리 배정해 두면 그 시각에 들어오는 것처럼 보임(실시간성). 실제 운영에서는 미래 시각 이벤트가 없으므로 영향 없음 |
| `app/reviews.py`, `app/events.py` (2026-12-02) | `save_review(..., note)`로 판정 사유 저장(`outputs/reviews.json`의 `note`), `load_review_notes()`, `apply_reviews(..., notes)`, `Event.review_note`(기본 빈 문자열). 사유 없는 예전 리뷰 파일도 그대로 읽힘 | 운영자가 위반 확인·오탐을 누를 때 사유를 남김 |
| `app/views/camera.py` (2026-12-02) | 운영자 확인에 '판정 사유' 입력칸. 버튼이 상태와 사유를 함께 저장(같은 상태로 다시 눌러 사유만 고칠 수 있게 버튼 비활성화 조건 제거) | 위와 같음 |
| `app/views/stats.py` (2026-12-02) | 검출 목록에서 '추적 번호'를 빼고 '킥보드 번호'·'회원 ID'(검출 시각·카메라로 조회한 모의 대여 기록) 추가. '위반 사유' 열을 누르면 사유 창(`st.dialog`)이 열림. 표 선택을 행 단위에서 칸 단위로 바꿈. CSV에는 사유 전문 | 통계 화면 요청(이유섭). 운영사 이름(지쿠터 등)은 모의 데이터가 실제 운영사 기록으로 보이지 않게 쓰지 않음 |
| `app/views/main.py`, `app/events.py`, `app/config/app.yaml` (2026-12-02) | 지도를 멀리서 보면 동 단위 묶음 표시(카메라 수, 오늘 검출 수 배지), `detail_zoom`(15) 이상으로 확대하거나 동을 누르면 도로별 카메라 표시(브라우저 쪽 전환 스크립트 `ZoomSwitch`). 동·카메라 모두 오늘 검출이 있으면 빨강 깜빡임, 없으면 회색. 멀리서 누른 클릭은 카메라 페이지로 넘기지 않음. 리포트에 동별 검출 비율 원그래프(오늘, 오탐 제외, 8개 이상이면 '기타'로 묶음). `dong_of`, `group_by_dong`, `dong_counts` 추가 | 카메라가 24곳으로 늘어 지도가 복잡해짐(이유섭 요청) |
| `app/views/main.py` (2026-12-02, 수정) | 동·카메라 전환을 레이어 빼기 대신 마커 숨기기로 바꿈. 오늘 검출 없는 동 묶음은 흐리게 표시하고 클릭·툴팁 없음 | st_folium은 처음 그릴 때 지도에 있는 마커에만 클릭 신호를 연결해, 빼 두었던 카메라를 눌러도 페이지가 넘어가지 않았음 |
| `app/assets/logo.svg`, `app/assets/mark.svg`(신규), `app/streamlit_app.py`, `scripts/*_service.ps1` 주석 (2026-12-02) | 프로그램 이름을 'Double Check'로 변경. 겹친 체크 두 개 마크(초록 그라데이션) + 'Double'(진초록)·'Check'(초록) + 빨간 점(검출). 탭 제목 'Double Check · 킥보드 다중 탑승 관제', 탭 아이콘 `:material/done_all:`, 메뉴 접힘용 마크 | 이름 변경 요청(이유섭). '두 명 탑승(Double)을 확인(Check)한다' |
| `tests/test_app_dong.py` (신규) | 동 이름 추출, 동별 묶기·중심 좌표, 동별 건수(오탐 제외) (3개) | |
| `tests/test_app_live.py` (신규) | 사유 저장·유지·삭제, 사유 없는 옛 파일, `apply_reviews` 사유 적용, 미래 이벤트 숨김 (4개) | |

`src/logic/`, `src/utils/`, `configs/logic.yaml`은 import만 하고 고치지 않았다.

## 새로 추가한 파일 (이유섭 범위)

| 파일 | 내용 |
|---|---|
| `src/train/pipeline.py` | 영상 → 탐지·추적 → 연관 → 판정 → 캡처·하이라이트 클립·(선택) 전체 결과 영상 → `outputs/events.json`. 영상을 두 번 읽어 메모리를 아낀다 |
| `configs/train_pipeline.yaml` | 출력 폴더, 기본 카메라, 클립 앞뒤 여유(초), 코덱, 최대 가로 크기 |
| `tests/test_pipeline.py` | 가짜 박스와 합성 영상으로 판정·클립 범위·파일 저장·`events.json` 병합·앱 읽기 확인 (12개) |
| `docs/beta-changes.md` | 이 노트 |
| `src/train/eval_events.py`, `tests/test_eval_events.py` | 다각도 CCTV 2인 탑승 영상(val 94개)의 위반 구간 정답으로 이벤트 Recall을 잰다. 영상별 탐지 결과를 캐시해 판정 임계값만 바꿔 다시 잴 수 있다 |
| `configs/train_auto_v0.yaml` | 자동 라벨 v0로 2클래스 1차 학습 (imgsz 960, batch 12, epochs 150, patience 30) |
| `configs/train_predict_auto.yaml`, `configs/tracker_kickboard.yaml` | 새 모델용 추론 설정(imgsz 960)과 ByteTrack 설정(track_buffer 60, new_track_thresh 0.3) |
| `configs/train_cctv_v1.yaml` | 2차 학습(EXP-005): 1차 가중치에서 시작해 AI Hub 자동 라벨 + CCTV 자동 라벨(2배 오버샘플링)로 미세조정 (SGD lr0 0.002, epochs 80) |

`src/train/eval_events.py`에는 `--only <파일>`(적힌 영상만 평가)과 `--out-name`(결과 파일 이름)을 추가했다. 학습에 쓰지 않은 촬영 위치의 영상만 따로 재기 위해서다.

## 데이터 담당 범위에 추가한 파일 (최민규 리뷰 필요)

| 파일 | 내용 |
|---|---|
| `src/data/aihub_autolabel.py`, `tests/test_aihub_autolabel.py` | `rider_trial_v0`(AI Hub 묶음 박스 + 탑승 상태)에서 kickboard/person 자동 라벨을 만든다. 사람은 yolo26x로 전체 이미지와 묶음 박스 주변 확대 영역을 함께 검출하고, 탑승자 수가 탑승 상태(1인·끌고 감=1명, 2인 이상=2명 이상)와 맞지 않는 이미지는 버린다. 킥보드는 `roboflow_autolabel.draft_kickboard` 규칙을 쓴다. 기존 `roboflow_autolabel.py`는 import만 하고 고치지 않았다 |
| `src/data/mvcctv_autolabel.py`, `tests/test_mvcctv_autolabel.py` | 다각도 CCTV 2인 탑승 영상(val 94개)에서 kickboard/person 자동 라벨을 만든다. 라벨 JSON의 탑승자 keyframe 박스 3개를 보간해 탑승자 위치를 잡고, yolo26x(전체 + 확대 영역)로 찾은 사람 중 그 위치에 발이 있는 사람을 탑승자로 본다. 뒷사람은 앞사람과 가로 중심·발 높이가 가까울 때만 센다(옆 보행자·자전거 제외). 킥보드는 `draft_kickboard` 규칙에 바퀴 높이만큼 아래를 더한다. 촬영 위치 단위로 분할한다(train P6·P5 / val P2·P3 / test P18·P11·P10) |

CCTV 자동 라벨 v0(2026-11-29, `C:/kickboard_data/cctv_v0`): train 1,293 / val 254 / test 1,332장(영상 34 / 8 / 52개). 탑승자 2명이 따로 잡힌 프레임은 train 80 / val 10 / test 129장뿐이다(앞사람이 뒷사람을 가림). 위치가 맞지 않거나 사람을 못 찾은 프레임은 버렸다. 흐리게 찍힌 카메라 바로 앞 보행자는 교사 모델이 놓쳐 라벨이 빠진 경우가 있다.

자동 라벨 v0 결과(2026-11-29): 5,123장 중 4,568장 통과(train 3,667 / val 484 / test 417), 다중 탑승 이미지 train 282 / val 68 / test 52. 사람 검수를 거치지 않았으므로 Project_Rule.md 6.4절에 따라 평가 정답으로 쓰지 않는다.

## 이벤트 JSON에 추가된 키

`pipeline.py`가 쓰는 이벤트에는 기존 샘플 형식(`app/sample_data/events.json`)에 더해 아래 키가 있다. `app/events.py`의 `load_events()`는 수정 없이 읽는다.

- `video`: 원본 영상 파일 이름. 같은 영상을 다시 돌리면 그 영상의 이전 이벤트를 바꿔 쓴다.
- `clip`, `clip_start_frame`, `clip_end_frame`: 하이라이트 클립 경로(`clips/<id>.webm`)와 원본 기준 프레임 범위
- `snapshot`: `snapshots/<id>.jpg` (이전에는 항상 `null`)
- `start_sec`, `end_sec`, `snapshot_*`: `ViolationEvent.to_dict()` 그대로

## 알려진 제약

- 클립은 WebM(VP8)이다. pip OpenCV 빌드에는 H.264 인코더(openh264)가 없어 mp4(H.264)를 쓸 수 없다. 브라우저와 Streamlit은 WebM을 재생한다.
- 지금 가진 가중치(EXP-002 묶음 박스 + COCO 사람, 베타 모드)로는 이벤트가 0건이다. 2026-11-29 `st_e4668_c1`(947프레임, 약 72초 처리)에서 확인했다. 라벨상 2인 탑승인 프레임에서 앞사람이 뒷사람을 가려 사람 박스가 하나만 잡힌다(EXP-003과 같은 원인). 2클래스 모델을 학습하면 `--weights`만 바꾸면 된다.
- `outputs/events.json`이 있으면 앱은 샘플 대신 그 파일을 쓴다. 이벤트 0건인 결과를 남겨 두면 대시보드가 빈 화면이 된다.

## 실행

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m src.train.pipeline --weights <best.pt> --video <영상.mp4> `
    --camera cam-01 --start-time 2025-09-03T07:40:50+09:00 --save-video
.\.venv\Scripts\streamlit.exe run app/streamlit_app.py
```

베타(묶음 박스) 가중치로 시험할 때는 `--predict-config configs/train_predict_beta.yaml`을 붙인다. `person_weights: yolo26n.pt`는 실행 폴더 기준이므로 저장소 루트에 `yolo26n.pt`가 있어야 한다.
