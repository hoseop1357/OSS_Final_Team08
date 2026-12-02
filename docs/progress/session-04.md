# 회차 04 (2026-12-02) — v0.4

> 초안: 이시준이 2026-12-02 수업 중 작성. `<!-- 병합 후 채움 -->` 표시는 PR이 병합된 뒤 번호와 결과로 바꾼다. 하지 않은 일은 쓰지 않는다.

## 이번 회차 목표

CCTV 영상에서 다중 탑승을 실제로 잡는 판정 파이프라인(v2)과 시연 서비스 통합, 대시보드 기록·통계 화면, 끊긴 추적 ID 잇기

## 팀원별 수행 내용

- 이유섭 (모델):
  - PR #22 로컬 베타 통합(`feat/beta-v2-integration`, 2026-11-29 ~ 12-02 작업)
    - AI Hub·다각도 CCTV 자동 라벨로 kickboard/person 2클래스 탐지 학습(EXP-004, EXP-005)
    - 탑승 인원 분류(YOLO26n-cls, '1명 / 2명 이상')와 추적 단위 판정(`src/train/pipeline_v2.py`, `count_judge.py`), count-v0 ~ v5 실험(EXP-007 ~ 013)
    - 추적 단위 평가(`track_feats.py`, `eval_count_tracks.py`), 영상 단위 이벤트 평가(`eval_events.py`)
    - 시연 서비스: 관제 지도·검출 영상 2페이지, 비밀 링크 접근, 모의 대여 조회, Cloudflare 터널 시작·중지 스크립트(`app/` 변경은 `docs/beta-changes.md`에 파일별 기록)
  - <!-- 병합 후 채움: 이시준 PR 리뷰·승인 -->
- 최민규 (데이터):
  - <!-- 병합 후 채움: 이번 회차 PR -->
  - PR #22의 `src/data/aihub_autolabel.py`, `src/data/mvcctv_autolabel.py` 교차 리뷰는 병합 전에 하지 못함(사후 검토 필요)
- 이시준 (로직·앱):
  - PR #22 리뷰·승인, 병합
  - <!-- PR 번호 --> `feat/dashboard-stats`: 기간·시간대·날짜·지점·상태별 집계 함수와 테스트, 기록·통계 페이지(검출 목록·CSV·통계). 미병합 브랜치 `feat/dashboard-ui`(11-25)의 목록·통계 탭을 새 화면 구조로 옮김
  - <!-- PR 번호 --> `fix/rental-mock-notice`: 모의 대여 기록(이용자 ID) 화면에 모의 데이터 안내 표시
  - <!-- PR 번호 --> `feat/track-stitch`: 끊긴 킥보드 추적 ID 잇기(`src/logic/tracker.py`, `configs/logic.yaml`의 `stitch` 절)와 단위 테스트
  - 회차 03 진행 기록 소급 작성(이 PR)

## 결과 및 수치

- 이번 회차 main 병합: PR #22 <!-- 병합 후 채움 -->
- main pytest: PR #22 병합 직후 259개 통과(이시준 PC, Python 3.12에서 확인) <!-- 마감 시 다시 측정 -->
- 탐지 (YOLO26n, imgsz 960, 자동 라벨 기준이라 참고값): EXP-005 CCTV test 위치 mAP50 0.849, mAP50-95 0.478 / AI Hub test mAP50 0.894
- 인원 분류: count-v5 채택(AI Hub F1 0.916)
- 추적 단위 평가 (CCTV test 위치 영상 52개, EXP-013): count-v5 권장 규칙으로 40/52 맞힘, 정밀도 0.784, F1 0.776
  - 52개 중 10개는 탐지·추적 단계에서 정답 킥보드를 놓침. 정답이 아닌 후보 추적 24개는 사람이 검수하지 않음
- 시연 영상 5개에서 이벤트 6건(2건은 라벨 정답 추적과 자동 매칭 안 됨)
- 규칙과 다른 점(PR #22에 명시): 학습은 RTX 4060 8GB, batch 12·128. 기능별 브랜치가 아니라 PR 하나로 통합

## 다음 회차 목표

- 정답이 아닌 후보 추적 24개 사람 검수로 실제 오탐 수 확정
- 추적 잇기(`src/logic/tracker.py`)를 파이프라인 v2에 연결해 같은 킥보드가 이벤트 두 건으로 나오는 문제 확인(파이프라인은 이유섭 범위)
- 판정 로직 위치 정리: v2 판정(`src/train/count_judge.py`)과 임계값(`configs/train_pipeline_v2.yaml`)을 규칙 5.1절(판정은 `src/logic/`, 임계값은 `configs/logic.yaml`)에 맞출지 결정
- 탐지 단계에서 놓친 영상 10개 분석
- AI Hub 데이터로 학습한 가중치의 Release 첨부 가능 여부(이용정책) 확인
