# LIMO PRO 기말 레이스 — 내 코드 (ROS2 Humble)

조교 지도(pgm/yaml)만 받아서: **경로 생성 → 시작 위치 찾기 → 위치추정하며 장애물·상대차 피해 5바퀴**.
모든 명령은 로봇 본체 터미널에서 `./run.sh 명령` 한 줄. 도커 안에 들어갈 필요 없음.

## 시험 조건 (12/16)
- 8 x 8 m, 최소 폭 1 m, **시계방향** 주행. 노란 선 = 출발선(반대편에도 하나, 상대차용)
- 장애물: 라바콘. 지도(.pgm/.yaml)는 준비시간에 USB 로 받음
- 코드 기본값: 시계방향만 찾고 시계방향으로만 돈다 (`direction:=cw`)

## 구조
| 파일 | 하는 일 |
|---|---|
| `make_global_path.py` | 지도 → 트랙 중심선 global path (`maps/path.csv`) + 확인 그림 |
| `pf_core.py` | 위치추정 핵심: 지도 거리장, 파티클 필터, 자동 시작위치 찾기, 클릭 스냅 |
| `localizer.py` | 위치추정 ROS 노드 → TF `map→odom`, `/map`, `/loc/ok` |
| `planner.py` | 로컬 플래너: 경로를 옆으로 민 후보 63개 중 안 부딪히는 길 선택(박스·상대차·벽 공통), 막히면 감속·정지·후진 |
| `pp_core.py` | Pure Pursuit, 바퀴 수 계산 |
| `pro_racer.py` | 주행 ROS 노드: READY → Enter 출발 → `/limo/ack_cmd` |
| `check_robot.py` | 센서·TF 점검 |
| `sim_exam.py` | ROS 없는 시험 흉내 시뮬레이터 (덕트 트랙, ±110° 라이다, odom 오차, 박스 2개, 상대차) |
| `run.sh` | 모든 실행 명령 |
| `docker/Dockerfile`, `.github/workflows/docker.yml` | 이미지 자동 빌드 → `ghcr.io/<아이디>/limo_race:latest` |

## 시험 당일 (요약)
```bash
cd ~/Documents && git clone https://github.com/jslee918/limo_race.git && cd limo_race
./run.sh setup                         # 이미지 받기 + 컨테이너
./run.sh map /media/wego/USB/지도.yaml  # 조교 지도 복사 -> maps/exam.yaml
./run.sh path                          # 경로 만들기 + 그림 확인
# Wi-Fi 끄기
./run.sh driver      # T1
./run.sh loc         # T2
./run.sh rviz        # T3 (위치 확인, 틀리면 2D Pose Estimate)
./run.sh race 0.6    # T4  READY -> Enter
# 끝: 모든 창 Ctrl+C -> ./run.sh clean
```

## 시뮬레이터 (노트북, ROS 불필요)
```bash
pip install numpy scipy pillow pyyaml
python3 sim_exam.py --track complex --init click        # 한 번 돌리고 그림 저장
python3 sim_exam.py --track hairpin --batch 6 --laps 3  # 여러 번
```
