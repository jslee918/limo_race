# LIMO PRO 레이싱 (Q1 / Q2 / Q3) 실행 순서 — 시험용 (차에서 직접 타이핑, 5바퀴)

## 일반 LIMO(limo1) 인 경우
`ros2 topic list` 에 /limo/ack_cmd 가 없고 /cmd_vel 만 있으면 실행 명령 끝에  -p output:=twist  를 붙인다.
(Ackermann 모드로 켜져 있어야 함. 조향/속도 한계, base 프레임 이름(base_link / base_footprint)은 ros2 topic echo 로 확인)

## 시험 당일 요약 (맵은 미리 받음, 차에서 git clone)
1) 컨테이너 진입 (docker start / exec)           2) cd ~ && git clone https://github.com/<아이디>/<저장소>.git && cd <저장소>
3) 받은 맵의 yaml 로 경로 생성:  python3 make_global_path.py <맵>.yaml path.csv   → path_preview.png 확인
4) bringup + localization(AMCL, map:=<맵>.yaml, RViz 로 2D Pose Estimate 로 시작 위치 지정)
5) python3 pro_racer.py --ros-args -p path_csv:=$PWD/path.csv -p v_scale:=0.4     (laps 기본 5)
   localization 이 안 되면 비상: 시작 자리에 차를 놓고  -p pose_source:=odom  추가 (경로 첫 점·진행방향에서 출발한다고 가정)

파일: `make_global_path.py` `pp_core.py` `racer_logic.py` `brain.py` `pro_racer.py` (전부 같은 폴더 `$D`에 둔다)
(`sim_race.py`, `test_logic.py`는 노트북에서 검증용, 차에는 안 올려도 됨)

## 0. 사전 준비 (한 번만)
노트북 → 차로 파일 복사 (노트북 터미널에서):
    scp make_global_path.py pp_core.py racer_logic.py brain.py pro_racer.py wego@172.30.1.121:~/Documents/team1/

## 1. 매핑 (맵 저장까지) — 기존 PDF 절차 그대로
    cd $D   (맵 저장한 폴더)
맵 파일 `map1.yaml`, `map1.pgm` 이 `$D` 에 있어야 함.

## 2. 전역 경로 생성 (차 또는 노트북, ROS 필요 없음)
    cd $D
    python3 make_global_path.py map1.yaml path.csv
→ `path.csv`, `path_preview.png` 생성. **preview를 꼭 열어서** 경로가 트랙 한가운데로 한 바퀴 닫혀 있는지 확인.
(열린 방 맵이면 loop 실패 → 시험 트랙은 닫힌 트랙이라 정상 동작)

## 3. 주행 (터미널 순서)
터미널 A (bringup, 팀 1명만):   ros2 launch wego teleop_launch.py
터미널 B (SLAM 맵 기준 pose 필요 → 매핑 때 쓴 localization/slam 을 켜둔다. map→base_link TF 가 있어야 함)
터미널 C:
    cd $D
    python3 pro_racer.py --ros-args -p path_csv:=$D/path.csv -p v_scale:=0.4
- 키보드 teleop 과 cmd_vel→ack 변환 노드는 꺼둔다. 리모컨/`control_mode` 가 1(command)인지 확인.
- 멈추기: Ctrl+C (노드가 정지 명령을 보내고 종료).

## 4. 속도 올리기 (안전하게 단계적으로)
    v_scale 0.4 → 0.6 → 0.8 → 1.0     (한 번에 0.2씩, 완주 확인 후 올림)
예:  python3 pro_racer.py --ros-args -p path_csv:=$D/path.csv -p v_scale:=0.6 -p laps:=3.0

## 5. 주요 파라미터 (-p 이름:=값)
| 이름 | 기본 | 의미 |
|---|---|---|
| v_scale | 0.5 | 전체 속도 배율 (가장 먼저 조정) |
| v_max | 0.8 | 속도 상한 [m/s] |
| laps | 코드 기본 | 몇 바퀴 달릴지 |
| direction | auto | 방향 (`cw`/`ccw` 지정 가능) |
| avoid | true | 장애물 회피 on/off (Q1은 상관 없음) |
| d_stop / d_slow | 0.35 / 1.2 | 이 안이면 정지 / 이 밖이면 감속 없음 |
| avoid_max | 0.6 | 옆으로 비킬 수 있는 최대 거리 |
| front_offset | 0 | 라이다 앞 방향 보정 [rad]. 장애물 반응이 반대면 3.14159 |
| max_steer | 0.40 | 조향 한계 [rad] |

## 6. 문제 생겼을 때
- 차가 안 움직임: `ros2 topic echo /limo_status` 의 control_mode=1 확인, TF(map→base_link) 확인, `/scan` 들어오는지 확인
- 장애물을 못 보거나 엉뚱한 쪽으로 피함: `-p front_offset:=3.14159`
- 벽에 붙어 달림/코너에서 밖으로 나감: v_scale 낮추기
- 장애물 앞에서 멈춰 섬(피할 공간 없음): avoid_max 올리기 or 트랙 폭 확인
- 스캔/TF 끊기면 자동 정지 (안전장치)

## 7. 시뮬레이션 검증 결과 (노트북, 폭 1.8m 스타디움 트랙 35 m, 0.8 m/s 상한)
| 시나리오 | 결과 |
|---|---|
| Q1 장애물 없음 | 완주 44.5 s, 충돌 없음 |
| Q2 고정 장애물 5개 | 완주 44.9 s, 충돌 없음 (트랙 반폭 0.7/0.9/1.2 모두) |
| Q3 느린 상대차(0.35 m/s) | 8.4 s 에 추월, 완주 44.6 s, 충돌 없음 |
※ 시뮬은 이상적 센서/위치 가정. 실차에선 v_scale 낮게 시작.
