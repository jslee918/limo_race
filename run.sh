#!/bin/bash
# =====================================================================================
#  LIMO PRO 시험용 실행 스크립트 (로봇 본체 터미널에서 실행)        사용:  ./run.sh 명령 [인자]
#
#  준비 (Wi-Fi 켜진 상태)
#    ./run.sh setup              도커 이미지 받기 + 컨테이너(limo_race) 만들기
#    ./run.sh build              (setup 의 이미지 받기가 안 될 때만) 로봇에서 이미지를 직접 만들기 (5~10분)
#    ./run.sh map 경로/지도.yaml  조교 지도를 maps/exam.yaml(.pgm) 로 복사
#    ./run.sh path               지도 -> global path (maps/path.csv) + 확인 그림 열기
#  주행 (Wi-Fi 꺼도 됨)  터미널 4개
#    T1  ./run.sh driver         로봇 드라이버 (라이다·모터·EKF). 안 되면 ./run.sh driver2
#    T2  ./run.sh loc            위치추정 (자동으로 시작 위치 찾기)
#    T3  ./run.sh rviz           위치 눈으로 확인, 틀리면 2D Pose Estimate  (확인 후 닫아도 됨)
#    T4  ./run.sh race 0.6       주행 (10바퀴) (READY 뜨면 Enter = 출발, q+Enter / Ctrl+C = 정지)
#  기타
#    ./run.sh check              센서·TF 점검        ./run.sh look   위치 확인 그림 열기
#    ./run.sh stop               주행 정지           ./run.sh clean  컨테이너·이미지·코드 전부 삭제(시험 끝)
# =====================================================================================
D=$(cd "$(dirname "$0")" && pwd)
C=limo_race
SUDO=${SUDO-sudo}
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}
export ROS_LOCALHOST_ONLY=${ROS_LOCALHOST_ONLY:-0}
MAP=${LIMO_MAP:-$D/maps/exam.yaml}
PATHCSV=$D/maps/path.csv
Y='\033[1;36m'; R='\033[1;31m'; N='\033[0m'
say() { echo -e "${Y}[run] $*${N}"; }
err() { echo -e "${R}[run] $*${N}"; }

image_name() {
  if [ -n "$LIMO_IMAGE" ]; then echo "$LIMO_IMAGE"; return; fi
  local url owner
  url=$(git -C "$D" remote get-url origin 2>/dev/null)
  owner=$(echo "$url" | sed -E 's#.*github.com[:/]([^/]+)/.*#\1#' | tr 'A-Z' 'a-z')
  [ -n "$owner" ] && [ "$owner" != "$url" ] && echo "ghcr.io/$owner/limo_race:latest" || echo "ghcr.io/jslee918/limo_race:latest"
}
dds_profile() {
  if [ "$ROS_LOCALHOST_ONLY" = 1 ]; then echo /opt/limo_dds/fastdds_udp_local.xml; else echo /opt/limo_dds/fastdds_udp.xml; fi
}
need_container() {
  if ! $SUDO docker ps --format '{{.Names}}' | grep -qx "$C"; then
    if $SUDO docker ps -a --format '{{.Names}}' | grep -qx "$C"; then $SUDO docker start "$C" >/dev/null
    else err "컨테이너가 없어요 -> 먼저 ./run.sh setup"; exit 1; fi
  fi
}
# 컨테이너 안에서 실행 (화면·키보드 연결: -it)
cx() {
  need_container
  local tty=-i; [ -t 0 ] && tty=-it
  $SUDO docker exec $tty -e ROS_DOMAIN_ID="$ROS_DOMAIN_ID" -e ROS_LOCALHOST_ONLY="$ROS_LOCALHOST_ONLY" \
      -e FASTRTPS_DEFAULT_PROFILES_FILE="$(dds_profile)" -e PYTHONUNBUFFERED=1 -w "$D" "$C" \
      bash -c "source /opt/ros/humble/setup.bash; $*"
}
host_ros() {
  unset FASTRTPS_DEFAULT_PROFILES_FILE
  source /opt/ros/humble/setup.bash 2>/dev/null
  for ws in "$HOME/wego_ws" "$HOME/agilex_ws" "$HOME/limo_ws" "$HOME/ros2_ws"; do
    [ -f "$ws/install/setup.bash" ] && source "$ws/install/setup.bash" && say "ROS 작업공간: $ws"
  done
  command -v ros2 >/dev/null || { err "로봇에 ROS2 가 안 잡혀요 (source /opt/ros/humble/setup.bash 확인)"; exit 1; }
}

cmd=${1:-help}; shift
case "$cmd" in
  setup)
    IMG=$(image_name)
    say "이미지: $IMG   (sudo 비밀번호를 물으면 입력)"
    if ! $SUDO docker image inspect "$IMG" >/dev/null 2>&1; then
      for t in 1 2 3; do
        say "이미지 받는 중 (시도 $t/3) ..."
        $SUDO docker pull "$IMG" && break
        sleep 3
      done
    fi
    if ! $SUDO docker image inspect "$IMG" >/dev/null 2>&1; then
      err "이미지 받기 실패. 인터넷 확인. 계속 안 되면: ./run.sh build  (로봇에서 직접 만들기)"; exit 1
    fi
    $SUDO docker rm -f "$C" >/dev/null 2>&1
    # --network host: 로봇 드라이버 토픽을 그대로 본다.  --user: 내 계정으로 실행(만든 파일이 root 소유가 안 되게)
    $SUDO docker run -d --name "$C" --network host --ipc host --user "$(id -u):$(id -g)" -e HOME=/tmp \
        -v "$D":"$D" -w "$D" "$IMG" sleep infinity >/dev/null || { err "컨테이너 실행 실패"; exit 1; }
    say "컨테이너 $C 실행됨. 확인:"
    cx "python3 -c 'import rclpy, numpy, scipy, ackermann_msgs; print(\"  라이브러리 OK\")'"
    ;;
  build)
    say "로봇에서 이미지 만들기 (인터넷 필요, 5~10분)"
    $SUDO docker build -f "$D/docker/Dockerfile" -t limo_race_local "$D" || { err "빌드 실패"; exit 1; }
    say "완료. 이제:  LIMO_IMAGE=limo_race_local ./run.sh setup"
    ;;
  map)
    SRC=${1:?사용: ./run.sh map 경로/지도.yaml}
    [ -f "$SRC" ] || { err "파일 없음: $SRC"; exit 1; }
    IMGF=$(python3 -c "import yaml,sys,os; y=yaml.safe_load(open(sys.argv[1])); p=str(y['image']); print(p if os.path.isabs(p) else os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), p))" "$SRC") \
      || { err "yaml 을 못 읽음"; exit 1; }
    [ -f "$IMGF" ] || { err "지도 그림 파일이 없어요: $IMGF  (yaml 의 image: 이름과 파일 이름이 같아야 함)"; exit 1; }
    EXT="${IMGF##*.}"
    mkdir -p "$D/maps"
    cp "$IMGF" "$D/maps/exam.$EXT"
    python3 -c "import yaml,sys; y=yaml.safe_load(open(sys.argv[1])); y['image']='exam.'+sys.argv[2]; yaml.safe_dump(y, open(sys.argv[3],'w'), sort_keys=False)" "$SRC" "$EXT" "$D/maps/exam.yaml"
    rm -f "$PATHCSV"
    say "지도 복사: $D/maps/exam.yaml (+ exam.$EXT).  다음: ./run.sh path"
    ;;
  path)
    [ -f "$MAP" ] || { err "지도 없음: $MAP  -> ./run.sh map 경로/지도.yaml"; exit 1; }
    cx "python3 make_global_path.py '$MAP' '$PATHCSV' --vmax 1.0 $*" || { err "경로 생성 실패 (--clearance 0.15 처럼 값을 줄여 다시: ./run.sh path --clearance 0.15)"; exit 1; }
    say "확인 그림을 엽니다: 빨간 선이 트랙 가운데를 한 바퀴 돌아야 정상 (닫으면 계속)"
    (xdg-open "${PATHCSV%.csv}_preview.png" >/dev/null 2>&1 &)
    ;;
  driver)
    host_ros
    say "드라이버 실행: ros2 launch wego teleop_launch.py   (이 창은 그대로 두기, 끌 땐 Ctrl+C)"
    ros2 launch wego teleop_launch.py
    ;;
  driver2)
    host_ros
    say "대체 드라이버 실행 (URDF + Ackermann 베이스 + 라이다 + EKF)"
    ros2 launch "$D/launch/limo_pro_driver.launch.py"
    ;;
  check)
    cx "python3 check_robot.py"
    ;;
  loc)
    [ -f "$MAP" ] || { err "지도 없음: $MAP"; exit 1; }
    [ -f "$PATHCSV" ] || say "경고: 경로(maps/path.csv)가 없어서 지도 전체에서 위치를 찾습니다(느림). 먼저 ./run.sh path 권장"
    cx "python3 localizer.py --ros-args -p map:='$MAP' -p path_csv:='$PATHCSV' $*"
    ;;
  race)
    V=${1:-0.6}; LAPS=${2:-10}; EXTRA="${*:3}"
    [ -f "$PATHCSV" ] || { err "경로 없음 -> ./run.sh path"; exit 1; }
    say "주행: 최고속도 $V m/s, $LAPS 바퀴.  READY 뜨면 Enter = 출발 / q + Enter = 정지"
    cx "python3 pro_racer.py --ros-args -p path_csv:='$PATHCSV' -p map:='$MAP' -p v_max:=$V -p laps:=$LAPS $EXTRA"
    ;;
  rviz)
    host_ros
    command -v rviz2 >/dev/null || { err "rviz2 가 없어요 -> ./run.sh look 으로 그림 확인"; exit 1; }
    [ -n "$DISPLAY" ] || export DISPLAY=:0
    say "RViz: 빨간 라이다 점이 지도의 검은 벽과 겹치면 OK."
    say "어긋나면 위쪽 '2D Pose Estimate' 클릭 -> 지도에서 차 위치를 누른 채 달릴 방향으로 끌기"
    rviz2 -d "$D/rviz/race.rviz"
    ;;
  look)
    F="$(dirname "$MAP")/loc_check.png"
    [ -f "$F" ] && (xdg-open "$F" >/dev/null 2>&1 &) || err "아직 그림 없음 (loc 이 위치를 찾으면 생김)"
    ;;
  pose)
    X=${1:?사용: ./run.sh pose X Y 각도deg}; YY=${2:?}; A=${3:?}
    cx "python3 -c \"
import math,rclpy,time
from geometry_msgs.msg import PoseWithCovarianceStamped
rclpy.init(); n=rclpy.create_node('pose_once'); p=n.create_publisher(PoseWithCovarianceStamped,'/initialpose',10)
m=PoseWithCovarianceStamped(); m.header.frame_id='map'; m.pose.pose.position.x=$X; m.pose.pose.position.y=$YY
a=math.radians($A); m.pose.pose.orientation.z=math.sin(a/2); m.pose.pose.orientation.w=math.cos(a/2)
t=time.time()
while time.time()-t<1.0: p.publish(m); rclpy.spin_once(n,timeout_sec=0.1)
print('보냄')\""
    ;;
  stop)
    need_container
    $SUDO docker exec "$C" pkill -INT -f pro_racer.py 2>/dev/null
    sleep 1
    cx "timeout 3 ros2 topic pub -t 5 -r 10 /limo/ack_cmd ackermann_msgs/msg/AckermannDrive '{speed: 0.0, steering_angle: 0.0}' >/dev/null 2>&1"
    say "정지 명령 보냄"
    ;;
  clean)
    IMG=$(image_name)
    echo "지울 것: 컨테이너 $C, 이미지 $IMG / limo_race_local, 코드 폴더 $D"
    read -r -p "진행? (y/N) " ans; [ "$ans" = y ] || { echo 취소; exit 0; }
    $SUDO docker rm -f "$C" 2>/dev/null
    $SUDO docker rmi "$IMG" limo_race_local 2>/dev/null
    $SUDO docker image prune -f >/dev/null 2>&1
    cd / && rm -rf "$D" 2>/dev/null || $SUDO rm -rf "$D"
    say "삭제 끝. 남은 것:"; $SUDO docker ps -a; $SUDO docker images
    ;;
  *)
    sed -n '2,20p' "$0"
    ;;
esac
