# LIMO PRO(Jetson, ARM64) 시험용 실행 환경: ROS2 Humble + 이 저장소 코드가 쓰는 라이브러리
# GitHub Actions(.github/workflows/docker.yml)가 자동으로 빌드해서 ghcr.io/<아이디>/limo_race:latest 로 올린다.
FROM ros:humble-ros-base

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-humble-ackermann-msgs \
        ros-humble-tf2-ros-py \
        python3-numpy python3-scipy python3-yaml python3-pil \
    && rm -rf /var/lib/apt/lists/*

# DDS(ROS2 통신) 설정: 공유메모리 대신 UDP 만 쓴다. 호스트(드라이버)와 컨테이너 사이에서 공유메모리 권한 문제로
# '토픽 목록은 보이는데 데이터가 안 오는' 일을 막는다. ROS_LOCALHOST_ONLY=1 이면 127.0.0.1 전용 파일을 쓴다(run.sh 가 고름)
COPY docker/fastdds_udp.xml docker/fastdds_udp_local.xml /opt/limo_dds/

# 코드도 이미지 안에 한 벌 넣어 둔다(/opt/limo_race). 시험 땐 git clone 한 폴더를 마운트해서 쓰고, clone 이 안 되면 이걸 쓴다
COPY *.py /opt/limo_race/
COPY run.sh /opt/limo_race/
COPY launch /opt/limo_race/launch
COPY rviz /opt/limo_race/rviz

RUN echo 'source /opt/ros/humble/setup.bash' >> /etc/bash.bashrc
WORKDIR /opt/limo_race
CMD ["sleep", "infinity"]
