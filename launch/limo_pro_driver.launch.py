# -*- coding: utf-8 -*-
"""대체 드라이버 (./run.sh driver2): 'ros2 launch wego teleop_launch.py' 로 /odom 이나 TF 가 안 나올 때 쓴다.
로봇에 깔린 패키지 중 있는 것만 골라서 켠다: URDF(TF) + Ackermann 모터 베이스 + 라이다 + EKF(odom->base_link)"""
import os

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, LogInfo
from launch.launch_description_sources import PythonLaunchDescriptionSource

PARTS = [  # (설명, 패키지, 후보 launch 파일들 - 앞에서부터 있는 것 사용)
    ('URDF/TF', 'limo_description', ['load_urdf.launch.py', 'limo_description.launch.py']),
    ('모터 베이스(Ackermann)', 'limo_base', ['limo_base_ackerman.launch.py', 'limo_base.launch.py']),
    ('라이다', 'ydlidar_ros2_driver', ['ydlidar.launch.py', 'ydlidar_launch.py']),
    ('EKF', 'robot_localization', ['limo_ekf_launch.py', 'ekf.launch.py']),
]


def generate_launch_description():
    from ament_index_python.packages import get_package_share_directory
    acts = []
    for what, pkg, files in PARTS:
        try:
            share = get_package_share_directory(pkg)
        except Exception:
            acts.append(LogInfo(msg='[driver2] %s: 패키지 %s 없음 -> 건너뜀' % (what, pkg)))
            continue
        f = next((os.path.join(share, 'launch', x) for x in files if os.path.exists(os.path.join(share, 'launch', x))), None)
        if f is None:
            acts.append(LogInfo(msg='[driver2] %s: %s 안에 launch 파일 없음 -> 건너뜀' % (what, pkg)))
            continue
        acts.append(LogInfo(msg='[driver2] %s: %s' % (what, f)))
        acts.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(f)))
    return LaunchDescription(acts)
