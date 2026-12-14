#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""센서·TF 점검 (컨테이너 안에서):  ./run.sh check
5초 동안 /scan, /odom, /odometry/filtered 가 몇 Hz 로 오는지, TF odom->base_link·base_link->라이다 가 있는지,
/limo/ack_cmd 를 듣는 쪽(모터 드라이버)이 있는지 보여 준다."""
import math
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener

rclpy.init()
n = rclpy.create_node('check_robot')
cnt = {'/scan': 0, '/odom': 0, '/odometry/filtered': 0}
info = {}


def mk(name):
    def cb(m):
        cnt[name] += 1
        if name == '/scan' and 'scan' not in info:
            import numpy as np
            r = np.asarray(m.ranges, float)
            ok = np.isfinite(r) & (r > 0.05)
            info['scan'] = (m.header.frame_id, math.degrees(m.angle_min), math.degrees(m.angle_max), len(r), int(ok.sum()))
    return cb


n.create_subscription(LaserScan, '/scan', mk('/scan'), qos_profile_sensor_data)
n.create_subscription(Odometry, '/odom', mk('/odom'), 10)
n.create_subscription(Odometry, '/odometry/filtered', mk('/odometry/filtered'), 10)
buf = Buffer()
TransformListener(buf, n)
t0 = time.time()
while time.time() - t0 < 5.0:
    rclpy.spin_once(n, timeout_sec=0.05)
print('\n===== 점검 결과 (5초) =====')
for k, v in cnt.items():
    print('  %-20s %5.1f Hz  %s' % (k, v / 5.0, 'OK' if v > 0 else '<- 안 들어옴'))
if 'scan' in info:
    f, a0, a1, nn, ok = info['scan']
    print('  라이다 frame=%s, 각도 %.0f~%.0f°, 점 %d개 중 유효 %d개' % (f, a0, a1, nn, ok))
for a, b in (('odom', 'base_link'), ('base_link', info.get('scan', ('laser_link',))[0])):
    try:
        tr = buf.lookup_transform(a, b, Time()).transform
        print('  TF %s -> %s : OK  (x %.3f y %.3f)' % (a, b, tr.translation.x, tr.translation.y))
    except Exception:
        print('  TF %s -> %s : 없음 <- %s' % (a, b, '드라이버의 EKF 확인 (./run.sh driver2 시도)' if a == 'odom' else 'URDF(robot_state_publisher) 확인. 없으면 라이다를 0.10 m 앞으로 가정함'))
subs = n.count_subscribers('/limo/ack_cmd')
print('  /limo/ack_cmd 구독자 %d개 %s' % (subs, '(모터 드라이버 OK)' if subs else '<- 모터 드라이버가 명령을 안 들음! 드라이버 확인 또는 output:=twist'))
print('  /cmd_vel 구독자 %d개' % n.count_subscribers('/cmd_vel'))
print('==========================\n')
n.destroy_node()
rclpy.shutdown()
