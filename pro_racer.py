#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LIMO PRO (ROS2 Humble) 주행 노드: global path(csv) 추종 + 장애물 감속/회피/추월

  경로   : make_global_path.py 가 만든 path.csv (x, y, curv, v)   - map 좌표
  위치   : pose_source:=tf   (기본) TF map -> base_link  (AMCL/SLAM 이 켜져 있어야 함)
           pose_source:=odom  /odom 만 사용. 시작 위치 = 경로 첫 점(또는 start_x/y/yaw), 방향 = 경로 진행방향.
                              (localization 없이 쓰는 비상용. 5바퀴면 오차가 쌓일 수 있음)
  장애물 : /scan  (QoS: sensor data / Best Effort - 라이다가 이 방식으로 publish)
  출력   : /limo/ack_cmd  (ackermann_msgs/AckermannDrive)

출력: output:=ack (LIMO PRO, 기본) / output:=twist (일반 LIMO, /cmd_vel). 어느 쪽인지는 `ros2 topic list` 로 확인.
실행 (teleop, cmd_vel_to_ack.py 는 끌 것 / /limo_status 의 control_mode 는 1):
  cd $D
  python3 pro_racer.py --ros-args -p path_csv:=$D/path.csv -p v_scale:=0.4

판단 로직은 전부 brain.py 안에 있다. 이 파일은 ROS 입출력만 한다.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rclpy
from ackermann_msgs.msg import AckermannDrive
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener

import racer_logic as RL
from brain import DEFAULTS, Brain
from pp_core import PurePursuit, load_path


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class ProRacer(Node):
    def __init__(self):
        super().__init__('pro_racer')
        P = self.declare_parameter
        P('path_csv', '')
        P('map_frame', 'map')
        P('base_frame', 'base_link')
        P('scan_topic', '/scan')
        P('ack_topic', '/limo/ack_cmd')
        P('output', 'ack')             # ack = LIMO PRO (AckermannDrive) / twist = 일반 LIMO (/cmd_vel Twist)
        P('twist_topic', '/cmd_vel')
        P('rate', 20.0)
        P('max_steer', 0.40)           # 문서 부록 B: 최대 조향 0.40 rad
        P('v_scale', 0.5)              # 경로 속도 배율 (처음엔 작게)
        P('laps', 5.0)                 # 시험: 5바퀴
        P('pose_source', 'tf')         # tf / odom
        P('odom_topic', '/odom')
        P('start_x', float('nan'))     # odom 모드 시작 위치 (nan 이면 경로 첫 점)
        P('start_y', float('nan'))
        P('start_yaw', float('nan'))
        P('direction', 'auto')         # auto / ccw / cw
        P('ld_min', 0.45)
        P('ld_gain', 0.45)
        P('ld_max', 1.4)
        P('front_offset', 0.0)         # 라이다가 거꾸로 달렸으면 3.14159
        P('scan_timeout', 0.5)         # 스캔이 이 시간 넘게 안 오면 정지
        for k, v in DEFAULTS.items():  # brain 파라미터 (wheelbase, d_stop, d_slow, avoid_* ...)
            P(k, v)

        g = lambda k: self.get_parameter(k).value
        self.g = g
        csv_path = g('path_csv')
        if not csv_path:
            raise SystemExit('path_csv 파라미터가 필요해요: -p path_csv:=$D/path.csv')
        x, y, _, v = load_path(csv_path)
        pp = PurePursuit(x, y, v, wheelbase=g('wheelbase'), max_steer=g('max_steer'),
                         ld_min=g('ld_min'), ld_gain=g('ld_gain'), ld_max=g('ld_max'),
                         v_scale=g('v_scale'), laps=g('laps'), direction=g('direction'))
        self.brain = Brain(pp, **{k: g(k) for k in DEFAULTS})

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(LaserScan, g('scan_topic'), self.on_scan, qos_profile_sensor_data)
        if g('output') == 'twist':
            self.pub = self.create_publisher(Twist, g('twist_topic'), 10)
        else:
            self.pub = self.create_publisher(AckermannDrive, g('ack_topic'), 10)

        self.odom0 = None
        self.odom = None
        if g('pose_source') == 'odom':
            sx, sy, syaw = g('start_x'), g('start_y'), g('start_yaw')
            if math.isnan(sx):
                sx, sy = float(x[0]), float(y[0])
            if math.isnan(syaw):
                k = 3
                syaw = math.atan2(float(y[k] - y[0]), float(x[k] - x[0]))
                if g('direction') == 'cw':
                    syaw += math.pi
            self.start = (sx, sy, syaw)
            self.create_subscription(Odometry, g('odom_topic'), self.on_odom, 10)
            self.get_logger().info('odom 모드: 시작 (%.2f, %.2f, %.2f rad) 로 가정' % self.start)
        self.scan = None
        self.scan_time = None
        self.dt = 1.0 / g('rate')
        self.finished = False
        self.last_log = 0.0
        self.create_timer(self.dt, self.on_timer)
        self.get_logger().info('경로 %d점 로드 (%s). TF %s->%s 와 /scan 을 기다리는 중...'
                               % (len(x), csv_path, g('map_frame'), g('base_frame')))

    def on_scan(self, msg):
        self.scan = msg
        self.scan_time = self.get_clock().now()

    def on_odom(self, msg):
        p = msg.pose.pose
        cur = (p.position.x, p.position.y, yaw_of(p.orientation))
        if self.odom0 is None:
            self.odom0 = cur
        self.odom = cur

    def odom_pose(self):
        """첫 odom 을 시작 위치로 놓고, 이후 이동량을 map 좌표로 옮긴다."""
        if self.odom is None:
            return None
        x0, y0, a0 = self.odom0
        dx, dy = self.odom[0] - x0, self.odom[1] - y0
        c, s = math.cos(-a0), math.sin(-a0)
        lx, ly = c * dx - s * dy, s * dx + c * dy
        sx, sy, sa = self.start
        c2, s2 = math.cos(sa), math.sin(sa)
        return (sx + c2 * lx - s2 * ly, sy + s2 * lx + c2 * ly,
                (sa + self.odom[2] - a0 + math.pi) % (2 * math.pi) - math.pi)

    def send(self, speed, steer):
        if self.g('output') == 'twist':
            m = Twist()
            m.linear.x = float(speed)
            m.angular.z = float(speed * math.tan(steer) / self.g('wheelbase'))   # 자전거 모델: 각속도 = v*tan(δ)/L
        else:
            m = AckermannDrive()
            m.speed = float(speed)
            m.steering_angle = float(steer)
        self.pub.publish(m)

    def stop(self):
        self.brain.v_cmd = 0.0
        self.send(0.0, 0.0)

    def on_timer(self):
        g = self.g
        now = self.get_clock().now()
        if g('pose_source') == 'odom':
            pose = self.odom_pose()
            if pose is None:
                self.stop()
                self.warn('/odom 이 안 들어와요')
                return
        else:
            try:
                t = self.tf_buffer.lookup_transform(g('map_frame'), g('base_frame'), Time(),
                                                    timeout=Duration(seconds=0.05))
            except Exception as e:
                self.stop()
                self.warn('TF %s->%s 없음 (AMCL/SLAM 이 켜져 있나요?): %s' % (g('map_frame'), g('base_frame'), e))
                return
            pose = (t.transform.translation.x, t.transform.translation.y, yaw_of(t.transform.rotation))
        if self.scan is None or (now - self.scan_time) > Duration(seconds=g('scan_timeout')):
            self.stop()
            self.warn('/scan 이 안 들어와서 정지 중')
            return

        sc = self.scan
        polar = RL.scan_to_polar(sc.ranges, sc.angle_min, sc.angle_increment,
                                 front_offset=g('front_offset'), rmin=max(sc.range_min, 0.06),
                                 rmax=min(sc.range_max, 8.0))
        tsec = now.nanoseconds * 1e-9
        speed, steer, d = self.brain.step(pose[0], pose[1], pose[2], polar, tsec, self.dt)
        if d['done']:
            if not self.finished:
                self.finished = True
                self.get_logger().info('완주! 정지합니다.')
            self.stop()
            return
        self.send(speed, steer)
        if tsec - self.last_log > 1.0:
            self.last_log = tsec
            self.get_logger().info('진행 %3.0f%% | 횡오차 %+.2f m | v %.2f (배율 %.2f) | 장애물 %s | 옆이동 %+.2f'
                                   % (100 * d['lap'], d['cte'], speed, d['scale'],
                                      ('%.2f m' % d['d']) if d['d'] is not None else '없음', d['offset']))

    def warn(self, text):
        t = self.get_clock().now().nanoseconds * 1e-9
        if t - self.last_log > 2.0:
            self.last_log = t
            self.get_logger().warn(text)


def main():
    rclpy.init()
    node = ProRacer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.stop()                       # 종료할 때 반드시 정지 명령
        except Exception:
            pass
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
