#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LIMO PRO (ROS2 Humble) 주행 노드: global path(csv) 추종 + 장애물 회피·상대차 대응 (planner.py)

  python3 pro_racer.py --ros-args -p path_csv:=$PWD/maps/path.csv -p map:=$PWD/maps/exam.yaml -p v_max:=0.7

  위치   : TF map -> base_link  (localizer.py 가 map->odom, 드라이버 EKF 가 odom->base_link 를 발행)
  장애물 : /scan (라이다 점 전부 = 벽·박스·상대차 구분 없이 '닿으면 안 되는 점')
  출력   : /limo/ack_cmd (ackermann_msgs/AckermannDrive)  /  output:=twist 면 /cmd_vel
  출발   : 준비가 끝나면 'READY' 를 띄우고 Enter 를 기다린다. READY 전에 Enter 를 누르면 '출발 예약'(준비되는 즉시 출발)
           q + Enter 또는 Ctrl+C = 정지
판단 로직은 planner.py (ROS 무관, sim_exam.py 로 검증) 에 있다. 이 파일은 ROS 입출력만 한다.
"""
import math
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDrive
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Path
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool
from tf2_ros import Buffer, TransformListener

import pf_core as PF
from planner import DEFAULTS, Planner
from pp_core import PurePursuit, load_path


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class ProRacer(Node):
    def __init__(self):
        super().__init__('pro_racer')
        P = self.declare_parameter
        P('path_csv', '')
        P('map', '')
        P('map_frame', 'map')
        P('base_frame', 'base_link')
        P('scan_topic', '/scan')
        P('ack_topic', '/limo/ack_cmd')
        P('output', 'ack')             # ack = LIMO PRO (AckermannDrive) / twist = /cmd_vel
        P('twist_topic', '/cmd_vel')
        P('rate', 15.0)
        P('laps', 10.0)
        P('direction', 'cw')           # 경로를 도는 방향: cw(시계, 시험) / ccw / auto(차가 향한 쪽)
        P('wait_enter', True)          # False 면 READY 되는 즉시 출발(시험에선 쓰지 말 것)
        P('need_loc_ok', True)         # localizer 의 /loc/ok 가 True 일 때만 출발
        P('laser_x', float('nan'))
        P('laser_y', 0.0)
        P('laser_yaw', 0.0)
        P('steer_trim', 0.0)           # 직진이 한쪽으로 쏠리면 보정 [rad] (+ = 왼쪽)
        P('ld_min', 0.45)
        P('ld_gain', 0.45)
        P('ld_max', 1.2)
        P('scan_timeout', 0.5)
        for k, v in DEFAULTS.items():  # planner 파라미터 (v_max, margin, max_steer ...)
            P(k, v)
        g = lambda k: self.get_parameter(k).value
        self.g = g
        if not g('path_csv'):
            raise SystemExit('path_csv 파라미터가 필요해요: -p path_csv:=$PWD/maps/path.csv')
        x, y, _, v = load_path(g('path_csv'))
        pp = PurePursuit(x, y, v, wheelbase=g('wheelbase'), max_steer=g('max_steer'),
                         ld_min=g('ld_min'), ld_gain=g('ld_gain'), ld_max=g('ld_max'),
                         v_scale=1.0, laps=g('laps'), direction=g('direction'))
        gm = PF.GridMap(g('map')) if g('map') else None
        self.planner = Planner(pp, gm, **{k: g(k) for k in DEFAULTS})

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(LaserScan, g('scan_topic'), self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Bool, '/loc/ok', self.on_ok, 10)
        if g('output') == 'twist':
            self.pub = self.create_publisher(Twist, g('twist_topic'), 10)
        else:
            self.pub = self.create_publisher(AckermannDrive, g('ack_topic'), 10)
        self.pub_plan = self.create_publisher(Path, '/race/plan', 10)
        self.scan, self.scan_time, self.laser = None, None, None
        self.loc_ok = not g('need_loc_ok')
        self.go = False                 # Enter 눌림(출발 예약 포함)
        self.started = False
        self.finished = False
        self.ready_said = False
        self.t0 = None
        self.lap_seen = 0
        self.last_log = 0.0
        self.dt = 1.0 / g('rate')
        self.create_timer(self.dt, self.on_timer)
        threading.Thread(target=self.keyboard, daemon=True).start()
        self.get_logger().info('경로 %d점, 최고속도 %.2f m/s, %g바퀴. TF·스캔·위치 확정을 기다리는 중...' % (len(x), g('v_max'), g('laps')))

    # ---------------------------------------------------------------- 입력
    def keyboard(self):
        while rclpy.ok():
            try:
                line = sys.stdin.readline()
            except Exception:
                return
            if not line:
                time.sleep(0.2)
                continue
            if line.strip().lower() == 'q':
                self.get_logger().warn('q 입력 -> 정지')
                self.finished = True
                continue
            if not self.go:
                self.go = True
                self.get_logger().info('출발!' if self.ready_said else '출발 예약: 준비되는 즉시 출발합니다')

    def on_ok(self, msg):
        if self.g('need_loc_ok'):
            self.loc_ok = bool(msg.data)

    def on_scan(self, msg):
        self.scan = msg
        self.scan_time = self.get_clock().now()
        if self.laser is None:
            g = self.g
            if not math.isnan(g('laser_x')):
                self.laser = (g('laser_x'), g('laser_y'), g('laser_yaw'))
            else:
                try:
                    tr = self.tf_buffer.lookup_transform(g('base_frame'), msg.header.frame_id, Time(),
                                                         timeout=Duration(seconds=0.1)).transform
                    lx, ly = tr.translation.x, tr.translation.y
                    if abs(lx) > 0.35 or abs(ly) > 0.2:
                        lx, ly = 0.10, 0.0
                    self.laser = (lx, ly, yaw_of(tr.rotation))
                except Exception:
                    return
            self.get_logger().info('라이다 위치(base_link 기준) x %.3f y %.3f yaw %.1f°' % (self.laser[0], self.laser[1], math.degrees(self.laser[2])))

    # ---------------------------------------------------------------- 출력
    def send(self, speed, steer):
        steer = steer + self.g('steer_trim') if abs(speed) > 1e-3 else steer
        if self.g('output') == 'twist':
            m = Twist()
            m.linear.x = float(speed)
            m.angular.z = float(speed * math.tan(steer) / self.g('wheelbase'))
        else:
            m = AckermannDrive()
            m.speed = float(speed)
            m.steering_angle = float(steer)
        self.pub.publish(m)

    def stop(self):
        self.planner.v_cmd = 0.0
        self.send(0.0, 0.0)

    # ---------------------------------------------------------------- 주기
    def on_timer(self):
        g = self.g
        now = self.get_clock().now()
        if self.finished:
            self.stop()
            return
        try:
            t = self.tf_buffer.lookup_transform(g('map_frame'), g('base_frame'), Time(), timeout=Duration(seconds=0.02))
            pose = (t.transform.translation.x, t.transform.translation.y, yaw_of(t.transform.rotation))
        except Exception:
            self.stop()
            self.warn('TF %s->%s 없음 (localizer 가 위치를 아직 못 찾음?)' % (g('map_frame'), g('base_frame')))
            return
        if self.scan is None or self.laser is None or (now - self.scan_time) > Duration(seconds=g('scan_timeout')):
            self.stop()
            self.warn('/scan 이 안 들어와서 정지 중')
            return
        if not self.started:
            ready = self.loc_ok
            if ready and not self.ready_said:
                self.ready_said = True
                self.get_logger().info('=' * 50)
                self.get_logger().info('READY  위치 (%.2f, %.2f, %.0f°)  ->  Enter = 출발' % (pose[0], pose[1], math.degrees(pose[2])))
                self.get_logger().info('=' * 50)
            if not ready and self.ready_said:
                self.ready_said = False
                self.get_logger().warn('위치 확정이 풀림 (다시 찾는 중) -> 기다리는 중')
            if not (ready and (self.go or not g('wait_enter'))):
                self.stop()
                if not ready:
                    self.warn('위치 확정 기다리는 중 (/loc/ok)')
                return
            self.started = True
            self.t0 = time.time()
            self.get_logger().info('출발 (%s)' % time.strftime('%H:%M:%S'))

        sc = self.scan
        lx, ly, lyaw = self.laser
        pts = PF.scan_points(sc.ranges, sc.angle_min, sc.angle_increment, lx, ly, lyaw,
                             rmin=max(0.10, sc.range_min), rmax=min(8.0, sc.range_max))
        c, s = math.cos(pose[2]), math.sin(pose[2])
        pw = np.stack([pose[0] + c * pts[:, 0] - s * pts[:, 1], pose[1] + s * pts[:, 0] + c * pts[:, 1]], 1) if len(pts) else pts
        tsec = time.time()
        speed, steer, d = self.planner.step(pose[0], pose[1], pose[2], pw, tsec, self.dt)
        if d['done']:
            self.finished = True
            self.stop()
            self.get_logger().info('완주! %g바퀴 %.1f s. 정지합니다.' % (g('laps'), time.time() - self.t0))
            return
        self.send(speed, steer)
        lap = int(d['lap'])
        if lap > self.lap_seen:
            self.lap_seen = lap
            self.get_logger().info('LAP %d  %.1f s' % (lap, time.time() - self.t0))
        self.publish_plan()
        if tsec - self.last_log > 1.0:
            self.last_log = tsec
            self.get_logger().info('%3.0f%% | v %+.2f 조향 %+.2f | 옆이동 %+.2f | 앞 막힘 %s | 여유 %.2f m%s'
                                   % (100 * d['lap'], speed, steer, d['offset'],
                                      ('%.2f m' % d['d']) if d['d'] is not None else '없음', d.get('clear', 9.0),
                                      ' | 후진' if d.get('reverse') else ''))

    def publish_plan(self):
        pl = self.planner
        if not pl.last or getattr(pl, 'C', None) is None:
            return
        m = Path()
        m.header.frame_id = self.g('map_frame')
        m.header.stamp = self.get_clock().now().to_msg()
        for x, y in pl.C[::3]:
            ps = PoseStamped()
            ps.header = m.header
            ps.pose.position.x, ps.pose.position.y = float(x), float(y)
            ps.pose.orientation.w = 1.0
            m.poses.append(ps)
        self.pub_plan.publish(m)

    def warn(self, text):
        t = time.time()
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
            for _ in range(3):
                node.stop()                       # 종료할 때 반드시 정지 명령
                time.sleep(0.05)
        except Exception:
            pass
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
