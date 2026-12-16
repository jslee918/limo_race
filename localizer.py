#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
위치추정 노드 (ROS2 Humble):  조교 지도(map.yaml) 위에서 '지금 차가 어디 있는지' 계속 계산한다.

  python3 localizer.py --ros-args -p map:=$PWD/maps/exam.yaml -p path_csv:=$PWD/maps/path.csv

하는 일
  - 시작하면 차가 멈춰 있는 동안 스캔 5장으로 지도 전체(경로 근처)에서 자동으로 시작 위치를 찾는다.
  - RViz 의 '2D Pose Estimate' 로 찍으면 그 근처에서 스캔이 가장 잘 맞는 자리로 스냅해서 그걸 쓴다(항상 우선).
  - 달리는 동안: 파티클 필터 (pf_core.ParticleFilter). 바퀴/IMU 이동량 = TF odom->base_link (드라이버의 EKF 가 발행)
  - 결과: TF map->odom 발행 (그래서 TF map->base_link 가 생긴다 -> pro_racer.py 가 이걸 읽는다)
          /map (RViz 표시용), /loc/pose, /loc/particles, /loc/ok (Bool, 위치 확정 여부), /race/path (global path)
  - 확정될 때마다 maps/loc_check.png 저장 (지도 + 라이다 점 + 차). RViz 없이도 눈으로 확인 가능.

파라미터 (-p 이름:=값)
  map           지도 yaml (필수)
  path_csv      make_global_path.py 결과 (있으면 자동 찾기가 경로 근처만 봐서 빠르고 정확)
  init_x/y/yaw  시작 자세를 직접 줄 때 (주면 자동 찾기 안 함)
  laser_x/y/yaw 라이다 위치(base_link 기준). 기본은 TF 에서 읽고, TF 가 없으면 0.10/0/0
  direction     cw(기본, 시계방향으로 달리는 자세만 찾음) / ccw / auto
  particles 500, beams 60
"""
import math
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray, PoseStamped, PoseWithCovarianceStamped, TransformStamped
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Empty
from tf2_ros import Buffer, TransformBroadcaster, TransformListener

import pf_core as PF


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def quat(yaw):
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


def compose(a, b):
    """2D 자세 합성 a ⊕ b"""
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], PF.wrap(a[2] + b[2]))


def inverse(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (-c * a[0] - s * a[1], s * a[0] - c * a[1], -a[2])


class Localizer(Node):
    def __init__(self):
        super().__init__('localizer')
        P = self.declare_parameter
        P('map', '')
        P('path_csv', '')
        P('scan_topic', '/scan')
        P('map_frame', 'map')
        P('odom_frame', 'odom')
        P('base_frame', 'base_link')
        P('init_x', float('nan'))
        P('init_y', float('nan'))
        P('init_yaw', float('nan'))
        P('laser_x', float('nan'))
        P('laser_y', 0.0)
        P('laser_yaw', 0.0)
        P('particles', 500)
        P('beams', 60)
        P('check_png', '')
        P('direction', 'cw')           # 주행 방향: cw(시계) / ccw / auto(둘 다 찾기)
        g = lambda k: self.get_parameter(k).value
        self.g = g
        if not g('map'):
            raise SystemExit('map 파라미터가 필요해요:  -p map:=$PWD/maps/지도.yaml')
        self.m = PF.GridMap(g('map'))
        self.get_logger().info('지도 %s: %dx%d 칸, %.3f m/칸, 벽 %d칸' % (g('map'), self.m.W, self.m.H, self.m.res, int(self.m.occ.sum())))
        self.path = None
        if g('path_csv') and os.path.exists(g('path_csv')):
            a = np.loadtxt(g('path_csv'), delimiter=',', skiprows=1, ndmin=2)
            self.path = a[:, :2]
            self.get_logger().info('경로 %d점 (자동 위치 찾기는 경로 근처만 본다)' % len(self.path))
        self.png = g('check_png') or os.path.join(os.path.dirname(os.path.abspath(g('map'))), 'loc_check.png')

        self.pf = PF.ParticleFilter(self.m, n=int(g('particles')), beams=int(g('beams')))
        self.lock = threading.RLock()
        self.laser = None                      # (x, y, yaw) base_link 기준
        self.scans = []                        # 정지 상태 스캔(base 기준 점)
        self.last_pts = None
        self.odom_last = None                  # 마지막 갱신 때 odom->base 자세
        self.odom_now = None
        self.map_to_odom = None
        self.state = 'wait'                    # wait -> searching -> ok
        self.cands = []
        self.search_thread = None
        self.last_status = 0.0

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_pub = TransformBroadcaster(self)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.pub_map = self.create_publisher(OccupancyGrid, '/map', latched)
        self.pub_path = self.create_publisher(Path, '/race/path', latched)
        self.pub_pose = self.create_publisher(PoseWithCovarianceStamped, '/loc/pose', 10)
        self.pub_parts = self.create_publisher(PoseArray, '/loc/particles', 10)
        self.pub_ok = self.create_publisher(Bool, '/loc/ok', latched)
        self.create_subscription(LaserScan, g('scan_topic'), self.on_scan, qos_profile_sensor_data)
        self.create_subscription(PoseWithCovarianceStamped, '/initialpose', self.on_initialpose, 10)
        self.create_subscription(Empty, '/loc/relocalize', lambda _m: self.start_search(), 10)
        self.create_timer(0.03, self.publish_tf)
        self.create_timer(0.5, self.publish_slow)
        self.publish_map()
        self.set_ok(False)

        if not math.isnan(g('init_x')):
            self.pf.init_at([(g('init_x'), g('init_y'), g('init_yaw') if not math.isnan(g('init_yaw')) else 0.0)])
            self.state = 'ok'
            self.get_logger().info('시작 자세를 파라미터로 받음: (%.2f, %.2f, %.0f°)' % (g('init_x'), g('init_y'), math.degrees(g('init_yaw'))))
            self.set_ok(True)
        else:
            self.get_logger().info('차를 출발 자리에 달릴 방향으로 놓고 가만히 두세요. 스캔 5장 모이면 자동으로 위치를 찾습니다.')

    # ------------------------------------------------------------------ 공통
    def set_ok(self, v):
        self.pub_ok.publish(Bool(data=bool(v)))

    def get_laser(self, frame):
        if self.laser is not None:
            return self.laser
        g = self.g
        if not math.isnan(g('laser_x')):
            self.laser = (g('laser_x'), g('laser_y'), g('laser_yaw'))
        else:
            try:
                t = self.tf_buffer.lookup_transform(g('base_frame'), frame, Time(), timeout=Duration(seconds=0.2))
                tr = t.transform
                lx, ly, ly_ = tr.translation.x, tr.translation.y, yaw_of(tr.rotation)
                if abs(lx) > 0.35 or abs(ly) > 0.2:
                    self.get_logger().warn('TF 라이다 위치가 이상함 (%.2f, %.2f) -> 0.10 m 앞으로 가정' % (lx, ly))
                    lx, ly = 0.10, 0.0
                self.laser = (lx, ly, ly_)
            except Exception:
                if not hasattr(self, '_lw'):
                    self._lw = time.time()
                if time.time() - self._lw < 3.0:
                    return None                      # TF 가 늦게 올 수 있어 3초는 기다린다
                self.get_logger().warn('TF %s->%s 없음 -> 라이다를 차 중심 0.10 m 앞으로 가정' % (g('base_frame'), frame))
                self.laser = (0.10, 0.0, 0.0)
        self.get_logger().info('라이다 위치(base_link 기준): x %.3f y %.3f yaw %.1f°' % (self.laser[0], self.laser[1], math.degrees(self.laser[2])))
        return self.laser

    def odom_pose(self, stamp):
        g = self.g
        for t in (stamp, Time()):
            try:
                tr = self.tf_buffer.lookup_transform(g('odom_frame'), g('base_frame'), t, timeout=Duration(seconds=0.02)).transform
                return (tr.translation.x, tr.translation.y, yaw_of(tr.rotation))
            except Exception:
                continue
        return None

    # ------------------------------------------------------------------ 스캔
    def on_scan(self, msg):
        lz = self.get_laser(msg.header.frame_id)
        if lz is None:
            return
        pts = PF.scan_points(msg.ranges, msg.angle_min, msg.angle_increment, lz[0], lz[1], lz[2],
                             rmin=max(0.10, msg.range_min), rmax=min(8.0, msg.range_max))
        od = self.odom_pose(Time.from_msg(msg.header.stamp))
        if od is None:
            self.status_warn('TF %s->%s 가 없음 (드라이버/EKF 가 켜져 있나요?)' % (self.g('odom_frame'), self.g('base_frame')))
            return
        self.odom_now = od
        self.last_pts = pts
        with self.lock:
            if self.state in ('wait', 'searching'):
                # 정지 스캔 모으기 (움직였으면 처음부터)
                if self.scans and self.odom_last is not None and \
                        (math.hypot(od[0] - self.odom_last[0], od[1] - self.odom_last[1]) > 0.02 or abs(PF.wrap(od[2] - self.odom_last[2])) > 0.03):
                    self.scans = []
                self.odom_last = od
                self.scans = (self.scans + [pts])[-5:]
                if self.state == 'wait' and len(self.scans) >= 5:
                    self.start_search()
                return
            if self.odom_last is None:
                self.odom_last = od
                return
            # odom 이동량 (직전 base 기준)
            d = compose(inverse(self.odom_last), od)
            moved = math.hypot(d[0], d[1]) > 0.02 or abs(d[2]) > math.radians(2)
            if moved:
                self.pf.predict(*d)
                self.pf.update(pts)
                self.odom_last = od
                self.scans = []
            else:
                self.scans = (self.scans + [pts])[-5:]
            est = self.pf.estimate()
            self.map_to_odom = compose(est, inverse(od))

    def start_search(self):
        with self.lock:
            if self.search_thread is not None and self.search_thread.is_alive():
                return
            if len(self.scans) < 3:
                self.state = 'wait'
                self.get_logger().info('자동 찾기: 정지 스캔을 모으는 중...')
                return
            scans = list(self.scans)
            self.state = 'searching'
        self.set_ok(False)
        self.search_thread = threading.Thread(target=self.search, args=(scans,), daemon=True)
        self.search_thread.start()

    def search(self, scans):
        t0 = time.time()
        self.get_logger().info('자동 위치 찾기 시작 (스캔 %d장)...' % len(scans))
        d_ = self.g('direction')
        cands = PF.global_search(self.m, scans, self.path, origin=self.laser[:2] if self.laser else (0.1, 0.0),
                                 direction=d_ if d_ in ('cw', 'ccw') else None)
        dt = time.time() - t0
        if not cands:
            self.get_logger().error('위치 후보를 못 찾았어요. 지도 파일이 맞는지, 차가 트랙 안에 있는지 확인 -> RViz 2D Pose Estimate 로 직접 찍어 주세요.')
            with self.lock:
                self.state = 'wait'
                self.scans = []
            return
        best = cands[0]
        # 1 m·30° 안의 후보는 같은 자리(통로를 따라 조금 밀린 것)로 본다
        far = [c for c in cands[1:] if math.hypot(c[0] - best[0], c[1] - best[1]) > 1.0 or abs(PF.wrap(c[2] - best[2])) > math.radians(30)]
        rivals = [c for c in far if c[3] >= best[3] - 0.03]
        with self.lock:
            self.pf.init_at([best[:3]] + [c[:3] for c in rivals], sxy=0.06, sth=math.radians(3))
            od = self.odom_now
            self.odom_last = od
            self.map_to_odom = compose(best[:3], inverse(od)) if od else None
            self.cands = [best] + rivals
            self.state = 'ok'
        self.get_logger().info('위치 찾음 (%.1f s): (%.2f, %.2f, %.0f°) 점수 %.2f' % (dt, best[0], best[1], math.degrees(best[2]), best[3]))
        if rivals:
            self.get_logger().warn('비슷한 다른 자리 %d곳: %s  -> RViz 로 꼭 확인! 틀리면 2D Pose Estimate 로 찍기'
                                   % (len(rivals), ', '.join('(%.1f,%.1f,%.0f°|%.2f)' % (c[0], c[1], math.degrees(c[2]), c[3]) for c in rivals)))
        if best[3] < 0.45:
            self.get_logger().warn('점수가 낮아요(%.2f). 지도와 현장이 다르거나 위치가 틀렸을 수 있어요 -> RViz 로 확인' % best[3])
        self.set_ok(best[3] >= 0.30)
        self.save_png(best, scans[-1])

    def on_initialpose(self, msg):
        p = msg.pose.pose
        x, y, yaw = p.position.x, p.position.y, yaw_of(p.orientation)
        scans = list(self.scans) if self.scans else ([self.last_pts] if self.last_pts is not None else [])
        if scans:
            rx, ry, ryaw, sc = PF.refine_pose(self.m, scans, x, y, yaw, origin=self.laser[:2] if self.laser else (0.1, 0.0))
        else:
            rx, ry, ryaw, sc = x, y, yaw, 0.0
        with self.lock:
            self.pf.init_at([(rx, ry, ryaw)], sxy=0.05, sth=math.radians(2))
            od = self.odom_now
            self.odom_last = od
            self.map_to_odom = compose((rx, ry, ryaw), inverse(od)) if od else None
            self.state = 'ok'
            self.cands = [(rx, ry, ryaw, sc)]
        self.get_logger().info('2D Pose Estimate: 찍은 곳 (%.2f, %.2f, %.0f°) -> 스냅 (%.2f, %.2f, %.0f°) 점수 %.2f'
                               % (x, y, math.degrees(yaw), rx, ry, math.degrees(ryaw), sc))
        if sc < 0.45:
            self.get_logger().warn('점수가 낮아요. 차 위치·방향을 다시 찍어 보세요(화살표 = 차가 향한 방향).')
        self.set_ok(True)
        if scans:
            self.save_png((rx, ry, ryaw, sc), scans[-1])

    # ------------------------------------------------------------------ 발행
    def publish_tf(self):
        if self.map_to_odom is None:
            return
        x, y, th = self.map_to_odom
        t = TransformStamped()
        t.header.stamp = (self.get_clock().now() + Duration(seconds=0.1)).to_msg()
        t.header.frame_id = self.g('map_frame')
        t.child_frame_id = self.g('odom_frame')
        t.transform.translation.x, t.transform.translation.y = float(x), float(y)
        q = quat(th)
        t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = q
        self.tf_pub.sendTransform(t)

    def publish_slow(self):
        now = self.get_clock().now().to_msg()
        if self.state == 'ok' and self.pf.ready:
            with self.lock:
                est = self.pf.estimate()
                sp, mass = self.pf.spread()
                sc = self.pf.score
                parts = self.pf.p[::5].copy()
            m = PoseWithCovarianceStamped()
            m.header.stamp, m.header.frame_id = now, self.g('map_frame')
            m.pose.pose.position.x, m.pose.pose.position.y = est[0], est[1]
            q = quat(est[2])
            m.pose.pose.orientation.x, m.pose.pose.orientation.y, m.pose.pose.orientation.z, m.pose.pose.orientation.w = q
            m.pose.covariance[0] = m.pose.covariance[7] = sp * sp
            self.pub_pose.publish(m)
            pa = PoseArray()
            pa.header = m.header
            for px_, py_, pt_ in parts:
                po = Pose()
                po.position.x, po.position.y = float(px_), float(py_)
                q = quat(pt_)
                po.orientation.x, po.orientation.y, po.orientation.z, po.orientation.w = q
                pa.poses.append(po)
            self.pub_parts.publish(pa)
            if time.time() - self.last_status > 2.0:
                self.last_status = time.time()
                self.get_logger().info('[위치] (%.2f, %.2f, %.0f°) 라이다-지도 일치 %.0f%% 퍼짐 %.2f m 덩어리 %.0f%%'
                                       % (est[0], est[1], math.degrees(est[2]), 100 * sc, sp, 100 * mass))
        elif self.state == 'wait' and time.time() - self.last_status > 3.0:
            self.last_status = time.time()
            self.get_logger().info('[위치] 대기: 정지 스캔 %d/5 (차를 움직이지 마세요)' % len(self.scans))

    def publish_map(self):
        m = self.m
        g = OccupancyGrid()
        g.header.frame_id = self.g('map_frame')
        g.header.stamp = self.get_clock().now().to_msg()
        g.info.resolution = m.res
        g.info.width, g.info.height = m.W, m.H
        g.info.origin.position.x, g.info.origin.position.y = m.ox, m.oy
        g.info.origin.orientation.w = 1.0
        data = np.full((m.H, m.W), -1, np.int8)
        data[m.free] = 0
        data[m.occ] = 100
        g.data = np.flipud(data).ravel().tolist()        # OccupancyGrid 는 아래 줄부터
        self.pub_map.publish(g)
        if self.path is not None:
            pm = Path()
            pm.header = g.header
            for x, y in self.path[::2]:
                ps = PoseStamped()
                ps.header = g.header
                ps.pose.position.x, ps.pose.position.y = float(x), float(y)
                ps.pose.orientation.w = 1.0
                pm.poses.append(ps)
            self.pub_path.publish(pm)

    def status_warn(self, text):
        if time.time() - getattr(self, '_sw', 0.0) > 3.0:
            self._sw = time.time()
            self.get_logger().warn(text)

    def save_png(self, pose, pts):
        """지도 + 라이다 점(초록) + 차(빨강 화살표). RViz 없이 위치 확인용"""
        try:
            from PIL import Image, ImageDraw
            m = self.m
            sc = 3
            img = np.full((m.H, m.W, 3), 205, np.uint8)
            img[m.free] = (255, 255, 255)
            img[m.occ] = (0, 0, 0)
            im = Image.fromarray(img).resize((m.W * sc, m.H * sc), Image.NEAREST)
            dr = ImageDraw.Draw(im)
            tp = lambda X, Y: ((X - m.ox) / m.res * sc, (m.H - (Y - m.oy) / m.res) * sc)
            if self.path is not None:
                dr.line([tp(a, b) for a, b in self.path[::3]], fill=(120, 160, 255), width=1)
            x, y, th = pose[:3]
            c, s = math.cos(th), math.sin(th)
            for qx, qy in pts:
                X, Y = tp(x + c * qx - s * qy, y + s * qx + c * qy)
                dr.ellipse([X - 2, Y - 2, X + 2, Y + 2], fill=(0, 200, 0))
            X0, Y0 = tp(x, y)
            X1, Y1 = tp(x + 0.5 * c, y + 0.5 * s)
            dr.line([X0, Y0, X1, Y1], fill=(255, 0, 0), width=4)
            dr.ellipse([X0 - 6, Y0 - 6, X0 + 6, Y0 + 6], outline=(255, 0, 0), width=3)
            im.save(self.png)
            self.get_logger().info('확인 그림 저장: %s (초록 점이 검은 벽과 겹치면 정상)' % self.png)
        except Exception as e:
            self.get_logger().warn('확인 그림 저장 실패: %s' % e)


def main():
    rclpy.init()
    node = Localizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
