# -*- coding: utf-8 -*-
"""
장애물 판단 로직 (ROS 와 무관한 순수 python -> 노드 없이도 단위 테스트 가능)

핵심 아이디어: '앞 복도'를 정면 직선이 아니라 **경로를 따라 휘어지는 띠**로 본다.
  - 정면 직선으로 보면 커브에서 바깥쪽 벽이 정면에 걸려서 장애물로 오인된다.
  - 경로 위의 점으로 좌표를 바꾸면(along = 경로를 따라 앞으로 몇 m, lat = 경로에서 옆으로 몇 m, 왼쪽 +)
    벽은 항상 |lat| 이 크고, 경로 위의 물체만 |lat| 이 작게 나온다.

함수
  scan_to_polar   : LaserScan -> (거리, 각도)
  analyze_path    : 경로 띠 안의 물체 덩어리(거리 d, 좌우 끝 ymin~ymax)와 물체 밖의 좌우 벽 거리
  speed_scale     : 거리에 따른 속도 배율 (안전장치)
  avoid_offset    : 어느 쪽으로 얼마나 비껴갈지
"""
import math

import numpy as np


def scan_to_polar(ranges, angle_min, angle_inc, front_offset=0.0, rmin=0.06, rmax=8.0):
    """LaserScan -> (거리, 각도) 배열. inf/nan/너무 가깝거나 먼 점은 버린다. 각도 0 = 정면."""
    r = np.asarray(ranges, dtype=float)
    ang = angle_min + angle_inc * np.arange(len(r)) + front_offset
    ang = (ang + math.pi) % (2 * math.pi) - math.pi
    ok = np.isfinite(r) & (r > rmin) & (r < rmax)
    return r[ok], ang[ok]


def path_frame(path_xy):
    """경로 점들(m,2)에서 진행방향 단위벡터와 왼쪽 법선 단위벡터를 만든다."""
    t = np.gradient(path_xy, axis=0)
    t /= (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)
    nrm = np.stack([-t[:, 1], t[:, 0]], 1)
    return t, nrm


def project(pts, path_xy, tang, nrm, ds, j0):
    """world 점들(k,2)을 경로 좌표로: (along, lat). along 은 j0 번째 경로점(차 위치) 기준, lat 왼쪽 +."""
    d2 = ((pts[:, None, :] - path_xy[None, :, :]) ** 2).sum(-1)
    j = d2.argmin(1)
    v = pts - path_xy[j]
    return (j - j0) * ds + (v * tang[j]).sum(1), (v * nrm[j]).sum(1)


def analyze_path(pts, ang, path_xy, ds, j0, center_offset, half_width, d_max,
                 gap=0.15, wall_lat_max=2.5, wall_extra=0.6):
    """경로 띠 안(|lat - center_offset| < half_width, 0 < along < d_max)에 물체가 있으면 정보를 돌려준다. 없으면 None.

    pts  : 스캔 점의 world 좌표 (k,2)      ang : 각 점의 스캔 각도 (이웃 점을 찾는 순서용)
    path_xy : 경로 창(차 근처 ~ 앞쪽) 점들   j0 : path_xy 안에서 차 위치의 인덱스
    center_offset : 지금 따라가려는 선이 경로에서 옆으로 얼마나 밀려 있는지 (피하는 중이면 0 이 아님)

    물체 덩어리 = 띠 안의 가장 가까운 점에서 시작해, 이웃한 스캔 점과의 거리가 gap(m) 미만으로 이어지는 점들.
    반환: dict(d=물체까지 경로를 따른 거리, ymin, ymax=물체의 좌우 끝(경로 기준 lat),
              left_wall, right_wall=물체 밖 가장 가까운 점의 경로 기준 옆 거리, cx, cy=물체 중심(world))
    """
    if len(pts) == 0:
        return None
    tang, nrm = path_frame(path_xy)
    order = np.argsort(ang)
    pts = pts[order]
    along, lat = project(pts, path_xy, tang, nrm, ds, j0)
    band = (along > 0.0) & (along < d_max) & (np.abs(lat - center_offset) < half_width)
    if not band.any():
        return None
    idx = np.where(band)[0]
    seed = int(idx[np.argmin(along[idx])])

    dd = np.hypot(*np.diff(pts, axis=0).T)
    lo = seed
    while lo > 0 and dd[lo - 1] < gap:
        lo -= 1
    hi = seed
    while hi < len(pts) - 1 and dd[hi] < gap:
        hi += 1
    obj = np.zeros(len(pts), bool)
    obj[lo:hi + 1] = True

    d_obj = float(along[obj].min())
    other = ~obj & (along > -0.2) & (along < d_obj + wall_extra) & (np.abs(lat) < wall_lat_max)
    left = lat[other & (lat > 0.0)]
    right = -lat[other & (lat < 0.0)]
    return dict(d=d_obj, ymin=float(lat[obj].min()), ymax=float(lat[obj].max()),
                left_wall=float(left.min()) if left.size else wall_lat_max,
                right_wall=float(right.min()) if right.size else wall_lat_max,
                cx=float(pts[obj, 0].mean()), cy=float(pts[obj, 1].mean()))


def speed_scale(d, d_stop, d_slow):
    """d <= d_stop 이면 0(정지), d >= d_slow 이면 1, 사이는 직선으로. d 가 None 이면 1."""
    if d is None or d >= d_slow:
        return 1.0
    if d <= d_stop:
        return 0.0
    return (d - d_stop) / (d_slow - d_stop)


def avoid_offset(info, car_half_width, margin, offset_max):
    """경로를 옆으로 얼마나 밀지 (+ = 왼쪽, - = 오른쪽, 경로 기준). 피할 수 없으면 0 (감속/정지에 맡긴다).

    차 중심이 물체 가장자리에서 (차 반폭 + 여유) 이상 떨어지게 한다.
      왼쪽으로 피하려면  lat >= ymax + half + margin,   오른쪽은  lat <= ymin - half - margin
    단 벽에 부딪히지 않게:  왼쪽 lat <= left_wall - half - margin  (오른쪽도 같은 식)
    두 방향 다 가능하면 이동량이 작은 쪽을 고른다.
    """
    h, m = car_half_width, margin
    need_l = info['ymax'] + h + m
    need_r = -info['ymin'] + h + m
    ok_l = need_l <= min(offset_max, info['left_wall'] - h - m)
    ok_r = need_r <= min(offset_max, info['right_wall'] - h - m)
    if ok_l and (not ok_r or need_l <= need_r):
        return need_l
    if ok_r:
        return -need_r
    return 0.0
