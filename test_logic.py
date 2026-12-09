# -*- coding: utf-8 -*-
"""racer_logic 단위 테스트: 가짜 스캔으로 감지/감속/회피 방향, 그리고 '커브에서 벽 오탐 없음'을 확인."""
import math
import sys

import numpy as np

sys.path.insert(0, '/home/claude/limo_pro')
import racer_logic as L

H, MARGIN, OFFMAX, DS = 0.11, 0.10, 0.6, 0.05


# ----------------------------------------------------------------- 가짜 라이다
def scan_corridor(obstacles=(), walls=(-0.9, 0.9), n=720):
    """원점(차, 정면 = +x)의 라이다. 벽 = 직선 y=walls[0], y=walls[1]. 물체 = (x, y, 반경) 원."""
    ang = np.linspace(-math.pi, math.pi, n, endpoint=False)
    rng = np.full(n, np.inf)
    for i, a in enumerate(ang):
        d = np.array([math.cos(a), math.sin(a)])
        best = np.inf
        for w in walls:
            if abs(d[1]) > 1e-6:
                t = w / d[1]
                if 0 < t < 6.0:
                    best = min(best, t)
        for (ox, oy, rad) in obstacles:
            c = np.array([ox, oy]); b = d @ c; disc = b * b - (c @ c - rad * rad)
            if disc >= 0 and b - math.sqrt(disc) > 0:
                best = min(best, b - math.sqrt(disc))
        rng[i] = best
    return rng, -math.pi, 2 * math.pi / n


def straight_path():
    xy = np.stack([np.arange(-12, 70) * DS, np.zeros(82)], 1)
    return xy, 12


def run_straight(obs, walls=(-0.9, 0.9), center_offset=0.0, front_offset=0.0):
    ranges, amin, ainc = scan_corridor(obs, walls)
    if front_offset:                                              # 거꾸로 달린 라이다 흉내
        ranges = np.roll(ranges, int(round(front_offset / ainc)))
    r, a = L.scan_to_polar(ranges, amin, ainc, front_offset=front_offset)
    pts = np.stack([r * np.cos(a), r * np.sin(a)], 1)
    xy, j0 = straight_path()
    return L.analyze_path(pts, a, xy, DS, j0, center_offset, H + MARGIN, 2.0)


def scan_rings(car_xy, yaw, r_in, r_out, obstacles=(), n=720):
    """원형 트랙(안쪽벽 반지름 r_in, 바깥벽 r_out) 에서의 라이다."""
    ang_rel = np.linspace(-math.pi, math.pi, n, endpoint=False)
    p0 = np.array(car_xy, float)
    out = np.full(n, np.inf)
    for i, ar in enumerate(ang_rel):
        d = np.array([math.cos(yaw + ar), math.sin(yaw + ar)])
        best = np.inf
        b = d @ p0                                                # 바깥벽: 원 안쪽에서 나가는 교점
        c = p0 @ p0 - r_out ** 2
        best = min(best, -b + math.sqrt(b * b - c))
        c = p0 @ p0 - r_in ** 2                                   # 안쪽벽: 원 바깥에서 들어가는 교점
        disc = b * b - c
        if disc >= 0 and -b - math.sqrt(disc) > 0:
            best = min(best, -b - math.sqrt(disc))
        for (ox, oy, rad) in obstacles:
            cc = np.array([ox, oy]) - p0; bb = d @ cc; dd = bb * bb - (cc @ cc - rad * rad)
            if dd >= 0 and bb - math.sqrt(dd) > 0:
                best = min(best, bb - math.sqrt(dd))
        out[i] = best if best <= 6.0 else np.inf
    return out, ang_rel


results = []


def check(name, cond, detail=''):
    print('%-46s %s  %s' % (name, 'OK  ' if cond else 'FAIL', detail))
    results.append(bool(cond))


# 1) 물체 없음
check('물체 없음 -> None, 배율 1', run_straight([]) is None and L.speed_scale(None, 0.35, 1.2) == 1.0)

# 2) 정면 1.0m, 약간 오른쪽 -> 왼쪽으로 피함 (+)
info = run_straight([(1.0, -0.10, 0.10)])
off = L.avoid_offset(info, H, MARGIN, OFFMAX)
check('오른쪽으로 치우친 물체 -> 왼쪽(+)으로 회피', off > 0.1, 'd=%.2f y=[%.2f,%.2f] off=%+.2f' % (info['d'], info['ymin'], info['ymax'], off))

# 3) 정면 0.8m, 약간 왼쪽 -> 오른쪽으로 피함 (-)
info = run_straight([(0.8, 0.12, 0.10)])
off = L.avoid_offset(info, H, MARGIN, OFFMAX)
check('왼쪽으로 치우친 물체 -> 오른쪽(-)으로 회피', off < -0.1, 'd=%.2f off=%+.2f' % (info['d'], off))

# 4) 복도 한가운데 물체, 넓은 복도 -> 어느 쪽이든 피함
info = run_straight([(1.0, 0.0, 0.10)])
off = L.avoid_offset(info, H, MARGIN, OFFMAX)
check('복도 한가운데 물체(넓은 복도) -> 피함', abs(off) > 0.2, 'left_wall=%.2f right_wall=%.2f off=%+.2f' % (info['left_wall'], info['right_wall'], off))

# 5) 좁은 복도(폭 0.5m)에 물체 -> 피할 공간 없음 -> 0
info = run_straight([(1.0, 0.0, 0.10)], walls=(-0.25, 0.25))
off = L.avoid_offset(info, H, MARGIN, OFFMAX)
check('좁은 복도 -> 피할 공간 없음(0)', off == 0.0, 'left_wall=%.2f right_wall=%.2f off=%+.2f' % (info['left_wall'], info['right_wall'], off))

# 6) 정면 0.3m -> 정지
info = run_straight([(0.3, 0.0, 0.08)])
check('정면 0.22m -> 속도 배율 0', L.speed_scale(info['d'], 0.35, 1.2) == 0.0, 'd=%.2f' % info['d'])

# 7) 감속은 단조(가까울수록 느림)
sc = [L.speed_scale(d, 0.35, 1.2) for d in (1.3, 1.0, 0.8, 0.5, 0.3)]
check('거리 감소 -> 배율 단조 감소', all(a >= b for a, b in zip(sc, sc[1:])) and sc[0] == 1.0 and sc[-1] == 0.0, str(['%.2f' % s for s in sc]))

# 8) 복도 밖(옆 벽 쪽) 물체는 무시
check('복도 밖 물체 무시', run_straight([(1.0, 0.7, 0.10)]) is None)

# 9) 벽만 있는 좁은 복도에서 오탐 없음
check('벽만 있을 때 오탐 없음', run_straight([], walls=(-0.5, 0.5)) is None)

# 10) 라이다 180도 거꾸로 달림 + front_offset=pi 보정
info = run_straight([(1.0, -0.10, 0.10)], front_offset=math.pi)
check('라이다 거꾸로 + 보정(front_offset=pi)', info is not None and abs(info['d'] - 0.9) < 0.1, 'd=%s' % (('%.2f' % info['d']) if info else None))

# 11) 이미 옆으로 밀려 달리는 중(center_offset)이면 정면 물체가 띠 밖 -> 감속 안 함
info = run_straight([(1.0, 0.0, 0.10)], center_offset=0.4)
check('옆으로 비껴 달리는 중이면 물체를 띠 밖으로 봄', info is None)

# 12) 커브: 정면 직선이었다면 바깥벽이 앞에 걸리는 상황에서 오탐 없음
R, rin, rout = 1.8, 0.9, 2.7
th = np.linspace(-0.3, 2.2, 130)                                   # 경로(원, 반시계) 점들
path = np.stack([R * np.cos(th), R * np.sin(th)], 1)
j0 = int(np.argmin(np.abs(th - 0.0)))
car = path[j0]; yaw = math.pi / 2                                  # (1.8, 0) 에서 +y 방향 = 접선
rng, rel = scan_rings(car, yaw, rin, rout)
ds_c = float(np.hypot(*np.diff(path, axis=0).T).mean())
r_, a_ = L.scan_to_polar(rng, rel[0], rel[1] - rel[0])
straight_ahead = r_[np.argmin(np.abs(a_))]
pts = np.stack([car[0] + r_ * np.cos(a_ + yaw), car[1] + r_ * np.sin(a_ + yaw)], 1)
info = L.analyze_path(pts, a_, path, ds_c, j0, 0.0, H + MARGIN, 2.0)
check('커브에서 바깥벽을 장애물로 오인하지 않음', info is None, '정면 직선으로는 %.2f m 앞에 벽이 보임' % straight_ahead)

# 13) 커브 위의 물체는 경로를 따른 거리로 감지
ob = (R * math.cos(0.5), R * math.sin(0.5), 0.10)
rng, rel = scan_rings(car, yaw, rin, rout, obstacles=[ob])
r_, a_ = L.scan_to_polar(rng, rel[0], rel[1] - rel[0])
pts = np.stack([car[0] + r_ * np.cos(a_ + yaw), car[1] + r_ * np.sin(a_ + yaw)], 1)
info = L.analyze_path(pts, a_, path, ds_c, j0, 0.0, H + MARGIN, 2.0)
exp = R * 0.5 - 0.10
check('커브 위 물체: 경로 거리로 감지', info is not None and abs(info['d'] - exp) < 0.12,
      'd=%s (기대 약 %.2f)' % (('%.2f' % info['d']) if info else None, exp))

print('\n전체:', 'PASS (%d/%d)' % (sum(results), len(results)) if all(results) else 'FAIL (%d/%d)' % (sum(results), len(results)))
sys.exit(0 if all(results) else 1)
