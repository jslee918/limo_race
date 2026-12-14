#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
시험 흉내 시뮬레이터 (ROS 없이):  조교 지도만 받고 -> 경로 만들기 -> 정지 스캔으로 시작 위치 찾기
                                  -> 파티클 필터로 위치추정하면서 brain 으로 5바퀴 주행.

실차와 비슷하게 만든 것
  - 덕트 벽 트랙(통로 폭 1.2 m), 지도 0.05 m, 지도 밖(섬 안/트랙 밖)은 '모름'
  - 라이다 ±110°(뒤 40° 못 봄), 248점, 10 Hz, 거리 잡음, 가끔 빈 값, 라이다는 차 중심보다 0.10 m 앞
  - 바퀴 odom 오차(거리 3 %, 회전 4 %, 자이로 치우침) -> 위치추정이 없으면 점점 틀어짐
  - 정지 장애물: 리모 박스(0.40 x 0.30 m 직사각형) 2개, 상대차(0.33 x 0.22 m)가 느리게 앞에서 달림
  - 출발: 트랙 아무 데나, 달릴 방향(정/역 무작위)으로 놓음 -> 위치는 모른다고 가정

  python3 sim_exam.py                     # 기본 트랙, 박스 2개 + 상대차
  python3 sim_exam.py --track hairpin --seed 4 --speed 0.7
  python3 sim_exam.py --batch 10          # 출발 위치 10곳 무작위로 반복 (요약만)
"""
import argparse
import math
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.interpolate import splprep, splev
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_global_path as MGP  # noqa: E402
import pf_core as PF  # noqa: E402
from brain import Brain  # noqa: E402
from planner import Planner  # noqa: E402
from pp_core import PurePursuit, load_path  # noqa: E402

TRACKS = {
    # 중심선 조절점 (m). 주기 스플라인으로 이어서 닫힌 트랙을 만든다.
    'oval': [(0, 0), (5, 0), (7, 1.5), (7, 3.5), (5, 5), (0, 5), (-2, 3.5), (-2, 1.5)],
    'complex': [(0, 0), (4, 0), (6.2, 0.8), (6.8, 2.8), (5.6, 4.4), (4.0, 3.6), (2.6, 4.6), (2.8, 6.4),
                (1.0, 7.2), (-1.0, 6.4), (-1.6, 4.2), (-0.4, 2.6), (-1.8, 1.2)],
    'hairpin': [(0, 0), (7, 0), (8.4, 1.2), (7.2, 2.4), (2.0, 2.6), (1.4, 3.4), (2.2, 4.4), (7.5, 4.6),
                (8.6, 5.8), (7.4, 7.0), (0, 7.0), (-1.6, 5.4), (-1.6, 1.6)],
}
HW, DUCT = 0.60, 0.35            # 통로 반폭, 덕트 두께
CAR_L, CAR_W, WB = 0.33, 0.22, 0.20
LASER_X = 0.10


def centerline(name):
    P = np.array(TRACKS[name], float)
    P = np.vstack([P, P[:1]])
    tck, _ = splprep([P[:, 0], P[:, 1]], s=0.0, per=True)
    u = np.linspace(0, 1, 6000, endpoint=False)
    x, y = splev(u, tck)
    return np.stack([x, y], 1)


def render(cl, res, pad=1.5, outside_free=False):
    """중심선 -> (이미지, origin). 빈칸 254, 덕트 0, 나머지 205"""
    x0, y0 = cl.min(0) - pad
    x1, y1 = cl.max(0) + pad
    W, H = int(math.ceil((x1 - x0) / res)), int(math.ceil((y1 - y0) / res))
    rows, cols = np.mgrid[0:H, 0:W]
    wx, wy = x0 + (cols + 0.5) * res, y0 + (H - rows - 0.5) * res
    d, _ = cKDTree(cl).query(np.stack([wx.ravel(), wy.ravel()], 1))
    d = d.reshape(H, W)
    img = np.full((H, W), 205, np.uint8)
    img[d < HW] = 254
    img[(d >= HW) & (d < HW + DUCT)] = 0
    if outside_free:                                   # 트랙 바깥 바닥까지 빈칸으로 그린 지도
        inside = ndi.binary_fill_holes(d < HW + DUCT)
        img[(~inside)] = 254
    return img, (x0, y0)


class World:
    """진짜 세상(라이다 레이캐스트용, 0.02 m 격자) + 움직이는 직사각형 물체들"""
    def __init__(self, cl, warp=0.0):
        cl2 = cl * (1.0 + warp)                       # 지도와 현장이 조금 다른 경우(휨)
        self.res = 0.02
        img, (self.ox, self.oy) = render(cl2, self.res)
        self.occ = img == 0
        self.H, self.W = img.shape
        self.edt = ndi.distance_transform_edt(~self.occ) * self.res

    def blocked(self, px, py):
        c = np.floor((px - self.ox) / self.res).astype(int)
        r = self.H - 1 - np.floor((py - self.oy) / self.res).astype(int)
        ins = (c >= 0) & (c < self.W) & (r >= 0) & (r < self.H)
        out = np.ones(px.shape, bool)
        out[ins] = self.occ[r[ins], c[ins]]
        return out

    def scan(self, x, y, yaw, rects, rng, n=248, fov=math.radians(220), rmax=8.0):
        lx, ly = x + LASER_X * math.cos(yaw), y + LASER_X * math.sin(yaw)
        rel = np.linspace(-fov / 2, fov / 2, n)
        a = yaw + rel
        ts = np.arange(0.03, rmax, 0.02)
        px = lx + ts[None, :] * np.cos(a)[:, None]
        py = ly + ts[None, :] * np.sin(a)[:, None]
        hit = self.blocked(px.ravel(), py.ravel()).reshape(px.shape)
        r = np.where(hit.any(1), ts[np.argmax(hit, 1)], np.inf)
        dx, dy = np.cos(a), np.sin(a)
        for (cx, cy, th, hl, hw) in rects:            # 직사각형: 차 기준 좌표로 돌려서 slab 교차
            c, s = math.cos(-th), math.sin(-th)
            ox, oy = c * (lx - cx) - s * (ly - cy), s * (lx - cx) + c * (ly - cy)
            ux, uy = c * dx - s * dy, s * dx + c * dy
            with np.errstate(divide='ignore', invalid='ignore'):
                t1x, t2x = (-hl - ox) / ux, (hl - ox) / ux
                t1y, t2y = (-hw - oy) / uy, (hw - oy) / uy
            tmin = np.maximum(np.minimum(t1x, t2x), np.minimum(t1y, t2y))
            tmax = np.minimum(np.maximum(t1x, t2x), np.maximum(t1y, t2y))
            ok = (tmax >= tmin) & (tmax > 0)
            t = np.where(ok, np.where(tmin > 0, tmin, np.inf), np.inf)
            r = np.minimum(r, t)
        r = r + rng.normal(0, 0.01, n)
        r[rng.random(n) < 0.03] = np.inf               # 가끔 빈 값
        r[r > rmax] = np.inf
        return r, -fov / 2, fov / (n - 1)


def rect_corners(cx, cy, th, hl, hw, k=4):
    pts = []
    for sx in np.linspace(-hl, hl, k):
        for sy in np.linspace(-hw, hw, 3):
            pts.append((cx + sx * math.cos(th) - sy * math.sin(th), cy + sx * math.sin(th) + sy * math.cos(th)))
    return np.array(pts)


def inside_rect(pts, rect):
    cx, cy, th, hl, hw = rect
    c, s = math.cos(-th), math.sin(-th)
    qx = c * (pts[:, 0] - cx) - s * (pts[:, 1] - cy)
    qy = s * (pts[:, 0] - cx) + c * (pts[:, 1] - cy)
    return (np.abs(qx) < hl) & (np.abs(qy) < hw)


def run_once(a, workdir, seed, verbose=True):
    rng = np.random.default_rng(seed)
    cl = centerline(a.track)
    # ---- 조교 지도 (0.05 m) ----
    img, (ox, oy) = render(cl, 0.05, outside_free=a.outside_free)
    os.makedirs(workdir, exist_ok=True)
    Image.fromarray(img).save(os.path.join(workdir, 'exam.pgm'))
    with open(os.path.join(workdir, 'exam.yaml'), 'w') as f:
        f.write('image: exam.pgm\nmode: trinary\nresolution: 0.05\norigin: [%.3f, %.3f, 0.0]\nnegate: 0\n'
                'occupied_thresh: 0.65\nfree_thresh: 0.25\n' % (ox, oy))
    yml = os.path.join(workdir, 'exam.yaml')
    path_csv = os.path.join(workdir, 'path.csv')
    if not os.path.exists(path_csv) or a.remake:
        import subprocess
        r = subprocess.run([sys.executable, os.path.join(HERE, 'make_global_path.py'), yml, path_csv, '--vmax', '1.0'],
                           capture_output=True, text=True)
        if r.returncode:
            print(r.stdout, r.stderr)
            raise SystemExit('경로 생성 실패')
        if verbose:
            print(''.join(l + '\n' for l in r.stdout.splitlines() if '길이' in l or '이격' in l or '곡률' in l), end='')
    px, py, _, pv = load_path(path_csv)
    n = len(px)
    m = PF.GridMap(yml)
    world = World(cl, warp=a.warp)

    # ---- 출발 자세 (참값): 경로 위 아무 데나, 정/역 방향 무작위 ----
    i0 = int(rng.integers(0, n))
    tx, ty = px[(i0 + 3) % n] - px[i0 - 3], py[(i0 + 3) % n] - py[i0 - 3]
    th0 = math.atan2(ty, tx)
    rev = bool(rng.integers(0, 2)) if a.dir == 'rand' else (a.dir == 'rev')
    if rev:
        th0 += math.pi
    lat = rng.uniform(-0.2, 0.2)
    x = px[i0] - math.sin(th0) * lat * (-1 if rev else 1)
    y = py[i0] + math.cos(th0) * lat * (-1 if rev else 1)
    yaw = PF.wrap(th0 + rng.normal(0, math.radians(6)))

    # ---- 물체: 박스 2개(경로 위, 출발점에서 2 m 이상), 상대차 ----
    ds = float(np.sum(np.hypot(np.diff(np.r_[px, px[0]]), np.diff(np.r_[py, py[0]]))) / n)
    sgn = -1 if rev else 1
    rects = []
    for frac, lt in ((0.33, rng.uniform(-0.2, 0.2)), (0.68, rng.uniform(-0.2, 0.2)))[:a.boxes]:
        j = (i0 + sgn * int(frac * n)) % n
        bth = math.atan2(py[(j + 3) % n] - py[j - 3], px[(j + 3) % n] - px[j - 3])
        rects.append((px[j] - math.sin(bth) * lt, py[j] + math.cos(bth) * lt, bth + rng.uniform(-0.4, 0.4), 0.20, 0.15))
    opp = None
    if a.opp > 0:
        # 상대차 = 우리와 같은 알고리즘(참값 위치)을 쓰는 다른 학생 차. 최고 속도만 다르다. 1.2 m 앞에서 같은 방향으로 출발
        j = (i0 + sgn * int(1.2 / ds)) % n
        oth = math.atan2(py[(j + 3) % n] - py[j - 3], px[(j + 3) % n] - px[j - 3]) + (math.pi if rev else 0.0)
        opp = dict(x=px[j], y=py[j], yaw=PF.wrap(oth), v=0.0, d=0.0)
        opp_pp = PurePursuit(px, py, pv, wheelbase=WB, max_steer=0.40, v_scale=1.0, laps=99, direction='auto')
        opp['pl'] = Planner(opp_pp, m, v_max=a.opp)

    def opp_rect():
        return (opp['x'] + 0.02 * math.cos(opp['yaw']), opp['y'] + 0.02 * math.sin(opp['yaw']), opp['yaw'], CAR_L / 2, CAR_W / 2)

    def car_rect():
        return (x + 0.02 * math.cos(yaw), y + 0.02 * math.sin(yaw), yaw, CAR_L / 2, CAR_W / 2)

    # ---- odom (오차 있는 적분) ----
    od = np.array([0.0, 0.0, 0.0])
    k_d, k_r, bias = 1.0 + a.odom_err * 1.0, 1.0 - a.odom_err * 1.3, a.odom_err * 0.3

    def body_pts(r_, amin, ainc):
        return PF.scan_points(r_, amin, ainc, laser_x=LASER_X)

    # ---- 1) 정지 상태 스캔 5장으로 시작 위치 찾기 ----
    t_s = time.time()
    rl = list(rects) + ([opp_rect()] if opp else [])
    scans = [body_pts(*world.scan(x, y, yaw, rl, rng)) for _ in range(5)]
    if a.init == 'click':        # 사람이 RViz 로 대충 찍음(0.2 m, 10° 오차) -> 스캔으로 스냅
        cx_ = x + rng.normal(0, 0.15); cy_ = y + rng.normal(0, 0.15); ct_ = yaw + rng.normal(0, math.radians(8))
        cands = [PF.refine_pose(m, scans, cx_, cy_, ct_)]
    else:
        cands = PF.global_search(m, scans, np.stack([px, py], 1), verbose=False)
    t_search = time.time() - t_s
    if not cands:
        print('위치 후보 없음'); return dict(ok=False, why='no cand')
    best = cands[0]
    gap = best[3] - (cands[1][3] if len(cands) > 1 else 0.0)
    near_true = math.hypot(best[0] - x, best[1] - y) < 0.3 and abs(PF.wrap(best[2] - yaw)) < math.radians(15)
    use = [c for c in cands if c[3] >= best[3] - 0.05] if gap < 0.02 else [best]
    pf = PF.ParticleFilter(m, n=400, seed=seed)
    pf.init_at([c[:3] for c in use])
    if verbose:
        print('[찾기] %.1f s, 후보 %d (1등 %.2f, 2등차 %.2f) -> %s, 참값과 %s' % (
            t_search, len(cands), best[3], gap, '확정' if len(use) == 1 else '후보 %d곳으로 출발' % len(use),
            '일치' if near_true else '다름(오차 %.2f m %.0f°)' % (math.hypot(best[0] - x, best[1] - y), math.degrees(abs(PF.wrap(best[2] - yaw))))))

    # ---- 2) 주행 ----
    pp = PurePursuit(px, py, pv, wheelbase=WB, max_steer=0.40, v_scale=1.0, laps=a.laps, direction='auto')
    brain = Brain(pp, v_max=a.speed) if a.brain == 'old' else Planner(pp, m, v_max=a.speed)
    dt, sub = 0.1, 10
    t, v, delta = 0.0, 0.0, 0.0
    last_od = od.copy()
    first_col, finished, col_t = None, False, 0.0
    min_wall, min_obj, loc_err = 9.0, 9.0, []
    traj, otraj = [], []
    lap_times, prev_lap = [], 0
    while t < a.tmax:
        rl = list(rects) + ([opp_rect()] if opp else [])
        r_, amin, ainc = world.scan(x, y, yaw, rl, rng)
        pts = body_pts(r_, amin, ainc)
        # odom 이동량 (직전 odom 자세 기준) -> PF
        dxw, dyw = od[0] - last_od[0], od[1] - last_od[1]
        c0, s0 = math.cos(last_od[2]), math.sin(last_od[2])
        ddx, ddy = c0 * dxw + s0 * dyw, -s0 * dxw + c0 * dyw
        dth = PF.wrap(od[2] - last_od[2])
        if math.hypot(ddx, ddy) > 0.02 or abs(dth) > math.radians(2):
            pf.predict(ddx, ddy, dth)
            pf.update(pts)
            last_od = od.copy()
        ex, ey, eth = pf.estimate() if not a.truth else (x, y, yaw)
        loc_err.append(math.hypot(ex - x, ey - y))
        if a.brain == 'old':
            polar = (np.hypot(pts[:, 0], pts[:, 1]), np.arctan2(pts[:, 1], pts[:, 0]))
            speed, steer, d = brain.step(ex, ey, eth, polar, t, dt)
        else:
            ce, se = math.cos(eth), math.sin(eth)
            pw = np.stack([ex + ce * pts[:, 0] - se * pts[:, 1], ey + se * pts[:, 0] + ce * pts[:, 1]], 1)
            speed, steer, d = brain.step(ex, ey, eth, pw, t, dt)
        if a.trace and a.trace[0] <= t <= a.trace[1]:
            li = None
            print('t=%5.1f v=%.2f cmd=%.2f st=%+.2f off=%+.2f tgt? d=%s | %s | tracked=%s' % (t, v, speed, steer, d['offset'],
                  ('%.2f' % d['d']) if d['d'] is not None else '-',
                  ('lat[%.2f,%.2f] L%.2f R%.2f' % (li['ymin'], li['ymax'], li['left_wall'], li['right_wall'])) if li else '',
                  getattr(brain, 'last', {}).get('s_free', '')))
        if d['done']:
            finished = True
            break
        lap = int(d['lap'])
        if lap > prev_lap:
            lap_times.append(t)
            prev_lap = lap
        for _ in range(sub):
            h = dt / sub
            v += max(-1.5 * h, min(1.0 * h, speed - v))
            delta += max(-2.0 * h, min(2.0 * h, steer - delta))
            delta = max(-0.40, min(0.40, delta))
            om = v / WB * math.tan(delta)
            x += v * math.cos(yaw) * h; y += v * math.sin(yaw) * h; yaw += om * h
            # odom: 거리·회전 오차 + 자이로 치우침
            vo, omo = v * k_d * (1 + rng.normal(0, 0.01)), om * k_r + bias * (v > 0.01)
            od[0] += vo * math.cos(od[2]) * h; od[1] += vo * math.sin(od[2]) * h; od[2] = PF.wrap(od[2] + omo * h)
        t += dt
        if opp is not None:
            orl = list(rects) + [car_rect()]
            r2, am2, ai2 = world.scan(opp['x'], opp['y'], opp['yaw'], orl, rng)
            p2 = PF.scan_points(r2, am2, ai2, laser_x=LASER_X)
            c2, s2 = math.cos(opp['yaw']), math.sin(opp['yaw'])
            pw2 = np.stack([opp['x'] + c2 * p2[:, 0] - s2 * p2[:, 1], opp['y'] + s2 * p2[:, 0] + c2 * p2[:, 1]], 1)
            sp2, st2, _ = opp['pl'].step(opp['x'], opp['y'], opp['yaw'], pw2, t, dt)
            for _ in range(sub):
                h = dt / sub
                opp['v'] += max(-1.5 * h, min(1.0 * h, sp2 - opp['v']))
                opp['d'] += max(-2.0 * h, min(2.0 * h, st2 - opp['d']))
                om2 = opp['v'] / WB * math.tan(opp['d'])
                opp['x'] += opp['v'] * math.cos(opp['yaw']) * h
                opp['y'] += opp['v'] * math.sin(opp['yaw']) * h
                opp['yaw'] += om2 * h
        traj.append((x, y))
        if opp is not None:
            otraj.append((opp['x'], opp['y']))
        fp = rect_corners(x + 0.02 * math.cos(yaw), y + 0.02 * math.sin(yaw), yaw, CAR_L / 2, CAR_W / 2)
        hit = bool(world.blocked(fp[:, 0], fp[:, 1]).any())
        what = 'wall' if hit else ''
        front = rect_corners(x + 0.12 * math.cos(yaw), y + 0.12 * math.sin(yaw), yaw, 0.06, CAR_W / 2, k=2)
        for k_, rc in enumerate(rl):
            if inside_rect(fp, rc).any():
                hit = True
                if k_ < len(rects):
                    what = 'box'
                else:
                    what = 'opp-내잘못' if (inside_rect(front, rc).any() and speed > 0.02) else 'opp-상대'
            min_obj = min(min_obj, math.hypot(x - rc[0], y - rc[1]) - math.hypot(rc[3], rc[4]))
        cc = int((x - world.ox) / world.res); rr = world.H - 1 - int((y - world.oy) / world.res)
        if 0 <= rr < world.H and 0 <= cc < world.W:
            min_wall = min(min_wall, world.edt[rr, cc] - CAR_W / 2)
        if hit:
            col_t += dt
            if first_col is None:
                first_col = (what, round(t, 1), round(float(x), 2), round(float(y), 2))
        if col_t > 3.0:
            break
    le = np.array(loc_err)
    res = dict(ok=finished and first_col is None, finished=finished, t=round(t, 1), col=first_col,
               search_ok=near_true, n_use=len(use), loc_mean=float(le.mean()), loc_max=float(le.max()),
               min_wall=round(float(min_wall), 3), laps=[round(q, 1) for q in lap_times], rev=rev)
    if verbose:
        print('완주 %s | %.1f s | 충돌 %s | 위치오차 평균 %.3f m 최대 %.3f m | 벽 여유(차 옆면) 최소 %.2f m | 랩 %s' % (
            finished, t, first_col or '없음', le.mean(), le.max(), min_wall, res['laps']))
        sc = 4
        vis = Image.fromarray(img).convert('RGB').resize((img.shape[1] * sc, img.shape[0] * sc), Image.NEAREST)
        dr = ImageDraw.Draw(vis)
        tp = lambda X, Y: ((X - ox) / 0.05 * sc, (img.shape[0] - (Y - oy) / 0.05) * sc)
        dr.line([tp(a_, b_) for a_, b_ in zip(px, py)], fill=(255, 150, 150), width=1)
        if otraj:
            dr.line([tp(*p) for p in otraj], fill=(255, 150, 0), width=2)
        if traj:
            dr.line([tp(*p) for p in traj], fill=(0, 0, 255), width=2)
        for rc in rects:
            q = rect_corners(*rc, k=2)
            dr.polygon([tp(*q[i]) for i in (0, 2, 5, 3)], fill=(0, 150, 0))
        if first_col:
            cx_, cy_ = tp(first_col[2], first_col[3])
            dr.ellipse([cx_ - 10, cy_ - 10, cx_ + 10, cy_ + 10], outline=(0, 0, 0), width=3)
        png = os.path.join(workdir, 'sim_%s_seed%d.png' % (a.track, seed))
        vis.save(png)
        print('그림:', png)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--track', default='complex', choices=list(TRACKS))
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--batch', type=int, default=0)
    ap.add_argument('--speed', type=float, default=0.7)
    ap.add_argument('--laps', type=float, default=5.0)
    ap.add_argument('--boxes', type=int, default=2)
    ap.add_argument('--opp', type=float, default=0.35, help='상대차 속도 (0 이면 없음)')
    ap.add_argument('--odom-err', type=float, default=0.03)
    ap.add_argument('--warp', type=float, default=0.0, help='현장이 지도보다 이만큼 크다(0.01 = 1 %)')
    ap.add_argument('--dir', default='rand', choices=['rand', 'fwd', 'rev'])
    ap.add_argument('--outside-free', action='store_true', help='트랙 바깥 바닥도 빈칸으로 그린 지도')
    ap.add_argument('--tmax', type=float, default=400.0)
    ap.add_argument('--init', default='auto', choices=['auto', 'click'], help='시작 위치: 자동 찾기 / RViz 로 찍기 흉내')
    ap.add_argument('--remake', action='store_true')
    ap.add_argument('--trace', type=float, nargs=2, default=None)
    ap.add_argument('--brain', default='new', choices=['new', 'old'])
    ap.add_argument('--truth', action='store_true', help='위치추정 대신 참값 사용(주행 로직만 시험)')
    ap.add_argument('--out', default='/tmp/sim_exam')
    a = ap.parse_args()
    work = os.path.join(a.out, a.track + ('_of' if a.outside_free else ''))
    if a.batch:
        a.remake = False
        rs = []
        for k in range(a.batch):
            r = run_once(a, work, a.seed + k, verbose=False)
            rs.append(r)
            print('seed %2d %s | 찾기 %s(후보%d) | 완주 %s %.0f s | 충돌 %s | 위치오차 평균 %.3f 최대 %.3f | 벽여유 %.2f' % (
                a.seed + k, '역' if r.get('rev') else '정', '맞음' if r.get('search_ok') else '틀림', r.get('n_use', 0),
                r.get('finished'), r.get('t', 0), r.get('col') or '없음', r.get('loc_mean', 9), r.get('loc_max', 9), r.get('min_wall', 0)), flush=True)
        ok = sum(r['ok'] for r in rs)
        print('== %s: %d/%d 무충돌 완주 ==' % (a.track, ok, len(rs)))
    else:
        a.remake = True
        run_once(a, work, a.seed)


if __name__ == '__main__':
    main()
