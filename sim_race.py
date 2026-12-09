#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ROS 없이 돌리는 폐루프 시뮬레이터: 합성 트랙(맵 이미지) -> make_global_path -> brain.Brain 으로 주행.
라이다는 맵 + 장애물 원을 레이캐스트해서 만든다. 실제 노드(pro_racer.py)와 같은 brain.py 를 쓴다.

  python3 sim_race.py q1                 # 장애물 없음
  python3 sim_race.py q2                 # 고정 장애물 5개
  python3 sim_race.py q3                 # 느린 상대차 1대 (따라가다 추월)
  python3 sim_race.py q2 --hw 0.7        # 트랙 폭을 좁게 (반폭 0.7 m)
결과 png 는 --out 폴더에 저장된다.
"""
import argparse
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import racer_logic as RL
from brain import Brain
from pp_core import PurePursuit, load_path

W, H, RES = 440, 156, 0.05
OX, OY = -11.9, -1.46


# ------------------------------------------------------------------ 트랙/맵
def make_track(outdir, hw, seed=3):
    rng = np.random.default_rng(seed)
    R, xl, xr, yc, m = 1.8, -7.0, 5.0, 2.6, 1500
    top = np.stack([np.linspace(xr, xl, m), np.full(m, yc + R)], 1)
    th = np.linspace(np.pi / 2, 3 * np.pi / 2, m)
    left = np.stack([xl + R * np.cos(th), yc + R * np.sin(th)], 1)
    bot = np.stack([np.linspace(xl, xr, m), np.full(m, yc - R)], 1)
    th = np.linspace(-np.pi / 2, np.pi / 2, m)
    right = np.stack([xr + R * np.cos(th), yc + R * np.sin(th)], 1)
    cl = np.vstack([top, left, bot, right])
    wave = np.where((cl[:, 0] > xl) & (cl[:, 0] < xr), 0.5 * np.sin(2 * np.pi * (cl[:, 0] - xl) / 8.0), 0.0)
    cl[:, 1] += np.where(cl[:, 1] > yc, wave, -0.5 * wave)
    cl = cl[::2]

    rows, cols = np.mgrid[0:H, 0:W]
    wx, wy = OX + (cols + 0.5) * RES, OY + (H - rows - 0.5) * RES
    d, _ = cKDTree(cl).query(np.stack([wx.ravel(), wy.ravel()], 1))
    d = d.reshape(H, W)
    img = np.full((H, W), 205, np.uint8)
    img[d < hw] = 254
    img[(d >= hw) & (d < hw + 0.10)] = 0
    for _ in range(25):                                   # 맵 노이즈: free 안의 작은 회색 점
        r, c = rng.integers(0, H), rng.integers(0, W)
        if img[r, c] == 254:
            img[r:r + 2, c:c + 2] = 205
    os.makedirs(outdir, exist_ok=True)
    Image.fromarray(img).save(os.path.join(outdir, 'map.pgm'))
    with open(os.path.join(outdir, 'map.yaml'), 'w') as f:
        f.write('image: map.pgm\nmode: trinary\nresolution: 0.05\norigin: [%.2f, %.2f, 0]\nnegate: 0\n'
                'occupied_thresh: 0.65\nfree_thresh: 0.25\n' % (OX, OY))
    return img


# ------------------------------------------------------------------ 월드/라이다
class World:
    def __init__(self, img):
        self.img = img
        self.occ = img < 240                              # free 가 아니면 (벽, unknown) 막힘
        self.edt = ndi.distance_transform_edt(~self.occ) * RES

    def cell(self, px, py):
        c = np.floor((px - OX) / RES).astype(int)
        r = (H - 1 - np.floor((py - OY) / RES)).astype(int)
        inside = (c >= 0) & (c < W) & (r >= 0) & (r < H)
        return r, c, inside

    def blocked(self, px, py):
        r, c, inside = self.cell(np.atleast_1d(px).astype(float), np.atleast_1d(py).astype(float))
        out = np.ones(r.shape, bool)
        out[inside] = self.occ[r[inside], c[inside]]
        return out

    def scan(self, x, y, yaw, circles, n=360, rmax=6.0, step=0.03):
        rel = np.linspace(-math.pi, math.pi, n, endpoint=False)
        a = yaw + rel
        ts = np.arange(step, rmax, step)
        px = x + ts[None, :] * np.cos(a)[:, None]
        py = y + ts[None, :] * np.sin(a)[:, None]
        hit = self.blocked(px.ravel(), py.ravel()).reshape(px.shape)
        first = np.argmax(hit, axis=1)
        rng_ = np.where(hit.any(axis=1), ts[first], np.inf)
        dx, dy = np.cos(a), np.sin(a)
        for (cx, cy, rad) in circles:                       # 장애물/상대차 (원)
            ux, uy = cx - x, cy - y
            b = dx * ux + dy * uy
            disc = b * b - (ux * ux + uy * uy - rad * rad)
            ok = disc >= 0
            t = np.where(ok, b - np.sqrt(np.where(ok, disc, 0.0)), np.inf)
            t = np.where(t > 0.0, t, np.inf)
            rng_ = np.minimum(rng_, t)
        rng_ = np.where(rng_ <= rmax, rng_, np.inf)
        return rng_, rel[0], rel[1] - rel[0]


def footprint(x, y, yaw, hl=0.17, hw=0.11):
    pts = []
    for sx in np.linspace(-hl, hl, 5):
        for sy in (-hw, 0.0, hw):
            pts.append((x + sx * math.cos(yaw) - sy * math.sin(yaw), y + sx * math.sin(yaw) + sy * math.cos(yaw)))
    return np.array(pts)


# ------------------------------------------------------------------ 시나리오
def scenario(name, px, py, ds, n, i0):
    """(고정 장애물 원 리스트, 상대차 정보 or None)"""
    def at(frac, lat, rad):
        i = int(frac * n) % n
        tx, ty = px[(i + 3) % n] - px[i - 3], py[(i + 3) % n] - py[i - 3]
        nn = math.hypot(tx, ty)
        return (px[i] - ty / nn * lat, py[i] + tx / nn * lat, rad)
    if name == 'q1':
        return [], None
    if name == 'q2':
        return [at(0.14, +0.30, 0.10), at(0.30, -0.30, 0.10), at(0.46, 0.0, 0.10),
                at(0.62, +0.35, 0.10), at(0.80, -0.30, 0.10)], None
    if name == 'q3':
        return [], dict(s=(i0 + 3.0 / ds) % n, v=0.35, r=0.14)
    if name == 'q3s':      # 상대차 + 고정 장애물
        return [at(0.55, 0.0, 0.10)], dict(s=(i0 + 3.0 / ds) % n, v=0.35, r=0.14)
    raise SystemExit('시나리오: q1 q2 q3 q3s')


# ------------------------------------------------------------------ 메인
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scenario')
    ap.add_argument('--hw', type=float, default=0.9, help='트랙 반폭 [m]')
    ap.add_argument('--out', default='/home/claude/limo_pro/sim_out')
    ap.add_argument('--vscale', type=float, default=1.0)
    ap.add_argument('--no-avoid', action='store_true')
    ap.add_argument('--trace', default='', help='t0,t1 구간의 상태를 출력')
    a = ap.parse_args()

    work = os.path.join(a.out, 'track_hw%.2f' % a.hw)
    img = make_track(work, a.hw)
    path_csv = os.path.join(work, 'path.csv')
    subprocess.run([sys.executable, '-I', os.path.join(HERE, 'make_global_path.py'),
                    os.path.join(work, 'map.yaml'), path_csv], check=True, capture_output=True)
    px, py, _, pv = load_path(path_csv)
    n = len(px)
    ds = float(np.sum(np.hypot(np.diff(np.r_[px, px[0]]), np.diff(np.r_[py, py[0]]))) / n)
    world = World(img)

    i0 = int(0.04 * n)
    yaw = math.atan2(py[(i0 + 3) % n] - py[i0 - 3], px[(i0 + 3) % n] - px[i0 - 3])
    x, y, v, delta = px[i0], py[i0], 0.0, 0.0
    statics, opp = scenario(a.scenario, px, py, ds, n, i0)

    L, MAXS = 0.20, 0.40
    pp = PurePursuit(px, py, pv, wheelbase=L, max_steer=MAXS, v_scale=a.vscale, laps=1.0)
    brain = Brain(pp, avoid=not a.no_avoid)

    dt, sub, tmax = 0.05, 5, 160.0
    t = 0.0
    traj, opp_traj = [], []
    min_wall, min_obj = 9.9, 9.9
    ctes, vs = [], []
    first_col, col_steps, finished = None, 0, False
    passed = None          # 상대차를 추월했는지 (경로상 앞/뒤)
    while t < tmax:
        circles = list(statics)
        if opp is not None:
            oi = int(opp['s']) % n
            circles.append((px[oi], py[oi], opp['r']))
        ranges, amin, ainc = world.scan(x, y, yaw, circles)
        polar = RL.scan_to_polar(ranges, amin, ainc, rmin=0.06, rmax=6.0)
        speed, steer, d = brain.step(x, y, yaw, polar, t, dt)
        ctes.append(abs(d['cte']))
        if a.trace:
            t0, t1 = [float(q) for q in a.trace.split(',')]
            if t0 <= t <= t1:
                print('t=%5.2f pos=(%5.2f,%5.2f) v=%.2f cmd=%.2f steer=%+.2f d=%s scale=%.2f off=%+.2f' % (t, x, y, v, speed, steer, ('%.2f' % d['d']) if d['d'] is not None else '--', d['scale'], d['offset']))
                li = brain.last_info
                if li: print('      info: d=%.2f lat=[%.2f,%.2f] walls L/R=%.2f/%.2f obj=(%.2f,%.2f) tracked=%s' % (li['d'], li['ymin'], li['ymax'], li['left_wall'], li['right_wall'], li['cx'], li['cy'], brain.tracked))
        if d['done']:
            finished = True
            break
        for _ in range(sub):
            h = dt / sub
            v += max(-1.0 * h, min(1.0 * h, speed - v))
            delta += max(-2.5 * h, min(2.5 * h, steer - delta))
            delta = max(-MAXS, min(MAXS, delta))
            x += v * math.cos(yaw) * h
            y += v * math.sin(yaw) * h
            yaw += v / L * math.tan(delta) * h
        t += dt
        vs.append(v)
        traj.append((x, y))
        if opp is not None:
            opp['s'] += opp['v'] * dt / ds
            opp_traj.append((px[int(opp['s']) % n], py[int(opp['s']) % n]))
            ego_i = brain.pp.idx
            # 경로 위 진행 거리 차이로 추월 여부 판정 (ego 가 앞서면 passed)
            gap = ((ego_i - int(opp['s'])) % n)
            if gap > n // 2:
                gap -= n
            if gap > 0 and passed is None:
                passed = t
        fp = footprint(x, y, yaw)
        blk = world.blocked(fp[:, 0], fp[:, 1])
        hit = bool(blk.any())
        for (cx, cy, rad) in circles:
            if (np.hypot(fp[:, 0] - cx, fp[:, 1] - cy) < rad).any():
                hit = True
        if hit:
            col_steps += 1
            if first_col is None:
                first_col = (t, x, y)
        r_, c_, ins = world.cell(np.array([x]), np.array([y]))
        if ins[0]:
            min_wall = min(min_wall, float(world.edt[r_[0], c_[0]]))
        for (cx, cy, rad) in circles:
            min_obj = min(min_obj, math.hypot(x - cx, y - cy) - rad)
        if col_steps > 5:
            break

    ok = finished and first_col is None
    print('=== %s (트랙 반폭 %.2f m, 경로 %.1f m, 회피 %s) ===' % (a.scenario, a.hw, n * ds, 'OFF' if a.no_avoid else 'ON'))
    print('완주: %s | 주행시간 %.1f s | 평균속도 %.2f m/s | 최대 횡오차 %.2f m' % (finished, t, np.mean(vs) if vs else 0, max(ctes)))
    print('벽까지 최소 거리(차 중심) %.2f m | 물체 표면까지 최소 거리(차 중심) %.2f m' % (min_wall, min_obj if min_obj < 9 else float('nan')))
    if opp is not None:
        print('상대차 추월: %s' % ('%.1f s 에 추월' % passed if passed else '못 함 (뒤에서 따라감)'))
    print('충돌: %s' % ('없음' if first_col is None else '%.1f s, (%.2f, %.2f) 에서 발생' % first_col))
    print('결과: %s' % ('PASS' if ok else 'FAIL'))

    # ---- 그림
    import cv2
    sc = 3
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    vis = cv2.resize(vis, (W * sc, H * sc), interpolation=cv2.INTER_NEAREST)

    def px2(wx, wy):
        return (int(((wx - OX) / RES) * sc), int((H - (wy - OY) / RES) * sc))
    cv2.polylines(vis, [np.array([px2(a_, b_) for a_, b_ in zip(px, py)], np.int32).reshape(-1, 1, 2)], True, (0, 0, 255), 1)
    if opp_traj:
        cv2.polylines(vis, [np.array([px2(*p) for p in opp_traj], np.int32).reshape(-1, 1, 2)], False, (0, 160, 255), 2)
    if traj:
        cv2.polylines(vis, [np.array([px2(*p) for p in traj], np.int32).reshape(-1, 1, 2)], False, (255, 0, 0), 2)
    for (cx, cy, rad) in statics:
        cv2.circle(vis, px2(cx, cy), max(2, int(rad / RES * sc)), (0, 140, 0), -1)
    if first_col:
        cv2.circle(vis, px2(first_col[1], first_col[2]), 9, (0, 0, 0), 2)
    png = os.path.join(a.out, 'sim_%s_hw%.2f%s.png' % (a.scenario, a.hw, '_noavoid' if a.no_avoid else ''))
    cv2.imwrite(png, vis)
    print('그림:', png)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
