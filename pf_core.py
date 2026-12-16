# -*- coding: utf-8 -*-
"""
위치추정 핵심 계산 (ROS 와 무관한 순수 python -> 시뮬레이터로 검증 가능)

  1) 지도: 조교가 준 map.yaml + map.pgm 을 읽어서 벽(occupied) 칸을 찾는다.
  2) 거리장(likelihood field): 지도의 모든 칸에 '가장 가까운 벽까지 거리'를 미리 계산해 둔다.
     -> 라이다 점을 지도에 얹었을 때 그 점이 벽에서 얼마나 떨어졌는지 표 한 번 찾기로 알 수 있다.
  3) 파티클 필터: '내가 여기 있을까?' 추측 수백 개를 동시에 굴린다.
       예측: 바퀴/IMU(odom) 이동량만큼 모든 추측을 옮기고 잡음을 조금 섞는다.
       보정: 각 추측 위치에서 라이다 점이 벽 위에 떨어지면 점수 ↑, 벗어나면 점수 ↓
       재추출: 점수 높은 추측은 복제, 낮은 추측은 버린다.
  4) 자동 시작 위치 찾기(global_search): 차가 멈춰 있을 때 스캔 몇 장으로 지도 전체(경로 근처)를
     훑어서 가장 잘 맞는 자세를 찾는다. 비슷한 곳이 여러 개면 후보를 여러 개 돌려준다.

좌표: map 좌표 (x 오른쪽, y 위쪽, yaw 반시계 +). 이미지 row 0 은 지도의 맨 위(y 최대).
"""
import math
import os

import numpy as np
import yaml
from PIL import Image
from scipy import ndimage as ndi


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ------------------------------------------------------------------ 지도
class GridMap:
    def __init__(self, yaml_path, dmax=1.0):
        with open(yaml_path) as f:
            meta = yaml.safe_load(f)
        img_path = str(meta['image'])
        if not os.path.isabs(img_path):
            img_path = os.path.join(os.path.dirname(os.path.abspath(yaml_path)), img_path)
        im = Image.open(img_path)
        a = np.array(im)
        if a.ndim == 3:                                    # 컬러 png 로 준 경우
            a = np.array(im.convert('L'))
        a = a.astype(np.float64)
        if a.max() > 255:                                  # 16비트 pgm
            a = a * 255.0 / a.max()
        neg = int(meta.get('negate', 0)) == 1
        p_occ = a / 255.0 if neg else (255.0 - a) / 255.0  # map_server 규칙: 어두울수록 점유 확률 높음
        occ_t = float(meta.get('occupied_thresh', 0.65))
        free_t = float(meta.get('free_thresh', 0.25))
        self.occ = p_occ > occ_t
        self.free = p_occ < free_t
        self.unknown = ~(self.occ | self.free)
        self.res = float(meta['resolution'])
        org = [float(v) for v in meta['origin']]
        self.ox, self.oy = org[0], org[1]
        self.oyaw = org[2] if len(org) > 2 else 0.0
        if abs(self.oyaw) > 1e-6:
            print('[지도] 경고: origin 각도 %.3f rad 는 무시합니다(보통 0).' % self.oyaw)
        self.H, self.W = self.occ.shape
        self.dmax = dmax
        # 가장 가까운 '벽 표면'까지 거리 [m] (표면 = 빈칸과 맞닿은 벽 칸).
        # 라이다는 벽의 안쪽 면만 보므로, 두꺼운 덕트 속이나 벽 너머(모름 칸)에 떨어진 점은 틀린 자세의 증거 -> 0.3 m 벌점
        surf = self.occ & ndi.binary_dilation(self.free, structure=np.ones((3, 3)))
        if not surf.any():
            surf = self.occ
        if surf.any():
            d = ndi.distance_transform_edt(~surf) * self.res
        else:
            d = np.full(self.occ.shape, dmax)
        behind = self.unknown | (self.occ & ~surf)
        d = np.where(behind & (d > self.res * 1.5), d + 0.3, d)
        self.dist = np.minimum(d, dmax).astype(np.float32)
        # 빈칸 기준 벽(또는 미지)까지 거리 = 차가 들어갈 수 있는 여유
        self.clear = (ndi.distance_transform_edt(self.free) * self.res).astype(np.float32)

    # 월드 -> 칸 (정수 인덱스, 지도 안인지)
    def cell(self, x, y):
        c = np.floor((np.asarray(x) - self.ox) / self.res).astype(np.int64)
        r = self.H - 1 - np.floor((np.asarray(y) - self.oy) / self.res).astype(np.int64)
        inside = (c >= 0) & (c < self.W) & (r >= 0) & (r < self.H)
        return r, c, inside

    def lookup(self, A, x, y, outside):
        r, c, ins = self.cell(x, y)
        out = np.full(np.shape(x), outside, dtype=np.float32)
        out[ins] = A[r[ins], c[ins]]
        return out

    def wall_dist(self, x, y):
        return self.lookup(self.dist, x, y, self.dmax)

    def clearance(self, x, y):
        return self.lookup(self.clear, x, y, 0.0)

    def xy_of(self, r, c):
        return self.ox + (np.asarray(c) + 0.5) * self.res, self.oy + (self.H - np.asarray(r) - 0.5) * self.res


# ------------------------------------------------------------------ 스캔 -> 차(base_link) 기준 점
def scan_points(ranges, angle_min, angle_inc, laser_x=0.0, laser_y=0.0, laser_yaw=0.0,
                rmin=0.12, rmax=8.0, body=(-0.22, 0.27, 0.16)):
    """LaserScan -> base_link 기준 점 (k,2). 무효 값·자기 차체(바퀴, 범퍼)에 찍힌 점은 버린다.
    body = (뒤 끝 x, 앞 끝 x, 옆 반폭) : 이 상자 안의 점은 내 차 몸이라 버린다."""
    r = np.asarray(ranges, dtype=np.float64)
    a = angle_min + angle_inc * np.arange(r.size) + laser_yaw
    ok = np.isfinite(r) & (r > rmin) & (r < rmax)
    r, a = r[ok], a[ok]
    px = laser_x + r * np.cos(a)
    py = laser_y + r * np.sin(a)
    xb0, xb1, yb = body
    inbody = (px > xb0) & (px < xb1) & (np.abs(py) < yb)
    return np.stack([px[~inbody], py[~inbody]], 1)


def subsample(pts, n):
    if len(pts) <= n:
        return pts
    idx = np.linspace(0, len(pts) - 1, n).round().astype(int)
    return pts[idx]


def score_poses(m, X, Y, T, P, sigma, origin=(0.0, 0.0), ray=True):
    """자세들 (X,Y,T: (k,)) 각각에 점 P(n,2) 를 얹었을 때 점수 (클수록 잘 맞음).
       = 평균 exp(-d^2/2σ^2)              (점이 벽 표면 위에 떨어지는가)
         - 0.5 x 빔 중간이 막힌 비율       (라이다 빛이 지나간 길이 지도에서 빈칸인가: 벽을 뚫고 지나가면 틀린 자세)
    메모리를 아끼려고 나눠서 계산한다."""
    k = len(X)
    out = np.empty(k, np.float32)
    P = np.asarray(P, float)
    if ray:
        o = np.asarray(origin, float)
        fr = np.array([0.3, 0.6, 0.85])[:, None, None]
        mid = (o[None, None, :] + fr * (P[None, :, :] - o[None, None, :])).reshape(-1, 2)
        # 끝점에서 0.12 m 이상 앞인 중간점만 (벽 바로 앞은 지도 오차로 막혀 보일 수 있음)
        far = np.hypot(*(P[None, :, :] - (o[None, None, :] + fr * (P[None, :, :] - o[None, None, :]))).reshape(-1, 2).T) > 0.12
        mid = mid[far]
    chunk = max(1, 300000 // max(len(P) * (4 if ray else 1), 1))
    blocked = (~m.free).astype(np.float32)
    for s in range(0, k, chunk):
        e = min(k, s + chunk)
        c, sn = np.cos(T[s:e])[:, None], np.sin(T[s:e])[:, None]
        wx = X[s:e, None] + c * P[None, :, 0] - sn * P[None, :, 1]
        wy = Y[s:e, None] + sn * P[None, :, 0] + c * P[None, :, 1]
        d = m.wall_dist(wx, wy)
        sc = np.exp(-(d * d) / (2 * sigma * sigma)).mean(1)
        if ray and len(mid):
            mx = X[s:e, None] + c * mid[None, :, 0] - sn * mid[None, :, 1]
            my = Y[s:e, None] + sn * mid[None, :, 0] + c * mid[None, :, 1]
            sc = sc - 0.5 * m.lookup(blocked, mx, my, 1.0).mean(1)
        out[s:e] = sc
    return out


# ------------------------------------------------------------------ 자동 시작 위치 찾기
def global_search(m, scans, path_xy=None, lat_max=0.45, verbose=False, origin=(0.10, 0.0), direction=None):
    """scans: 정지 상태에서 모은 base_link 기준 점 배열 리스트 (같은 자리에서 찍힌 것).
    path_xy: 트랙 경로 (있으면 경로 근처만 찾아서 빠르고 트랙 밖 오답이 없다).
    direction: 'cw'(시계방향) / 'ccw' 를 주면 그 방향으로 달리는 자세만 찾는다(반대 방향 오답이 원천 차단됨).
    반환: [(x, y, yaw, 점수), ...] 점수 높은 순, 서로 다른 자리만 (최대 5개)"""
    P0 = subsample(scans[0], 50)
    if path_xy is not None and len(path_xy) > 10:
        P = np.asarray(path_xy, float)
        flips = (0.0, np.pi)
        if direction in ('cw', 'ccw'):
            area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])  # >0 = 반시계
            if (area > 0) != (direction == 'ccw'):
                P = P[::-1].copy()
            flips = (0.0,)
        seg = np.hypot(*np.diff(np.vstack([P, P[:1]]), axis=0).T)
        s = np.concatenate([[0], np.cumsum(seg)])
        si = np.arange(0, s[-1], 0.10)
        px = np.interp(si, s, np.r_[P[:, 0], P[0, 0]])
        py = np.interp(si, s, np.r_[P[:, 1], P[0, 1]])
        tx = np.gradient(np.r_[px[-2:], px, px[:2]])[2:-2]
        ty = np.gradient(np.r_[py[-2:], py, py[:2]])[2:-2]
        th = np.arctan2(ty, tx)
        lats = np.arange(-lat_max, lat_max + 1e-9, 0.10)
        dyaws = np.radians(np.arange(-36, 37, 6))
        X, Y, T = [], [], []
        for lat in lats:
            cx, cy = px - np.sin(th) * lat, py + np.cos(th) * lat
            for flip in flips:                                 # 정방향(/역방향)
                for dy in dyaws:
                    X.append(cx); Y.append(cy); T.append(th + flip + dy)
        X, Y, T = np.concatenate(X), np.concatenate(Y), wrap(np.concatenate(T))
    else:                                                      # 경로가 없으면 빈칸 전체를 0.15 m 간격으로
        step = max(1, int(round(0.15 / m.res)))
        rr, cc = np.mgrid[0:m.H:step, 0:m.W:step]
        ok = m.free[rr, cc] & (m.clear[rr, cc] > 0.12)
        gx, gy = m.xy_of(rr[ok], cc[ok])
        yaws = np.radians(np.arange(0, 360, 8))
        X = np.repeat(gx, len(yaws)); Y = np.repeat(gy, len(yaws)); T = wrap(np.tile(yaws, len(gx)))
    keep = m.clearance(X, Y) > 0.10                          # 차 중심이 벽 속이면 제외
    X, Y, T = X[keep], Y[keep], T[keep]
    if len(X) == 0:
        return []
    sc = score_poses(m, X, Y, T, P0, 0.15, origin)
    top = np.argsort(-sc)[:80]
    if verbose:
        print('[찾기] 후보 %d개 -> 상위 %d개 정밀화 (거친 1등 %.2f)' % (len(X), len(top), sc[top[0]]))
    # 정밀화: 스캔 여러 장 평균, 작은 격자 두 번
    Ps = [subsample(p, 120) for p in scans]
    res = []
    for i in top:
        x, y, t = float(X[i]), float(Y[i]), float(T[i])
        for (dxy, dth, n) in ((0.04, math.radians(2.5), 3), (0.015, math.radians(0.8), 2)):
            g = np.arange(-n, n + 1)
            gx, gy, gt = np.meshgrid(g * dxy, g * dxy, g * dth, indexing='ij')
            cx, cy, ct = x + gx.ravel(), y + gy.ravel(), t + gt.ravel()
            s = np.mean([score_poses(m, cx, cy, ct, Pk, 0.07, origin) for Pk in Ps], axis=0)
            j = int(np.argmax(s))
            x, y, t = float(cx[j]), float(cy[j]), float(wrap(ct[j]))
        res.append((x, y, t, float(s[j])))
    res.sort(key=lambda q: -q[3])
    out = []
    for q in res:                                              # 같은 자리 중복 제거
        if all(math.hypot(q[0] - o[0], q[1] - o[1]) > 0.5 or abs(wrap(q[2] - o[2])) > math.radians(25) for o in out):
            out.append(q)
        if len(out) >= 5:
            break
    return out


def refine_pose(m, scans, x, y, yaw, rxy=0.35, rth=math.radians(20), origin=(0.10, 0.0)):
    """사람이 RViz 로 대충 찍은 자세(x,y,yaw) 근처에서 스캔이 가장 잘 맞는 자세로 '스냅'한다. 반환 (x,y,yaw,점수)"""
    Ps = [subsample(p, 120) for p in scans]
    for (dxy, dth, nxy, nth) in ((0.05, math.radians(3), int(rxy / 0.05), int(rth / math.radians(3))),
                                 (0.015, math.radians(0.8), 3, 3)):
        gx, gy, gt = np.meshgrid(np.arange(-nxy, nxy + 1) * dxy, np.arange(-nxy, nxy + 1) * dxy,
                                 np.arange(-nth, nth + 1) * dth, indexing='ij')
        cx, cy, ct = x + gx.ravel(), y + gy.ravel(), yaw + gt.ravel()
        ok = m.clearance(cx, cy) > 0.05
        cx, cy, ct = cx[ok], cy[ok], ct[ok]
        if len(cx) == 0:
            return x, y, yaw, 0.0
        s = np.mean([score_poses(m, cx, cy, ct, Pk, 0.07, origin) for Pk in Ps], axis=0)
        j = int(np.argmax(s))
        x, y, yaw = float(cx[j]), float(cy[j]), float(wrap(ct[j]))
    return x, y, yaw, float(s[j])


# ------------------------------------------------------------------ 파티클 필터
class ParticleFilter:
    def __init__(self, m, n=500, sigma=0.08, z_rand=0.2, beams=60, seed=None):
        self.m, self.n, self.sigma, self.z_rand, self.beams = m, n, sigma, z_rand, beams
        self.rng = np.random.default_rng(seed)
        self.p = np.zeros((n, 3))
        self.w = np.full(n, 1.0 / n)
        self.ready = False
        self.score = 0.0

    def init_at(self, poses, sxy=0.08, sth=math.radians(4)):
        """poses: [(x,y,yaw), ...] 후보 자세들. 파티클을 후보들에 나눠 뿌린다."""
        poses = np.atleast_2d(np.asarray(poses, float))[:, :3]
        k = len(poses)
        idx = np.arange(self.n) % k
        self.p = poses[idx].copy()
        self.p[:, 0] += self.rng.normal(0, sxy, self.n)
        self.p[:, 1] += self.rng.normal(0, sxy, self.n)
        self.p[:, 2] = wrap(self.p[:, 2] + self.rng.normal(0, sth, self.n))
        self.w = np.full(self.n, 1.0 / self.n)
        self.ready = True

    def predict(self, dx, dy, dth):
        """odom 이동량 (직전 base_link 기준 dx, dy, dth) 를 모든 파티클에 적용 + 잡음"""
        d = math.hypot(dx, dy)
        n = self.n
        sx = 0.04 * d + 0.002
        sr = 0.04 * abs(dth) + 0.03 * d + 0.002
        ddx = dx + self.rng.normal(0, sx, n)
        ddy = dy + self.rng.normal(0, sx * 0.5, n)
        dt = dth + self.rng.normal(0, sr, n)
        c, s = np.cos(self.p[:, 2]), np.sin(self.p[:, 2])
        self.p[:, 0] += c * ddx - s * ddy
        self.p[:, 1] += s * ddx + c * ddy
        self.p[:, 2] = wrap(self.p[:, 2] + dt)

    def update(self, pts):
        """pts: base_link 기준 스캔 점 (k,2)"""
        P = subsample(pts, self.beams)
        if len(P) < 10:
            return
        c, s = np.cos(self.p[:, 2])[:, None], np.sin(self.p[:, 2])[:, None]
        wx = self.p[:, 0:1] + c * P[None, :, 0] - s * P[None, :, 1]
        wy = self.p[:, 1:2] + s * P[None, :, 0] + c * P[None, :, 1]
        d = self.m.wall_dist(wx, wy)
        lik = (1 - self.z_rand) * np.exp(-(d * d) / (2 * self.sigma ** 2)) + self.z_rand
        ll = np.log(lik).sum(1) * (12.0 / len(P))               # 점 12개 몫으로 눌러서 과신을 막는다
        inwall = self.m.clearance(self.p[:, 0], self.p[:, 1]) <= 0.0   # 중심이 빈칸 밖이면 크게 감점
        ll = ll - 5.0 * inwall
        ll -= ll.max()
        w = self.w * np.exp(ll)
        sw = w.sum()
        self.w = w / sw if sw > 0 and np.isfinite(sw) else np.full(self.n, 1.0 / self.n)
        if 1.0 / np.sum(self.w ** 2) < 0.5 * self.n:
            self.resample()
        est = self.estimate()
        ce, se = math.cos(est[2]), math.sin(est[2])
        de = self.m.wall_dist(est[0] + ce * P[:, 0] - se * P[:, 1], est[1] + se * P[:, 0] + ce * P[:, 1])
        self.score = float(np.mean(de < 0.10))                  # 벽에 맞은 점 비율 (상태 표시용)

    def resample(self):
        n = self.n
        pos = (self.rng.random() + np.arange(n)) / n
        idx = np.searchsorted(np.cumsum(self.w), pos)
        idx = np.minimum(idx, n - 1)
        self.p = self.p[idx].copy()
        self.w = np.full(n, 1.0 / n)

    def estimate(self):
        """가장 무거운 파티클 주변 덩어리의 가중 평균 (후보가 여러 곳이면 평균이 엉뚱한 곳이 되지 않게)"""
        b = self.p[int(np.argmax(self.w))]
        near = (np.hypot(self.p[:, 0] - b[0], self.p[:, 1] - b[1]) < 0.3) & (np.abs(wrap(self.p[:, 2] - b[2])) < 0.35)
        w = self.w[near]
        q = self.p[near]
        x = float(np.sum(w * q[:, 0]) / w.sum())
        y = float(np.sum(w * q[:, 1]) / w.sum())
        t = float(math.atan2(np.sum(w * np.sin(q[:, 2])), np.sum(w * np.cos(q[:, 2]))))
        return x, y, t

    def spread(self):
        """주 덩어리의 퍼짐 [m] 과 그 덩어리에 실린 확률(1이면 한 곳으로 모임)"""
        x, y, _ = self.estimate()
        dd = np.hypot(self.p[:, 0] - x, self.p[:, 1] - y)
        near = dd < 0.3
        mass = float(self.w[near].sum())
        sp = float(np.sqrt(np.sum(self.w[near] * dd[near] ** 2) / max(mass, 1e-9)))
        return sp, mass
