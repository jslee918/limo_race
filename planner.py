# -*- coding: utf-8 -*-
"""
로컬 플래너 v2 (ROS 무관) — 실차 노드(pro_racer.py)와 시뮬레이터(sim_exam.py)가 똑같이 쓴다.

한 주기(10~20 Hz)에 하는 일
  1) pp_core.PurePursuit.step 으로 global path 위 내 위치(idx), 바퀴 수, 경로 속도를 구한다.
  2) global path 를 옆으로 민 '후보 길' 21개를 만든다 (-0.5 ~ +0.5 m, 0.05 m 간격).
       지금 차가 있는 옆 위치에서 시작해서 1 m 남짓에 걸쳐 부드럽게 그 옆 위치로 옮겨 간다.
  3) 각 후보 길 위 점마다 '가장 가까운 장애물까지 거리'(여유)를 잰다.
       장애물 = 지금 라이다 점 전부(벽, 박스, 상대차 구분 없이) + 지도의 벽.
       -> 벽과 장애물을 따로 구분할 필요가 없어서, 지도와 현장이 조금 달라도 안전하다.
  4) 차 반폭 + 여유보다 가까워지는 지점 전까지가 그 길로 '갈 수 있는 거리'.
     충분히 갈 수 있는 길 중에서 [global path 에 가까움 + 직전 선택과 비슷함 + 여유가 넉넉함] 점수가 가장 좋은 길을 고른다.
  5) 고른 길 위 lookahead 점을 Pure Pursuit 로 따라간다. 속도는 경로 속도, 곡률, 앞이 막힌 거리로 제한한다.
     어느 길도 충분히 못 가면(상대차가 막고 있음) 막힌 거리만큼만 가다가 멈춰 기다린다.

장애물 회피·추월·상대차 뒤따라가기가 전부 3)~5) 하나로 처리된다.
"""
import math

import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import uniform_filter1d


def ndi_max(kc):
    """점 3개 평균한 곡률의 최댓값 (한 점짜리 튐은 무시)"""
    return uniform_filter1d(kc, 3, axis=1).max(1)

DEFAULTS = dict(
    wheelbase=0.20, max_steer=0.40,
    v_max=0.7, a_acc=0.8, a_dec=1.5, a_lat=1.0,
    half_width=0.12,          # 차 반폭(0.11) + 범퍼
    margin=0.18,              # 장애물(지도에 없는 점: 라바콘·상대차)에서 이만큼 더 떨어진다 (차 앞모서리가 커브에서 쓸고 지나가는 폭 + 라바콘 받침 0.28 m 사각판까지 고려)
    wall_margin=0.05,         # 벽(지도 벽 위에 찍힌 라이다 점)에서는 이만큼만 (폭 1 m 통로에서 콘을 피할 공간 확보)
    wall_band=0.12,           # 지도 벽에서 이 거리 안의 라이다 점은 '벽'으로 본다
    comfort=0.32,             # 여유가 이보다 작으면 비용 (가운데로 가려는 힘)
    lat_max=0.50, lat_step=0.05,
    horizon=3.0,              # 후보 길 길이 [m]
    blend=1.0,                # 옆으로 옮겨 가는 거리 [m] (속도에 비례해 늘림)
    w_center=1.0, w_change=2.0, w_clear=3.0,
    tight_margin=0.13,        # 보통 여유로 갈 길이 없으면 이 작은 여유로 천천히(v_tight) 비집고 지나간다
    tight_wall_margin=0.03,
    squeeze_margin=0.08,      # 그래도 길이 없으면(콘이 급커브 바로 뒤 등) 마지막으로 이 여유로 아주 천천히(v_squeeze)
    squeeze_wall_margin=0.02,
    v_squeeze=0.15,
    v_tight=0.25,
    stop_gap=0.30,            # 막힌 지점까지 이 거리 남으면 정지
    stuck_time=2.5,           # 이 시간 넘게 막혀 서 있으면 후진해서 다시 잡는다
    rev_speed=0.15, rev_dist=0.30, rev_time=2.5,
    rev_side_clear=0.45,      # 후진 전: 옆·옆뒤(라이다가 보는 ±80~110°)에 이 거리 안 물체가 있으면 후진 안 함(상대차 보호)
    rear_x=-0.20,             # base_link 기준 차 뒤끝 [m] (후진할 때 지도 벽과 거리 확인)
)


class Planner:
    def __init__(self, pp, grid_map=None, **kw):
        self.pp = pp
        self.m = grid_map
        self.p = dict(DEFAULTS)
        self.p.update(kw)
        self.v_cmd = 0.0
        self.o_prev = 0.0
        self.last = {}
        self.stuck_t = 0.0
        self.rev = None          # 후진 중이면 dict(시작 위치, 시작 시각, 조향)
        self.C = None

    def _rear_side_clear(self, x, y, yaw, pts):
        """차 옆~옆뒤(진행방향 기준 ±80° 바깥)에 가까운 물체가 없나. 지도 벽에 붙은 점은 벽이라 무시"""
        if pts is None or not len(pts):
            return True
        dx, dy = pts[:, 0] - x, pts[:, 1] - y
        ang = np.abs((np.arctan2(dy, dx) - yaw + np.pi) % (2 * np.pi) - np.pi)
        sel = (ang > np.radians(80)) & (np.hypot(dx, dy) < self.p['rev_side_clear'])
        if self.m is not None and sel.any():
            q = pts[sel]
            sel_obj = self.m.wall_dist(q[:, 0], q[:, 1]) > 0.12
            return not sel_obj.any()
        return not sel.any()

    def _frame(self, i, n_back, n_fwd):
        pp = self.pp
        ids = (np.arange(-n_back, n_fwd + 1) + i) % pp.n
        P = np.stack([pp.x[ids], pp.y[ids]], 1)
        t = np.gradient(P, axis=0)
        t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
        nrm = np.stack([-t[:, 1], t[:, 0]], 1)
        return P, t, nrm

    def step(self, x, y, yaw, pts_world, t, dt):
        """pts_world: 라이다 점(map 좌표, (k,2)). 반환: (속도, 조향각, 정보 dict)"""
        p, pp = self.p, self.pp
        r = pp.step(x, y, yaw, self.v_cmd)
        if r['done']:
            self.v_cmd = 0.0
            return 0.0, 0.0, dict(done=True, lap=r['lap_frac'], cte=r['cte'], d=None, scale=1.0, offset=self.o_prev)
        if self.rev is not None:                               # ---- 후진 중 ----
            rv = self.rev
            gone = math.hypot(x - rv['x'], y - rv['y'])
            rx, ry = x + p['rear_x'] * math.cos(yaw), y + p['rear_x'] * math.sin(yaw)
            rear_clear = self.m.wall_dist(np.array([rx]), np.array([ry]))[0] if self.m is not None else 9.0
            if gone < p['rev_dist'] and t - rv['t'] < p['rev_time'] and rear_clear > 0.12:
                self.v_cmd = 0.0
                return -p['rev_speed'], rv['steer'], dict(done=False, lap=r['lap_frac'], cte=r['cte'], d=0.0,
                                                          scale=0.0, offset=self.o_prev, reverse=True)
            self.rev = None
            self.stuck_t = 0.0
        i = r['idx']
        ds = pp.ds
        nf = int(p['horizon'] / ds)
        P, T, N = self._frame(i, 0, nf)
        s = np.arange(nf + 1) * ds
        # 차의 현재 옆 위치(경로 기준, 왼쪽 +)와 경로에 대한 방향 오차
        o_car = float(np.dot(np.array([x, y]) - P[0], N[0]))
        e_th = (yaw - math.atan2(T[0, 1], T[0, 0]) + math.pi) % (2 * math.pi) - math.pi
        d0 = float(np.clip(math.tan(max(-1.2, min(1.2, e_th))), -2.5, 2.5))
        o_list = np.arange(-p['lat_max'], p['lat_max'] + 1e-9, p['lat_step'])
        # 후보 = (목표 옆 위치 o) x (옮겨 가는 거리 L). 지금 방향(기울기 d0)에서 시작하는 3차 곡선으로 o 에 도달
        Ls = [L * max(1.0, self.v_cmd / 0.6) for L in (0.6, 1.0, 1.6)]
        offs, Lc, lats = [], [], []
        for L in Ls:
            u = np.clip(s / L, 0, 1)
            h00, h10, h01 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2
            for o in o_list:
                lat_ = h00 * o_car + h10 * L * d0 + h01 * o
                lat_[s >= L] = o
                lats.append(lat_); offs.append(o); Lc.append(L)
        offs, Lc, lat = np.array(offs), np.array(Lc), np.array(lats)
        C = P[None, :, :] + N[None, :, :] * lat[:, :, None]    # 후보 길 점들 (후보, 점, 2)
        # 차가 실제로 돌 수 있는 곡선만 (후보 길의 곡률 <= 최대 조향 곡률). 경로 자체가 그보다 급하면 검사 생략
        dC = np.diff(C, axis=1)
        hdg = np.arctan2(dC[:, :, 1], dC[:, :, 0])
        segl = np.hypot(dC[:, :, 0], dC[:, :, 1])[:, 1:] + 1e-6
        kc = np.abs((np.diff(hdg, axis=1) + np.pi) % (2 * np.pi) - np.pi) / segl
        kc = ndi_max(kc)
        too_sharp = kc > 1.05 * math.tan(p['max_steer']) / p['wheelbase']
        if too_sharp.all():
            too_sharp[:] = False
        flat = C.reshape(-1, 2)
        # 여유: 라이다 점을 '벽 점'(지도 벽 위)과 '장애물 점'(지도에 없는 것: 콘·상대차)으로 나눠 따로 잰다
        cs = np.full(len(flat), 9.0)      # 장애물까지
        cw = np.full(len(flat), 9.0)      # 벽(라이다로 본 벽)까지
        if pts_world is not None and len(pts_world):
            near = pts_world[np.hypot(pts_world[:, 0] - x, pts_world[:, 1] - y) < p['horizon'] + 1.0]
            if len(near):
                if self.m is not None:
                    onwall = self.m.wall_dist(near[:, 0], near[:, 1]) < p['wall_band']
                else:
                    onwall = np.zeros(len(near), bool)
                if (~onwall).any():
                    cs = cKDTree(near[~onwall]).query(flat)[0]
                if onwall.any():
                    cw = cKDTree(near[onwall]).query(flat)[0]
        cm = self.m.wall_dist(flat[:, 0], flat[:, 1]) if self.m is not None else np.full(len(flat), 9.0)
        cs = cs.reshape(len(offs), -1)
        cm = np.minimum(cm, cw).reshape(len(offs), -1)        # 벽 = 지도 벽과 라이다로 본 벽 중 가까운 것
        clear = np.minimum(cs - 0.05, cm + 0.05)              # 비용 계산용(가운데로·장애물에서 멀리)
        R = p['half_width'] + p['margin']
        # 이미 R 보다 가까이 붙어 있으면(조향 늦음 등) 처음 1 m 는 '지금 여유'까지 허용하고 점점 R 로 회복해야 한다.
        # (안 그러면 모든 후보가 바로 막힘 판정 -> 벽에 더 붙는 길을 고르는 악순환)
        def ramp(R_, c_now):
            c0 = max(0.06, min(R_, c_now - 0.03))
            return np.minimum(R_, c0 + (R_ - c0) * np.clip(s / 1.0, 0, 1))
        need = min(p['horizon'], 1.0 + 1.5 * self.v_cmd)
        tight = 0
        tiers = ((p['margin'], p['wall_margin']), (p['tight_margin'], p['tight_wall_margin']),
                 (p['squeeze_margin'], p['squeeze_wall_margin']))
        for ti, (mg, wmg) in enumerate(tiers):
            Rr = p['half_width'] + mg
            Rm = p['half_width'] + wmg
            bad = (cs < ramp(Rr, float(cs[:, 0].min()))[None, :]) | (cm < ramp(Rm, float(cm[:, 0].min()))[None, :])
            bad[:, 0] = False                                  # 지금 서 있는 자리는 판단에서 뺀다
            s_free = np.where(bad.any(1), s[np.argmax(bad, 1)], s[-1] + ds)
            s_free = np.where(too_sharp, 0.0, s_free)
            ok = s_free >= need
            if ok.any():
                tight = ti
                break
            need = min(need, 1.2)
        if not ok.any():
            tight = 0
        cost = (p['w_center'] * np.abs(offs) + p['w_change'] * np.abs(offs - self.o_prev) + 0.15 / Lc
                + p['w_clear'] * np.clip(p['comfort'] - clear, 0, None)[:, :int(need / ds) + 1].mean(1))
        if ok.any():
            cost = np.where(ok, cost, np.inf)
            k = int(np.argmin(cost))
            blocked = None
        else:                                                  # 다 막힘: 가장 멀리 갈 수 있는 길
            k = int(np.argmax(s_free - 0.1 * np.abs(offs - self.o_prev)))
            blocked = float(s_free[k])
        self.o_prev = float(offs[k])
        self.C = C[k].copy()                                   # 고른 길 (RViz 표시용)

        # ---- 조향: 고른 길 위 lookahead 점을 Pure Pursuit 로 ----
        v_now = self.v_cmd
        ld = min(pp.ld_max, max(pp.ld_min, pp.ld_min + pp.ld_gain * (v_now - 0.3)))
        j = min(int(round(ld / ds)), nf)
        tx, ty = C[k, j]
        ldr = max(math.hypot(tx - x, ty - y), 1e-3)
        alpha = (math.atan2(ty - y, tx - x) - yaw + math.pi) % (2 * math.pi) - math.pi
        kappa = 2.0 * math.sin(alpha) / ldr
        kmax = math.tan(p['max_steer']) / p['wheelbase']
        kappa = max(-kmax, min(kmax, kappa))
        steer = math.atan(p['wheelbase'] * kappa)

        # ---- 속도 ----
        v = min(r['v'], p['v_max']) if r['v'] > 0 else min(p['v_max'], 0.3)
        v = min(v, math.sqrt(p['a_lat'] / max(abs(kappa), 1e-3)))
        if abs(alpha) > 1.0:
            v = min(v, 0.25)
        if tight == 1:
            v = min(v, p['v_tight'])
        elif tight == 2:
            v = min(v, p['v_squeeze'])
        if blocked is not None:
            room = max(0.0, blocked - p['stop_gap'])
            v = min(v, math.sqrt(2 * p['a_dec'] * room) * 0.8)
            if room < 0.05:
                v = 0.0
        if v > self.v_cmd:
            v = min(v, self.v_cmd + p['a_acc'] * dt)
        self.v_cmd = max(0.0, v)
        # 막혀서 서 있는 시간이 길면 후진: 앞바퀴를 '가고 싶은 쪽의 반대'로 꺾고 뒤로 가면 차 앞이 그쪽으로 돈다
        if blocked is not None and self.v_cmd < 0.05:
            self.stuck_t += dt
            if self.stuck_t > p['stuck_time'] and self._rear_side_clear(x, y, yaw, pts_world):
                st = -math.copysign(p['max_steer'], steer) if abs(steer) > 0.05 else 0.0
                self.rev = dict(x=x, y=y, t=t, steer=st)
        else:
            self.stuck_t = 0.0
        self.last = dict(k=k, s_free=s_free, ok=ok, blocked=blocked, o_car=o_car)
        return self.v_cmd, steer, dict(done=False, lap=r['lap_frac'], cte=r['cte'], d=blocked,
                                       scale=1.0, offset=self.o_prev, clear=float(clear[k, 1:int(need / ds) + 1].min()))
