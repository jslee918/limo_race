# -*- coding: utf-8 -*-
"""
주행 판단부 (ROS 무관). 노드(pro_racer.py)와 시뮬레이터(sim_race.py)가 똑같이 이 코드를 쓴다.

한 주기에 하는 일
  1) Pure Pursuit 로 '경로를 따라가는' 조향·목표속도를 구한다                   (pp_core)
  2) 스캔 점을 경로 좌표(along, lat)로 바꿔서, 경로 위의 물체(고정 장애물/상대차)를 찾는다 (racer_logic)
  3) 거리에 따라 감속·정지한다                                                   -> 안전장치
  4) 비껴갈 공간이 있으면 목표점을 경로의 옆으로 민다 (회피/추월)                -> local path
     피하기 시작한 물체는 '추적'해서, 차 뒤로 완전히 지나갈 때까지 옆 위치를 유지한다
     (옆을 지나는 동안 먼저 돌아오면 옆구리를 친다)
  5) 가속 제한을 건다 (감속은 즉시)

Q1 : 물체가 없으니 1) 만 쓰임.   Q2 : 고정 장애물 -> 3), 4).   Q3 : 느린 상대차 -> 3), 4) 가 '따라가다 추월'이 된다.
"""
import math

import numpy as np

import racer_logic as RL

DEFAULTS = dict(
    wheelbase=0.20, car_half_width=0.11,
    v_max=0.8, a_acc=0.6,
    corridor_margin=0.05,     # 경로 띠 반폭 = 차 반폭 + 이 값
    d_check=2.0,              # 이 거리(경로를 따라) 안의 물체만 본다 [m]
    d_stop=0.35, d_slow=1.2,  # 이 안이면 정지 / 이 밖이면 감속 없음
    avoid=True, avoid_start=1.6, avoid_margin=0.10, avoid_max=0.6,
    avoid_rate=1.0,           # 옆 이동량 변화 속도 [m/s]
    release_behind=0.45,      # 추적하던 물체가 차보다 이만큼 뒤로 가면 원래 선으로 복귀 [m]
)


class Brain:
    def __init__(self, pp, **kw):
        self.pp = pp
        self.p = dict(DEFAULTS)
        self.p.update(kw)
        self.v_cmd = 0.0
        self.offset = 0.0
        self.tracked = None        # 피하는 중인 물체: dict(x, y, off)

    # 차 근처 경로 창 (뒤 0.6 m ~ 앞 d_check+1 m)
    def _window(self, i):
        pp, p = self.pp, self.p
        back = int(0.6 / pp.ds)
        ahead = int((p['d_check'] + 1.0) / pp.ds)
        ids = (np.arange(-back, ahead + 1) + i) % pp.n
        return np.stack([pp.x[ids], pp.y[ids]], 1), back

    def step(self, x, y, yaw, polar, t, dt):
        """polar = (거리 배열, 각도 배열) (racer_logic.scan_to_polar 결과). 반환: (속도, 조향각, 디버그 dict)"""
        p, pp = self.p, self.pp
        r = pp.step(x, y, yaw, self.v_cmd)
        if r['done']:
            self.v_cmd = 0.0
            return 0.0, 0.0, dict(done=True, lap=r['lap_frac'], cte=r['cte'], d=None, scale=1.0, offset=self.offset)
        steer, v_ref = r['steer'], min(r['v'], p['v_max'])

        # ---- 장애물 (경로 좌표) ----
        rr, aa = polar
        pts = np.stack([x + rr * np.cos(aa + yaw), y + rr * np.sin(aa + yaw)], 1)
        wxy, j0 = self._window(r['idx'])
        h = p['car_half_width']
        info = RL.analyze_path(pts, aa, wxy, pp.ds, j0, self.offset, h + p['corridor_margin'], p['d_check'])
        self.last_info = info
        scale = RL.speed_scale(info['d'] if info else None, p['d_stop'], p['d_slow'])

        target = 0.0
        if p['avoid']:
            if info is not None and info['d'] < p['avoid_start']:
                target = RL.avoid_offset(info, h, p['avoid_margin'], p['avoid_max'])
                if target != 0.0:
                    self.tracked = dict(x=info['cx'], y=info['cy'], off=target)
            if target == 0.0 and self.tracked is not None:
                target = self._hold(pts, wxy, j0)
        step = p['avoid_rate'] * dt
        self.offset += max(-step, min(step, target - self.offset))

        if abs(self.offset) > 0.02:
            # 목표점을 '경로의 법선 방향'으로 옆으로 민다
            jt = (r['idx'] + int(round(r['ld'] / pp.ds))) % pp.n
            tx, ty = pp.x[jt], pp.y[jt]
            ux = pp.x[(jt + 2) % pp.n] - pp.x[(jt - 2) % pp.n]
            uy = pp.y[(jt + 2) % pp.n] - pp.y[(jt - 2) % pp.n]
            un = math.hypot(ux, uy) + 1e-9
            tx2, ty2 = tx + (-uy / un) * self.offset, ty + (ux / un) * self.offset
            ld2 = max(math.hypot(tx2 - x, ty2 - y), 1e-3)
            a2 = (math.atan2(ty2 - y, tx2 - x) - yaw + math.pi) % (2 * math.pi) - math.pi
            kappa = max(-pp.k_max, min(pp.k_max, 2.0 * math.sin(a2) / ld2))
            steer = math.atan(p['wheelbase'] * kappa)

        # ---- 속도 ----
        v = min(v_ref * scale, self.v_cmd + p['a_acc'] * dt)
        self.v_cmd = max(0.0, v)
        return self.v_cmd, steer, dict(done=False, lap=r['lap_frac'], cte=r['cte'],
                                       d=(info['d'] if info else None), scale=scale, offset=self.offset)

    def _hold(self, pts, wxy, j0):
        """추적 중인 물체가 아직 차 옆이거나 앞에 있으면 옆 위치를 유지, 완전히 뒤로 갔으면 해제."""
        tr = self.tracked
        near = pts[np.hypot(pts[:, 0] - tr['x'], pts[:, 1] - tr['y']) < 0.4]
        if len(near):                                   # 움직이는 상대차도 따라간다
            tr['x'], tr['y'] = float(near[:, 0].mean()), float(near[:, 1].mean())
        tang, nrm = RL.path_frame(wxy)
        along, _ = RL.project(np.array([[tr['x'], tr['y']]]), wxy, tang, nrm, self.pp.ds, j0)
        if along[0] > -self.p['release_behind']:
            return tr['off']
        self.tracked = None
        return 0.0
