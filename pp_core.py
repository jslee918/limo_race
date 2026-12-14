# -*- coding: utf-8 -*-
"""
Pure Pursuit 핵심 계산 (ROS 와 무관한 순수 python -> 노드 없이도 시뮬레이션으로 검증 가능)

아이디어
  - 경로 위에서 '내 위치와 가장 가까운 점'을 찾고,
  - 거기서 lookahead 거리 Ld 만큼 앞의 점을 목표점으로 잡아,
  - 그 점을 지나는 원호의 곡률 kappa = 2*sin(alpha)/Ld 로 조향한다.
      alpha = (목표점 방향) - (차 진행 방향)
  - Ackermann 조향각 delta = atan(L * kappa),  yaw rate = v * kappa
"""
import csv
import math

import numpy as np


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def load_path(csv_path):
    rows = []
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            rows.append([float(r['x']), float(r['y']), float(r['curv']), float(r['v'])])
    a = np.array(rows)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


class PurePursuit:
    def __init__(self, x, y, v_ref, wheelbase=0.2, max_steer=0.45,
                 ld_min=0.45, ld_gain=0.45, ld_max=1.4,
                 a_lat=0.8, v_scale=1.0, preview=0.8, laps=1.0, direction='auto'):
        self.x, self.y, self.v_ref = np.asarray(x), np.asarray(y), np.asarray(v_ref)
        self.n = len(self.x)
        # 점 간격 (루프 전체 둘레 / 점 개수)
        self.ds = float(np.sum(np.hypot(np.diff(np.r_[self.x, self.x[0]]), np.diff(np.r_[self.y, self.y[0]]))) / self.n)
        self.L, self.max_steer = wheelbase, max_steer
        self.ld_min, self.ld_gain, self.ld_max = ld_min, ld_gain, ld_max
        self.a_lat, self.v_scale, self.preview = a_lat, v_scale, preview
        self.laps, self.direction = laps, direction
        self.k_max = math.tan(max_steer) / wheelbase
        self.idx = None
        self.progress = 0          # 출발 이후 전진한 경로 점 개수 (바퀴 수 계산용)

    # ---------- 시작할 때 한 번: 가장 가까운 점 + 진행 방향 결정 ----------
    def reset(self, x, y, yaw):
        i = int(np.argmin((self.x - x) ** 2 + (self.y - y) ** 2))
        if self.direction in ('ccw', 'cw', 'auto'):
            tx = self.x[(i + 3) % self.n] - self.x[(i - 3) % self.n]
            ty = self.y[(i + 3) % self.n] - self.y[(i - 3) % self.n]
            along = math.cos(yaw) * tx + math.sin(yaw) * ty
            if self.direction == 'auto':
                flip = along < 0                      # 차가 향한 쪽으로 돌도록 경로 방향 자동 선택
            else:
                # 반시계(ccw) 판정: 부호 있는 면적이 양수면 ccw
                area = 0.5 * np.sum(self.x * np.roll(self.y, -1) - np.roll(self.x, -1) * self.y)
                flip = (area > 0) != (self.direction == 'ccw')
            if flip:
                self.x, self.y, self.v_ref = self.x[::-1].copy(), self.y[::-1].copy(), self.v_ref[::-1].copy()
                i = int(np.argmin((self.x - x) ** 2 + (self.y - y) ** 2))
        self.idx = i
        self.progress = 0

    def _nearest(self, x, y):
        # 직전 위치 근처(앞쪽 위주)만 탐색 -> 트랙의 반대편 직선으로 점프하는 일을 방지
        win = np.arange(-10, int(3.0 / self.ds)) + self.idx
        w = win % self.n
        d2 = (self.x[w] - x) ** 2 + (self.y[w] - y) ** 2
        j = int(np.argmin(d2))
        if d2[j] > 1.0:
            # 1 m 넘게 떨어짐 = 위치추정이 다른 곳으로 '점프'(후보 정리)했다 -> 경로 전체에서 다시 찾는다
            self.jumped = True
            return int(np.argmin((self.x - x) ** 2 + (self.y - y) ** 2))
        return int(w[j])

    # ---------- 매 제어 주기마다 ----------
    def step(self, x, y, yaw, v_now):
        if self.idx is None:
            self.reset(x, y, yaw)
        self.jumped = False
        new = self._nearest(x, y)
        d = (new - self.idx) % self.n
        if d > self.n // 2:
            d -= self.n
        if self.jumped or abs(d) * self.ds > 1.0:     # 위치 점프는 진행 거리(바퀴 수)에 넣지 않는다
            prog = self.progress
            self.reset(x, y, yaw)                     # 새 자리에서 진행 방향도 다시 맞춘다(차가 향한 쪽)
            self.progress = prog
            new, d = self.idx, 0
        self.progress += d
        self.idx = new
        i = self.idx

        # lookahead 거리: 빠를수록 멀리 본다
        ld = min(self.ld_max, max(self.ld_min, self.ld_min + self.ld_gain * (v_now - 0.3)))
        j = (i + int(round(ld / self.ds))) % self.n
        tx, ty = self.x[j], self.y[j]
        ld_real = max(math.hypot(tx - x, ty - y), 1e-3)
        alpha = wrap(math.atan2(ty - y, tx - x) - yaw)
        kappa = 2.0 * math.sin(alpha) / ld_real
        kappa = max(-self.k_max, min(self.k_max, kappa))         # 조향 한계

        # 속도: 앞쪽 preview 구간의 최소 목표속도(미리 감속) + 횡가속도 한계
        npre = max(1, int(self.preview / self.ds))
        v_path = float(np.min(self.v_ref[np.arange(i, i + npre) % self.n]))
        v_cmd = self.v_scale * v_path
        v_cmd = min(v_cmd, math.sqrt(self.a_lat / max(abs(kappa), 1e-3)))
        if abs(alpha) > 1.0:                                      # 경로에서 크게 벗어났으면 천천히
            v_cmd = min(v_cmd, 0.25)

        # 부호 있는 횡방향 오차 (경로 진행방향 기준 왼쪽이 +)
        tgx = self.x[(i + 2) % self.n] - self.x[(i - 2) % self.n]
        tgy = self.y[(i + 2) % self.n] - self.y[(i - 2) % self.n]
        nrm = math.hypot(tgx, tgy) + 1e-9
        cte = (-tgy * (x - self.x[i]) + tgx * (y - self.y[i])) / nrm

        done = self.progress >= self.laps * self.n - int(0.3 / self.ds)
        return dict(v=0.0 if done else v_cmd, kappa=kappa, steer=math.atan(self.L * kappa),
                    yaw_rate=(0.0 if done else v_cmd) * kappa, cte=cte, idx=i, target=(tx, ty),
                    alpha=alpha, ld=ld, done=done, lap_frac=self.progress / self.n)
