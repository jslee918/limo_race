#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
저장한 맵(.yaml + .pgm) -> 트랙 '중심선' global path(csv) 생성기  (ROS 없이 순수 python)

사용:
  python3 make_global_path.py <map.yaml> <out.csv> [--clearance 0.2] [--spacing 0.05]

처리 순서
  1) pgm 읽기: 흰색(free)만 주행 가능. 회색(unknown)·검정(wall)은 제외
  2) distance transform: 각 free 픽셀에서 가장 가까운 벽/미지 영역까지 거리 계산
     -> clearance 보다 가까운 곳은 버림 (= 벽 부풀리기, 차 폭 + 여유)
  3) skeletonize: 남은 영역을 1픽셀 두께 중심선으로 얇게 만듦
  4) 곁가지(spur) 제거 후, 닫힌 루프를 따라가며 점을 순서대로 나열
  5) 주기(periodic) 스플라인으로 부드럽게 + 일정 간격 재샘플링
  6) 픽셀 -> 월드 좌표 (yaml 의 resolution, origin / 이미지 y축은 위아래가 뒤집혀 있음)
  7) 곡률 -> 속도 프로파일 계산, csv(x,y,curv,v) 와 확인용 png 저장
"""
import argparse
import math
import os
import sys

import numpy as np
import yaml
from PIL import Image
from scipy import ndimage as ndi
from scipy.interpolate import splprep, splev
try:                                              # skimage 가 없거나 깨져 있어도 돌아가게 numpy 대체 구현을 둔다
    from skimage.morphology import skeletonize
except Exception:
    skeletonize = None


def _zhang_suen(img):
    """Zhang-Suen 세선화 (numpy 만 사용). img: bool 2D -> bool 2D (1픽셀 두께)"""
    im = np.pad(img.astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            P = [im[:-2, 1:-1], im[:-2, 2:], im[1:-1, 2:], im[2:, 2:],
                 im[2:, 1:-1], im[2:, :-2], im[1:-1, :-2], im[:-2, :-2]]   # P2..P9
            c = im[1:-1, 1:-1]
            B = sum(P)
            A = sum(((P[i] == 0) & (P[(i + 1) % 8] == 1)).astype(np.uint8) for i in range(8))
            if step == 0:
                c1 = (P[0] * P[2] * P[4]) == 0
                c2 = (P[2] * P[4] * P[6]) == 0
            else:
                c1 = (P[0] * P[2] * P[6]) == 0
                c2 = (P[0] * P[4] * P[6]) == 0
            rm = (c == 1) & (B >= 2) & (B <= 6) & (A == 1) & c1 & c2
            if rm.any():
                im[1:-1, 1:-1][rm] = 0
                changed = True
        if not changed:
            break
    return im[1:-1, 1:-1].astype(bool)


if skeletonize is None:
    skeletonize = _zhang_suen

NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def load_map(yaml_path):
    """map_server 규칙대로 읽는다: negate, occupied_thresh/free_thresh 를 지키고 16비트·컬러 이미지도 받는다.
    반환 img 는 '254=빈칸, 205=모름, 0=벽' 으로 정리한 8비트 이미지."""
    with open(yaml_path) as f:
        meta = yaml.safe_load(f)
    img_path = str(meta['image'])
    if not os.path.isabs(img_path):
        img_path = os.path.join(os.path.dirname(os.path.abspath(yaml_path)), img_path)
    im = Image.open(img_path)
    a = np.array(im if im.mode in ('L', 'I', 'I;16', 'I;16B', 'F') else im.convert('L')).astype(np.float64)
    if a.max() > 255:
        a = a * 255.0 / a.max()
    p_occ = a / 255.0 if int(meta.get('negate', 0)) == 1 else (255.0 - a) / 255.0
    occ = p_occ > float(meta.get('occupied_thresh', 0.65))
    free = p_occ < float(meta.get('free_thresh', 0.25))
    img = np.full(a.shape, 205, np.uint8)
    img[free] = 254
    img[occ] = 0
    return img, float(meta['resolution']), [float(v) for v in meta['origin']]


def pick_track(safe, edt, res, near=None, H=None, origin=None):
    """여유 공간 덩어리 중 '트랙'을 고른다.
    - near(x,y) 를 주면 그 점에 가장 가까운 덩어리
    - 아니면: 가운데에 구멍(섬)이 있는 고리 모양 덩어리 중 통로가 가장 좁은 것(= 덕트 트랙).
      트랙 바깥 바닥까지 빈칸으로 그려진 지도에서 '바깥 넓은 바닥'을 고르는 실수를 막는다.
    """
    lab, n = ndi.label(safe, structure=np.ones((3, 3)))
    if n == 0:
        return None
    sizes = ndi.sum(safe, lab, index=np.arange(1, n + 1))
    if near is not None:
        c = int((near[0] - origin[0]) / res)
        r = int(H - 1 - (near[1] - origin[1]) / res)
        d = ndi.distance_transform_edt(lab == 0, return_indices=True)[1]
        r = min(max(r, 0), lab.shape[0] - 1); c = min(max(c, 0), lab.shape[1] - 1)
        k = lab[d[0][r, c], d[1][r, c]]
        return lab == k
    big = sizes.max()
    cands = []
    for k in range(1, n + 1):
        if sizes[k - 1] < 0.05 * big or sizes[k - 1] * res * res < 0.5:
            continue
        comp = lab == k
        filled = ndi.binary_fill_holes(comp)
        if filled.sum() > comp.sum() * 1.05:                  # 섬을 둘러싼 고리
            cands.append((float(np.median(edt[comp])), k))
    if cands:
        cands.sort()
        if len(cands) > 1:
            print('고리 모양 영역 %d개 중 통로가 가장 좁은 것을 트랙으로 선택 (통로 반폭 중앙값 %.2f m)' % (len(cands), cands[0][0]))
        return lab == cands[0][1]
    return lab == (np.argmax(sizes) + 1)


def fill_small_unknown_holes(img, free, max_px):
    """free 영역 안의 작은 회색 점(센서 노이즈, 점선 자국)은 free 로 메운다. 검정(장애물)은 건드리지 않음."""
    unknown = (img > 100) & (img < 240)
    lab, n = ndi.label(unknown)
    if n == 0:
        return free
    sizes = ndi.sum(unknown, lab, index=np.arange(1, n + 1))
    small = np.isin(lab, np.where(sizes <= max_px)[0] + 1)
    return free | small


def prune_spurs(sk):
    """끝점(이웃 1개 이하)을 더 이상 없을 때까지 계속 지운다 -> 곁가지가 사라지고 닫힌 루프만 남는다."""
    sk = sk.copy()
    k = np.ones((3, 3), np.uint8)
    k[1, 1] = 0
    while True:
        n = ndi.convolve(sk.astype(np.uint8), k, mode='constant')
        ends = sk & (n <= 1)
        if not ends.any():
            return sk
        sk[ends] = False


def trace_loop(sk):
    """1픽셀 두께 루프를 한 방향으로 따라가며 (row, col) 순서 리스트를 만든다.
    갈림길에서는 '직전 진행 방향과 가장 비슷한' 이웃을 고른다."""
    pts = np.argwhere(sk)
    pset = {(int(r), int(c)) for r, c in pts}
    start = (int(pts[0][0]), int(pts[0][1]))
    path = [start]
    visited = {start}
    cur = start
    while True:
        cands = [(cur[0] + dr, cur[1] + dc) for dr, dc in NB8
                 if (cur[0] + dr, cur[1] + dc) in pset and (cur[0] + dr, cur[1] + dc) not in visited]
        if not cands:
            break
        if len(path) >= 6:
            d = np.array(cur, float) - np.array(path[-6], float)
            d /= (np.linalg.norm(d) + 1e-9)
            best = max(cands, key=lambda c: float(np.dot(d, np.array(c, float) - np.array(cur, float))
                                                   / np.linalg.norm(np.array(c, float) - np.array(cur, float))))
        else:
            best = cands[0]
        path.append(best)
        visited.add(best)
        cur = best
    return path, len(pset)


def smooth_resample(xy, spacing, sigma, stride):
    """닫힌 곡선을 주기 스플라인으로 부드럽게 만들고 arc length 기준 일정 간격으로 재샘플링."""
    pts = xy[::stride]
    pts = np.vstack([pts, pts[:1]])                      # per=True 는 첫 점 = 마지막 점이어야 함
    tck, _ = splprep([pts[:, 0], pts[:, 1]], s=len(pts) * sigma ** 2, per=True)
    u = np.linspace(0.0, 1.0, 40001)
    x, y = splev(u, tck)
    dx, dy = splev(u, tck, der=1)
    ddx, ddy = splev(u, tck, der=2)
    kappa = (dx * ddy - dy * ddx) / np.power(dx * dx + dy * dy, 1.5)   # 부호 있는 곡률 (왼쪽 +)
    seg = np.hypot(np.diff(x), np.diff(y))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    n = int(round(total / spacing))
    s_new = np.linspace(0.0, total, n, endpoint=False)
    return (np.interp(s_new, s, x), np.interp(s_new, s, y), np.interp(s_new, s, kappa),
            total / n, total)


def circ_smooth(a, win):
    if win <= 1:
        return a
    pad = win // 2
    ap = np.pad(a, pad, mode='wrap')
    return np.convolve(ap, np.ones(win) / win, mode='valid')[:len(a)]


def speed_profile(kappa, ds, vmax, vmin, a_lat, a_acc, a_dec):
    """곡률이 크면 느리게(횡가속도 제한), 가속/감속 한계를 앞뒤로 전파해서 미리 감속하게 만든다."""
    v = np.minimum(vmax, np.sqrt(a_lat / np.maximum(np.abs(kappa), 1e-6)))
    v = np.maximum(v, vmin)
    n = len(v)
    for _ in range(2):                                   # 루프라서 두 바퀴 돌려야 수렴
        for i in range(2 * n):                           # 앞으로: 가속 한계
            j, k = i % n, (i + 1) % n
            v[k] = min(v[k], math.sqrt(v[j] ** 2 + 2 * a_acc * ds))
        for i in range(2 * n):                           # 뒤로: 감속 한계
            j = (n - 1 - i) % n
            k = (j - 1) % n
            v[k] = min(v[k], math.sqrt(v[j] ** 2 + 2 * a_dec * ds))
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('yaml')
    ap.add_argument('out_csv')
    ap.add_argument('--clearance', type=float, default=0.20, help='벽에서 최소 이격 거리 [m] (차 반폭 0.11 + 여유)')
    ap.add_argument('--spacing', type=float, default=0.05, help='경로 점 간격 [m]')
    ap.add_argument('--smooth', type=float, default=0.06, help='스플라인 평활 정도 [m] (클수록 매끈, 코너를 더 깎음)')
    ap.add_argument('--near', type=float, nargs=2, default=None, metavar=('X', 'Y'),
                    help='트랙이 여러 덩어리로 보일 때 이 점(map 좌표) 근처 덩어리를 트랙으로 사용')
    ap.add_argument('--free-pix', type=int, default=250, help='(load_map 이 254/205/0 으로 정리하므로 보통 그대로)')
    ap.add_argument('--fill-holes', type=int, default=40, help='이 픽셀 수 이하의 회색 점은 free 로 메움')
    ap.add_argument('--remove-obstacles', type=int, default=150,
                    help='이 픽셀 수 이하의 검은 덩어리(= 장애물)는 지우고 경로를 만든다. 장애물은 주행 중 라이다로 피한다. 0 이면 끔')
    ap.add_argument('--vmax', type=float, default=0.8)
    ap.add_argument('--vmin', type=float, default=0.3)
    ap.add_argument('--a-lat', type=float, default=0.8, help='허용 횡가속도 [m/s^2]')
    ap.add_argument('--a-acc', type=float, default=0.6)
    ap.add_argument('--a-dec', type=float, default=0.8)
    a = ap.parse_args()

    img, res, origin = load_map(a.yaml)
    H, W = img.shape
    free = img >= a.free_pix          # load_map 이 빈칸을 254 로 정리해 둠
    free = fill_small_unknown_holes(img, free, a.fill_holes)
    if a.remove_obstacles > 0:                              # 작은 검은 덩어리(장애물)는 free 로 바꿔서 중앙선이 끊기지 않게 함
        occ = img < 128
        lab_o, n_o = ndi.label(occ, structure=np.ones((3, 3)))
        if n_o > 0:
            sz = ndi.sum(occ, lab_o, index=np.arange(1, n_o + 1))
            small = np.isin(lab_o, np.where(sz <= a.remove_obstacles)[0] + 1)
            print('장애물로 보고 지운 덩어리: %d개 (각 %d px 이하)' % (int((sz <= a.remove_obstacles).sum()), a.remove_obstacles))
            free = free | small

    edt = ndi.distance_transform_edt(free) * res           # 각 픽셀에서 벽/미지까지 거리 [m]
    safe = edt >= a.clearance
    safe = pick_track(safe, edt, res, near=a.near, H=H, origin=origin)
    if safe is None:
        sys.exit('주행 가능 영역이 없어요. --clearance 를 줄여 보세요.')

    sk = prune_spurs(skeletonize(safe))
    if sk.sum() < 20:
        sys.exit('닫힌 루프 중심선을 못 찾았어요. 트랙이 막혀 있거나 clearance 가 너무 커요. --clearance 를 줄여 보세요.')
    order, n_sk = trace_loop(sk)
    rc = np.array(order, float)
    close_px = float(np.linalg.norm(rc[0] - rc[-1]))
    if close_px > 3.0 or len(order) < 0.85 * n_sk:
        print('[경고] 루프가 깔끔하게 닫히지 않았어요 (끝점 간격 %.1f px, 사용 %d/%d px). '
              '맵의 벽이 끊겼거나 clearance 가 너무 클 수 있어요. 확인용 png 를 꼭 보세요.'
              % (close_px, len(order), n_sk))

    # 픽셀(row,col) -> 월드(x,y). 이미지 row 0 이 맨 위(= y 최대)라서 뒤집어 준다.
    x_pix = origin[0] + (rc[:, 1] + 0.5) * res
    y_pix = origin[1] + (H - rc[:, 0] - 0.5) * res
    stride = max(1, int(round(0.15 / res)))
    x, y, kappa, ds, total = smooth_resample(np.stack([x_pix, y_pix], 1), a.spacing, a.smooth, stride)
    kappa = circ_smooth(kappa, max(1, int(round(0.6 / ds))))
    v = speed_profile(kappa, ds, a.vmax, a.vmin, a.a_lat, a.a_acc, a.a_dec)

    # 결과 점검: 경로 위 벽 이격 거리
    cc = (x - origin[0]) / res - 0.5
    rr = H - 1 - ((y - origin[1]) / res - 0.5)
    clr = ndi.map_coordinates(edt, [rr, cc], order=1)
    print('경로 점 %d개, 간격 %.3f m, 총 길이 %.2f m' % (len(x), ds, total))
    print('벽 이격 거리: 최소 %.2f m / 평균 %.2f m  (clearance 설정 %.2f m)' % (clr.min(), clr.mean(), a.clearance))
    print('최대 곡률 %.2f 1/m (최소 회전반경 %.2f m), 속도 %.2f ~ %.2f m/s'
          % (np.abs(kappa).max(), 1 / max(np.abs(kappa).max(), 1e-6), v.min(), v.max()))

    np.savetxt(a.out_csv, np.stack([x, y, kappa, v], 1), delimiter=',',
               header='x,y,curv,v', comments='', fmt='%.5f')
    print('저장:', a.out_csv)

    # 확인용 그림 (opencv 없이 PIL 로): 빨강 = 경로, 초록 = 경로 시작점, 파랑 = 그 다음(방향 표시)
    try:
        from PIL import ImageDraw
        sc = 3
        vis = Image.fromarray(img).convert('RGB').resize((W * sc, H * sc), Image.NEAREST)
        dr = ImageDraw.Draw(vis)
        pts = [((c + 0.5) * sc, (r + 0.5) * sc) for r, c in zip(rr, cc)]
        dr.line(pts + pts[:1], fill=(255, 0, 0), width=2)
        for k, col, rad in ((0, (0, 200, 0), 7), (len(pts) // 20, (0, 0, 255), 5)):
            x0, y0 = pts[k]
            dr.ellipse([x0 - rad, y0 - rad, x0 + rad, y0 + rad], fill=col)
        png = os.path.splitext(a.out_csv)[0] + '_preview.png'
        vis.save(png)
        print('확인용 이미지:', png)
    except Exception as e:
        print('(미리보기 png 생략: %s)' % e)


if __name__ == '__main__':
    main()
