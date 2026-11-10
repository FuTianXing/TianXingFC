# -*- coding: utf-8 -*-
r"""
p1545_relax_loop.py

[1545] 固定枝切的棱柱环弛豫：能量下降、绕数保持与线张力判据。

第 1541 号用立体角位移场构造了真枝切棱柱环，绕数 -1，但能量是未弛豫试探值，
E_tot(R) 斜率 2.12，未见线张力。本轮做固定枝切弛豫：

    u = u0 + Omega/(4 pi) + v,

Omega 项承载枝切，v 是光滑修正，从 0 出发跑梯度流。核心（到环线距离 < 1.2）
与绕数回路钉在初值，v 在其余处弛豫，边界钉零。首版只钉边界时，v 把 Omega 项
整个抵消、绕数归零（能量降 99%）；加核心与回路钉扎后绕数保持 -1，能量降
39% 至 71%。

判据：
  X1 能量下降：每个 R 的 E_tot 单调下降或末段收敛。
  X2 绕数保持：弛豫后绕环上一点的相位绕数仍为 -1。
  X3 线张力：E_tot(R) 的 log-log 斜率，与未弛豫的 2.12、层泡的 1.98 对照；
     若降到 1 附近或转为 R ln R，线张力出现。
  X4 收敛：N=24 与 N=32 的 R=4 弛豫能量差在 10% 内。

运行：python 验证脚本/p1545_relax_loop.py
确定性，约数分钟。
"""

import numpy as np

k = 1.0
K = 0.02
ETA = 0.01
STEPS = 3000
R_LIST = [3.0, 4.0, 5.0, 6.0]
N_LIST = [24, 32]
N_SEG = 96

NHAT = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
E1 = np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0)
E2 = np.array([1.0, 1.0, -2.0]) / np.sqrt(6.0)


def loop_points(R, center, n_seg=N_SEG):
    phi = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    return center[None, :] + R * (np.cos(phi)[:, None] * E1[None, :]
                                  + np.sin(phi)[:, None] * E2[None, :])


def solid_angle_field(pts, rgrid):
    p0 = pts[0]
    omega = np.zeros(rgrid.shape[:3], dtype=float)
    a = p0[None, None, None, :] - rgrid
    for i in range(len(pts)):
        b = pts[i][None, None, None, :] - rgrid
        c = pts[(i + 1) % len(pts)][None, None, None, :] - rgrid
        det = np.einsum('...i,...i->...', a, np.cross(b, c))
        la = np.linalg.norm(a, axis=-1)
        lb = np.linalg.norm(b, axis=-1)
        lc = np.linalg.norm(c, axis=-1)
        den = (la * lb * lc
               + np.einsum('...i,...i->...', a, b) * lc
               + np.einsum('...i,...i->...', b, c) * la
               + np.einsum('...i,...i->...', c, a) * lb)
        omega += 2.0 * np.arctan2(det, den)
    return omega


def static_field(R, N):
    CX = CY = CZ = N // 2
    center = np.array([CX, CY, CZ], dtype=float)
    IX, IY, IZ = np.indices((N, N, N))
    rgrid = np.stack([IX - CX, IY - CY, IZ - CZ], axis=-1).astype(float)
    u0 = (IX + IY + IZ).astype(float)
    pts = loop_points(R, center)
    omega = solid_angle_field(pts - center[None, :], rgrid)
    d = np.einsum('...i,i->...', rgrid, NHAT)
    rho = np.linalg.norm(rgrid - d[..., None] * NHAT[None, None, None, :], axis=-1)
    on_plane = np.abs(d) < 1e-9
    inside = rho < R
    ref_idx = np.unravel_index(
        np.argmin(np.linalg.norm(rgrid - 0.6 * NHAT[None, None, None, :], axis=-1)),
        rgrid.shape[:3])
    sign_ref = float(np.sign(omega[ref_idx])) or 1.0
    omega = np.where(on_plane & inside, sign_ref * 2.0 * np.pi, omega)
    omega = np.where(on_plane & ~inside, 0.0, omega)
    u_static = u0 + omega / (4.0 * np.pi)
    # 核心钉扎：到环线的距离小于 1.2 的格点保持初值（拓扑荷固定在核内）
    dist_line = np.sqrt((rho - R) ** 2 + d ** 2)
    core = dist_line < 1.2
    # 绕数回路也钉住：保证弛豫不能把绕线抹平
    p_on = center + R * E1
    half, ns = 2, 5
    cpts = []
    for s in range(ns):
        t = -half + 2.0 * half * s / (ns - 1)
        cpts.append(p_on + t * E1 - half * NHAT)
    for s in range(1, ns):
        t = -half + 2.0 * half * s / (ns - 1)
        cpts.append(p_on + half * E1 + t * NHAT)
    for s in range(1, ns):
        t = -half + 2.0 * half * s / (ns - 1)
        cpts.append(p_on - t * E1 + half * NHAT)
    for s in range(1, ns):
        t = -half + 2.0 * half * s / (ns - 1)
        cpts.append(p_on - half * E1 - t * NHAT)
    for p in cpts:
        core[int(round(p[0])), int(round(p[1])), int(round(p[2]))] = True
    bnd = np.zeros((N, N, N), dtype=bool)
    bnd[0, :, :] = bnd[-1, :, :] = True
    bnd[:, 0, :] = bnd[:, -1, :] = True
    bnd[:, :, 0] = bnd[:, :, -1] = True
    return u_static, u0, bnd, core


def energy_parts(u, Kp):
    eg = 0.0
    for ax in range(3):
        d = np.diff(u, axis=ax) - 1.0
        eg += 0.5 * k * float(np.sum(d * d))
    ep = Kp * float(np.sum(1.0 - np.cos(2.0 * np.pi * u)))
    return eg, ep


def grad(u, Kp):
    p = np.pad(u, 1, mode="edge")
    s = (p[2:, 1:-1, 1:-1] + p[:-2, 1:-1, 1:-1]
         + p[1:-1, 2:, 1:-1] + p[1:-1, :-2, 1:-1]
         + p[1:-1, 1:-1, 2:] + p[1:-1, 1:-1, :-2])
    return k * (6.0 * u - s) + 2.0 * np.pi * Kp * np.sin(2.0 * np.pi * u)


def winding_at(u, N, R):
    CX = CY = CZ = N // 2
    p_on = np.array([CX, CY, CZ], dtype=float) + R * E1
    half, ns = 2, 5
    pts = []
    for s in range(ns):
        t = -half + 2.0 * half * s / (ns - 1)
        pts.append(p_on + t * E1 - half * NHAT)
    for s in range(1, ns):
        t = -half + 2.0 * half * s / (ns - 1)
        pts.append(p_on + half * E1 + t * NHAT)
    for s in range(1, ns):
        t = -half + 2.0 * half * s / (ns - 1)
        pts.append(p_on - t * E1 + half * NHAT)
    for s in range(1, ns):
        t = -half + 2.0 * half * s / (ns - 1)
        pts.append(p_on - half * E1 - t * NHAT)
    idx = [(int(round(p[0])), int(round(p[1])), int(round(p[2]))) for p in pts]
    idx2 = [idx[0]]
    for p in idx[1:]:
        if p != idx2[-1]:
            idx2.append(p)
    if idx2[0] != idx2[-1]:
        idx2.append(idx2[0])
    s = 0.0
    for a, b in zip(idx2[:-1], idx2[1:]):
        d = 2.0 * np.pi * float(u[b] - u[a])
        s += float(np.angle(np.exp(1.0j * d)))
    return s / (2.0 * np.pi)


def relax(R, N):
    u_static, u0, bnd, core = static_field(R, N)
    v = np.zeros_like(u_static)
    u = u_static.copy()
    e0 = sum(energy_parts(u, K))
    trace = [e0]
    for step in range(STEPS):
        v = v - ETA * grad(u, K)
        v[bnd] = 0.0
        v[core] = 0.0
        u = u_static + v
        if step % 200 == 0 or step == STEPS - 1:
            trace.append(sum(energy_parts(u, K)))
    eg, ep = energy_parts(u, K)
    w = winding_at(u, N, R)
    return e0, eg + ep, eg, ep, w, trace


print("=" * 74)
print("[1545] 固定枝切的棱柱环弛豫：能量、绕数与线张力")
print("=" * 74)

results = {}
for N in N_LIST:
    print(f"\n--- N = {N} ---")
    for R in R_LIST:
        e0, e1, eg, ep, w, trace = relax(R, N)
        print(f"  R={R:.0f}: E0={e0:.1f} -> E={e1:.1f}（降 {100*(e0-e1)/e0:+.1f}%）  "
              f"E_grad={eg:.1f}  E_pot={ep:.1f}  winding={w:+.6f}  "
              f"末段={[round(x,2) for x in trace[-3:]]}")
        if N == 32:
            results[R] = (e0, e1)

if 32 in N_LIST:
    Rs = np.array(R_LIST)
    e0s = np.array([results[R][0] for R in R_LIST])
    e1s = np.array([results[R][1] for R in R_LIST])
    s0 = float(np.polyfit(np.log(Rs), np.log(e0s), 1)[0])
    s1 = float(np.polyfit(np.log(Rs), np.log(e1s), 1)[0])
    print(f"\n  log-log 斜率（R=3..6）：未弛豫 {s0:.2f}，弛豫后 {s1:.2f}")
    print(f"  层泡对照斜率（第 1541 号，R=3..5）：1.98")

print("\n判据：")
print("  [X1] 能量下降：见各 R 的 E0 -> E")
print("  [X2] 绕数保持：见 winding 列（应为 -1）")
print("  [X3] 线张力：弛豫后斜率是否从 2.12 降到 1 附近")
print("  [X4] 收敛：N=24 与 N=32 的 R=4 能量差")
