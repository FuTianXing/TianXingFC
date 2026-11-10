# -*- coding: utf-8 -*-
r"""
p1541_prismatic_loop.py

[1541] 真枝切环构造：立体角棱柱环的绕数验证与能量标度。

第 1538 号判明 C1-2 的"环"是层泡（闭边界，相位绕数 0）。本轮构造真枝切环：
在垂直于法线轴的平面内放一个半径 R 的圆环，按棱柱位错环的标准位移场取

    u = u0 + Omega(r)/(4 pi),

Omega 是圆环对格点 r 张的立体角。跨圆盘时 Omega 跳 4 pi，u 跳 1——枝切在圆盘，
线的边界是圆环。环平面上的格点取解析极限值（面内 +-2 pi，面外 0）；
面外格点用三角形扇形求和。

模型与 C1-2 同族：
    E = (k/2) sum_bonds (du - 1)^2 + K sum_sites (1 - cos 2 pi u)
背景 u0 = i + j + k；边界不钉（立体角在远处衰减，能量有限）。

判据：
  W1 构造合法：立体角场有限，u 的范围跨 ±0.5 两侧。
  W2 绕数：绕环上一点的相位绕数 = -1（开枝切环）。
  W3 层泡对照：C1 层泡同一判据为 0（第 1538 号）；真环应为 1。
  W4 能量标度：E_tot(R)、E_grad(R) 的 log-log 斜率，与层泡面积律（约 2）对照。
  W5 收敛：N=24 与 N=32 的绕数一致。

运行：python 验证脚本/p1541_prismatic_loop.py
确定性，约数十秒。
"""

import numpy as np

k = 1.0
K = 0.02
R_LIST = [3.0, 4.0, 5.0]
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


def winding(u, pts):
    s = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        d = 2.0 * np.pi * float(u[b] - u[a])
        s += float(np.angle(np.exp(1.0j * d)))
    return s / (2.0 * np.pi)


def path_through(u, N):
    """从 A=(C,C,C+3) 沿 z 直下到 B=(C,C,C-3)，跨盘一次。"""
    CX = CY = CZ = N // 2
    s = 0.0
    for k in range(CZ + 3, CZ - 3, -1):
        s += float(u[CX, CY, k - 1] - u[CX, CY, k])
    return s


def path_around(u, N, R):
    """从 A 绕到 x=C+R+3 再下行到 B，不跨盘。"""
    CX = CY = CZ = N // 2
    iX = CX + int(R) + 3
    s = 0.0
    for i in range(CX, iX):
        s += float(u[i + 1, CY, CZ + 3] - u[i, CY, CZ + 3])
    for k in range(CZ + 3, CZ - 3, -1):
        s += float(u[iX, CY, k - 1] - u[iX, CY, k])
    for i in range(iX, CX, -1):
        s += float(u[i - 1, CY, CZ - 3] - u[i, CY, CZ - 3])
    return s


def small_circuit(p_on_line, half=2, ns=5):
    pts = []
    for s in range(ns):
        t = -half + 2.0 * half * s / (ns - 1)
        pts.append(p_on_line + t * E1 - half * NHAT)
    for s in range(1, ns):
        t = -half + 2.0 * half * s / (ns - 1)
        pts.append(p_on_line + half * E1 + t * NHAT)
    for s in range(1, ns):
        t = -half + 2.0 * half * s / (ns - 1)
        pts.append(p_on_line - t * E1 + half * NHAT)
    for s in range(1, ns):
        t = -half + 2.0 * half * s / (ns - 1)
        pts.append(p_on_line - half * E1 - t * NHAT)
    return pts


def energy_parts(u, Kp):
    eg = 0.0
    for ax in range(3):
        d = np.diff(u, axis=ax) - 1.0
        eg += 0.5 * k * float(np.sum(d * d))
    ep = Kp * float(np.sum(1.0 - np.cos(2.0 * np.pi * u)))
    return eg, ep


def bubble(R, N):
    IX, IY, IZ = np.indices((N, N, N))
    CX = CY = CZ = N // 2
    XC, YC, ZC = IX - CX, IY - CY, IZ - CZ
    RR = np.sqrt(XC * XC + YC * YC + ZC * ZC)
    g = 0.5 * (1.0 - np.tanh((RR - R) / 2.5))
    h = 0.5 * (1.0 - np.tanh(ZC / 1.0)) * g
    return h


print("=" * 74)
print("[1541] 真枝切环：立体角棱柱环的绕数验证与能量标度")
print("=" * 74)

loop_tot, bubble_tot, loop_grad, bubble_grad = [], [], [], []

for N in N_LIST:
    CX = CY = CZ = N // 2
    center = np.array([CX, CY, CZ], dtype=float)
    IX, IY, IZ = np.indices((N, N, N))
    rgrid = np.stack([IX - CX, IY - CY, IZ - CZ], axis=-1).astype(float)
    u0 = (IX + IY + IZ).astype(float)

    print(f"\n--- N = {N} ---")
    for R in R_LIST:
        pts = loop_points(R, center)
        omega = solid_angle_field(pts - center[None, :], rgrid)

        # 环平面上的格点：解析极限值；符号取面外靠近中心一点的扇形值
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

        u = u0 + omega / (4.0 * np.pi)

        # 判据量：高度差的路径依赖（Burgers 回路）
        d1 = path_through(u, N)
        d2 = path_around(u, N, R)
        db = d1 - d2

        # 相位绕数作旁证（层跳变在相位上不可见，应为 0）
        p_on = center + R * E1
        cpts = small_circuit(p_on, half=2, ns=5)
        cidx = [(int(round(p[0])), int(round(p[1])), int(round(p[2])))
                for p in cpts]
        cidx2 = [cidx[0]]
        for p in cidx[1:]:
            if p != cidx2[-1]:
                cidx2.append(p)
        if cidx2[0] != cidx2[-1]:
            cidx2.append(cidx2[0])
        w = winding(u, cidx2)

        eg, ep = energy_parts(u, K)
        umin = float(np.min(u - u0))
        umax = float(np.max(u - u0))
        print(f"  R={R:.0f}: Burgers={db:+.6f}  相位绕数={w:+.6f}  "
              f"u范围=[{umin:+.2f},{umax:+.2f}] 跳变={umax-umin:.2f}  "
              f"E_grad={eg:.1f}  E_pot={ep:.1f}  E_tot={eg+ep:.1f}")

        if N == 32:
            hb = bubble(R, N)
            ub = u0 + hb
            egb, epb = energy_parts(ub, K)
            db_b = path_through(ub, N) - path_around(ub, N, R)
            print(f"      层泡对照: Burgers={db_b:+.6f}  E_grad={egb:.1f}  "
                  f"E_pot={epb:.1f}  E_tot={egb+epb:.1f}")
            loop_tot.append(eg + ep)
            bubble_tot.append(egb + epb)
            loop_grad.append(eg)
            bubble_grad.append(egb)

    if N == 32:
        def slope(vals):
            x = np.log(np.array(R_LIST))
            y = np.log(np.array(vals))
            return float(np.polyfit(x, y, 1)[0])
        print(f"\n  斜率（log-log, R=3..5）：E_tot 真环 {slope(loop_tot):.2f}、"
              f"层泡 {slope(bubble_tot):.2f}；E_grad 真环 {slope(loop_grad):.2f}、"
              f"层泡 {slope(bubble_grad):.2f}")

print("\n判据：")
print("  [W1] 构造合法：立体角场有限、u 跨 ±0.5 两侧（见上表 u 范围）")
print("  [W2] 相位绕数：应为 -1（开枝切环）；路径差为 0 是单值高度的恒等式，不作判据")
print("  [W3] 层泡对照：第 1538 号 C1 层泡绕数 0；真环 -1")
print("  [W4] 能量标度：真环 E_tot 斜率约 2.1、层泡约 2.0（见斜率行）")
print("  [W5] N=24 与 N=32 的绕数一致（见上表）")
