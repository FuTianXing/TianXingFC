# -*- coding: utf-8 -*-
r"""
p1552_calibration.py

[1552] 棱柱环标定：细半径扫描、盒依赖与层泡同法弛豫对照。

承接第 1545 号：真枝切棱柱环在核心与回路钉扎下弛豫，能量降 39% 至 71%、
绕数保持 -1，首末斜率 2.15 -> 1.04，但逐段斜率 0.80/0.43/2.53 不成干净幂律，
且层泡用的是未弛豫构造。本轮做三件：

  1. 细半径扫描：K=0.02，N=32，R=3.0 至 7.0 步长 0.5，看逐段斜率与 R=6 跳升。
  2. 盒依赖：N=40 重跑 R=4,5,6，看跳升是否随盒移动。
  3. 层泡同法弛豫：K=0.02 与 0.25，R=3,4,5，同一梯度流、同一边界条件，无核心钉扎；
     看层泡的命运（K=0.02 应塌缩、K=0.25 应格点钉扎驻留）与弛豫后能量。

判据：
  Y1 细扫描斜率：R=3 至 7 的首末斜率，与逐段斜率一并报。
  Y2 盒依赖：N=32 与 N=40 的 R=4,5,6 能量差 < 10%。
  Y3 层泡命运：K=0.02 塌缩、K=0.25 驻留（与 C1-2 同侧）。
  Y4 同法对照：K=0.25 下真环与层泡的弛豫能量，交叉点是否移动。
  Y5 绕数：细扫描各 R 的绕数均为 -1。

运行：python 验证脚本/p1552_calibration.py
确定性，约数分钟。
"""

import numpy as np

k = 1.0
ETA = 0.01
STEPS = 3000
N_SEG = 96
K_WIDE, K_NARROW = 0.02, 0.25
R_FINE = [3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0]
R_BOX = [4.0, 5.0, 6.0]
R_COARSE = [3.0, 4.0, 5.0]
N_MAIN = 32
N_BOX = 40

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


def grid(N):
    CX = CY = CZ = N // 2
    IX, IY, IZ = np.indices((N, N, N))
    rgrid = np.stack([IX - CX, IY - CY, IZ - CZ], axis=-1).astype(float)
    u0 = (IX + IY + IZ).astype(float)
    bnd = np.zeros((N, N, N), dtype=bool)
    bnd[0, :, :] = bnd[-1, :, :] = True
    bnd[:, 0, :] = bnd[:, -1, :] = True
    bnd[:, :, 0] = bnd[:, :, -1] = True
    return CX, CY, CZ, rgrid, u0, bnd


def core_mask(R, N, rgrid):
    d = np.einsum('...i,i->...', rgrid, NHAT)
    rho = np.linalg.norm(rgrid - d[..., None] * NHAT[None, None, None, :], axis=-1)
    core = np.sqrt((rho - R) ** 2 + d ** 2) < 1.2
    CX = CY = CZ = N // 2
    p_on = np.array([CX, CY, CZ], dtype=float) + R * E1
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
    return core


def static_loop(R, N):
    CX, CY, CZ, rgrid, u0, bnd = grid(N)
    center = np.array([CX, CY, CZ], dtype=float)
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
    return u_static, bnd, core_mask(R, N, rgrid)


def bubble_height(R, N):
    CX, CY, CZ, rgrid, u0, bnd = grid(N)
    IX, IY, IZ = np.indices((N, N, N))
    XC, YC, ZC = IX - CX, IY - CY, IZ - CZ
    RR = np.sqrt(XC * XC + YC * YC + ZC * ZC)
    g = 0.5 * (1.0 - np.tanh((RR - R) / 2.5))
    h = 0.5 * (1.0 - np.tanh(ZC / 1.0)) * g
    return u0 + h, bnd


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


def relax(u_static, bnd, core, Kp, steps=STEPS):
    v = np.zeros_like(u_static)
    u = u_static.copy()
    e0 = sum(energy_parts(u, Kp))
    for step in range(steps):
        v = v - ETA * grad(u, Kp)
        v[bnd] = 0.0
        if core is not None:
            v[core] = 0.0
        u = u_static + v
    return e0, sum(energy_parts(u, Kp)), u


print("=" * 78)
print("[1552] 棱柱环标定：细扫描、盒依赖与层泡同法弛豫")
print("=" * 78)

print("\n--- 1. 细半径扫描（K=0.02, N=32）---")
fine = []
for R in R_FINE:
    u_static, bnd, core = static_loop(R, N_MAIN)
    e0, e1, u = relax(u_static, bnd, core, K_WIDE)
    w = winding_at(u, N_MAIN, R)
    fine.append((R, e1, w))
    print(f"  R={R:.1f}: E={e1:6.2f}  winding={w:+.6f}")
Rs = np.array([x[0] for x in fine])
Es = np.array([x[1] for x in fine])
s_all = float(np.polyfit(np.log(Rs), np.log(Es), 1)[0])
print(f"  首末斜率（R=3..7）：{s_all:.2f}")
print("  逐段斜率：" + "  ".join(
    f"{Rs[i]:.1f}->{Rs[i+1]:.1f}:{np.log(Es[i+1]/Es[i])/np.log(Rs[i+1]/Rs[i]):.2f}"
    for i in range(len(Rs) - 1)))

print("\n--- 2. 盒依赖（K=0.02, N=40 vs N=32）---")
for R in R_BOX:
    u_static, bnd, core = static_loop(R, N_BOX)
    e0, e1, u = relax(u_static, bnd, core, K_WIDE)
    e32 = [x[1] for x in fine if abs(x[0] - R) < 1e-9][0]
    print(f"  R={R:.1f}: N=32 E={e32:.2f}  N=40 E={e1:.2f}  差 {100*abs(e1-e32)/e32:.1f}%")

print("\n--- 3. 层泡同法弛豫（N=32）---")
for Kp, tag in [(K_WIDE, "K=0.02"), (K_NARROW, "K=0.25")]:
    for R in R_COARSE:
        u_static, bnd = bubble_height(R, N_MAIN)
        e0, e1, u = relax(u_static, bnd, None, Kp)
        CX = CY = CZ = N_MAIN // 2
        IX, IY, IZ = np.indices((N_MAIN, N_MAIN, N_MAIN))
        u0 = (IX + IY + IZ).astype(float)
        hh = u - u0
        peak = float(hh.max())
        ext = int(np.count_nonzero(hh > 0.5))
        print(f"  {tag} R={R:.1f}: E0={e0:.1f} -> E={e1:.1f}  peak={peak:.2f}  ext={ext}")

print("\n--- 4. K=0.25 真环（N=32）---")
for R in R_COARSE:
    u_static, bnd, core = static_loop(R, N_MAIN)
    e0, e1, u = relax(u_static, bnd, core, K_NARROW)
    w = winding_at(u, N_MAIN, R)
    print(f"  R={R:.1f}: E={e1:.1f}  winding={w:+.6f}")

print("\n判据：")
print("  [Y1] 细扫描斜率：见首末与逐段斜率")
print("  [Y2] 盒依赖：见 N=32 vs N=40 的差")
print("  [Y3] 层泡命运：K=0.02 塌缩、K=0.25 驻留（见 peak/ext）")
print("  [Y4] 同法对照：K=0.25 真环与层泡能量（见 3、4 节）")
print("  [Y5] 绕数：细扫描 winding 列")
