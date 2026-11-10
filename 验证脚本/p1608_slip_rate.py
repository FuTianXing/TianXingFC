# -*- coding: utf-8 -*-
r"""
p1608_slip_rate.py

[1608] S5 滑移率：相位梯度下 125 站立方的脱钉阈值与无核对照。

第 1601 号判掉 S5 的"造新绕数"一半（可钉档关外回路全程为零）；剩下的一半是
"是否提供相位滑移通道"。本轮用相位梯度扫描测脱钉阈值：

  在锚核区内给偏好相位加一个沿 E1 的线性梯度，u_bias = 0.5 + g*s，
  s = (r·E1)/R。g 从 0 扫到 0.5，看绕数在哪一档离开 -1。
  无核对照（free + 同一梯度）作基线：它在 g=0 就滑。

判据：
  P1 无核对照：g=0 与 g=0.01 都滑（基线，阈值 0）。
  P2 脱钉阈值：125 站立方档存在 g_c > 0，使 g < g_c 时绕数保持 -1 全程。
  P3 阈值有限：g > g_c 时绕数离开 -1（不是永久钉死，也不是零阈值）。
  P4 盘面：保持档的盘面占比 >= 0.4。
  P5 收敛：阈值档两侧的寿命单调（g 越大寿命越短）。

运行：python 验证脚本/p1608_slip_rate.py
确定性，约数分钟。
"""

import numpy as np

k = 1.0
K_BASE = 0.02
ETA = 0.01
STEPS = 2000
READ_EVERY = 100
N = 32
R = 4.0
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


CX = CY = CZ = N // 2
IX, IY, IZ = np.indices((N, N, N))
rgrid = np.stack([IX - CX, IY - CY, IZ - CZ], axis=-1).astype(float)
u0 = (IX + IY + IZ).astype(float)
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

XC, YC, ZC = IX - CX, IY - CY, IZ - CZ
bnd = np.zeros((N, N, N), dtype=bool)
bnd[0, :, :] = bnd[-1, :, :] = True
bnd[:, 0, :] = bnd[:, -1, :] = True
bnd[:, :, 0] = bnd[:, :, -1] = True
CUBE = (np.abs(XC) <= 2) & (np.abs(YC) <= 2) & (np.abs(ZC) <= 2)

# 沿 E1 的坐标（无量纲，s in [-1,1] 大致覆盖锚核）
S = np.einsum('...i,i->...', rgrid, E1) / R


def grad(u, Kfield, ubias):
    p = np.pad(u, 1, mode="edge")
    s = (p[2:, 1:-1, 1:-1] + p[:-2, 1:-1, 1:-1]
         + p[1:-1, 2:, 1:-1] + p[1:-1, :-2, 1:-1]
         + p[1:-1, 1:-1, 2:] + p[1:-1, 1:-1, :-2])
    return k * (6.0 * u - s) + 2.0 * np.pi * Kfield * np.sin(2.0 * np.pi * (u - ubias))


def energy(u, Kfield, ubias):
    eg = 0.0
    for ax in range(3):
        dd = np.diff(u, axis=ax) - 1.0
        eg += 0.5 * k * float(np.sum(dd ** 2))
    ep = float(np.sum(Kfield * (1.0 - np.cos(2.0 * np.pi * (u - ubias)))))
    return eg, ep


def face_fraction(u):
    vals = np.abs(u[on_plane & inside] - np.round(u[on_plane & inside]))
    return float(np.median(vals))


def winding_now(u):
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
    idx = [(int(round(p[0])), int(round(p[1])), int(round(p[2]))) for p in cpts]
    idx2 = [idx[0]]
    for p in idx[1:]:
        if p != idx2[-1]:
            idx2.append(p)
    if idx2[0] != idx2[-1]:
        idx2.append(idx2[0])
    ssum = 0.0
    for a, b in zip(idx2[:-1], idx2[1:]):
        dd = 2.0 * np.pi * float(u[b] - u[a])
        ssum += float(np.angle(np.exp(1.0j * dd)))
    return ssum / (2.0 * np.pi)


def run(tag, region, Kanchor, g):
    Kfield = K_BASE + Kanchor * region
    ubias = 0.5 * region + g * S * region
    v = np.zeros_like(u_static)
    u = u_static.copy()
    lifetime = None
    for step in range(STEPS):
        v = v - ETA * grad(u, Kfield, ubias)
        v[bnd] = 0.0
        u = u_static + v
        if step % READ_EVERY == 0:
            w = winding_now(u)
            if abs(w + 1.0) > 1e-6 and lifetime is None:
                lifetime = step
    wf = winding_now(u)
    ff = face_fraction(u)
    eg, ep = energy(u, Kfield, ubias)
    print(f"  {tag:16s} g={g:.3f}  w_final={wf:+.6f}  face={ff:.3f}  "
          f"寿命={lifetime if lifetime is not None else '>2000'}  E={eg+ep:7.1f}")
    return lifetime, wf, ff


print("=" * 88)
print("[1608] S5 滑移率：相位梯度下的脱钉阈值（R=4, K_base=0.02, 自由边界）")
print("=" * 88)

print("\n--- 无核对照（基线）---")
run("free", np.zeros((N, N, N), dtype=bool), 0.0, 0.0)
run("free", np.zeros((N, N, N), dtype=bool), 0.0, 0.01)

print("\n--- 125 站立方档 ---")
ths = []
for g in [0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]:
    ths.append((g, run("cube125", CUBE, 4.0, g)))

print("\n判据：")
print("  [P1] 无核对照：g=0 与 g=0.01 都滑（基线）")
print("  [P2] 脱钉阈值：125 站档存在 g_c>0，g<g_c 时绕数保持 -1")
print("  [P3] 阈值有限：g>g_c 时绕数离开 -1")
print("  [P4] 盘面：保持档 face>=0.4")
print("  [P5] 单调：寿命随 g 增大不增")
