# -*- coding: utf-8 -*-
r"""
p1562_anchor_pin.py

[1562] 锚核能否钉住枝切面：局部锁定、位置对照与绕数寿命。

第 1548 号把真环的稳定化问题精确成"钉住枝切面"：硬钉枝切面则绕数保持，
硬钉环线壳层则滑。本轮把"硬钉"换成体系内的物理对象——锚核的 kappa_phi 锁定
（局部提高 K，势项 K(1-cos 2 pi u)），看它能否在自由边界下保住绕数。

关键点先行：枝切面上 u 是半整层（第 1548 号 F1：|frac(u)|=0.5），而 kappa_phi
锁定的势能在半整层处取最大值 2K。故锚核锁定与枝切面在能量上是对立的：
锁定越强，枝切面越贵。本轮的数值检验就是看这个对立有多硬。

装置：
  真环：立体角位移场 u = u0 + Omega/4 pi，R=4，K_base=0.02，N=32。
  锚核：K(r) = K_base + K_anchor，区域四种——
    free：无锚核（对照，应滑）；
    line_tube：到环线距离 < 2.0（粒子核）；
    cut_surface：|d|<1.0 且 rho<R+1（枝切面，1548 硬钉的软版本）；
    center_disk：rho<2.0 且 |d|<1.0（盘心）。
  边界只钉盒边界；绕数回路不钉。梯度流 2000 步，每 100 步读绕数。

判据：
  Z1 对照：free 的绕数在 400 步内滑到 0。
  Z2 枝切面软钉：cut_surface 在某个 K_anchor 下绕数保持 -1。
  Z3 局部锚核：line_tube 与 center_disk 能否保住绕数。
  Z4 能量：锚核区的势能代价是否有限。
  Z5 寿命：记录各档绕数离开 -1 的步数。

运行：python 验证脚本/p1562_anchor_pin.py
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

dist_line = np.sqrt((rho - R) ** 2 + d ** 2)
bnd = np.zeros((N, N, N), dtype=bool)
bnd[0, :, :] = bnd[-1, :, :] = True
bnd[:, 0, :] = bnd[:, -1, :] = True
bnd[:, :, 0] = bnd[:, :, -1] = True

REGIONS = {
    "free": np.zeros((N, N, N), dtype=bool),
    "line_tube": dist_line < 2.0,
    "cut_surface": (np.abs(d) < 1.0) & (rho < R + 1.0),
    "center_disk": (rho < 2.0) & (np.abs(d) < 1.0),
}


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
        eg += 0.5 * k * float(np.sum(dd * dd))
    ep = float(np.sum(Kfield * (1.0 - np.cos(2.0 * np.pi * (u - ubias)))))
    return eg, ep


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


def run(tag, region, Kanchor, ubias_amp=0.0):
    Kfield = K_BASE + Kanchor * region
    ubias = ubias_amp * region
    v = np.zeros_like(u_static)
    u = u_static.copy()
    e0g, e0p = energy(u, Kfield, ubias)
    lifetime = None
    trace = []
    for step in range(STEPS):
        v = v - ETA * grad(u, Kfield, ubias)
        v[bnd] = 0.0
        u = u_static + v
        if step % READ_EVERY == 0:
            w = winding_now(u)
            if abs(w + 1.0) > 1e-6 and lifetime is None:
                lifetime = step
            if step % 500 == 0:
                trace.append((step, w, round(energy(u, Kfield, ubias)[0] + energy(u, Kfield, ubias)[1], 1)))
    wf = winding_now(u)
    eg, ep = energy(u, Kfield, ubias)
    print(f"  {tag:26s} K_anchor={Kanchor:5.2f}  w_final={wf:+.6f}  "
          f"寿命={lifetime if lifetime is not None else '>2000'}步  "
          f"E={eg+ep:8.1f}  采样={trace}")


print("=" * 80)
print("[1562] 锚核能否钉住枝切面（R=4, K_base=0.02, 自由边界，回路不钉）")
print("=" * 80)

run("free（对照）", REGIONS["free"], 0.0)
for Kanchor in [0.25, 1.0, 4.0]:
    run("line_tube", REGIONS["line_tube"], Kanchor)
for Kanchor in [0.25, 1.0, 4.0]:
    run("cut_surface", REGIONS["cut_surface"], Kanchor)
for Kanchor in [1.0, 4.0]:
    run("center_disk", REGIONS["center_disk"], Kanchor)
for Kanchor in [1.0, 4.0]:
    run("cut_surface_biased", REGIONS["cut_surface"], Kanchor, ubias_amp=0.5)

print("\n判据：")
print("  [Z1] 对照：free 应滑（w_final=0、寿命 200-400 步）")
print("  [Z2] 枝切面软钉：cut_surface 是否在某档保持 -1")
print("  [Z3] 局部锚核：line_tube / center_disk 是否保住 -1")
print("  [Z4] 能量：各档 E 是否有限")
print("  [Z5] 寿命：见各行的寿命列")
