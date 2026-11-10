# -*- coding: utf-8 -*-
r"""
p1601_s5_offwinding.py

[1601] 半层偏好锁定的 S5 风险：钉扎是否造出新绕数——关外回路与盘面占比。

背景：第 1583 号给出可钉的两档（81 站球形 r=2.5、125 站立方 half=2）；
第 1594 号判 19 站平面盘不钉、环线管偏置会翻出 +1（造新绕数）。
规格 S5 要求：驻留机制不得以提供相位滑移通道为代价。第 1594 号的 +1 就是 S5 型失败。

本轮对可钉档做 S5 检查：钉扎是否在别处造出新绕数。
判据量三个：
  w_in  绕位错线的回路（应 -1，钉住）；
  w_off 两条不绕线的关外回路（应 0，无新绕数）；
  face  盘面半整层占比（应 >= 0.4，枝切面在）。

装置：真环 R=4、K_base=0.02、自由边界、半层偏好 u_bias=0.5、K_anchor=4、2000 步。

判据：
  S5-1 对照：free 的 w_in 滑到 0。
  S5-2 81 站球形档：w_in=-1、w_off=0、face>=0.4。
  S5-3 125 站立方档：同上。
  S5-4 整片档：同上。
  S5-5 关外回路全程为 0（无瞬态新绕数）。

运行：python 验证脚本/p1601_s5_offwinding.py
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
rho3 = np.sqrt(rho ** 2 + d ** 2)
bnd = np.zeros((N, N, N), dtype=bool)
bnd[0, :, :] = bnd[-1, :, :] = True
bnd[:, 0, :] = bnd[:, -1, :] = True
bnd[:, :, 0] = bnd[:, :, -1] = True

REGIONS = {
    "free": np.zeros((N, N, N), dtype=bool),
    "sphere81": rho3 < 2.5,
    "cube125": (np.abs(XC) <= 2) & (np.abs(YC) <= 2) & (np.abs(ZC) <= 2),
    "whole_face": (np.abs(d) < 1.0) & (rho < R + 1.0),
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
        eg += 0.5 * k * float(np.sum(dd ** 2))
    ep = float(np.sum(Kfield * (1.0 - np.cos(2.0 * np.pi * (u - ubias)))))
    return eg, ep


def face_fraction(u):
    vals = np.abs(u[on_plane & inside] - np.round(u[on_plane & inside]))
    return float(np.median(vals))


def winding_square(u, c0, half=2, ns=5):
    """x-z 平面小方回路，中心 c0，返回相位绕数。"""
    c0 = np.array(c0, dtype=float)
    pts = []
    for s in range(ns):
        t = -half + 2.0 * half * s / (ns - 1)
        pts.append(c0 + t * E1 - half * NHAT)
    for s in range(1, ns):
        t = -half + 2.0 * half * s / (ns - 1)
        pts.append(c0 + half * E1 + t * NHAT)
    for s in range(1, ns):
        t = -half + 2.0 * half * s / (ns - 1)
        pts.append(c0 - t * E1 + half * NHAT)
    for s in range(1, ns):
        t = -half + 2.0 * half * s / (ns - 1)
        pts.append(c0 - half * E1 - t * NHAT)
    idx = [(int(round(p[0])), int(round(p[1])), int(round(p[2]))) for p in pts]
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


# 关外回路：远离环线、不绕线
OFF1 = (CX + 8, CY, CZ)
OFF2 = (CX, CY + 8, CZ)
ON = center + R * E1


def run(tag, region, Kanchor, ubias_amp):
    Kfield = K_BASE + Kanchor * region
    ubias = ubias_amp * region
    v = np.zeros_like(u_static)
    u = u_static.copy()
    woff_max = 0.0
    lifetime = None
    for step in range(STEPS):
        v = v - ETA * grad(u, Kfield, ubias)
        v[bnd] = 0.0
        u = u_static + v
        if step % READ_EVERY == 0:
            w = winding_square(u, ON)
            wo1 = winding_square(u, OFF1)
            wo2 = winding_square(u, OFF2)
            woff_max = max(woff_max, abs(wo1), abs(wo2))
            if abs(w + 1.0) > 1e-6 and lifetime is None:
                lifetime = step
    wf = winding_square(u, ON)
    wo1 = winding_square(u, OFF1)
    wo2 = winding_square(u, OFF2)
    ff = face_fraction(u)
    eg, ep = energy(u, Kfield, ubias)
    print(f"  {tag:14s} n={int(region.sum()):3d}  w_in={wf:+.6f}  "
          f"w_off=({wo1:+.3f},{wo2:+.3f})  |w_off|max={woff_max:.3f}  "
          f"face={ff:.3f}  寿命={lifetime if lifetime is not None else '>2000'}  E={eg+ep:7.1f}")


print("=" * 96)
print("[1601] S5 风险：钉扎是否造出新绕数（R=4, K_base=0.02, 自由边界, 半层偏好）")
print("=" * 96)

run("free（对照）", REGIONS["free"], 0.0, 0.0)
run("sphere81", REGIONS["sphere81"], 4.0, 0.5)
run("cube125", REGIONS["cube125"], 4.0, 0.5)
run("whole_face", REGIONS["whole_face"], 1.0, 0.5)

print("\n判据：")
print("  [S5-1] free：w_in 滑到 0")
print("  [S5-2] sphere81：w_in=-1、w_off=0、face>=0.4")
print("  [S5-3] cube125：同上")
print("  [S5-4] whole_face：同上")
print("  [S5-5] 关外回路全程为 0（|w_off|max=0）")
