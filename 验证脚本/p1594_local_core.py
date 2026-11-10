# -*- coding: utf-8 -*-
r"""
p1594_local_core.py

[1594] 局部半层核能否钉住整片枝切面：盘心 15 站与整面覆盖对照。

第 1562 号判：整片枝切面上的半层偏好锁定（pi 移相）把绕数钉住 2000 步；
整数偏好锚核（任意位置）钉不住且反毁枝切。
第 1573 号判：反相核是半层偏移体（BH7 的 15 站核），与枝切面同一结构；
但 S2 的局域性要求与 1562 的"整面覆盖"冲突，未测。

本轮测这个冲突：把半层偏好区从整片枝切面缩到盘心 15 站尺度，看绕数还钉不钉得住。

装置：真环（立体角位移场，R=4，K_base=0.02，N=32，自由边界，绕数回路不钉），
      锚核 = 区域内的 K 增强 + 区域内的相位偏置 u_bias；
      半层偏好 u_bias=0.5，整数偏好 u_bias=0；梯度流 2000 步，每 100 步读绕数。

判据：
  L1 对照：free 绕数滑到 0。
  L2 对照：整片枝切面半层偏好（K=1）钉住 2000 步。
  L3 主判：盘心 15 站半层偏好（K=1, 4）能否钉住。
  L4 旁判：环线管半层偏好（K=1, 4）能否钉住。
  L5 对照：盘心整数偏好（K=4）滑掉。
  L6 能量：各档末态能量有限。

运行：python 验证脚本/p1594_local_core.py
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
    "cut_surface": (np.abs(d) < 1.0) & (rho < R + 1.0),
    "center15": (rho < 1.7) & (np.abs(d) < 1.0),
    "center_thin": (rho < 1.5) & (np.abs(d) < 0.6),
    "line_tube": dist_line < 2.0,
}
# BH7 反相核的精确 15 站形状：3x3x3 方块去掉 12 条棱的中点
XC, YC, ZC = IX - CX, IY - CY, IZ - CZ
_cube = (np.abs(XC) <= 1) & (np.abs(YC) <= 1) & (np.abs(ZC) <= 1)
_edge_mid = (np.abs(XC) + np.abs(YC) + np.abs(ZC)) == 2
REGIONS["bh7_15"] = _cube & ~_edge_mid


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


def face_fraction(u):
    """盘面半整层占比：盘内平面格点 |frac(u)| 的中位数（第 1583 号主判据）。"""
    vals = np.abs(u[on_plane & inside] - np.round(u[on_plane & inside]))
    return float(np.median(vals))


def run(tag, region, Kanchor, ubias_amp):
    Kfield = K_BASE + Kanchor * region
    ubias = ubias_amp * region
    v = np.zeros_like(u_static)
    u = u_static.copy()
    f0 = face_fraction(u)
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
    print(f"  {tag:24s} K={Kanchor:5.2f} bias={ubias_amp:.1f}  "
          f"w_final={wf:+.6f}  盘面={f0:.3f}->{ff:.3f}  "
          f"寿命={lifetime if lifetime is not None else '>2000'}  "
          f"E={eg+ep:8.1f}  n_anchor={int(region.sum())}")


print("=" * 84)
print("[1594] 局部半层核能否钉住整片枝切面（R=4, K_base=0.02, 自由边界）")
print("=" * 84)

run("free（对照）", REGIONS["free"], 0.0, 0.0)
run("cut_surface 半层", REGIONS["cut_surface"], 1.0, 0.5)
run("center15 半层", REGIONS["center15"], 1.0, 0.5)
run("center15 半层", REGIONS["center15"], 4.0, 0.5)
run("center_thin 半层", REGIONS["center_thin"], 4.0, 0.5)
run("line_tube 半层", REGIONS["line_tube"], 1.0, 0.5)
run("line_tube 半层", REGIONS["line_tube"], 4.0, 0.5)
run("center15 整数", REGIONS["center15"], 4.0, 0.0)
run("bh7_15 半层", REGIONS["bh7_15"], 1.0, 0.5)
run("bh7_15 半层", REGIONS["bh7_15"], 4.0, 0.5)

print("\n判据：")
print("  [L1] free 应滑（w_final=0）")
print("  [L2] cut_surface 半层 K=1 应钉住（-1）")
print("  [L3] center15 半层能否钉住——本轮主判")
print("  [L4] line_tube 半层能否钉住——旁判")
print("  [L5] center15 整数 K=4 应滑（对照）")
print("  [L6] 能量有限（各档 E）")
