# -*- coding: utf-8 -*-
r"""
p1584_barrier_scan.py

[1584] 钉扎势垒的位置扫描：S3 的对应形式与滑移收益对表。

背景：第 1583 号把半层偏好锁定的局部支撑下限测出（15 站否、81 站量级是、
须覆盖盘心）。规格书 S3 要求"有效负项达线张力同阶"，但那是对涡旋环族的
比值型门槛；对半层偏好锁定，S3 的对应形式是什么，本轮判。

先立理论期望。半层偏好锁定不是"负项"，是"锁定"：它把核区内的层相位拉向
半整层。核与枝切面重合时（核在盘心），两者相容、能量低；核移出盘面时，
偏置会把整层推离，能量升高。所以位置势 E(r) 应在 r=0 起单调上升，r=0 是
局部极小，势垒 = E(远端) - E(0)。若单调，则"核在盘心"是有势垒的亚稳位置；
若出现下降段，则核会自发移到该处、枝切面随之滑走。

S3 的对应形式因此取"势垒对滑移收益"：收益 = free 末态能量与核在盘心末态
能量之差（即枝切面存在本身的能量代价）。比值 < 1 表示势垒低于收益——一旦
路径打开就回不来；比值 ≥ 1 表示钉扎能把枝切面按在亚稳态。

判据：
  P1 复刻：r=0、81 站核，盘面占比保持 0.5 达 2000 步（复现第 1583 号）。
  P2 位置扫描：核心沿 E1 方向 r=0..6，各档 E、盘面占比、绕数。
  P3 势垒：E(r) 的极小与上升段，势垒 = max E - E(0)。
  P4 对表：势垒 / 滑移收益。
  P5 恒真检验：整数偏好核（ubias=0）同一扫描，应全部滑移。
  P6 收敛：N=24 与 N=32 的 r=0 与 r=4 两档。

运行：python 验证脚本/p1584_barrier_scan.py
确定性，约 6 至 8 分钟。
"""

import os
import numpy as np

k = 1.0
K_BASE = 0.02
K_ANCHOR = 4.0
ETA = 0.01
STEPS = int(os.environ.get("P1584_STEPS", "2000"))
READ_EVERY = 100
N = 32
R = 4.0
RAD = 2.5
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


def build(Nloc, Rloc):
    CX = CY = CZ = Nloc // 2
    center = np.array([CX, CY, CZ], dtype=float)
    IX, IY, IZ = np.indices((Nloc, Nloc, Nloc))
    rgrid = np.stack([IX - CX, IY - CY, IZ - CZ], axis=-1).astype(float)
    u0 = (IX + IY + IZ).astype(float)
    pts = loop_points(Rloc, center)
    omega = solid_angle_field(pts - center[None, :], rgrid)
    d = np.einsum('...i,i->...', rgrid, NHAT)
    rho = np.linalg.norm(rgrid - d[..., None] * NHAT[None, None, None, :], axis=-1)
    on_plane = np.abs(d) < 1e-9
    inside = rho < Rloc
    ref_idx = np.unravel_index(
        np.argmin(np.linalg.norm(rgrid - 0.6 * NHAT[None, None, None, :], axis=-1)),
        rgrid.shape[:3])
    sign_ref = float(np.sign(omega[ref_idx])) or 1.0
    omega = np.where(on_plane & inside, sign_ref * 2.0 * np.pi, omega)
    omega = np.where(on_plane & ~inside, 0.0, omega)
    u_static = u0 + omega / (4.0 * np.pi)
    bnd = np.zeros((Nloc, Nloc, Nloc), dtype=bool)
    bnd[0, :, :] = bnd[-1, :, :] = True
    bnd[:, 0, :] = bnd[:, -1, :] = True
    bnd[:, :, 0] = bnd[:, :, -1] = True
    disk = on_plane & (rho < 0.9 * Rloc)
    return u_static, bnd, disk, rgrid, center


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


def frac_disk(u, disk):
    if not np.any(disk):
        return float("nan")
    fr = u - np.round(u)
    return float(np.median(np.abs(fr[disk])))


def winding_now(u, center, Rloc):
    p_on = center + Rloc * E1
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


def run(tag, Nloc, Rloc, shift, ubias_amp, rad=RAD, steps=STEPS):
    u_static, bnd, disk, rgrid, center = build(Nloc, Rloc)
    c = center + shift * E1
    region = np.linalg.norm(rgrid - (c - center)[None, None, None, :], axis=-1) <= rad
    npts = int(np.sum(region))
    Kfield = K_BASE + K_ANCHOR * region
    ubias = ubias_amp * region
    v = np.zeros_like(u_static)
    u = u_static.copy()
    f0 = frac_disk(u, disk)
    lifetime = None
    for step in range(steps):
        v = v - ETA * grad(u, Kfield, ubias)
        v[bnd] = 0.0
        u = u_static + v
        if step % READ_EVERY == 0 or step == steps - 1:
            fd = frac_disk(u, disk)
            if lifetime is None and abs(fd - f0) > 0.1:
                lifetime = step
    fd = frac_disk(u, disk)
    w = winding_now(u, center, Rloc)
    eg, ep = energy(u, Kfield, ubias)
    print(f"  {tag:30s} N={Nloc} 站{npts:4d}  r={shift:3.1f}  "
          f"frac={f0:.3f}->{fd:.3f}  寿命={lifetime if lifetime is not None else '>%d' % steps}  "
          f"w={w:+.3f}  E={eg+ep:7.2f}")
    return eg + ep, fd, w


def main():
    print("=" * 88)
    print("[1584] 钉扎势垒的位置扫描（R=4, K_base=0.02, K_anchor=4, r=2.5 球形核）")
    print("=" * 88)

    print("\n[P1/P2] 半层偏好核：核心沿 E1 方向 r=0..6")
    Es = []
    for shift in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0):
        E, fd, w = run("pi-移相核", N, R, shift, 0.5)
        Es.append(E)

    print("\n[P5] 恒真检验：整数偏好核（ubias=0）同一扫描")
    Es_int = []
    for shift in (0.0, 2.0, 4.0, 6.0):
        E, fd, w = run("整数偏好核", N, R, shift, 0.0)
        Es_int.append(E)

    print("\n[P4] 滑移收益：无锁定（free）末态能量对照")
    zeros = np.zeros((N, N, N), dtype=bool)
    u_static, bnd, disk, rgrid, center = build(N, R)
    v = np.zeros_like(u_static)
    u = u_static.copy()
    for step in range(STEPS):
        p = np.pad(u, 1, mode="edge")
        s = (p[2:, 1:-1, 1:-1] + p[:-2, 1:-1, 1:-1]
             + p[1:-1, 2:, 1:-1] + p[1:-1, :-2, 1:-1]
             + p[1:-1, 1:-1, 2:] + p[1:-1, 1:-1, :-2])
        g = k * (6.0 * u - s) + 2.0 * np.pi * K_BASE * np.sin(2.0 * np.pi * u)
        v = v - ETA * g
        v[bnd] = 0.0
        u = u_static + v
    eg, ep = energy(u, K_BASE, np.zeros_like(u))
    Efree = eg + ep
    print(f"  free 末态：frac={frac_disk(u, disk):.3f}  E={Efree:.2f}")

    print("\n[P3/P4] 势垒与对表")
    Es = np.array(Es)
    E0 = Es[0]
    imin = int(np.argmin(Es))
    imax = int(np.argmax(Es))
    barrier = float(Es[imax] - Es[imin])
    gain = float(E0 - Efree)
    print(f"  位置扫描 E(r)：{[round(float(x),2) for x in Es]}")
    print(f"  极小档 r={imin:.1f}（E={Es[imin]:.2f}），极大档 r={imax:.1f}（E={Es[imax]:.2f}）")
    print(f"  势垒（max-min）= {barrier:.2f}；滑移收益（E(r=0)-E_free）= {gain:.2f}")
    if gain > 0:
        print(f"  对表比值 势垒/收益 = {barrier / gain:.3f}")
    print(f"  整数偏好核对表：{[round(float(x),2) for x in Es_int]}")

    print("\n[P6] 收敛：N=24 的 r=0 与 r=4 两档")
    for shift in (0.0, 4.0):
        run("pi-移相核", 24, R, shift, 0.5)

    print("\n判据：")
    print("  [P1] r=0 保持（复现第 1583 号）")
    print("  [P2] E(r) 应在 r=0 起单调上升（核与枝切面重合时最省）")
    print("  [P3] 势垒 = max E - min E")
    print("  [P4] 势垒/收益 < 1 则钉扎不够劲，>= 1 则亚稳可保")
    print("  [P5] 整数偏好核应全部滑移且能量低于 pi-移相档")
    print("  [P6] N=24 与 N=32 同侧")


if __name__ == "__main__":
    main()
