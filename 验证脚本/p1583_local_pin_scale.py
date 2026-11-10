# -*- coding: utf-8 -*-
r"""
p1583_local_pin_scale.py

[1583] 15 站反相核的局部钉扎测量：覆盖尺度扫描与钉扎下限。

背景：第 1562 号用"整片枝切面 + pi 移相"钉住真环绕数 2000 步；第 1573 号据此
判 S2 条件过——局部 15 站核局域，但成功读数用的是整片覆盖，两者差一个 R^2 的
支撑面积因子。本轮把覆盖压到局部核，判"多大局域才够"。

判据量的选择（先立）：不用回路绕数作主判据。锁定区若覆盖回路路径，绕数守恒
是构造所给（第 1548 号已判过这一类恒等式）。主判据取**盘面半整层占比**：
盘内格点的 |frac(u)| 中位数，初值 0.5（第 1548 号 F1），枝切面滑走后趋于 0。
绕数作辅助读数（应与之一致）。

判据：
  L1 对照：free 在 200 至 400 步内 frac_disk 从 0.5 塌到 0（复现第 1548 号）。
  L2 整片覆盖：cut_surface + pi 移相，frac_disk 保持 0.5（复现第 1562 号 Z6）。
  L3 局部核：以盘心为中心的立方核，半边长 0.5/1.0/1.5/2.0/3.0（约 1/8/27/64/216 站）。
  L4 位置对照：15 站核放在盘心 vs 放在绕数回路穿盘点。
  L5 收敛：N=24 与 N=32 的整片覆盖与最大核两档。

运行：python 验证脚本/p1583_local_pin_scale.py
确定性，约 5 至 10 分钟。
"""

import os
import numpy as np

k = 1.0
K_BASE = 0.02
K_ANCHOR = 4.0
ETA = 0.01
STEPS = int(os.environ.get("P1583_STEPS", "2000"))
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
    return u_static, bnd, disk, rgrid, center, d, rho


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


def run(tag, Nloc, Rloc, region, ubias_amp, steps=STEPS):
    u_static, bnd, disk, rgrid, center, d, rho = build(Nloc, Rloc)
    Kfield = K_BASE + K_ANCHOR * region
    ubias = ubias_amp * region
    v = np.zeros_like(u_static)
    u = u_static.copy()
    f0 = frac_disk(u, disk)
    lifetime = None
    trace = []
    for step in range(steps):
        v = v - ETA * grad(u, Kfield, ubias)
        v[bnd] = 0.0
        u = u_static + v
        if step % READ_EVERY == 0 or step == steps - 1:
            fd = frac_disk(u, disk)
            if lifetime is None and abs(fd - f0) > 0.1:
                lifetime = step
            if step % 500 == 0 or step == steps - 1:
                trace.append((step, round(fd, 3)))
    fd = frac_disk(u, disk)
    w = winding_now(u, center, Rloc)
    eg, ep = energy(u, Kfield, ubias)
    print(f"  {tag:24s} N={Nloc} frac_disk={f0:.3f}->{fd:.3f}  "
          f"寿命={lifetime if lifetime is not None else '>%d' % steps}步  "
          f"w={w:+.3f}  E={eg+ep:7.1f}  采样={trace}")


def main():
    print("=" * 84)
    print("[1583] 15 站反相核的局部钉扎：覆盖尺度扫描（R=4, K_base=0.02, 自由边界）")
    print("=" * 84)

    Nloc, Rloc = N, R
    CX = CY = CZ = Nloc // 2
    center = np.array([CX, CY, CZ], dtype=float)
    IX, IY, IZ = np.indices((Nloc, Nloc, Nloc))
    rgrid = np.stack([IX - CX, IY - CY, IZ - CZ], axis=-1).astype(float)
    d = np.einsum('...i,i->...', rgrid, NHAT)
    rho = np.linalg.norm(rgrid - d[..., None] * NHAT[None, None, None, :], axis=-1)
    on_plane = np.abs(d) < 1e-9
    zeros = np.zeros((Nloc, Nloc, Nloc), dtype=bool)

    print("\n[L1] 对照：无锁定（free）")
    run("free", Nloc, Rloc, zeros, 0.0)

    print("\n[L2] 整片覆盖（复现第 1562 号 Z6）")
    cut = (np.abs(d) < 1.0) & (rho < Rloc + 1.0)
    run("cut_surface+pi", Nloc, Rloc, cut, 0.5)

    print("\n[L3] 局部立方核：半边长扫描（中心=盘心）")
    for half in (0.5, 1.0, 2.0, 3.0):
        region = ((np.abs(rgrid[..., 0]) <= half)
                  & (np.abs(rgrid[..., 1]) <= half)
                  & (np.abs(rgrid[..., 2]) <= half))
        npts = int(np.sum(region))
        run(f"cube half={half}（{npts}站）", Nloc, Rloc, region, 0.5)

    print("\n[L4] 球形核：半径扫描（中心=盘心；判下限对形状是否敏感）")
    for rad in (1.5, 2.0, 2.5):
        region = np.linalg.norm(rgrid, axis=-1) <= rad
        npts = int(np.sum(region))
        run(f"sphere r={rad}（{npts}站）", Nloc, Rloc, region, 0.5)

    print("\n[L4b] 位置对照：临界档（cube half=2）放在盘心 vs 回路上穿盘点")
    for tagc, c in (("盘心", center), ("穿盘点", center + Rloc * E1)):
        region = ((np.abs(rgrid[..., 0] - (c[0] - CX)) <= 2.0)
                  & (np.abs(rgrid[..., 1] - (c[1] - CY)) <= 2.0)
                  & (np.abs(rgrid[..., 2] - (c[2] - CZ)) <= 2.0))
        run(f"cube half=2 {tagc}（{int(np.sum(region))}站）", Nloc, Rloc, region, 0.5)

    print("\n[L5] 收敛：N=24 与 N=32，整片与最大核两档")
    for Nloc2 in (24,):
        CX2 = CY2 = CZ2 = Nloc2 // 2
        IX2, IY2, IZ2 = np.indices((Nloc2, Nloc2, Nloc2))
        rg2 = np.stack([IX2 - CX2, IY2 - CY2, IZ2 - CZ2], axis=-1).astype(float)
        d2 = np.einsum('...i,i->...', rg2, NHAT)
        rho2 = np.linalg.norm(rg2 - d2[..., None] * NHAT[None, None, None, :], axis=-1)
        cut2 = (np.abs(d2) < 1.0) & (rho2 < Rloc + 1.0)
        run("cut_surface+pi", Nloc2, Rloc, cut2, 0.5)
        region2 = ((np.abs(rg2[..., 0]) <= 3.0)
                   & (np.abs(rg2[..., 1]) <= 3.0)
                   & (np.abs(rg2[..., 2]) <= 3.0))
        run("cube half=3", Nloc2, Rloc, region2, 0.5)

    print("\n判据：")
    print("  [L1] free 的 frac_disk 应从 0.5 塌到 0（复现第 1548 号）")
    print("  [L2] 整片覆盖应保持 0.5（复现第 1562 号）")
    print("  [L3] 局部核：多大局域才能保持？临界半边长即钉扎下限")
    print("  [L4] 位置效应：盘心与穿盘点是否不同")
    print("  [L5] N=24 与 N=32 两档应同侧")


if __name__ == "__main__":
    main()
