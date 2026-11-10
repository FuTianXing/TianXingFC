# -*- coding: utf-8 -*-
r"""
p1606_wall_channel.py

[1606] 反相壁是否构成相位滑移通道：沿壁与穿壁驱动的各向异性阈值。

背景：第 1573 号把规格 S5 记为风险项——"反相壁本身是相位结构，是否成为滑移
通道未测"。若钉扎结构自己开出一条低阻力的滑移路，前面 S1、S2、S3 的读数全部
作废。本轮判它。

判据设计（各向异性）。"壁成为通道"的意思不是"施加力能否推走枝切面"（那由核
的能量代价决定，第 1584 号已给），而是"沿壁方向是否比穿壁方向更省力"。故主判据
取两个方向上的滑移阈值之比：

  沿壁：驱动力沿 E1（盘内径向，与枝切面平行、与反相壁相切）；
  穿壁：驱动力沿 NHAT（垂直盘面，穿过反相壁）。

若 f_parallel / f_perp < 1，则沿壁是优选路径、壁构成通道；若比值 >= 1，则壁
不提供低阻力方向。无核构型作恒真检验：两方向阈值都应趋零、无各向异性。

装置：第 1583/1584 号的球形核（r=2.5、81 站、K_anchor=4、pi 移相），核在盘心；
驱动力项 H_f = -f * sum(x_n u_n)，x_n = r_n · e_drive，梯度加 -f * x。
判据量：盘面半整层占比（主）、绕数（辅）。2000 步。

判据：
  W1 基线：无驱动时 81 站核保持 2000 步（复现第 1583 号）。
  W2 沿壁驱动扫力：f = 0.02/0.05/0.1/0.3，得 f_parallel。
  W3 穿壁驱动扫力：同档，得 f_perp。
  W4 各向异性判定：f_parallel / f_perp 的读数。
  W5 恒真检验：无核构型在两方向上的阈值（应趋零、无各向异性）。
  W6 收敛：N=24 与 N=32 的沿壁中等档。

运行：python 验证脚本/p1606_wall_channel.py
确定性，约 8 至 12 分钟。
"""

import os
import numpy as np

k = 1.0
K_BASE = 0.02
K_ANCHOR = 4.0
ETA = 0.01
STEPS = int(os.environ.get("P1606_STEPS", "2000"))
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


def grad(u, Kfield, ubias, fx, fy, fz):
    p = np.pad(u, 1, mode="edge")
    s = (p[2:, 1:-1, 1:-1] + p[:-2, 1:-1, 1:-1]
         + p[1:-1, 2:, 1:-1] + p[1:-1, :-2, 1:-1]
         + p[1:-1, 1:-1, 2:] + p[1:-1, 1:-1, :-2])
    g = k * (6.0 * u - s) + 2.0 * np.pi * Kfield * np.sin(2.0 * np.pi * (u - ubias))
    return g + fx + fy + fz


def energy(u, Kfield, ubias):
    eg = 0.0
    for ax in range(3):
        dd = np.diff(u, axis=ax) - 1.0
        eg += 0.5 * k * float(np.sum(dd * dd))
    ep = float(np.sum(Kfield * (1.0 - np.cos(2.0 * np.pi * (u - ubias)))))
    return eg, ep


def frac_disk(u, disk):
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


def run(tag, Nloc, Rloc, shift_dir, shift_len, ubias_amp=0.5, rad=RAD, steps=STEPS):
    """位置扫描：核心沿 shift_dir 移动 shift_len 格，测盘面占比与绕数。

    首版用均匀力驱动（H_f = -f sum x u），实测无效：该力只推动 u 的整体平移
    零模，枝切面不动（f=10 仍保持 0.482），故改用位置扫描作反应坐标。"""
    u_static, bnd, disk, rgrid, center = build(Nloc, Rloc)
    c_shift = shift_len * shift_dir
    region = np.linalg.norm(rgrid - c_shift[None, None, None, :], axis=-1) <= rad
    npts = int(np.sum(region))
    Kfield = K_BASE + K_ANCHOR * region
    ubias = ubias_amp * region
    v = np.zeros_like(u_static)
    u = u_static.copy()
    f0 = frac_disk(u, disk)
    lifetime = None
    for step in range(steps):
        v = v - ETA * grad(u, Kfield, ubias, 0.0, 0.0, 0.0)
        v[bnd] = 0.0
        u = u_static + v
        if step % READ_EVERY == 0 or step == steps - 1:
            fd = frac_disk(u, disk)
            if lifetime is None and abs(fd - f0) > 0.1:
                lifetime = step
    fd = frac_disk(u, disk)
    w = winding_now(u, center, Rloc)
    eg, ep = energy(u, Kfield, ubias)
    print(f"  {tag:22s} N={Nloc} 站{npts:4d} 移{shift_len:3.1f}格  "
          f"frac={f0:.3f}->{fd:.3f}  寿命={lifetime if lifetime is not None else '>%d' % steps}  "
          f"w={w:+.3f}  E={eg+ep:7.2f}")
    return fd, w, eg + ep


def main():
    print("=" * 84)
    print("[1606] 反相壁是否构成相位滑移通道（81 站核，K_anchor=4，pi 移相）")
    print("=" * 84)
    print("反应坐标：核心相对枝切面的位移（径向=沿壁、轴向=穿壁）")

    SHIFTS = [0.0, 1.0, 2.0, 3.0]

    print("\n[W1/W2] 径向扫描（E1：盘内径向，与枝切面平行、与反相壁相切）")
    rad_rows = []
    for s in SHIFTS:
        rad_rows.append((s,) + run("径向", N, R, E1, s))

    print("\n[W3] 轴向扫描（NHAT：垂直盘面，穿过反相壁）")
    ax_rows = []
    for s in SHIFTS:
        ax_rows.append((s,) + run("轴向", N, R, NHAT, s))

    print("\n[W5] 恒真检验：整数偏好核（ubias=0）同两方向")
    for s in (0.0, 2.0):
        run("整数 径向", N, R, E1, s, ubias_amp=0.0)
        run("整数 轴向", N, R, NHAT, s, ubias_amp=0.0)

    print("\n[W6] 收敛：N=24 的两方向各一档")
    run("径向", 24, R, E1, 2.0)
    run("轴向", 24, R, NHAT, 2.0)

    print("\n[W4] 各向异性判定（临界位移 = 盘面占比首次跌破 0.2 的位移档）")
    def crit(rows):
        for s, fd, w, E in rows:
            if fd < 0.2:
                return s
        return None
    rc = crit(rad_rows)
    ac = crit(ax_rows)
    print(f"  径向临界位移 = {rc if rc is not None else '未跌破（>3）'}")
    print(f"  轴向临界位移 = {ac if ac is not None else '未跌破（>3）'}")
    if rc is not None and ac is not None:
        if rc < ac:
            print(f"  径向 {rc} < 轴向 {ac}：沿壁更省，壁构成滑移通道")
        elif rc > ac:
            print(f"  径向 {rc} > 轴向 {ac}：穿壁更省，壁不提供低阻力方向")
        else:
            print(f"  径向 = 轴向 = {rc}：各向同性，壁不构成特惠通道")
    # 能量斜率对照（每格能量变化）
    if len(rad_rows) >= 2 and len(ax_rows) >= 2:
        sr = rad_rows[1][3] - rad_rows[0][3]
        sa = ax_rows[1][3] - ax_rows[0][3]
        print(f"  首格能量变化：径向 {sr:+.2f}、轴向 {sa:+.2f}（每移一格）")

    print("\n判据：")
    print("  [W1] 零位移保持（复现第 1583 号）")
    print("  [W2] 径向扫位移给出临界位移")
    print("  [W3] 轴向扫位移给出临界位移")
    print("  [W4] 临界位移小者为优选滑移方向；径向更小则壁构成通道")
    print("  [W5] 整数偏好核两方向都应在零位移即滑")
    print("  [W6] N=24 与 N=32 同侧")


if __name__ == "__main__":
    main()
