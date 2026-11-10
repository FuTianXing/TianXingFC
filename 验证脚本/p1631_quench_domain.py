# -*- coding: utf-8 -*-
r"""
p1631_quench_domain.py

[1631] 淬火畴壁作为半层结构的形成通道：半层面统计与盘面覆盖。

背景：第 1573 号把 S4（形成通道）记为未过堂——"反相核怎么被放到枝切面上，
完全没建模"。前序各轮的都是"手工放置"（把 K_anchor 增强与 pi 移相加在指定
区域），不是产生机制。本轮判：自然淬火能否产生可用的半层结构。

判据设计（形成层，与 P1-4 的 Kibble 产额同型）。体系里半层结构（u 的小数
部分为 0.5）只出现在两类地方：枝切面（拓扑荷的面）与畴壁（两个整数真空域
的交界）。前者是构造给的，后者是淬火的自然产物。故问三件事：淬火后有没有
半层面的残骸、残骸多大、能否覆盖枝切面所在的盘面。

  F1 淬火产物：随机初态弛豫后，全局半层占比（|frac(u)|>0.3）应大于 0。
  F2 盘面覆盖：盘内半层占比（关键判据——畴壁是否穿过枝切面）。
  F3 时间演化：200/500/1000 步三个时刻的读数（Kibble 型衰减）。
  F4 种子依赖：三档随机初态。
  F5 恒真检验：无噪声初态（应无畴壁，盘面占比维持枝切面自身）。

运行：python 验证脚本/p1631_quench_domain.py
确定性（固定种子），约 5 至 8 分钟。
"""

import os
import numpy as np

k = 1.0
K_BASE = 0.02
ETA = 0.01
STEPS = int(os.environ.get("P1631_STEPS", "1000"))
READ_EVERY = 100
N = int(os.environ.get("P1631_N", "24"))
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
    return u_static, bnd, disk, rgrid


def grad(u, Kp):
    p = np.pad(u, 1, mode="edge")
    s = (p[2:, 1:-1, 1:-1] + p[:-2, 1:-1, 1:-1]
         + p[1:-1, 2:, 1:-1] + p[1:-1, :-2, 1:-1]
         + p[1:-1, 1:-1, 2:] + p[1:-1, 1:-1, :-2])
    return k * (6.0 * u - s) + 2.0 * np.pi * Kp * np.sin(2.0 * np.pi * u)


def energy(u, Kp):
    eg = 0.0
    for ax in range(3):
        dd = np.diff(u, axis=ax) - 1.0
        eg += 0.5 * k * float(np.sum(dd * dd))
    ep = Kp * float(np.sum(1.0 - np.cos(2.0 * np.pi * u)))
    return eg, ep


def half_layer_stats(u, disk):
    frac = np.abs(u - np.round(u))
    half = frac > 0.3
    return float(np.mean(half)), float(np.mean(half[disk])), int(np.sum(half))


def run(tag, Nloc, Rloc, noise, seed, steps=STEPS):
    u_static, bnd, disk, rgrid = build(Nloc, Rloc)
    rng = np.random.default_rng(seed)
    u = u_static + noise * (rng.random(u_static.shape) - 0.5)
    v = np.zeros_like(u_static)
    g0, p0, _ = half_layer_stats(u, disk)
    print(f"  {tag:22s} N={Nloc} 噪声{noise:.1f} 种子{seed}  "
          f"初：全局{g0:.3f} 盘面{p0:.3f}")
    marks = []
    for step in range(steps):
        v = v - ETA * grad(u, K_BASE)
        v[bnd] = 0.0
        u = u_static + v
        if step % READ_EVERY == 0 and (step + READ_EVERY) % 200 == 0:
            gg, dd, _ = half_layer_stats(u, disk)
            marks.append((step + READ_EVERY, round(gg, 3), round(dd, 3)))
    gg, dd, cnt = half_layer_stats(u, disk)
    eg, ep = energy(u, K_BASE)
    print(f"      终：全局{gg:.3f} 盘面{dd:.3f} 半层站数{cnt}  E={eg+ep:.1f}")
    print(f"      时刻读数（步，全局，盘面）：{marks}")
    return gg, dd, marks


def main():
    print("=" * 80)
    print("[1631] 淬火畴壁作为半层结构的形成通道")
    print("=" * 80)

    print("\n[F1/F2/F4] 随机初态淬火（三档种子）")
    for seed in (1, 2, 3):
        run("淬火", N, R, 1.0, seed)

    print("\n[F3] 时间演化（低噪声档，看衰减）")
    run("淬火-低噪", N, R, 0.5, 1)

    print("\n[F5] 恒真检验：无噪声初态")
    run("无噪声", N, R, 0.0, 1)

    print("\n判据：")
    print("  [F1] 淬火后全局半层占比 > 0（畴壁残骸存在）")
    print("  [F2] 盘面半层占比（畴壁是否穿过枝切面）")
    print("  [F3] 200/500/1000 步的衰减（Kibble 型）")
    print("  [F4] 三档种子的一致性")
    print("  [F5] 无噪声档应无畴壁")


if __name__ == "__main__":
    main()
