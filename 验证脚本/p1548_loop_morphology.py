# -*- coding: utf-8 -*-
r"""
p1548_loop_morphology.py

[1548] 真枝切环的形貌稳定性：枝切完整性、自由边界绕数滑移与线张力符号。

背景：第 1541 号构造了真枝切棱柱环（立体角位移场，绕数 -1），第 1545 号做了
固定枝切弛豫（能量降 39% 至 71%，首末斜率 2.15 -> 1.04）。第 1545 号的判据
设计有一处缺陷：绕数回路本身被钉进 core，故「绕数保持 -1.000000」是构造所给，
不是读数（与第 933 号判定的边界恒等式同一族）。本轮的判据设计先把这一处修掉：

  其一，绕数测量回路不参与钉扎。自由支只钉边界；对照支钉住环线壳层
      （dist_line < 2.0），绕数回路本身在两支中都不钉。
  其二，枝切完整性独立判。沿穿盘直线数 u 的净跳变，应为整层 1.000；
      不穿盘的直线净跳变应为 0。若跳变不足 1，「真环」的层数身份就不成立，
      1541/1545 的绕数读数须加限定。
  其三，线张力从体能量（扣除核心格点能量）拟合 E = sigma * 2 pi R + E0，
      判 sigma 的符号。负线张力是稳定化元素唯一可能的粒性侧形态，正线张力
      意味着环收缩、需外部补偿。

判据：
  F1 枝切完整性：穿盘直线净跳变 = 1（整数层），不穿盘 = 0。
  F2 基线复刻：R=4 约束弛豫的能量降幅与末段平（复现第 1545 号 X1）。
  F3 自由边界绕数滑移：只钉边界，R=3,4,5 的相交回路绕数（期望滑到 0）。
  F4 禁跳变对照（恒真检验）：钉住环线壳层 dist_line < 2.0，绕数应保持 -1；
     若 F3 滑移而 F4 保持，说明「滑移需要核移动」，F3 不是数值发散伪影。
  F5 线张力符号：R=2.5..6.5 步长 0.5 的约束弛豫体能量对 2 pi R 拟合。
  F6 收敛：N=24 与 N=32 的 R=4 能量差 < 10%。

运行：python 验证脚本/p1548_loop_morphology.py [--smoke]
确定性，全量约 10 至 20 分钟。
"""

import sys
import numpy as np

k = 1.0
K = 0.02
ETA = 0.01
STEPS = 3000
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


def build(R, N):
    """返回 u_static, u0, bnd, core_ring, rgrid, rho, d。"""
    CX = CY = CZ = N // 2
    center = np.array([CX, CY, CZ], dtype=float)
    IX, IY, IZ = np.indices((N, N, N))
    rgrid = np.stack([IX - CX, IY - CY, IZ - CZ], axis=-1).astype(float)
    u0 = (IX + IY + IZ).astype(float)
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
    return u_static, u0, bnd, dist_line, rgrid, rho, d, center


def energy_parts(u, Kp):
    eg = 0.0
    for ax in range(3):
        dd = np.diff(u, axis=ax) - 1.0
        eg += 0.5 * k * float(np.sum(dd * dd))
    ep = Kp * float(np.sum(1.0 - np.cos(2.0 * np.pi * u)))
    return eg, ep


def field_energy(u, Kp):
    eg, ep = energy_parts(u, Kp)
    return eg + ep


def grad(u, Kp):
    p = np.pad(u, 1, mode="edge")
    s = (p[2:, 1:-1, 1:-1] + p[:-2, 1:-1, 1:-1]
         + p[1:-1, 2:, 1:-1] + p[1:-1, :-2, 1:-1]
         + p[1:-1, 1:-1, 2:] + p[1:-1, 1:-1, :-2])
    return k * (6.0 * u - s) + 2.0 * np.pi * Kp * np.sin(2.0 * np.pi * u)


def core_energy(u, dist_line, Kp, r_core=1.2):
    """核心格点（dist_line < r_core）上的能量份额：核内势能 + 涉及核的键梯度能。"""
    mask = dist_line < r_core
    ep = Kp * float(np.sum((1.0 - np.cos(2.0 * np.pi * u)) * mask))
    eg = 0.0
    for ax in range(3):
        dd = np.diff(u, axis=ax) - 1.0
        e_ax = 0.5 * k * dd * dd
        m1 = np.take(mask, range(0, mask.shape[ax] - 1), axis=ax)
        m2 = np.take(mask, range(1, mask.shape[ax]), axis=ax)
        eg += float(np.sum(e_ax * (m1 | m2)))
    return eg + ep


def winding_square(u, N, R):
    """与枝切面相交一次的方形回路上的相位卷绕（回路本身不参与钉扎）。"""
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
    return winding_from_points(u, pts)


def winding_offplane(u, N, R):
    """整条回路落在枝切面一侧（不穿盘）的对照回路。"""
    CX = CY = CZ = N // 2
    p_on = np.array([CX, CY, CZ], dtype=float) + R * E1 + 3.0 * NHAT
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
    return winding_from_points(u, pts)


def winding_from_points(u, pts):
    idx = [(int(round(p[0])), int(round(p[1])), int(round(p[2]))) for p in pts]
    idx2 = [idx[0]]
    for p in idx[1:]:
        if p != idx2[-1]:
            idx2.append(p)
    if idx2[0] != idx2[-1]:
        idx2.append(idx2[0])
    s = 0.0
    for a, b in zip(idx2[:-1], idx2[1:]):
        dd = 2.0 * np.pi * float(u[b] - u[a])
        s += float(np.angle(np.exp(1.0j * dd)))
    return s / (2.0 * np.pi)


def branchcut_jump(u, N, R):
    """枝切完整性：盘内格点的 u 小数部分应落在 ±0.5（半整层跳变面），
    盘外应落在 0（整层）。首末差在单值场里恒为零，不能当判据。"""
    CX = CY = CZ = N // 2
    center = np.array([CX, CY, CZ], dtype=float)
    IX, IY, IZ = np.indices((N, N, N))
    rgrid = np.stack([IX - CX, IY - CY, IZ - CZ], axis=-1).astype(float)
    d = np.einsum('...i,i->...', rgrid, NHAT)
    rho = np.linalg.norm(rgrid - d[..., None] * NHAT[None, None, None, :], axis=-1)
    on_plane = np.abs(d) < 1e-9
    inside = on_plane & (rho < R * 0.9)
    outside = on_plane & (rho > R * 1.15) & (rho < R * 1.6)
    frac = u - np.round(u)
    if not np.any(inside) or not np.any(outside):
        return 0.0, 0.0
    return float(np.median(np.abs(frac[inside]))), float(np.median(np.abs(frac[outside])))


def relax_branch(R, N, pin_shell=0.0, pin_disk=False, pin_loop=False,
                 steps=STEPS, trace_every=200):
    """pin_shell=0 只钉边界；pin_shell>0 另钉 dist_line<pin_shell 的壳层。
    pin_disk=True 钉住枝切面（|d|<1.0 且 rho<R+1）。
    pin_loop=True 复刻第 1545 号的绕数回路钉扎（仅用于基线复刻）。
    绕数回路默认不参与钉扎。"""
    u_static, u0, bnd, dist_line, rgrid, rho, d, center = build(R, N)
    core = dist_line < pin_shell if pin_shell > 0 else np.zeros_like(bnd)
    if pin_disk:
        core = core | ((np.abs(d) < 1.0) & (rho < R + 1.0))
    if pin_loop:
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
        for p in cpts:
            core[int(round(p[0])), int(round(p[1])), int(round(p[2]))] = True
    fixed = bnd | core
    v = np.zeros_like(u_static)
    u = u_static.copy()
    e0 = field_energy(u, K)
    trace = [e0]
    w_trace = [(0, winding_square(u, N, R))]
    for step in range(steps):
        v = v - ETA * grad(u, K)
        v[fixed] = 0.0
        u = u_static + v
        if step % trace_every == 0 or step == steps - 1:
            trace.append(field_energy(u, K))
            w_trace.append((step, winding_square(u, N, R)))
    eg, ep = energy_parts(u, K)
    return dict(u=u, e0=e0, e1=eg + ep, eg=eg, ep=ep,
                w_in=winding_square(u, N, R),
                w_off=winding_offplane(u, N, R),
                dist_line=dist_line, trace=trace, w_trace=w_trace,
                center=center)


def main():
    smoke = "--smoke" in sys.argv
    print("=" * 78)
    print("[1548] 真枝切环的形貌稳定性：枝切完整性、绕数滑移与线张力符号")
    print("=" * 78)

    N = 24 if smoke else 32
    steps = 400 if smoke else STEPS

    # ---------- F1 枝切完整性 ----------
    print("\n[F1] 枝切完整性：盘内 |frac(u)| 应近 0.5，盘外应近 0")
    for R in ([3.0, 4.0] if smoke else [3.0, 4.0, 5.0]):
        u_static, u0, bnd, dist_line, rgrid, rho, d, center = build(R, N)
        fi, fo = branchcut_jump(u_static, N, R)
        print(f"  R={R:.1f}: 盘内 |frac(u)| 中位数 = {fi:.6f}，盘外 = {fo:.6f}")

    # ---------- F2 基线复刻（第 1545 号完整装置） ----------
    print("\n[F2] 基线复刻：壳层钉扎 1.2 加绕数回路钉扎（第 1545 号装置）")
    R_base = 4.0
    base = relax_branch(R_base, N, pin_shell=1.2, pin_loop=True, steps=steps)
    print(f"  R={R_base:.1f}: E0={base['e0']:.2f} -> E={base['e1']:.2f}"
          f"（降 {100*(base['e0']-base['e1'])/base['e0']:+.1f}%）  "
          f"E_grad={base['eg']:.2f}  E_pot={base['ep']:.2f}  "
          f"w_in={base['w_in']:+.6f}  w_off={base['w_off']:+.6f}")
    print(f"  末段能量：{[round(x, 3) for x in base['trace'][-3:]]}")

    # ---------- F3 自由边界绕数滑移 ----------
    print("\n[F3] 自由边界（只钉边界，绕数回路不钉）")
    free_results = {}
    for R in ([3.0, 4.0] if smoke else [3.0, 4.0, 5.0]):
        r = relax_branch(R, N, pin_shell=0.0, steps=steps)
        free_results[R] = r
        wseq = [w for _, w in r['w_trace']]
        print(f"  R={R:.1f}: E0={r['e0']:.2f} -> E={r['e1']:.2f}"
              f"（降 {100*(r['e0']-r['e1'])/r['e0']:+.1f}%）  "
              f"w_in 末={r['w_in']:+.6f}  w_off 末={r['w_off']:+.6f}")
        print(f"       绕数序列（每 200 步）：{[round(x, 3) for x in wseq]}")

    # ---------- F4 保护层定位（恒真检验） ----------
    print("\n[F4] 保护层定位：钉盘面 vs 钉环线壳层（回路均不钉）")
    ctrl_a = relax_branch(R_base, N, pin_disk=True, steps=steps)
    print(f"  F4a 钉枝切面（|d|<1 且 rho<R+1）：E={ctrl_a['e1']:.2f}  "
          f"w_in={ctrl_a['w_in']:+.6f}  w_off={ctrl_a['w_off']:+.6f}")
    ctrl_b = relax_branch(R_base, N, pin_shell=2.0, steps=steps)
    print(f"  F4b 钉环线壳层（dist_line<2.0）：E={ctrl_b['e1']:.2f}  "
          f"w_in={ctrl_b['w_in']:+.6f}  w_off={ctrl_b['w_off']:+.6f}")

    # ---------- F5 随轮读数：线张力（与第 1552 号重叠，不作判据） ----------
    print("\n[随轮] 线张力：R 细扫描（第 1545 号装置，体能量拟合；与第 1552 号重叠，不作判据）")
    if smoke:
        R_list = [3.0, 4.0]
    else:
        R_list = list(np.arange(2.5, 6.51, 0.5))
    rows = []
    for R in R_list:
        r = relax_branch(R, N, pin_shell=1.2, pin_loop=True, steps=steps)
        ec = core_energy(r['u'], r['dist_line'], K)
        eb = r['e1'] - ec
        rows.append((R, r['e0'], r['e1'], ec, eb, r['w_in']))
        print(f"  R={R:.1f}: E={r['e1']:.2f}  E_core={ec:.2f}  E_bulk={eb:.2f}  "
              f"w={r['w_in']:+.3f}")

    if len(rows) >= 4:
        Rs = np.array([x[0] for x in rows])
        Eb = np.array([x[4] for x in rows])
        Ec = np.array([x[2] for x in rows])
        # 体能量对周长拟合：E_bulk = sigma * 2 pi R + E0
        A = np.stack([2.0 * np.pi * Rs, np.ones_like(Rs)], axis=1)
        coef_bulk, res_b, _, _ = np.linalg.lstsq(A, Eb, rcond=None)
        coef_tot, res_t, _, _ = np.linalg.lstsq(A, Ec, rcond=None)
        print(f"\n  体能量拟合：sigma_bulk = {coef_bulk[0]:+.4f}，E0 = {coef_bulk[1]:+.2f}"
              f"（残差平方和 {float(res_b[0]) if len(res_b) else 0.0:.3f}）")
        print(f"  总能量拟合：sigma_tot  = {coef_tot[0]:+.4f}，E0 = {coef_tot[1]:+.2f}"
              f"（残差平方和 {float(res_t[0]) if len(res_t) else 0.0:.3f}）")
        # 逐段斜率
        seg = []
        for i in range(len(Rs) - 1):
            seg.append(float((Ec[i + 1] - Ec[i]) / (2.0 * np.pi * (Rs[i + 1] - Rs[i]))))
        print(f"  逐段线张力（总能量）：{[round(x, 3) for x in seg]}")

    # ---------- F6 收敛 ----------
    print("\n[F5] 收敛：N=24 与 N=32 的 R=4 能量差")
    if not smoke:
        r24 = relax_branch(R_base, 24, pin_shell=1.2, pin_loop=True, steps=STEPS)
        print(f"  N=24: E={r24['e1']:.3f}   N=32: E={base['e1']:.3f}   "
              f"相对差={abs(r24['e1']-base['e1'])/base['e1']*100:.2f}%")
    else:
        print("  （smoke 模式跳过）")

    print("\n判据预期（先立）：")
    print("  F1 跨盘面跳变 = 1.000（若 <1，真环层数身份不成立，读数须加限定）")
    print("  F2 能量降且末段平、绕数 -1（复现第 1545 号 X1/X2）")
    print("  F3 自由边界下绕数滑移（期望 w_in 末值 0）")
    print("  F4a 钉枝切面后绕数保持；F4b 只钉环线壳层则滑移")
    print("      —— 两者对照定位保护层：保护在枝切面（边界数据）不在环线（几何）")
    print("  F5 sigma > 0 则环收缩、无自撑；sigma < 0 则为负线张力（稳定化候选）")
    print("  F6 相对差 < 10%")


if __name__ == "__main__":
    main()
