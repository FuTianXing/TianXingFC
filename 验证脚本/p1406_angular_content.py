#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1406 号：张量扇区源 T_ij^TT 的角向内容。

判环状复合位错源的 T_00 多极谱、TT 投影的低极选择定则与形态签名。
设计与理论期望见 内部草稿/判据设计-张量扇区源TijTT的角向内容：环状缺陷的多极谱与TT杀低极（第1406号）.md

单位 G = c = 1。环在 x-y 平面，环芯半径 Rc，z 为环轴。
多极矩 Q_l = int rho r^l P_l(cos theta) dV（薄环给 M Rc^l P_l(0)）。
"""
import numpy as np
from scipy.special import eval_legendre

FAIL = []


def report(tag, detail, ok):
    print("[%s] %-5s %s" % ("PASS" if ok else "FAIL", tag, detail))
    if not ok:
        FAIL.append(tag)


def make_grid(N, L):
    x = np.linspace(-L, L, N, endpoint=False) + L / N
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    return X, Y, Z, x[1] - x[0]


def ring_rho(X, Y, Z, Rc, w):
    rho = np.hypot(X, Y)
    d2 = (rho - Rc) ** 2 + Z ** 2
    return np.exp(-0.5 * d2 / w ** 2)


def sphere_rho(X, Y, Z, w):
    return np.exp(-0.5 * (X ** 2 + Y ** 2 + Z ** 2) / w ** 2)


def two_point_rho(X, Y, Z, d, w):
    """沿极轴 z 的双点（与赤道环在同一极轴下比较符号）。"""
    return (np.exp(-0.5 * (X ** 2 + Y ** 2 + (Z - d) ** 2) / w ** 2)
            + np.exp(-0.5 * (X ** 2 + Y ** 2 + (Z + d) ** 2) / w ** 2))


def moments(rho, X, Y, Z, dx, ls):
    r = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    ct = np.divide(Z, r, out=np.zeros_like(Z), where=r > 0)
    out = {}
    for l in ls:
        out[l] = float(np.sum(rho * r ** l * eval_legendre(l, ct)) * dx ** 3)
    return out


def azimuthal(rho, X, Y, dx, ms):
    phi = np.arctan2(Y, X)
    c0 = float(np.sum(rho) * dx ** 3)
    out = {}
    for m in ms:
        out[m] = abs(complex(np.sum(rho * np.exp(-1j * m * phi)) * dx ** 3)) / c0
    return out


def winding(Rc, h, n=400):
    """y=0 平面内绕右环芯 (Rc, 0) 的方框边界相位绕数。"""
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    # 逆时针四边：下、右、上、左
    x1 = Rc - h + 2 * h * t
    z1 = np.full_like(t, -h)
    z2 = -h + 2 * h * t
    x2 = np.full_like(t, Rc + h)
    x3 = Rc + h - 2 * h * t
    z3 = np.full_like(t, +h)
    z4 = h - 2 * h * t
    x4 = np.full_like(t, Rc - h)
    xs = np.concatenate([x1, x2, x3, x4])
    zs = np.concatenate([z1, z2, z3, z4])
    # y = 0 时 rho = |x|，窗口在 x>0 一侧故 rho = x
    phi = np.arctan2(zs, xs - Rc)
    dphi = np.diff(np.concatenate([phi, phi[:1]]))
    dphi = (dphi + np.pi) % (2.0 * np.pi) - np.pi
    return float(np.sum(dphi) / (2.0 * np.pi))


def tt_project_field(T, n):
    """T shape (3,3,...)，TT 投影 Lambda T。"""
    P = np.eye(3) - np.outer(n, n)
    TT = np.einsum("ik,kltuv,jl->ijtuv", P, T, P)
    trPQ = np.einsum("kl,kltuv->tuv", P, T)
    return TT - 0.5 * P[:, :, None, None, None] * trPQ[None, None]


def main():
    print("=" * 78)
    print("第 1406 号：张量扇区源 T_ij^TT 的角向内容（环状缺陷的多极谱）")
    print("=" * 78)

    L = 9.6
    N = 160
    X, Y, Z, dx = make_grid(N, L)
    print("grid N=%d L=%.2f dx=%.4f" % (N, L, dx))

    # ---------------- J1 绕数 ----------------
    wnd = winding(Rc=4.0, h=2.0 * dx)
    report("J1", "涡环相位场绕数 = %.8f（期望 1）" % wnd, abs(abs(wnd) - 1.0) < 1e-6)

    # ---------------- J2 选择定则 ----------------
    Rc0, w0 = 4.0, 0.45
    rho_r = ring_rho(X, Y, Z, Rc0, w0)
    mcomp = azimuthal(rho_r, X, Y, dx, (1, 2))
    odd = moments(rho_r, X, Y, Z, dx, (0, 1, 3, 5))
    q0 = abs(odd[0])
    dev_m = max(mcomp.values())
    dev_odd = max(abs(odd[1]), abs(odd[3]), abs(odd[5])) / q0
    ok2 = (dev_m < 1e-12) and (dev_odd < 1e-12)
    report("J2", "m=1,2 相对分量 %.2e ; 奇 l 矩/Q0 %.2e" % (dev_m, dev_odd), ok2)

    # ---------------- J3/J4 宽度收敛 ----------------
    ws = (0.45, 0.60, 0.75)
    target4 = -0.75 * Rc0 ** 2
    target6 = 0.625 * Rc0 ** 4
    rows = []
    for w in ws:
        rr = ring_rho(X, Y, Z, Rc0, w)
        q = moments(rr, X, Y, Z, dx, (0, 2, 4, 6))
        r42 = q[4] / q[2]
        r62 = q[6] / q[2]
        rows.append((w, r42 / target4, r62 / target6, r42, r62))
        print("  w=%.2f : Q4/Q2/解析=%.6f  Q6/Q2/解析=%.6f  (Q4/Q2=%.4f, Q6/Q2=%.4f)"
              % (w, r42 / target4, r62 / target6, r42, r62))
    dev3 = abs(rows[0][1] - 1.0)
    dev4 = abs(rows[0][2] - 1.0)
    mono3 = all(abs(rows[i][1] - 1) < abs(rows[i + 1][1] - 1) for i in range(len(rows) - 1))
    mono4 = all(abs(rows[i][2] - 1) < abs(rows[i + 1][2] - 1) for i in range(len(rows) - 1))
    report("J3", "最窄档 Q4/Q2 对解析偏差 %.4f（限 0.03），三档单调 %s" % (dev3, mono3),
           dev3 < 0.03 and mono3)
    report("J4", "最窄档 Q6/Q2 对解析偏差 %.4f（限 0.08），三档单调 %s" % (dev4, mono4),
           dev4 < 0.08 and mono4)

    # ---------------- J5 两档 Rc 标度 ----------------
    q42 = {}
    for Rc in (3.0, 5.0):
        rr = ring_rho(X, Y, Z, Rc, 0.15 * Rc)
        q = moments(rr, X, Y, Z, dx, (2, 4))
        q42[Rc] = q[4] / q[2]
    ratio = q42[5.0] / q42[3.0]
    expect = (5.0 / 3.0) ** 2
    dev5 = abs(ratio / expect - 1.0)
    report("J5", "(Q4/Q2)[Rc=5]/[Rc=3] = %.6f（期望 %.6f，偏差 %.4f）"
           % (ratio, expect, dev5), dev5 < 0.02)

    # ---------------- J6 TT 杀低极 ----------------
    Ntt = 96
    Xt, Yt, Zt, dxt = make_grid(Ntt, L)
    rho_s = sphere_rho(Xt, Yt, Zt, 1.5)
    Tr = np.zeros((3, 3, Ntt, Ntt, Ntt))
    for i in range(3):
        Tr[i, i] = rho_s
    n_dir = np.array([1.0, 0.0, 0.0])
    TT_tr = tt_project_field(Tr, n_dir)
    zero_scale = float(np.max(np.abs(Tr)))
    s_l0 = float(np.max(np.abs(TT_tr))) / max(zero_scale, 1e-300)

    Tq = np.zeros((3, 3, Ntt, Ntt, Ntt))
    nz = np.array([0.0, 0.0, 1.0])
    quad = np.outer(nz, nz) - np.eye(3) / 3.0
    for i in range(3):
        for j in range(3):
            Tq[i, j] = quad[i, j] * rho_s
    TT_q = tt_project_field(Tq, n_dir)
    s_l2 = float(np.max(np.abs(TT_q))) / max(float(np.max(np.abs(Tq))), 1e-300)
    report("J6a", "TT(l=0 纯迹) 相对残余 %.2e（限 1e-14）" % s_l0, s_l0 < 1e-14)
    report("J6b", "TT(l=2 四极) 相对幅度 %.4f（须 >1e-3）" % s_l2, s_l2 > 1e-3)

    # 对照：去掉 TT 投影时 l=0 内容显然非零
    s_ctrl = float(np.max(np.abs(Tr))) / max(zero_scale, 1e-300)
    report("J6c", "未投影的 l=0 相对幅度 %.4f（须非零）" % s_ctrl, s_ctrl > 1e-3)

    # ---------------- J7 形态签名 ----------------
    rr = ring_rho(X, Y, Z, 4.0, 0.45)
    qr = moments(rr, X, Y, Z, dx, (0, 2, 4))
    ring_ratio = qr[4] / qr[2]
    tpr = two_point_rho(X, Y, Z, 4.0, 0.45)
    qt = moments(tpr, X, Y, Z, dx, (0, 2, 4))
    tp_ratio = qt[4] / qt[2]
    sph = sphere_rho(X, Y, Z, 1.5)
    qs = moments(sph, X, Y, Z, dx, (0, 2, 4))
    sph_ratio = abs(qs[2]) / abs(qs[0])
    ok7 = (ring_ratio < 0) and (tp_ratio > 0) and (sph_ratio < 1e-12)
    report("J7", "环 Q4/Q2=%.4f(<0) ; 双点=%.4f(>0, 解析 d^2=16) ; 球 |Q2/Q0|=%.2e"
           % (ring_ratio, tp_ratio, sph_ratio), ok7)

    # ---------------- 图 ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(2, 2, figsize=(10.6, 7.4))

        ic = N // 2
        ax[0, 0].imshow(rho_r[ic, :, :].T, origin="lower",
                        extent=[-L, L, -L, L], cmap="inferno")
        ax[0, 0].set_title("环管密度 y=0 切片")
        ax[0, 0].set_xlabel("x")
        ax[0, 0].set_ylabel("z")

        ax[0, 1].plot([r[0] for r in rows], [r[1] for r in rows], "o-",
                      label=r"$(Q_4/Q_2)/(-\frac{3}{4}R_c^2)$")
        ax[0, 1].plot([r[0] for r in rows], [r[2] for r in rows], "s-",
                      label=r"$(Q_6/Q_2)/(\frac{5}{8}R_c^4)$")
        ax[0, 1].axhline(1.0, color="k", ls="--", lw=1)
        ax[0, 1].set_xlabel("宽度 w")
        ax[0, 1].set_ylabel("对薄环解析的比值")
        ax[0, 1].set_title("宽度收敛")
        ax[0, 1].legend(fontsize=8)

        Rc = 4.0
        rho_axis = np.hypot(X[:, ic, ic], np.zeros_like(X[:, ic, ic]))
        line, = ax[1, 0].plot(np.linspace(-L, L, N), rho_r[:, ic, ic], lw=1.4,
                              label="环 (y=z=0)")
        ax[1, 0].plot(np.linspace(-L, L, N), tpr[:, ic, ic], lw=1.4, label="双点")
        ax[1, 0].plot(np.linspace(-L, L, N), sph[:, ic, ic], lw=1.4, label="球")
        ax[1, 0].set_xlabel("x")
        ax[1, 0].set_ylabel(r"$\rho_E$")
        ax[1, 0].set_title("三种形态的源剖面")
        ax[1, 0].legend(fontsize=8)

        labels = ["环", "双点", "球"]
        vals = [ring_ratio, tp_ratio, sph_ratio]
        ax[1, 1].bar(labels, vals, width=0.5)
        ax[1, 1].axhline(0.0, color="k", lw=0.8)
        ax[1, 1].set_ylabel(r"$Q_4/Q_2$")
        ax[1, 1].set_title("形态签名：环负、双点正、球零")

        for a_ in ax.ravel():
            a_.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig("images/p1406_angular_content.png", dpi=150)
        print("figure saved: images/p1406_angular_content.png")
    except Exception as exc:
        print("plot skipped: %s" % exc)

    print("-" * 78)
    print("薄环解析：Q4/Q2 = -3/4 Rc^2 = %.4f ; Q6/Q2 = 5/8 Rc^4 = %.4f"
          % (target4, target6))
    print("FAILED: %s" % (FAIL if FAIL else "none"))
    print("=" * 78)


if __name__ == "__main__":
    main()
