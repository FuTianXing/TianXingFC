#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 979 号：注入-扩散平衡的空间侧。

判据 S1 至 S6，设计与理论期望见
内部草稿/判据设计-注入-扩散平衡的空间侧：稳态两条路径、幂律涌现与三替身（第979号）.md

连续期望：kappa * lap(theta) + J * delta = 0
  三维开边界 theta = J/(4 pi kappa r)
  一维笛卡尔 theta = J/(2 kappa) |x|
  二维 theta = -(J/(2 pi kappa)) ln r + C
  加质量项后远场指数衰减；扩散系数随半径变时幂指数随算子改变。
"""
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

KAPPA = 1.0
JSRC = 1.0
RBOX = 400.0

FAIL = []


def thomas(a, b, c, d):
    """三对角求解：a 下对角（a[0] 不用），b 对角，c 上对角（c[-1] 不用）。"""
    n = b.size
    cp = np.empty(n)
    dp = np.empty(n)
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for i in range(1, n):
        m = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / m if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) / m
    x = np.empty(n)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def radial_system(N, kappa, J, R, r_shell=None, r_uniform=None, m2=0.0, varying=False):
    """一维球对称有限体积的三对角矩阵与右端。"""
    h = R / N
    idx = np.arange(N, dtype=float)
    rf = (idx + 1.0) * h
    rc = (idx + 0.5) * h
    A_up = 4.0 * np.pi * rf ** 2
    A_dn = np.concatenate(([0.0], A_up[:-1]))
    V = (4.0 * np.pi / 3.0) * (rf ** 3 - np.concatenate(([0.0], rf[:-1] ** 3)))

    D_up = np.ones(N)
    if varying:
        D_up = rf / rf[0]
    D_dn = np.concatenate(([D_up[0]], D_up[:-1]))

    Ji = np.zeros(N)
    if r_shell is not None:
        mask = (rc >= r_shell) & (rc < r_shell + h)
        if not mask.any():
            raise ValueError("shell radius not on grid")
        Ji[mask] = J / mask.sum()
    elif r_uniform is not None:
        mask = rc <= r_uniform
        Ji[mask] = J / mask.sum()
    else:
        Ji[0] = J

    diag = kappa * (D_up * A_up + D_dn * A_dn) + h * kappa * m2 * V
    upper = -kappa * D_up * A_up
    lower = -kappa * D_dn * A_dn
    rhs = h * Ji
    return rc, lower, diag, upper, rhs


def radial_solve(N, kappa=KAPPA, J=JSRC, R=RBOX, **kw):
    rc, lower, diag, upper, rhs = radial_system(N, kappa, J, R, **kw)
    return rc, thomas(lower, diag, upper, rhs)


def radial_evolve(N, R=100.0, kappa=KAPPA, J=JSRC, nsteps=3000, cfl=1000.0):
    """后向欧拉演化到稳态；cfl 只影响瞬态，不影响稳态。"""
    h = R / N
    rc, lower, diag, upper, rhs0 = radial_system(N, kappa, J, R)
    idx = np.arange(N, dtype=float)
    rf = (idx + 1.0) * h
    A_up = 4.0 * np.pi * rf ** 2
    A_dn = np.concatenate(([0.0], A_up[:-1]))
    V = (4.0 * np.pi / 3.0) * (rf ** 3 - np.concatenate(([0.0], rf[:-1] ** 3)))
    dt = cfl * h * h / kappa
    src = np.zeros(N)
    src[0] = J / V[0]
    m_diag = 1.0 + dt * kappa * (A_up + A_dn) / (h * V)
    m_up = -dt * kappa * A_up / (h * V)
    m_low = -dt * kappa * A_dn / (h * V)
    theta = np.zeros(N)
    resid = np.inf
    for _ in range(nsteps):
        rhs = theta + dt * src
        new = thomas(m_low, m_diag, m_up, rhs)
        resid = np.max(np.abs(new - theta)) / max(np.max(np.abs(new)), 1e-300)
        theta = new
        if resid < 1e-14:
            break
    return rc, theta, resid, dt


def q_ratio(rc, theta, kappa, J, R, lo, hi):
    """三维判据量：4 pi kappa theta r / [J (1 - r/R)]。"""
    mask = (rc >= lo) & (rc <= hi)
    return 4.0 * np.pi * kappa * theta[mask] * rc[mask] / (J * (1.0 - rc[mask] / R))


def loglog_slope(r, f, lo, hi):
    mask = (r >= lo) & (r <= hi) & (f > 0)
    return np.polyfit(np.log(r[mask]), np.log(f[mask]), 1)[0]


def cart1d(N, half, kappa, J):
    """一维笛卡尔：稳态 theta = J/(2 kappa) |x|，源在中心，两侧各出一半。"""
    h = 2.0 * half / N
    x = -half + (np.arange(N) + 0.5) * h
    diag = 2.0 * kappa * np.ones(N) / h
    off = -kappa * np.ones(N) / h
    rhs = np.zeros(N)
    ic = N // 2
    rhs[ic] = J
    theta = thomas(np.concatenate(([0.0], off[:-1])), diag,
                   np.concatenate((off[1:], [0.0])), rhs)
    return x, theta


def cart2d_make(N, half, kappa, J):
    """二维笛卡尔：稳态 theta = -(J/(2 pi kappa)) ln r + C。"""
    h = 2.0 * half / N
    xs = -half + (np.arange(N) + 0.5) * h
    X, Y = np.meshgrid(xs, xs)
    main = 4.0 * kappa / h * np.ones(N * N)
    off1 = -kappa / h * np.ones(N * N - 1)
    for i in range(1, N):
        off1[i * N - 1] = 0.0
    offN = -kappa / h * np.ones(N * N - N)
    A = diags([off1, main, off1], [-1, 0, 1]) + diags([offN, offN], [-N, N])
    rhs = np.zeros(N * N)
    ic = (N // 2) * N + (N // 2)
    rhs[ic] = J
    theta = spsolve(A.tocsr(), rhs).reshape(N, N)
    return X, Y, theta


def report(tag, value, ok):
    print("[%s] %-5s %s" % ("PASS" if ok else "FAIL", tag, value))
    if not ok:
        FAIL.append(tag)


def main():
    print("=" * 78)
    print("第 979 号：注入-扩散平衡的空间侧（kappa=%.3f, J=%.3f）" % (KAPPA, JSRC))
    print("=" * 78)

    # S1 稳态两条独立路径
    rc_d, th_d = radial_solve(200, R=100.0)
    rc_e, th_e, resid, dt = radial_evolve(200, R=100.0, nsteps=4000, cfl=1000.0)
    s1 = np.max(np.abs(th_e - th_d)) / np.max(np.abs(th_d))
    report("S1", "direct vs backward-Euler rel=%.3e resid=%.2e dt=%.2e" % (s1, resid, dt), s1 < 1e-9)

    # S2 三维点源的幂律与幅度
    rc, th = radial_solve(40000, R=RBOX)
    q = q_ratio(rc, th, KAPPA, JSRC, RBOX, 10.0, 100.0)
    d2 = np.max(np.abs(q - 1.0))
    report("S2", "max|Q-1| on r in [10,100] = %.3e (mean Q=%.6f)" % (d2, q.mean()), d2 < 1e-3)

    # S3 收敛阶
    errs = []
    r_probe = 2.0
    for h in [0.04, 0.02, 0.01]:
        N = int(round(RBOX / h))
        rr, tt = radial_solve(N, R=RBOX)
        val = np.interp(r_probe, rr, tt)
        exact = JSRC / (4.0 * np.pi * KAPPA) * (1.0 / r_probe - 1.0 / RBOX)
        errs.append(abs(val - exact))
    orders = [np.log2(errs[i] / errs[i + 1]) for i in range(2)]
    ord_ok = all(1.9 <= o <= 2.1 for o in orders)
    report("S3", "errors=%s orders=%s" % (["%.2e" % e for e in errs], ["%.3f" % o for o in orders]), ord_ok)

    # S4 配平率标度
    _, th_j = radial_solve(40000, kappa=KAPPA, J=2.0, R=RBOX)
    _, th_k = radial_solve(40000, kappa=2.0 * KAPPA, J=JSRC, R=RBOX)
    ratio_j = th_j[0] / th[0]
    ratio_k = th_k[0] / th[0]
    s4 = max(abs(ratio_j - 2.0), abs(ratio_k - 0.5))
    report("S4", "theta(2J)/theta(J)=%.12f theta(2k)/theta(k)=%.12f" % (ratio_j, ratio_k), s4 < 1e-12)

    # S5 维度阶梯
    x, th1 = cart1d(4000, 200.0, KAPPA, JSRC)
    mask = (np.abs(x) >= 10.0) & (np.abs(x) <= 100.0)
    slope1 = np.polyfit(np.abs(x[mask]), th1[mask], 1)[0]
    r1 = -slope1 / (JSRC / (2.0 * KAPPA))
    report("S5a", "1D -dtheta/d|x| ratio = %.6f (expect 1)" % r1, 0.99 <= r1 <= 1.01)

    N2 = 161
    X, Y, th2 = cart2d_make(N2, 80.0, KAPPA, JSRC)
    Rr = np.sqrt(X ** 2 + Y ** 2)
    ic = N2 // 2
    rad = Rr[ic, ic:]
    prof = th2[ic, ic:]
    m2d = (rad >= 3.0) & (rad <= 30.0)
    sl2 = np.polyfit(np.log(rad[m2d]), prof[m2d], 1)[0]
    r2 = sl2 / (-JSRC / (2.0 * np.pi * KAPPA))
    report("S5b", "2D dtheta/dlnr ratio = %.6f (expect 1)" % r2, 0.99 <= r2 <= 1.01)

    r3 = q.mean()
    report("S5c", "3D theta*r ratio = %.6f (expect 1)" % r3, 0.99 <= r3 <= 1.01)

    # S6 三替身
    rc_s, th_s = radial_solve(40000, R=RBOX, r_shell=50.0)
    p_in = loglog_slope(rc_s, th_s, 5.0, 40.0)
    report("S6a", "shell-source inner loglog slope=%.4f (expect ~0)" % p_in, abs(p_in) < 0.05)

    rc_y, th_y = radial_solve(40000, R=RBOX, m2=0.01)
    qy = 4.0 * np.pi * KAPPA * th_y * rc_y / JSRC
    ratio_y = np.interp(60.0, rc_y, qy) / np.interp(30.0, rc_y, qy)
    report("S6b", "Yukawa q(60)/q(30)=%.4f (expect <<1)" % ratio_y, ratio_y < 0.5)

    rc_v, th_v = radial_solve(40000, R=RBOX, varying=True)
    p_v = loglog_slope(rc_v, th_v, 10.0, 100.0)
    report("S6c", "varying-D far slope=%.4f (expect -2, i.e. |p+1|=1)" % p_v, abs(p_v + 1.0) > 0.5)

    # 附加读数
    print("-" * 78)
    print("S2 profile (r, theta, 4pi*kappa*theta*r/J):")
    for rp in [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]:
        v = np.interp(rp, rc, th)
        print("   r=%7.2f  theta=%.6e  scaled=%.6f" % (rp, v, v * rp * 4 * np.pi * KAPPA / JSRC))
    print("S5b 2D fit: slope=%.6e expected=%.6e" % (sl2, -JSRC / (2 * np.pi * KAPPA)))
    print("S5a 1D slope=%.6e expected=%.6e" % (slope1, JSRC / (2 * KAPPA)))
    print("-" * 78)
    print("FAILED: %s" % (FAIL if FAIL else "none"))
    print("=" * 78)

    # ---- 图 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 2, figsize=(11.0, 7.6))
        step = 40
        rp = np.logspace(np.log10(0.3), np.log10(150.0), 300)
        ana = JSRC / (4.0 * np.pi * KAPPA) * (1.0 / rp - 1.0 / RBOX)
        ax[0, 0].loglog(rc[::step], th[::step], ".", ms=1.5, label="finite volume N=40000")
        ax[0, 0].loglog(rp, ana, "-", lw=1.0, label="analytic")
        ax[0, 0].set_xlabel("r"); ax[0, 0].set_ylabel("theta")
        ax[0, 0].set_title("(a) 3D point source: profile")
        ax[0, 0].legend(fontsize=8)

        m = (rc >= 1.0) & (rc <= 150.0)
        ax[0, 1].semilogx(rc[m], 4.0 * np.pi * KAPPA * th[m] * rc[m] / (JSRC * (1.0 - rc[m] / RBOX)), lw=1.5)
        ax[0, 1].axhline(1.0, color="k", ls="--", lw=0.8)
        ax[0, 1].set_ylim(0.90, 1.01)
        ax[0, 1].set_xlabel("r"); ax[0, 1].set_ylabel(r"$4\pi\kappa\theta r/[J(1-r/R)]$")
        ax[0, 1].set_title("(b) S2: shape is the Green function")

        ax[1, 0].bar(["1D", "2D", "3D"], [r1, r2, r3], width=0.5)
        ax[1, 0].axhline(1.0, color="k", ls="--", lw=0.8)
        ax[1, 0].set_ylim(0.90, 1.05)
        ax[1, 0].set_title("(c) S5: dimension ladder (ratio to analytic)")

        ax[1, 1].loglog(rc[::step], th[::step], lw=1.5, label="point source")
        ax[1, 1].loglog(rc_s[::step], th_s[::step], lw=1.2, label="shell R0=50")
        ax[1, 1].loglog(rc_y[::step], th_y[::step], lw=1.2, label="Yukawa m=0.1")
        ax[1, 1].loglog(rc_v[::step], th_v[::step], lw=1.2, label="D ~ r")
        ax[1, 1].set_xlabel("r"); ax[1, 1].set_ylabel("theta")
        ax[1, 1].set_title("(d) S6: three proxies must change shape")
        ax[1, 1].legend(fontsize=7)
        for a in ax.ravel():
            a.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig("images/p979_injection_diffusion.png", dpi=150)
        print("figure saved: images/p979_injection_diffusion.png")
    except Exception as exc:
        print("plot skipped: %s" % exc)


if __name__ == "__main__":
    main()
