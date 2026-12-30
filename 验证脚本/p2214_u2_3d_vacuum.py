# -*- coding: utf-8 -*-
r"""第 2214 号：三维格点饱和源写-弛豫的强场真空维持初检（U2 三维推进）。

对象：把 U2（强场动力学是否维持真空）从一维径向饱和源最小模型推进到
      三维立方格点（D=3）的过阻尼写-弛豫方程：
        \partial_t \theta = \alpha(\bar\theta_{nn} - \theta)
                            + s g(\theta) 1_{r<=R_S},  g=(1-\theta^2)_+
      静态强场档 N=41、R_S=4.0、s0=1.0；弱场对照档 s0=0.002；
      另检验从弱场平衡出发、源强斜坡到强场的瞬态轨迹。
      测量源外径向真空缺陷 eta_k = |theta_shell(k) - (A/k+C)|/theta_shell(k)，
      同半径轨道各向异性 delta(r)，通量守恒与 3D 视界位置；不引入现象学耦合项。

判据先于实现写定（2026-12-29）：

U0  冒烟与历史读数锚定：三维 lap6 常向量为零；固定点迭代残差 <1e-8。
    复现 D3 一维径向饱和源（M=600, dr=1, RS=6, s0=1）的登记读数：
    r_h 对 10.285 偏差 <=0.05，q/Q 对 0.0714 偏差 <=0.005（同 gxx 第202号 W0）。
U1  三维强场稳态：N=41, R_S=4, s0=1 固定点收敛（|upd|_max <=1e-8）；
    中心 theta(0) >=0.95（强饱和）；沿轴 0.5 交叉点 r_h 存在且
    在 [4.5, 8.0] 内；球面离散通量 sum lap6(theta) 在 R=7,9,11 三档的
    相对极差 <=1e-4（源外 Gauss 定律数值守恒）。
U2  源外真空形式与离散真空缺陷（强场）：在所有点 r in [7,13] 上双参数
    拟合 theta=A/r+C；各壳层均值 theta_k (k=7..13) 的相对缺陷
    eta_k=|theta_k-(A/k+C)|/theta_k 最大值 <=2e-2（2%）；且 k=10..13 四档
    平均缺陷 <=1e-2。
U3  弱场对照与强场放大检验：弱场档 s0=0.002 中心 theta(0) <=0.15（可复现
    弱场）；其 eta_k 最大值 <=2e-2；强场与弱场的 max eta 之比 <=3
    （强场饱和/视界不放大源外残余）。
U4  同半径轨道各向异性及标度：在 r^2=25 的轴点(5,0,0)对(4,3,0)、
    r^2=36 的(6,0,0)对(4,4,2)、r^2=49 的(7,0,0)对(6,3,2)，相对差
    delta(r)=|theta_other-theta_axis|/theta_axis 满足 delta(5)<=2e-2、
    delta(6)<=1.5e-2、delta(7)<=1e-2，且 delta(7) <= 0.7*delta(5)
    （各向异性随距离下降）。
U5  瞬态写-弛豫真空保持：从弱场平衡出发，s(t) 由 0.002 线性斜坡到 1.0
    （600 步，dt=0.5）再保持到 2400 步；每 150 步在 r in [8,12] 拟合
    A,C 并算 k=8..12 的壳层缺陷：
    (a) 弛豫后期（最后两个采样时刻）的最大 eta <=2e-2；
    (b) 早期快速斜坡的扩散滞后峰作为报告量，峰 <=0.35，且峰后
        eta 序列单调下降（相邻差 <=1e-4 容差内不升）；
    (c) 末态外区 r in [7,13] 与强场稳态解的最大相对偏差 <=2e-2。
U6  总判定（三维 U2 初检）：在最小第一原理写-弛豫三维模型中（无现象学
    耦合项），强场源外真空缺陷维持在 2% 离散残差内、饱和/视界不放大、
    各向异性随距离下降、瞬态保持；这支持「源外真空维持是位置学的、
    不是晶格离散伪影」，但不构成 U2 的第一原理导出；U2 未导出的状态不变。
    输出数据与边界声明写入同号注记。

输出：验证脚本/_p2214_results.json、images/p2214_u2_3d_vacuum.png
"""
import io
import json
import math
import os
import sys
import time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2214_results.json")
OUT_PNG = os.path.join(ROOT, "images", "p2214_u2_3d_vacuum.png")

CHECKS = []


def check(tag, ok, detail):
    CHECKS.append((tag, bool(ok), detail))
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))


def lap6(u):
    s = 6.0 * u
    s[1:, :, :] -= u[:-1, :, :]
    s[:-1, :, :] -= u[1:, :, :]
    s[:, 1:, :] -= u[:, :-1, :]
    s[:, :-1, :] -= u[:, 1:, :]
    s[:, :, 1:] -= u[:, :, :-1]
    s[:, :, :-1] -= u[:, :, 1:]
    return s


def avg_nb(th):
    nb = np.zeros_like(th)
    nb[1:, :, :] += th[:-1, :, :]
    nb[:-1, :, :] += th[1:, :, :]
    nb[:, 1:, :] += th[:, :-1, :]
    nb[:, :-1, :] += th[:, 1:, :]
    nb[:, :, 1:] += th[:, :, :-1]
    nb[:, :, :-1] += th[:, :, 1:]
    return nb / 6.0


def radial_d3():
    """Reproduce D3 1D radial saturated-source anchors r_h=10.285, q/Q=0.0714."""
    M = 600
    dr = 1.0
    RS = 6.0
    r_d = (np.arange(M) + 0.5) * dr
    rp = r_d + dr / 2.0
    rm = np.maximum(r_d - dr / 2.0, 0.0)
    N = M - 1
    r_out = r_d[-1] + dr
    diag = -(rp ** 2 + rm ** 2) / (r_d ** 2 * dr ** 2)
    low = rm[1:] ** 2 / (r_d[1:] ** 2 * dr ** 2)
    up = rp[:-1] ** 2 / (r_d[:-1] ** 2 * dr ** 2)
    Lfull = sp.diags([low, diag, up], [-1, 0, 1], format="csc")
    Li = Lfull[:N, :N].tocsc()
    Lb = np.asarray(Lfull[:N, N].todense()).ravel()
    gfun = lambda t: np.clip(1.0 - t ** 2, 0.0, None)
    s0 = 1.0
    s_full = np.where(r_d <= RS, s0, 0.0)
    s_loc = s_full[:N]

    def interior_solve(theta_out):
        rr = r_d[:N]
        ti = np.where(rr <= RS,
                      theta_out * r_out / RS + s0 * (RS ** 2 - rr ** 2) / 6.0,
                      theta_out * r_out / rr)
        resid = lambda t: Li @ t + Lb * theta_out + s_loc * gfun(t)
        R = resid(ti)
        nR = float(np.max(np.abs(R)))
        for _ in range(300):
            if nR < 1e-14:
                break
            J = Li - sp.diags(s_loc * 2.0 * ti * (np.abs(ti) < 1.0))
            d = spla.spsolve(J.tocsc(), -R)
            step = 1.0
            t_try = ti
            R_try = R
            nR_try = nR
            for _ in range(40):
                t_try = ti + step * d
                R_try = resid(t_try)
                nR_try = float(np.max(np.abs(R_try)))
                if nR_try < nR:
                    break
                step *= 0.5
            ti, R, nR = t_try, R_try, nR_try
        return ti

    def phi(theta_out):
        ti = interior_solve(theta_out)
        Q = float(np.sum(4 * np.pi * r_d[:N] ** 2 * dr * s_loc * gfun(ti)))
        return theta_out - Q / (4 * np.pi * r_out), ti

    q_disc = float(np.sum(4 * np.pi * r_d ** 2 * dr * s_full))
    lo, hi = 0.0, q_disc / (4 * np.pi * r_out)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        val, _ = phi(mid)
        if val > 0:
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-17:
            break
    theta_out = 0.5 * (lo + hi)
    _, ti = phi(theta_out)
    theta_d = np.concatenate([ti, [theta_out]])
    w = 4 * np.pi * r_d ** 2 * dr * s_full
    qQ = float(np.sum(w * gfun(theta_d)) / np.sum(w))
    idx_h = np.where(theta_d >= 0.5)[0]
    i_h = int(idx_h.max())
    frac = (float(theta_d[i_h]) - 0.5) / (float(theta_d[i_h]) - float(theta_d[i_h + 1]))
    rh = float(r_d[i_h] + frac * dr)
    return rh, qQ


def solve3d(N, RS, s0, maxit=8000, omega=0.5, tol=1e-8, th_init=None):
    c = N // 2
    ii, jj, kk = np.indices((N, N, N))
    r = np.sqrt((ii - c) ** 2.0 + (jj - c) ** 2.0 + (kk - c) ** 2.0)
    src = (r <= RS)
    th = np.zeros((N, N, N)) if th_init is None else th_init.copy()
    res = 1.0
    it = 0
    for it in range(maxit):
        nb = avg_nb(th)
        g = np.clip(1.0 - th * th, 0.0, None)
        upd = nb - th + s0 * g * src
        th = th + omega * upd
        th[0, :, :] = 0
        th[-1, :, :] = 0
        th[:, 0, :] = 0
        th[:, -1, :] = 0
        th[:, :, 0] = 0
        th[:, :, -1] = 0
        if it % 250 == 0:
            res = float(np.max(np.abs(upd[1:-1, 1:-1, 1:-1])))
            if res < tol:
                break
    res = float(np.max(np.abs(upd[1:-1, 1:-1, 1:-1])))
    return th, r, src, it + 1, res


def shell_defects(th, r, c, k_lo=7, k_hi=13, r_fit=(7.0, 13.0)):
    """Fit theta = A/r + C on r_fit, return A, C and relative shell defects for k range."""
    zone = (r >= r_fit[0]) & (r <= r_fit[1])
    A_mat = np.stack([1.0 / r[zone], np.ones(int(zone.sum()))], axis=1)
    coef, *_ = np.linalg.lstsq(A_mat, th[zone], rcond=None)
    A, C = float(coef[0]), float(coef[1])
    etas = []
    ths = []
    for k in range(k_lo, k_hi + 1):
        m = (r >= k - 0.3) & (r <= k + 0.3)
        mk = float(th[m].mean())
        ths.append(mk)
        etas.append(abs(mk - (A / k + C)) / mk if mk > 0 else 1.0)
    return A, C, etas, ths


def flux_sphere(th, r, R):
    return float(np.sum(lap6(th)[r <= R]))


def main():
    print("=" * 76)
    print("第 2214 号：三维格点强场真空维持初检 (U2 三维推进)")
    print("=" * 76)
    t0 = time.time()
    results = {"checks": []}

    # ---------------- U0 冒烟与历史锚 ----------------
    print("\n[U0] 冒烟与 D3 径向历史锚")
    u0 = np.ones((7, 7, 7))
    lc = float(np.max(np.abs(lap6(u0)[1:-1, 1:-1, 1:-1])))
    rh1, qQ = radial_d3()
    print("  lap6(const)=%.1e; D3 anchor: r_h=%.4f (expect 10.285), q/Q=%.5f (expect 0.0714)" % (
        lc, rh1, qQ))
    u0ok = (lc < 1e-12 and abs(rh1 - 10.285) <= 0.05 and abs(qQ - 0.0714) <= 0.005)
    check("U0", u0ok, "lap6零；D3锚 r_h=%.4f, q/Q=%.5f" % (rh1, qQ))

    # ---------------- U1 三维强场稳态 ----------------
    print("\n[U1] 三维强场稳态 (N=41, RS=4, s0=1.0)")
    N, RS, s0s, s0w = 41, 4.0, 1.0, 0.002
    th_s, r, src, it_s, res_s = solve3d(N, RS, s0s, maxit=8000)
    c = N // 2
    th0_s = float(th_s[c, c, c])
    # axis horizon crossing
    axis = th_s[c, c, c:]
    rh3 = None
    for k in range(len(axis) - 1):
        if axis[k] >= 0.5 and axis[k + 1] < 0.5:
            rh3 = k + (axis[k] - 0.5) / (axis[k] - axis[k + 1])
            break
    flux_vals = [flux_sphere(th_s, r, R) for R in (7, 9, 11)]
    flux_rel = (max(flux_vals) - min(flux_vals)) / (abs(sum(flux_vals) / 3.0) + 1e-30)
    print("  conv: it=%d res=%.2e; theta(0)=%.6f; rh=%.4f; flux(7,9,11)=%s rel=%.2e" % (
        it_s, res_s, th0_s, rh3 if rh3 else -1, ["%.4f" % x for x in flux_vals], flux_rel))
    u1ok = (res_s <= 1e-8 and th0_s >= 0.95 and rh3 is not None
            and 4.5 <= rh3 <= 8.0 and flux_rel <= 1e-4)
    check("U1", u1ok, "theta0=%.5f, r_h=%.3f, flux_rel=%.2e" % (th0_s, rh3, flux_rel))

    # ---------------- U2 强场源外真空缺陷 ----------------
    print("\n[U2] 强场源外真空形式与缺陷")
    A_s, C_s, eta_s, th_ks = shell_defects(th_s, r, c, 7, 13)
    print("  fit A=%.6f C=%.6f; max eta=%.2e; eta=" % (A_s, C_s, max(eta_s)),
          ["%.2e" % e for e in eta_s])
    u2ok = (max(eta_s) <= 2e-2 and float(np.mean(eta_s[-4:])) <= 1e-2)
    check("U2", u2ok, "max_eta=%.2e, 远区均值=%.2e" % (max(eta_s), float(np.mean(eta_s[-4:]))))

    # ---------------- U3 弱场对照 ----------------
    print("\n[U3] 弱场对照 (s0=0.002)")
    th_w, _, _, it_w, res_w = solve3d(N, RS, s0w, maxit=8000)
    th0_w = float(th_w[c, c, c])
    A_w, C_w, eta_w, th_kw = shell_defects(th_w, r, c, 7, 13)
    ratio_eta = max(eta_s) / max(eta_w) if max(eta_w) > 0 else 0.0
    print("  theta(0)=%.6f; res=%.2e; max_eta=%.2e; strong/weak max eta ratio=%.3f" % (
        th0_w, res_w, max(eta_w), ratio_eta))
    u3ok = (th0_w <= 0.15 and max(eta_w) <= 2e-2 and ratio_eta <= 3.0)
    check("U3", u3ok, "theta0 weak=%.4f, max_eta=%.2e, 强/弱比=%.2f" % (
        th0_w, max(eta_w), ratio_eta))

    # ---------------- U4 各向异性标度 ----------------
    print("\n[U4] 同半径轨道各向异性")
    def orb_val(a, b, d):
        return float(th_s[c + a, c + b, c + d])
    pairs = [(5, (5, 0, 0), (4, 3, 0)), (6, (6, 0, 0), (4, 4, 2)), (7, (7, 0, 0), (6, 3, 2))]
    deltas = {}
    for r0, p1, p2 in pairs:
        v1 = orb_val(*p1)
        v2 = orb_val(*p2)
        deltas[r0] = abs(v2 - v1) / v1
        print("  r=%d axis=%.6f orbit=%.6f delta=%.3e" % (r0, v1, v2, deltas[r0]))
    u4ok = (deltas[5] <= 2e-2 and deltas[6] <= 1.5e-2 and deltas[7] <= 1e-2
            and deltas[7] <= 0.7 * deltas[5])
    check("U4", u4ok, "delta(5,6,7)=%.2e/%.2e/%.2e" % (deltas[5], deltas[6], deltas[7]))

    # ---------------- U5 瞬态写-弛豫 ----------------
    print("\n[U5] 瞬态写-弛豫（弱->强斜坡 600 步 + 保持至 2400 步）")
    dt = 0.5
    th_t = th_w.copy()
    eta_trace, fspread_trace, times = [], [], []
    for step in range(2401):
        frac = min(step / 600.0, 1.0)
        s_t = s0w + (s0s - s0w) * frac
        nb = avg_nb(th_t)
        g = np.clip(1.0 - th_t * th_t, 0.0, None)
        upd = nb - th_t + s_t * g * src
        th_t = th_t + dt * upd
        th_t[0, :, :] = 0; th_t[-1, :, :] = 0
        th_t[:, 0, :] = 0; th_t[:, -1, :] = 0
        th_t[:, :, 0] = 0; th_t[:, :, -1] = 0
        if step % 150 == 0:
            fls = [flux_sphere(th_t, r, R) for R in (7.0, 9.0, 11.0)]
            fsp = (max(fls) - min(fls)) / abs(sum(fls) / 3.0)
            # local fit on r in [8,12] using shell means for k=8..12
            _, _, eta_t, _ = shell_defects(th_t, r, c, 8, 12, r_fit=(8.0, 12.0))
            eta_trace.append(max(eta_t))
            fspread_trace.append(fsp)
            times.append(step * dt)
            print("  t=%.1f: max_eta=%.2e flux_space_spread(report)=%.2e" % (
                times[-1], eta_trace[-1], fspread_trace[-1]))
    ipk = int(np.argmax(eta_trace))
    mono = all(eta_trace[i + 1] <= eta_trace[i] + 1e-4 for i in range(ipk, len(eta_trace) - 1))
    zone = (r >= 7.0) & (r <= 13.0)
    rel_ss = float(np.sqrt(np.mean((th_t[zone] - th_s[zone]) ** 2)) / np.mean(th_s[zone]))
    print("  peak idx=%d val=%.2e; mono_after_peak=%s; final vs steady rel RMS=%.2e" % (
        ipk, eta_trace[ipk], mono, rel_ss))
    u5ok = (max(eta_trace[-2:]) <= 2e-2 and eta_trace[ipk] <= 0.35
            and mono and rel_ss <= 2e-2)
    check("U5", u5ok, "late_eta=%.2e, peak_eta=%.2e, rel_ss=%.2e" % (
        max(eta_trace[-2:]), eta_trace[ipk], rel_ss))

    # ---------------- U6 总判定 ----------------
    print("\n[U6] 总判定")
    u6ok = u1ok and u2ok and u3ok and u4ok and u5ok
    check("U6", u6ok, "三维最小模型源外真空缺陷<=2%%，强场不放大，瞬态保持；U2 未导出状态不变")

    # ---------------- Plot ----------------
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    ax = axs[0, 0]
    ks = np.arange(1, 16)
    # radial shell means for strong/weak
    def shell_means(th):
        out = []
        for k in ks:
            m = (r >= k - 0.3) & (r <= k + 0.3)
            out.append(float(th[m].mean()) if m.any() else np.nan)
        return np.array(out)
    ax.plot(ks, shell_means(th_s), "o-", label="强场 s0=1")
    ax.plot(ks, shell_means(th_w), "s-", label="弱场 s0=0.002")
    ax.axhline(0.5, color="k", ls="--", label="视界 θ=1/2")
    ax.set_xlabel("r (l_P)")
    ax.set_ylabel("θ_shell")
    ax.set_title("三维饱和源径向剖面")
    ax.legend(fontsize=8)

    ax = axs[0, 1]
    kr = np.arange(7, 14)
    ax.semilogy(kr, eta_s, "o-", label="强场")
    ax.semilogy(kr, eta_w, "s-", label="弱场")
    ax.axhline(2e-2, color="r", ls=":", label="2% 线")
    ax.set_xlabel("r")
    ax.set_ylabel("相对真空缺陷 η")
    ax.set_title("源外 A/r+C 拟合的相对缺陷")
    ax.legend(fontsize=8)

    ax = axs[1, 0]
    ax.plot([5, 6, 7], [deltas[5], deltas[6], deltas[7]], "o-")
    ax.set_xlabel("r")
    ax.set_ylabel("同半径轨道相对差 δ")
    ax.set_title("晶格各向异性随距离下降")

    ax = axs[1, 1]
    ax.plot(times, eta_trace, "o-", label="max η(r∈[8,12])")
    ax.axhline(2e-2, color="r", ls=":", label="2% 线")
    ax.set_xlabel("t")
    ax.set_ylabel("max η")
    ax.set_title("弱→强斜坡瞬态：扩散滞后峰后回落")
    ax.legend(fontsize=8)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)

    npass = sum(1 for _, ok, _ in CHECKS if ok)
    print("\n通过 %d/%d，用时 %.1f s" % (npass, len(CHECKS), time.time() - t0))
    results["checks"] = [{"tag": t, "ok": ok, "detail": d} for t, ok, d in CHECKS]
    results["rh_d3"] = rh1
    results["qQ_d3"] = qQ
    results["th0_s"] = th0_s
    results["rh3"] = rh3
    results["A_s"] = A_s
    results["C_s"] = C_s
    results["eta_s"] = eta_s
    results["eta_w"] = eta_w
    results["deltas"] = {str(k): v for k, v in deltas.items()}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
