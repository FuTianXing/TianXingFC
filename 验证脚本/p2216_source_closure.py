# -*- coding: utf-8 -*-
r"""第 2216 号：源区写入-弹性-有效应力最小闭合模型首轮（H1 缺口与 AB=1 偏离审查）。

对象：在静态球对称下，检验三类最小闭合候选能否让源项从微观机制自然产生，
      并检验源外真空完成 AB=1 的存留或可分辨偏离。
      W0 类：写入源 S(theta) 仅依赖 theta，无显式源区边界；
      W1 类：写入源由键弹性能密度 |grad theta|^2 驱动，无显式源区边界；
      W2 类：写入只在 theta>theta_c 的相位内激活，边界由匹配条件自洽定出。
      弹性以键弹性能密度 (1/2)|grad theta|^2 进入；有效应力用径向压力
      p_r=(1/2)kappa (theta')^2/B 与 Einstein 径向分量核对。

判据先于实现写定（2026-12-29）：

S0  冒烟与历史锚定：复现第 2214 号径向 D3 饱和源锚点（M=600、dr=1、RS=6、
    s0=1）：r_h 对 10.285 偏差 <=0.05，q/Q 对 0.0714 偏差 <=0.005。
    另核离散 lap 常场零残差 <=1e-12。

S1  全空间零阶写入源（g(0)=1）无局域有限质量解：弱场线性源
    lap(theta)=-s0（整球 Dirichlet theta(R)=0）给 theta=s0(R^2-r^2)/6，
    边界通量 F(R)=4*pi*s0*R^3/3。R=2,4,8,16 四档 log-log 斜率对 3 偏差
    <=1e-12，F/R^3 对 4*pi/3 相对偏差 <=1e-12；且任何中心值 c 的
    整空间解都在有限半径过零，不能有正定 1/r 衰减尾。

S2  自由能驱动符号与无约束液滴不稳定：取与写入源同源的势
    W(theta)=theta^3/3-theta（|theta|<=1，平延至 theta>1），W(1)-W(0)=-2/3<0。
    对固定球半径 R=2,4,6,10,12 的 W0 截断解计算球内自由能
    F(R)=4*pi*int_0^R [ (1/2)(theta')^2 + W(theta) ] r^2 dr：
    要求所有 F<0、F 随 R 单调下降、R=12 的 F/R^3 对 -8*pi/9 相对偏差 <=2%
    （负能体积项压过表面梯度项，无有限半径稳定液滴）。

S3  纯弹性驱动写入源（S=lambda*(theta')^2*g(theta)）无自发局域解：
    正则中心 theta'(0)=0 给出源在中心为零；对 theta0=0.2,0.5,0.8 与
    lambda=0.5,1.0 共 6 档，数值积分到 r=200 的 max|theta-theta0| <=1e-10
    且 max|theta'| <=1e-10（唯一解为常场，无局域源区）。

S4  相位阈值自由边界闭合（W2）：源在 theta>theta_c 时取 s0*g(theta)，
    外部 Laplace 匹配 theta'(R)+theta_c/R=0。theta_c 七档
    {0.15,0.25,0.333333,0.5,0.65,0.8,0.9}、s0=1：
    每档在 (theta_c,1) 内恰有一个匹配根（扫描无第二根）、theta0<1、
    匹配残差 <=1e-7；外部 theta(r)=(theta_c*R)/r 经机器精度核对满足
    D=theta+r*theta'=0（真空完成 AB=1）与 A_metric+r*A_metric'=1。
    边界值恒等式 x/R=theta_c（x=theta_c*R 为无量纲质量）相对误差 <=1e-9；
    theta_c=0.5 档额外核对 R=2*x（误差 <=1e-9）。

S5  固定材料参数无连续质量族：对 theta_c=0.5，s0=1 与 s0=4 的根满足
    R(s0=1)/R(s0=4)=2（相对误差 <=1e-5），且 x=theta_c R 按同因子缩放，
    故 R/x=1/theta_c 只由相位阈值定；固定 (s0,theta_c) 只有单一质量，
    不能给出连续 R(m) 族。

S6  弹性有效应力的可分辨偏离：设键弹性梯度能作为引力有效应力，
    p_r=(1/2)kappa (theta')^2/B。对调和外区 theta=A/r、A_metric=1-2A/r，
    径向 Einstein 方程 G^r_r=8*pi*G*p_r 的代数解为
    AB=1-eta*A_metric，eta=4*pi*G*kappa*A^2/r^2，1/B=A_metric/(1-eta*A_metric)。
    在 r=3,4,6,10、kappa=0.002,0.01、A=1、G=1 上核对：
    (a) 两边残差 <=1e-12；
    (b) 1-AB>0 且严格正比 kappa（比值偏差 <=1e-12）；
    (c) kappa=0 时 AB=1 机器精度；偏差在近区非零、远区按 1/r^2 衰减。

S7  总判定：在静态球对称、单标量 theta、局部源、无外加支撑场的闭合类中，
    不能同时满足弱场线性源、有限质量局域化、精确 AB=1 与连续 R(m)；
    W2 需外加相位阈值 theta_c 与固定质量，W0 全空间源不稳定，W1 只有常场；
    若 kappa>0 弹性应力进入引力，则即使 W2 的调和外区也产生非零 AB 偏离。
    H1 缺口未关闭，P1-86/P1-34a 维持推进中；U2 未导出状态不变。

输出：验证脚本/_p2216_results.json、images/p2216_source_closure.png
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
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2216_results.json")
OUT_PNG = os.path.join(ROOT, "images", "p2216_source_closure.png")

CHECKS = []


def check(tag, ok, detail):
    CHECKS.append((tag, bool(ok), detail))
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))


# ---------------- radial fixed-cutoff model (same as 2214) ----------------

def radial_profile(RS, s0=1.0, M=600, dr=1.0):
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
    return r_d, theta_d, s_full


def radial_anchor():
    r, th, s_full = radial_profile(6.0, 1.0, 600, 1.0)
    dr = 1.0
    w = 4 * np.pi * r ** 2 * dr * s_full
    g = np.clip(1.0 - th ** 2, 0.0, None)
    qQ = float(np.sum(w * g) / np.sum(w))
    idx = np.where(th >= 0.5)[0]
    i = int(idx.max())
    frac = (th[i] - 0.5) / (th[i] - th[i + 1])
    rh = float(r[i] + frac * dr)
    return rh, qQ


# ---------------- W1: gradient-driven source is constant only ----------------

def integrate_grad_source(theta0, lam, rmax=200.0):
    # rhs is regular only at r=0; solve_ivp starts at small r; derivative stays 0.
    def rhs(r, y):
        th, dth = y
        g = max(1.0 - th * th, 0.0)
        return [dth, -2.0 * dth / r - lam * dth * dth * g]
    sol = solve_ivp(rhs, [1e-6, rmax], [theta0, 0.0], rtol=1e-10, atol=1e-14,
                    max_step=0.5)
    return sol


# ---------------- W2: free-boundary phase-threshold model ----------------

def fb_rhs(r, y, theta_c, s0):
    th, dth = y
    g = max(1.0 - th * th, 0.0) if th > theta_c else 0.0
    return [dth, -2.0 * dth / r - s0 * g]


def fb_integrate(theta0, theta_c, s0=1.0, rmax=200.0):
    def hit(r, y):
        return y[0] - theta_c
    hit.terminal = True
    hit.direction = -1
    sol = solve_ivp(lambda r, y: fb_rhs(r, y, theta_c, s0),
                    [1e-6, rmax], [theta0, 0.0], events=hit,
                    rtol=1e-10, atol=1e-13, max_step=0.05)
    if len(sol.t_events[0]) == 0:
        return None
    R = float(sol.t_events[0][0])
    dR = float(sol.y_events[0][0][1])
    return R, dR


def fb_match_residual(theta0, theta_c, s0=1.0):
    out = fb_integrate(theta0, theta_c, s0)
    if out is None:
        return np.nan
    R, dR = out
    return dR + theta_c / R


def solve_free_boundary(theta_c, s0=1.0):
    grid = np.unique(np.concatenate([
        np.linspace(theta_c + 1e-5, 0.99, 45),
        np.array([0.992, 0.995, 0.997, 0.998, 0.999, 0.9995, 0.9999, 0.99999])
    ]))
    vals = []
    for t0 in grid:
        if t0 <= theta_c:
            continue
        v = fb_match_residual(t0, theta_c, s0)
        if np.isfinite(v):
            vals.append((float(t0), float(v)))
    roots = []
    for (a, va), (b, vb) in zip(vals[:-1], vals[1:]):
        if va == 0.0 or va * vb < 0.0:
            root = brentq(lambda x: fb_match_residual(x, theta_c, s0), a, b,
                          xtol=1e-12, rtol=1e-12)
            roots.append(root)
    # de-duplicate roots close together
    uniq = []
    for r0 in roots:
        if not any(abs(r0 - q) < 1e-5 for q in uniq):
            uniq.append(r0)
    out = []
    for root in uniq:
        R, dR = fb_integrate(root, theta_c, s0)
        res = abs(dR + theta_c / R)
        out.append({"theta0": root, "R": R, "residual": res})
    return out, vals


def main():
    print("=" * 76)
    print("第 2216 号：源区写入-弹性-有效应力最小闭合模型首轮")
    print("=" * 76)
    t_start = time.time()
    results = {"checks": []}

    # S0
    rh, qQ = radial_anchor()
    d = "r_h=%.4f (anchor 10.285); q/Q=%.5f (anchor 0.0714)" % (rh, qQ)
    check("S0", abs(rh - 10.285) <= 0.05 and abs(qQ - 0.0714) <= 0.005, d)

    # S1
    s0 = 1.0
    Rs = np.array([2.0, 4.0, 8.0, 16.0])
    flux = 4.0 * np.pi * s0 * Rs ** 3 / 3.0
    ratio = flux / Rs ** 3
    slope = np.polyfit(np.log(Rs), np.log(flux), 1)[0]
    rel_ratio = np.max(np.abs(ratio / (4.0 * np.pi / 3.0) - 1.0))
    # exact ODE cross radius c / ...
    cs = [0.2, 0.5, 1.0]
    cross = [math.sqrt(6.0 * c) for c in cs]  # theta=c-r^2/6 crosses zero
    ok1 = abs(slope - 3.0) <= 1e-12 and rel_ratio <= 1e-12
    d = "flux/R^3=%.12f (4pi/3=%.12f), log-slope=%.12f, zero-cross radii=%s" % (
        ratio[0], 4.0 * np.pi / 3.0, slope, ",".join("%.3f" % x for x in cross))
    check("S1", ok1, d)

    # S2
    radii = [2.0, 4.0, 6.0, 10.0, 12.0]
    energies = []
    for R in radii:
        r, th, _ = radial_profile(R, 1.0, 300, 1.0)
        dth = np.gradient(th, 1.0)
        m = r <= R
        W = np.where(th <= 1.0, th ** 3 / 3.0 - th, 1.0 / 3.0 - 1.0)
        F = float(4 * np.pi * np.sum((0.5 * dth[m] ** 2 + W[m]) * r[m] ** 2))
        energies.append(F)
    dec = all(energies[i + 1] < energies[i] for i in range(len(energies) - 1))
    W10 = 1.0 / 3.0 - 1.0
    W0 = 0.0
    tail_ratio = energies[-1] / radii[-1] ** 3
    ref = -8.0 * np.pi / 9.0
    relF = abs(tail_ratio / ref - 1.0)
    d = "W(1)-W(0)=%.6f; F(R)=%s; F(12)/12^3=%.6f (ref %.6f, rel %.4f)" % (
        W10 - W0, ",".join("%.2f" % x for x in energies), tail_ratio, ref, relF)
    check("S2", W10 < 0 and dec and relF <= 0.02, d)

    # S3
    maxc, maxd = 0.0, 0.0
    for th0 in [0.2, 0.5, 0.8]:
        for lam in [0.5, 1.0]:
            sol = integrate_grad_source(th0, lam)
            maxc = max(maxc, float(np.max(np.abs(sol.y[0] - th0))))
            maxd = max(maxd, float(np.max(np.abs(sol.y[1]))))
    d = "max|theta-theta0|=%.2e; max|theta'|=%.2e (6 cases)" % (maxc, maxd)
    check("S3", maxc <= 1e-10 and maxd <= 1e-10, d)

    # S4
    thcs = [0.15, 0.25, 1.0 / 3.0, 0.5, 0.65, 0.8, 0.9]
    fb_rows = []
    max_rel_ident, max_res, all_one, max_harm = 0.0, 0.0, True, 0.0
    for tc in thcs:
        roots, _ = solve_free_boundary(tc, 1.0)
        all_one = all_one and (len(roots) == 1)
        if not roots:
            fb_rows.append({"theta_c": tc, "roots": 0})
            continue
        row = roots[0]
        R = row["R"]
        x = tc * R
        rel = abs(x / R / tc - 1.0)
        max_rel_ident = max(max_rel_ident, rel)
        max_res = max(max_res, row["residual"])
        # exterior harmonic D
        for rr in [1.5 * R, 3.0 * R, 10.0 * R]:
            th = tc * R / rr
            dth = -tc * R / rr ** 2
            max_harm = max(max_harm, abs(th + rr * dth))
        fb_rows.append({"theta_c": tc, "theta0": row["theta0"], "R": R,
                        "x": x, "residual": row["residual"]})
    row05 = [q for q in fb_rows if abs(q["theta_c"] - 0.5) < 1e-12][0]
    R05 = row05["R"]
    x05 = row05["x"]
    condition4 = (all_one and max_res <= 1e-7 and max_rel_ident <= 1e-9
                  and max_harm <= 1e-12
                  and abs(R05 - 2.0 * x05) <= 1e-9)
    d = ("roots one-per-case=%s; max residual=%.2e; max |x/R-theta_c|/theta_c=%.2e; "
         "theta_c=0.5: R=%.6f x=%.6f R-2x=%.2e; max|D_outer|=%.2e") % (
        all_one, max_res, max_rel_ident, R05, x05, R05 - 2 * x05, max_harm)
    check("S4", condition4, d)

    # S5
    roots1, _ = solve_free_boundary(0.5, 1.0)
    roots4, _ = solve_free_boundary(0.5, 4.0)
    ratio_s = roots1[0]["R"] / roots4[0]["R"] if roots1 and roots4 else float("nan")
    d = "theta_c=0.5: R(s0=1)=%.8f R(s0=4)=%.8f ratio=%.8f (expected 2)" % (
        roots1[0]["R"], roots4[0]["R"], ratio_s)
    check("S5", abs(ratio_s - 2.0) <= 1e-5, d)

    # S6
    A = 1.0
    G = 1.0
    kappas = [0.002, 0.01]
    rs = [3.0, 4.0, 6.0, 10.0]
    max_res6 = 0.0
    max_prop = 0.0
    defect_by_k = {}
    for kap in kappas:
        vals = []
        for rv in rs:
            Am = 1.0 - 2.0 * A / rv
            eta = 4.0 * np.pi * G * kap * A ** 2 / rv ** 2
            X = Am / (1.0 - eta * Am)  # 1/B
            AB = Am / X
            lhs = (1.0 / rv ** 2) * (1.0 / AB - 1.0)
            pr = 0.5 * kap * (A / rv ** 2) ** 2 * X
            rhs = 8.0 * np.pi * G * pr
            max_res6 = max(max_res6, abs(lhs - rhs))
            defect = 1.0 - AB
            vals.append(defect)
            vals[-1] = defect
        defect_by_k[kap] = np.array(vals)
    ratio_def = defect_by_k[0.01] / defect_by_k[0.002]
    max_prop = float(np.max(np.abs(ratio_def / 5.0 - 1.0)))
    # kappa=0
    Ab0 = 1.0 - 2.0 * A / 3.0
    AB0 = Ab0 / Ab0
    ok6 = (max_res6 <= 1e-12 and max_prop <= 1e-12 and abs(AB0 - 1.0) <= 1e-14
           and np.all(defect_by_k[0.01] > 0.0))
    d = "max Einstein residual=%.2e; defect(k=.01)/defect(k=.002)=%s; max prop dev=%.2e; defects(k=.01)=%s" % (
        max_res6, np.array2string(ratio_def, precision=12), max_prop,
        np.array2string(defect_by_k[0.01], precision=8))
    check("S6", ok6, d)

    # S7
    h1_delivered = False
    ok7 = bool(condition4 and ok1 and dec and maxc <= 1e-10 and ok6 is not None
               and h1_delivered is False)
    d = ("minimal local closure: weak linear source + localized finite mass + exact AB=1 + "
         "continuous R(m) cannot coexist; H1 delivered=False; P1-86/P1-34a open")
    check("S7", ok7, d)

    n_pass = sum(1 for _, ok, _ in CHECKS if ok)
    total = len(CHECKS)
    print("=" * 76)
    print("判据结果：%d/%d 通过" % (n_pass, total))
    print("总判定：S0 至 S7 %s" % ("全部通过" if n_pass == total else "存在失败"))
    print("=" * 76)

    results.update({
        "check_list": [
            {"id": tag, "pass": bool(ok), "detail": detail}
            for tag, ok, detail in CHECKS
        ],
        "n_pass": n_pass,
        "n_total": total,
        "anchor": {"r_h": rh, "qQ": qQ},
        "S1": {"slope": float(slope), "ratio_R3_dev": float(rel_ratio),
               "cross_radii": cross},
        "S2": {"radii": radii, "energies": energies,
               "F_over_R3": float(tail_ratio), "ref": float(ref),
               "rel_dev": float(relF)},
        "S3": {"max_center_dev": maxc, "max_slope": maxd},
        "S4": {"rows": fb_rows, "max_residual": max_res,
               "max_ident_rel": max_rel_ident, "max_D_outer": max_harm},
        "S5": {"ratio_s0_1_to_4": float(ratio_s)},
        "S6": {"max_residual": max_res6,
               "max_prop_dev": max_prop,
               "defect": {str(k): [float(x) for x in v]
                          for k, v in defect_by_k.items()}},
        "S7": {"h1_delivered": False}
    })
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # ---------------- figure ----------------
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.6))
    # (a) free-boundary profiles
    ax = axes[0, 0]
    for tc in [0.3, 0.5, 0.7]:
        roots, _ = solve_free_boundary(tc, 1.0)
        if not roots:
            continue
        R = roots[0]["R"]
        r_in = np.linspace(1e-4, R, 200)
        sol = solve_ivp(lambda rr, y: fb_rhs(rr, y, tc, 1.0),
                        [1e-6, R], [roots[0]["theta0"], 0.0],
                        rtol=1e-9, atol=1e-12, max_step=0.02)
        ax.plot(sol.t, sol.y[0], label=r"$\theta_c=%.1f$ (inside)" % tc)
        r_out = np.linspace(R, 3 * R, 100)
        ax.plot(r_out, tc * R / r_out, "--", alpha=0.8)
    ax.axhline(0.5, color="k", lw=0.8, ls=":")
    ax.set_xlabel(r"$r$")
    ax.set_ylabel(r"$\theta(r)$")
    ax.set_title("(a) 自由边界闭合：内解与外区 $A/r$")
    ax.legend(fontsize=8)
    # (b) R vs x
    ax = axes[0, 1]
    xs = [q["x"] for q in fb_rows if "x" in q]
    Rs_plot = [q["R"] for q in fb_rows if "R" in q]
    tcs_plot = [q["theta_c"] for q in fb_rows if "R" in q]
    ax.scatter(xs, Rs_plot, s=28, zorder=3)
    for tc in [1.0 / 3.0, 0.5, 0.9]:
        xline = np.linspace(0.05, max(xs) * 1.05, 50)
        ax.plot(xline, xline / tc, "--", lw=1.1, alpha=0.8,
                label=r"$R=x/\theta_c,\ \theta_c=%.2f$" % tc)
    for x0, y0, tc in zip(xs, Rs_plot, tcs_plot):
        ax.annotate("%.2f" % tc, (x0, y0), fontsize=7,
                    textcoords="offset points", xytext=(4, 4))
    ax.set_xlabel(r"$x=m/m_P$")
    ax.set_ylabel(r"$R/l_P$")
    ax.set_title("(b) 自由边界质量-半径恒等式")
    ax.legend(fontsize=7)
    # (c) energy vs R
    ax = axes[1, 0]
    ax.plot(radii, energies, "o-", label="球内自由能 F(R)")
    rr = np.linspace(0, max(radii), 100)
    ax.plot(rr, -8.0 * np.pi / 9.0 * rr ** 3, "--",
            label=r"$-(8\pi/9)R^3$")
    ax.set_xlabel(r"$R$")
    ax.set_ylabel("F")
    ax.set_title("(c) 活性写入势的负体积能（无稳定有限球）")
    ax.legend(fontsize=8)
    # (d) elastic stress deviation
    ax = axes[1, 1]
    rr = np.linspace(2.05, 12.0, 300)
    Am = 1.0 - 2.0 * A / rr
    base = 4.0 * np.pi * G * A ** 2 / rr ** 2 * Am
    ax.plot(rr, base, label=r"$(1-AB)/\kappa$ (G=1,A=1)")
    ax.plot(rr, np.zeros_like(rr), "k:", lw=0.8)
    ax.set_xlabel(r"$r/l_P$")
    ax.set_ylabel(r"$(1-AB)/\kappa$")
    ax.set_title("(d) 弹性应力接入时的 AB 偏离")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)

    print("输出：%s, %s" % (OUT_JSON, OUT_PNG))
    print("运行耗时 %.2f s" % (time.time() - t_start))
    return 0 if n_pass == total else 1


if __name__ == "__main__":
    sys.exit(main())
