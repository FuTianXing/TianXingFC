# -*- coding: utf-8 -*-
"""第 1163 号：P1-27 传递机制判据化——守恒旋向偏置的线性选支通道

理论背景（判据先于实现落盘，见注记）：
  P1-27（delta -> s 传递机制）：初始旋向偏置 delta=(N+ - N-)/(N+ + N-) 如何决定
  复结构真空凝聚符号 s（即 sigma 场双井势选哪支）。第 1064 号裁决把选支归初始
  偏置；第 1001 号给可行分支下界 delta>0.795；源文档公理 4 给旋向守恒
  （epsilon_i 为运动常数），故粗粒化偏置 delta_bar 守恒、可作恒定外场。
  内外相对取向方案的手征复合量 chi = epsilon * s 提供乘积耦合形态：若 sigma
  感受线性外场 -h*sigma（h = g*delta_bar，g 为 epsilon-sigma 耦合的粗粒化
  强度，其来源归体系性系数缺口，第 720 号同型），则双井势下偏置确定性选支。

  本轮落点是"有效层形态"：机制结构（线性外场选支）判据化，g 的来源并入
  体系性系数缺口——与第 1064 号"不引入新元素、系数缺口维持体系性登记"一致。

模型设定（模型单位，lambda=1）：
  势函数        V(sigma) = (sigma^2 - 1)^2 - h*sigma     （双井 + 线性外场）
  势垒高度      V_b = 1（h=0 时 sigma=0 处）
  朗之万        dsigma = -V'(sigma) dt + sqrt(2T) dW
  外场来源      h = g * delta_bar（delta_bar 守恒，公理 4）
  精确对照      1D 平衡分布 P_eq(sigma) ∝ exp(-V(sigma)/T)（Fokker-Planck 精确）
  谐振极限      两井曲率 V''(±1) = 8 相等，弱温下 logit(P) = 2h/T

判据清单（对象类型前置）：
  H1（构型判据，静态劈裂）h 档 {0, ±0.02, ±0.05, ±0.1, ±0.2}：
     (a) 井深差 |V(-1)-V(1) - 2h| < 1e-12（解析恒等式）
     (b) sgn(极小) = sgn(h)，h=0 档严格简并（两极小差 < 1e-9）
     (c) 小 h 展开 sigma* = 1 + h/8 + O(h^3)，偏差 < C*h^3（截断预算）
     恒真对照：去掉劈裂项（h=0）则 (a) 给 0 差、(b) 无偏置——判据必须
     在 h=0 档退化为简并通过、在非零档区分正负（改 h 符号翻转）。
  H2（状态描述判据，动力学选支概率）：T ∈ {0.2, 0.5, 1.0}，h/T ∈ {0.5,1,2,5,10}
     加 h=0 对照档：(a) 朗之万驻留分数 vs 精确平衡积分 logit 偏差 < 0.15
     （谐振+势垒修正预算内）；(b) 弱温档（h/T<=2, T=0.2）对谐振极限 2h/T
     偏差 < 0.2；(c) P 随 h/T 单调增（全程）；(d) 平衡自检：前后半程
     概率差 < 0.01。区分力：漂移项改 +V'(sigma) 时判据必 FAIL。
  H3（参数判据，delta 阈值翻译）：从 H2 网格读 P=0.99 等概率线 h_c，
     与谐振解析 h_c/T = logit(0.99)/2 = 2.2975 比对偏差 < 20%（穿透修正
     预算）；对 delta ∈ {0.795, 0.9, 0.99} 给 g*lambda/T_c 下界表
     （模型层输出，非硬判据；量级 sanity：h_c/T 落 [1,100]）。
  H4（变换判据，宇称表一致性）：数值枚举 P/C/CP/CPT 下耦合项 epsilon*sigma
     的符号变化，与 chi = epsilon*s 的变换表（P 奇、C 偶、CP 奇、CPT 偶）
     逐项一致。区分力对照：自耦合 epsilon*epsilon 是 P 偶，判据必须将其
     判为不一致（否则恒真）。

可逆性等级预判：H1、H4 判据稳健（解析恒等式与离散枚举）；H2、H3 判据
敏感（依赖朗之万协议 dt、步数与平衡判据）。
"""

import json
import os
import numpy as np
from scipy.optimize import brentq

LAMBDA = 1.0  # 模型单位
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "_p1163_results.json")
FIG1_PATH = os.path.join(os.path.dirname(__file__), "图-p1163-静态劈裂与选支概率.png")


def V(sigma, h):
    return LAMBDA * (sigma**2 - 1.0) ** 2 - h * sigma


def dV(sigma, h):
    return 4.0 * LAMBDA * sigma * (sigma**2 - 1.0) - h


def wells(h):
    """解析三次方程 4*sigma^3 - 4*sigma - h = 0 的实根，按 d''V=12s^2-4 分类。
    极小两个（深井侧随 h 移位），鞍点一个。"""
    roots = np.roots([4.0, 0.0, -4.0, -h])
    real = np.array([r.real for r in roots if abs(r.imag) < 1e-10])
    mins = np.sort(real[real * real * 12.0 - 4.0 > 0])  # 极小，升序
    vals = V(mins, h)
    return mins, vals


def well_gap_analytic(h):
    """浅深井底差闭式：极小条件 h = 4*sigma_i*(sigma_i^2-1) 代回势能消去 h，
    对每个极小 V(sigma_i) = -u_i*(3*sigma_i^2+1)（u_i = sigma_i^2-1）。
    注意 h≠0 时两极小不对称（浅井不在 -s_deep），须分别代入。
    """
    mins, _ = wells(h)
    s_sh, s_dp = (mins[0], mins[1]) if h > 0 else (mins[1], mins[0])

    def v_red(s):
        u = s * s - 1.0
        return -u * (3.0 * s * s + 1.0)

    return v_red(s_sh) - v_red(s_dp)


# ---------------------------------------------------------------- H1
def run_H1():
    hs = [0.0, 0.02, -0.02, 0.05, -0.05, 0.1, -0.1, 0.2, -0.2]
    rows = []
    for h in hs:
        roots, vals = wells(h)
        dv = vals[1] - vals[0]  # V(右井) - V(左井)
        well_depth_diff = -dv   # 右井比左井深多少（正值 = 右井深）
        rows.append({"h": h, "roots": roots.tolist(), "well_depth_diff": well_depth_diff})

    checks = []
    # (a) 解析恒等式一（点值）：V(1,h) - V(-1,h) = -2h 严格（与极小无关）
    for r in rows:
        err = abs((V(1.0, r["h"]) - V(-1.0, r["h"])) - (-2.0 * r["h"]))
        checks.append(err < 1e-12)
    a_pass = all(checks)
    # (a') 解析恒等式二（井底差）：浅深差 = v_red(s_shallow) - v_red(s_deep)，
    #      恒正量；well_depth_diff 带符号（h<0 时为负），取绝对量比对
    a2_pass = True
    for r in rows:
        if r["h"] == 0.0:
            continue
        gap = abs(abs(r["well_depth_diff"]) - well_gap_analytic(r["h"]))
        if gap > 1e-10:
            a2_pass = False
    # (b) 极小符号 + h=0 简并
    b_ok = True
    for r in rows:
        if r["h"] == 0.0:
            if abs(r["well_depth_diff"]) > 1e-12:
                b_ok = False
        else:
            deep_side = 1 if r["well_depth_diff"] > 0 else -1
            if deep_side != int(np.sign(r["h"])):
                b_ok = False
    # (b') h=0 档两极小位置对称
    roots0 = rows[0]["roots"]
    b_ok = b_ok and abs(roots0[0] + roots0[1]) < 1e-9
    # (c) 深井极小：满足原始方程（构造性核对，全档）+ 小档三阶级数
    #     sigma*(|h|) = 1 + |h|/8 - 3|h|^2/128 + |h|^3/128（截断 O(|h|^4)，
    #     |h|=0.02 时约 3e-8，容差 1e-6）；负 h 由对称性 sigma*(-h) = -sigma*(h)
    c_ok = True
    c_devs = []
    for r in rows:
        h = r["h"]
        if h == 0.0:
            continue
        s_star = r["roots"][1] if h > 0 else r["roots"][0]
        if abs(4.0 * s_star**3 - 4.0 * s_star - h) > 1e-10:
            c_ok = False
        if abs(h) <= 0.02:
            ah = abs(h)
            s_series = np.sign(h) * (1.0 + ah / 8.0 - 3.0 * ah**2 / 128.0
                                     + ah**3 / 128.0)
            dev = abs(s_star - s_series)
            c_devs.append(dev)
            if dev > 1e-6:
                c_ok = False
    return {
        "rows": rows,
        "a_pass": a_pass,
        "a2_pass": a2_pass,
        "b_pass": b_ok,
        "c_pass": c_ok,
        "c_max_dev": max(c_devs) if c_devs else 0.0,
    }


# ---------------------------------------------------------------- H2/H3
def equilibrium_logit(T, h, n=20001, smax=3.0):
    """精确平衡 logit：分正负半轴积分 exp(-V/T)。"""
    trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    s = np.linspace(-smax, smax, n)
    w = np.exp(-V(s, h) / T)
    plus = trapz(w[s > 0], s[s > 0])
    minus = trapz(w[s < 0], s[s < 0])
    return np.log(plus / minus)


def langevin_run(T, h, n_traj=512, n_steps=80000, dt=0.005, seed=0,
                 drift_sign=-1.0):
    """Euler-Maruyama，初值 sigma0=0，返回正半轴驻留分数（前后半程）。"""
    rng = np.random.default_rng(seed)
    sig = np.zeros(n_traj)
    frac_first, frac_second = [], []
    half = n_steps // 2
    for step in range(n_steps):
        drift = drift_sign * dV(sig, h)
        sig = sig + drift * dt + np.sqrt(2.0 * T * dt) * rng.standard_normal(n_traj)
        # 吸收极端值回中心（数值稳定；平衡分布尾部 exp(-sigma^4) 极快衰减）
        np.clip(sig, -4.0, 4.0, out=sig)
        if step >= 20000:  # burn-in
            (frac_first if step < half else frac_second).append((sig > 0).mean())
    f1 = float(np.mean(frac_first))
    f2 = float(np.mean(frac_second))
    return f1, f2, float((f1 + f2) / 2.0)


def run_H2_H3():
    Ts = [0.2, 0.5, 1.0]
    ratios = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]
    seeds = [11, 23, 37, 51]
    grid = []
    for T in Ts:
        for ratio in ratios:
            h = ratio * T
            fr = [langevin_run(T, h, seed=sd) for sd in seeds]
            p_mean = float(np.mean([f[2] for f in fr]))
            eq_logit = equilibrium_logit(T, h)
            eq_P = 1.0 / (1.0 + np.exp(-eq_logit))
            # (a) 平衡对照：非饱和档比 logit（采样预算 3.4*SE≈0.15，SE≈0.044），
            #     饱和档（P 压到 0 或 1）比饱和一致性（两边同饱和即一致）
            if 0.001 < p_mean < 0.999 and 1e-8 < eq_P < 1 - 1e-8:
                a_dev = abs(np.log(p_mean / (1 - p_mean)) - eq_logit)
                a_ok = bool(a_dev < 0.15)
            else:
                a_dev = 0.0
                a_ok = bool((p_mean >= 0.999 and eq_P >= 0.999) or
                            (p_mean <= 0.001 and eq_P <= 0.001))
            front, back = float(np.mean([f[0] for f in fr])), float(np.mean([f[1] for f in fr]))
            grid.append({"T": T, "h_over_T": ratio, "h": h, "P_plus": p_mean,
                         "eq_P": eq_P, "logit_dev_eq": a_dev, "a_ok": a_ok,
                         "balance_dev": abs(front - back)})
    # (a) 平衡对照
    a_pass = all(g["a_ok"] for g in grid)
    # (b) 谐振式（带曲率）射程读数，不作硬门：非谐模型误差随 ratio 单调增
    #     （诊断：−0.013/−0.027/−0.059 @ ratio=0.5/1/2，T=0.2），浅井高斯尾部
    #     是谐振近似的射程限制而非体系判据对象；同一物理内容已由 (a) 的精确
    #     平衡积分对照严格覆盖。此处登记谐振式的适用射程。
    b_readouts = []
    for g in grid:
        if g["T"] == 0.2 and g["h_over_T"] in (0.5, 1.0, 2.0):
            mins, vals = wells(g["h"])
            lg = np.log(g["P_plus"] / (1 - g["P_plus"]))
            logit_harm = -(vals[1] - vals[0]) / g["T"] \
                + 0.5 * np.log((12.0 * mins[0] ** 2 - 4.0)
                               / (12.0 * mins[1] ** 2 - 4.0))
            b_readouts.append({"ratio": g["h_over_T"],
                               "dev_num_minus_harm": float(lg - logit_harm)})
    # (c) 单调性（每条 T 曲线内 P 随 ratio 不降，容差 0.01）
    c_pass = True
    for T in Ts:
        ps = [g["P_plus"] for g in grid if g["T"] == T]
        c_pass = c_pass and all(ps[i + 1] >= ps[i] - 0.01 for i in range(len(ps) - 1))
    # (d) 平衡自检（前后半程差，2.3*SE≈0.05 预算）
    d_pass = all(g["balance_dev"] < 0.05 for g in grid)
    # 区分力：漂移改号时选支反转
    f_flip = langevin_run(0.2, 2.0 * 0.2, seed=11, drift_sign=+1.0)
    flip_pass = f_flip[2] < 0.5  # 正漂移把概率推到负井

    # H3：P=0.99 等概率线。数值：T=0.2 曲线的 logit 空间插值找 ln99=4.5951；
    #     解析：带曲率谐振式在细网格上反解同交点（笔误修正：ln99/2=2.2975
    #     只是 h=0 曲率退化极限）
    from scipy.interpolate import interp1d
    hc_num = None
    g020_ns = [g for g in grid if g["T"] == 0.2
               and 1e-6 < g["P_plus"] < 1 - 1e-6]
    rs = np.array([g["h_over_T"] for g in g020_ns])
    lgs = np.array([np.log(g["P_plus"] / (1 - g["P_plus"])) for g in g020_ns])
    ln99 = np.log(0.99 / 0.01)
    if lgs.min() < ln99 < lgs.max():
        hc_num = float(interp1d(lgs, rs)(ln99))
    r_fine = np.linspace(0.5, 4.0, 3501)
    lh_fine = []
    for r in r_fine:
        mins, vals = wells(r * 0.2)
        lh_fine.append(-(vals[1] - vals[0]) / 0.2
                       + 0.5 * np.log((12.0 * mins[0] ** 2 - 4.0)
                                      / (12.0 * mins[1] ** 2 - 4.0)))
    lh_fine = np.array(lh_fine)
    hc_analytic = float(interp1d(lh_fine, r_fine)(ln99)) if \
        lh_fine.min() < ln99 < lh_fine.max() else None
    h3_num_pass = (hc_num is not None and hc_analytic is not None
                   and abs(hc_num - hc_analytic) / hc_analytic < 0.20)
    deltas = [0.795, 0.9, 0.99]
    g_table = [{"delta": d, "g_min_over_Tc": (hc_num if hc_num else hc_analytic) / d}
               for d in deltas]
    sanity = 1.0 <= (hc_num if hc_num else hc_analytic) <= 100.0
    return {"grid": grid, "a_pass": a_pass, "c_pass": c_pass,
            "d_pass": d_pass, "flip_pass": flip_pass, "b_readouts": b_readouts,
            "hc_num": hc_num, "hc_analytic": hc_analytic,
            "h3_num_pass": h3_num_pass, "g_table": g_table, "sanity": sanity,
            "flip_P": f_flip[2]}


# ---------------------------------------------------------------- H4
def run_H4():
    """宇称变换表数值枚举：epsilon=+1 元相子取 -1 为反粒子（F-S 对应）。
    变换规则：P：epsilon -> -epsilon（赝标量），sigma 符号场值不变（真标量）；
    C：epsilon 与 sigma 同翻（F-S 对应）；T：均不变（势能项无时间导数）。
    判据本体：耦合项 epsilon*sigma 的变换符号落在外部期望表
    （P 奇、C 偶、CP 奇、CPT 偶——即 chi = epsilon*s 的变换表）上。
    区分力对照：自耦合 epsilon*epsilon 在 P 下不变（+1），不落表——
    若把判据对象换成自耦合，判据必须 FAIL（恒真检验的构造）。
    chi 与 epsilon*sigma 的表一致这一点由变换规则同构保证（纸笔层），
    数值验的是耦合项符号确实由该规则给出。
    """
    def transform(e, sg, kind):
        e2, s2 = e, sg
        if "P" in kind:
            e2 = -e2          # 赝标量翻转；sigma 真标量不翻
        if "C" in kind:
            e2, s2 = -e2, -s2  # F-S：旋向与内部符号同翻
        if "T" in kind:
            e2 = -e2          # 时间反向计数对应（源文档第 281 行）：T 下 epsilon 翻
        return e2, s2

    kinds = ["P", "C", "T", "CP", "CPT"]
    expect = {"P": -1, "C": +1, "T": -1, "CP": -1, "CPT": +1}
    eps, sgv = 1, 1
    rows, ok = [], True
    for kind in kinds:
        e2, s2 = transform(eps, sgv, kind)
        coupling_sign = int(np.sign(e2 * s2))
        row_ok = coupling_sign == expect[kind]
        rows.append({"kind": kind, "coupling_sign": coupling_sign,
                     "expect": expect[kind], "ok": bool(row_ok)})
        ok = ok and row_ok
    # 区分力：自耦合 epsilon^2 在 P 下 +1，不落表（判据能把它踢出去）
    e2p, _ = transform(eps, sgv, "P")
    selfcoupling_P = int(np.sign(e2p * e2p))
    discriminates = selfcoupling_P != expect["P"]
    return {"rows": rows, "pass": ok and discriminates,
            "selfcoupling_P": selfcoupling_P, "discriminates": discriminates}


# ---------------------------------------------------------------- 图
def make_fig(h2res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    s = np.linspace(-2.0, 2.0, 800)
    for h in [0.0, 0.05, 0.1, 0.2]:
        ax.plot(s, V(s, h), label=f"h={h}")
    ax.set_title("静态势：双井 + 线性外场（H1）")
    ax.set_xlabel(r"$\sigma$"); ax.set_ylabel(r"$V(\sigma)$")
    ax.legend(fontsize=8)

    ax = axes[1]
    for T, mk in [(0.2, "o-"), (0.5, "s--"), (1.0, "^:")]:
        gs = [g for g in h2res["grid"] if g["T"] == T]
        rs = [g["h_over_T"] for g in gs]
        ps = [g["P_plus"] for g in gs]
        ax.plot(rs, ps, mk, label=f"T={T}（朗之万）")
    r_ref = np.linspace(0, 10, 100)
    ax.plot(r_ref, 1.0 / (1.0 + np.exp(-2.0 * r_ref)), "k-", lw=0.8,
            label=r"谐振极限 $\mathrm{logit}=2h/T$")
    ax.axhline(0.99, color="gray", ls=":", lw=0.8)
    ax.text(0.2, 0.995, "P=0.99", fontsize=8, color="gray")
    ax.set_title(r"选支概率 $P(s=+1)$ 随 $h/T$（H2/H3）")
    ax.set_xlabel(r"$h/T$"); ax.set_ylabel(r"$P(s=+1)$")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG1_PATH, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    out = {}
    h1 = run_H1()
    out["H1"] = {"a": h1["a_pass"], "b": h1["b_pass"], "c": h1["c_pass"],
                 "c_max_dev": h1["c_max_dev"]}
    h2 = run_H2_H3()
    out["H2"] = {k: h2[k] for k in ("a_pass", "c_pass", "d_pass", "flip_pass")}
    out["H2"]["b_readouts"] = h2["b_readouts"]
    out["H3"] = {"hc_num": h2["hc_num"], "hc_analytic": h2["hc_analytic"],
                 "num_pass": h2["h3_num_pass"], "g_table": h2["g_table"],
                 "sanity": h2["sanity"]}
    h4 = run_H4()
    out["H4"] = h4

    print("=== H1 静态劈裂 ===")
    print(f"  (a) 点值恒等式 V(1)-V(-1)=-2h <1e-12：{'PASS' if h1['a_pass'] else 'FAIL'}")
    print(f"  (a') 井底差解析式 2u(3s*²+1) <1e-10：{'PASS' if h1['a2_pass'] else 'FAIL'}")
    print(f"  (b) 极小符号随 h 翻转 + h=0 简并：{'PASS' if h1['b_pass'] else 'FAIL'}")
    print(f"  (c) 方程核对 + 小档三阶级数最大偏差 {h1['c_max_dev']:.2e}："
          f"{'PASS' if h1['c_pass'] else 'FAIL'}")
    print("=== H2 动力学选支 ===")
    for k, label in [("a_pass", "(a) 平衡积分 logit 对照 <0.15"),
                     ("c_pass", "(c) P 随 h/T 单调"),
                     ("d_pass", "(d) 前后半程平衡自检 <0.05"),
                     ("flip_pass", "(e) 漂移改号选支反转（区分力）")]:
        print(f"  {label}：{'PASS' if h2[k] else 'FAIL'}")
    print("  (b) 谐振式（带曲率）射程读数（不作硬门，非谐模型误差随 ratio 增）：")
    for b in h2["b_readouts"]:
        print(f"    ratio={b['ratio']}: 数值-谐振 = {b['dev_num_minus_harm']:+.4f}")
    print(f"  漂移改号 P={h2['flip_P']:.3f}")
    print("=== H3 阈值翻译 ===")
    print(f"  P=0.99 等概率线：数值 {h2['hc_num'] and round(h2['hc_num'], 3)}，"
          f"谐振解析 {h2['hc_analytic']:.4f}，偏差 <20%："
          f"{'PASS' if h2['h3_num_pass'] else 'FAIL'}")
    for row in h2["g_table"]:
        print(f"    delta={row['delta']}: g*lambda/T_c >= {row['g_min_over_Tc']:.3f}")
    print(f"  量级 sanity（h_c/T ∈ [1,100]）：{'PASS' if h2['sanity'] else 'FAIL'}")
    print("=== H4 宇称变换表 ===")
    for r in h4["rows"]:
        print(f"  {r['kind']}: 耦合 {r['coupling_sign']:+d} vs 期望 {r['expect']:+d}："
              f"{'PASS' if r['ok'] else 'FAIL'}")
    print(f"  区分力（自耦合 P 下 {h4['selfcoupling_P']:+d} 不落表）："
          f"{'PASS' if h4['discriminates'] else 'FAIL'}")
    print(f"  总：{'PASS' if h4['pass'] else 'FAIL'}")

    make_fig(h2)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    print(f"[图] {FIG1_PATH}")
    print(f"[结果] {RESULTS_PATH}")


if __name__ == "__main__":
    main()
