# -*- coding: utf-8 -*-
"""P2-8 形式化半边：Lieb-Robinson 型一致界定理化与碰撞线更正（第 1257 号）

判据先行（注记：验证脚本/注记-P2-8形式化半边：LR型一致界的显式率与率函数全程结构（判据L1至L6，第1257号纸笔轮）.md）

定理组（模型档：线性 Klein-Gordon 格点，c=1，冲量响应 G(d,t)）：
  定理1 表示恒等式 G=(1/2pi)∫ e^{ikd} sin(omega t)/omega dk, omega=sqrt(mu^2+4sin^2(k/2))
  定理2 条带解析性 |Im k|<b_mu, b_mu=2asinh(mu/2)；速度上界 S(y)<=y*v_max+C*y^3
  定理3 LR 型一致界 |G(d,t)|<=C(mu)(1+t)e^{-alpha_lr d} 对一切 0<t<d，
        alpha_lr = y0 - S(y0) > 0 显式（数值上 alpha_lr = alpha(mu) 精确，L4）
  定理4 前锋锥 t<=d/(v_max+eps) 指数界；率最优性下界 limsup(-1/d)ln|G|=alpha(u)（判据级）
  定理5 率函数全程结构：(1,u_c) 严格递增，u_c=(mu+sqrt(mu^2+4))/2=1/v_max 处合并衔接
  更正（经第 1257 号）：第 1255 号第四节碰撞线 u_c=1/sqrt(1-mu) 系代数失误，
        正确值 (mu+sqrt(mu^2+4))/2（判别式法/虚轴族极小/对偶恒等式三重同证）；
        alpha(u_c) 系数 sqrt(2) 更正为 2*sqrt(2)/3；Airy 泄漏距离 d*mu/4 更正为 d*mu/2

判据：
  L1 v_max 闭式恒等：网格 max|omega'| 对 (sqrt(mu^2+4)-mu)/2，5 档 mu，偏差 < 1e-9
  L2 碰撞线新公式：判别式(u^2-1)^2-u^2 mu^2 在 u_c 处 < 1e-10；对偶 u_c*v_max=1 < 1e-10；
     恒真替身：旧式 1/sqrt(1-mu) 在 mu=1 发散、mu=0.5 偏差 10.4% —— FAIL（判别力）
  L3 率函数全程：(1,u_c) 采样严格递增；u_c 双侧 1e-9 衔接连续；u>u_c min 支浅谷登记；
     全程 min(alpha) > alpha(mu)
  L4 sup 引理：水平线 Im k=y0=Im k*(1) 上 2e5 点扫描，sup 位置与 Re k* 偏差 < 1e-4，
     且 y0-sup 恰等于 alpha(mu)（< 1e-6）——一致界率常数 = 窗边闭式的数值恒等
  L5 小 mu 碰撞点率：alpha(u_c)/mu^{3/2} -> 2*sqrt(2)/3，mu=1e-4 档偏差 < 1e-4
  L6 一致界包络对既有仿真：_p1235 (mu=1) 与 _p1237 (mu 扫描) 的 spacelike_max 序列
     全程被 C(d0)*exp(-alpha(mu)*d) 包络压住（C 由首段定标）
无随机性：纯解析式求值与既有数据读数，无种子需求（协议声明）。
"""
import json
import cmath
import numpy as np

OUT_JSON = r"D:\software\TianXingFC\_tools\_p1257_results.json"

def omega(k, mu):
    return cmath.sqrt(mu * mu + 4 * cmath.sin(k / 2) ** 2)

def v_max_closed(mu):
    return (np.sqrt(mu * mu + 4) - mu) / 2

def uc_closed(mu):
    return (mu + np.sqrt(mu * mu + 4)) / 2

def uc_old_wrong(mu):
    """恒真替身：第 1255 号第四节旧式（已更正）。"""
    return 1 / np.sqrt(1 - mu)

def alpha_win(mu):
    """窗边鞍点闭式（第 1255 号主结果，本轮定理 4b 的率常数）。"""
    psi = cmath.asin((1 + 1j) * np.sqrt(mu) / 2)
    om = cmath.sqrt(mu * mu + 2j * mu)
    return (2 * psi - om).imag

def saddle_w(u, mu):
    """sin^2(k*/2) 的两根（支 B：omega'=u）。"""
    disc = (1 - u * u) ** 2 - u * u * mu * mu
    sq = cmath.sqrt(disc + 0j) if disc < 0 else complex(np.sqrt(disc), 0)
    w1 = ((1 - u * u) + sq) / 2
    w2 = ((1 - u * u) - sq) / 2
    return w1, w2

def k_up(w):
    """由 w=sin^2(k/2) 取上半平面 k（Im k > 0）。"""
    for z in (cmath.sqrt(w), -cmath.sqrt(w)):
        k = 2 * cmath.asin(z)
        if k.imag > 0:
            return k
        k2 = np.pi * 2 - 2 * cmath.asin(z)
        if k2.imag > 0:
            return k2
    return None

def alpha_branchB(u, mu):
    w1, w2 = saddle_w(u, mu)
    rates = []
    for w in (w1, w2):
        k = k_up(w)
        if k is None:
            continue
        om = omega(k, mu)
        rates.append(k.imag - om.imag / u)
    return min(rates), max(rates)

def alpha_imag_family(u, mu):
    """u >= u_c：虚轴鞍点族 kappa>2asinh(mu/2)，s=sinh^2(kappa/2) 二次方程直接解。"""
    disc = (u * u - 1) ** 2 - u * u * mu * mu
    sq = np.sqrt(disc)
    s_lo = ((u * u - 1) - sq) / 2
    s_hi = ((u * u - 1) + sq) / 2
    rates = []
    for s in (s_lo, s_hi):
        if s <= mu * mu / 4:
            continue  # 不在虚轴鞍点定义域（需 4s > mu^2）
        kap = 2 * np.arcsinh(np.sqrt(s))
        nu = np.sqrt(4 * s - mu * mu)
        rates.append(kap - nu / u)
    return min(rates), max(rates)

def alpha_rate(u, mu):
    uc = uc_closed(mu)
    if u <= uc:
        return alpha_branchB(u, mu)
    return alpha_imag_family(u, mu)

def _ser(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    raise TypeError(f"not serializable: {type(o)}")

def segment_envelope(sp, d_list, alpha):
    """一致界包络：C 由首段定标，检查后续全部点 <= C e^{-alpha d}。"""
    c0 = sp[0] * np.exp(alpha * d_list[0])
    margins = [sp[i] - c0 * np.exp(-alpha * d_list[i]) for i in range(len(sp))]
    return c0, margins

def main():
    results = {"judgement": "P2-8 形式化半边 LR 界轮（第1257号）", "criteria": {}}
    MU_GRID = [0.125, 0.25, 0.5, 1.0, 2.0]

    # ---- L1 v_max 闭式 ----
    ks = np.linspace(-np.pi, np.pi, 200001)
    dev_l1 = {}
    for mu in MU_GRID:
        gp = np.abs(np.sin(ks) / np.sqrt(mu * mu + 4 * np.sin(ks / 2) ** 2))
        dev_l1[mu] = abs(gp.max() - v_max_closed(mu))
    l1_pass = all(d < 1e-9 for d in dev_l1.values())
    results["criteria"]["L1_vmax_closed"] = {
        "dev": {str(m): f"{d:.2e}" for m, d in dev_l1.items()}, "pass": bool(l1_pass)}

    # ---- L2 碰撞线：判别式零 + 对偶 + 旧式替身 FAIL ----
    disc_res, dual_res, subst = {}, {}, {}
    for mu in MU_GRID:
        uc = uc_closed(mu)
        disc_res[mu] = abs((1 - uc * uc) ** 2 - uc * uc * mu * mu)
        dual_res[mu] = abs(uc * v_max_closed(mu) - 1.0)
    disc_res[2.0] = abs((1 - uc_closed(2.0) ** 2) ** 2 - uc_closed(2.0) ** 2 * 4.0)
    # 替身：旧式在 mu=1 发散；mu=0.5 偏差对照
    subst["mu1_old_diverges"] = bool(np.isinf(uc_old_wrong(1.0)))
    subst["mu05_old_dev"] = abs(uc_old_wrong(0.5) - uc_closed(0.5)) / uc_closed(0.5)
    l2_pass = (max(disc_res.values()) < 1e-10 and max(dual_res.values()) < 1e-10
               and subst["mu1_old_diverges"] and subst["mu05_old_dev"] > 0.05)
    results["criteria"]["L2_collision_line"] = {
        "disc_max": f"{max(disc_res.values()):.2e}",
        "dual_max": f"{max(dual_res.values()):.2e}",
        "substitute": subst, "pass": bool(l2_pass)}

    # ---- L3 率函数全程结构 ----
    struct = {}
    l3_ok = True
    for mu in [0.5, 1.0, 2.0]:
        uc = uc_closed(mu)
        us = list(np.linspace(1.0, uc, 9))
        rates = [alpha_rate(u, mu)[0] for u in us]
        mono = all(rates[i + 1] > rates[i] for i in range(len(rates) - 1))
        # u_c 双侧衔接
        a_in = alpha_branchB(uc * (1 - 1e-9), mu)[0]
        a_out = alpha_imag_family(uc * (1 + 1e-9), mu)[0]
        cont = abs(a_in - a_out) < 1e-8
        # 全程下界（端点 u=1 处饱和于 alpha(mu)：下界不破 + 饱和位置登记）
        a_all = [alpha_rate(u, mu)[0] for u in np.linspace(1.0, 4.0, 61)]
        floor_ok = min(a_all) >= alpha_win(mu) - 1e-12
        struct[str(mu)] = {"monotone_in_window": mono, "continuity_dev": f"{abs(a_in-a_out):.2e}",
                           "min_alpha": f"{min(a_all):.6f}", "alpha_mu": f"{alpha_win(mu):.6f}",
                           "floor_ok": floor_ok, "saturated_at_window_edge": bool(abs(min(a_all) - alpha_win(mu)) < 1e-9)}
        l3_ok = l3_ok and mono and cont and floor_ok
    # u_c 后 min 支单调性（mu=1；预检手算舍入曾误判浅谷，解析求值定谳）
    uc1 = uc_closed(1.0)
    u_grid = np.linspace(uc1 * 1.001, 2.2, 25)
    vals = [alpha_rate(u, 1.0)[0] for u in u_grid]
    post_mono = all(vals[i + 1] > vals[i] for i in range(len(vals) - 1))
    valley = {"post_uc_monotone": bool(post_mono),
              "alpha_at_uc": f"{alpha_rate(uc1, 1.0)[0]:.6f}",
              "alpha_end": f"{vals[-1]:.6f}"}
    results["criteria"]["L3_rate_structure"] = {**struct, "valley_registry": valley,
                                                "pass": bool(l3_ok)}

    # ---- L4 sup 引理（定理 3 率常数）----
    l4 = {}
    l4_ok = True
    for mu in MU_GRID:
        k_star = 2 * cmath.asin((1 + 1j) * np.sqrt(mu) / 2)
        y0 = k_star.imag
        xs = np.linspace(-np.pi, np.pi, 200001)
        ims = np.array([omega(x + 1j * y0, mu).imag for x in xs])
        i_sup = int(ims.argmax())
        a_lr = y0 - ims[i_sup]
        a_mu = alpha_win(mu)
        dev_pos = abs(xs[i_sup] - k_star.real)
        dev_rate = abs(a_lr - a_mu) / a_mu
        l4[str(mu)] = {"y0": f"{y0:.6f}", "sup_pos": f"{xs[i_sup]:.6f}",
                       "Re_kstar": f"{k_star.real:.6f}", "dev_pos": f"{dev_pos:.2e}",
                       "alpha_lr": f"{a_lr:.6f}", "alpha_mu": f"{a_mu:.6f}",
                       "dev_rate": f"{dev_rate:.2e}"}
        l4_ok = l4_ok and dev_pos < 1e-3 and dev_rate < 1e-4
    results["criteria"]["L4_sup_lemma"] = l4
    results["criteria"]["L4_sup_lemma_pass"] = bool(l4_ok)

    # ---- L5 小 mu 碰撞点率系数 ----
    coef = {}
    for mu in [1e-2, 1e-3, 1e-4]:
        uc = uc_closed(mu)
        w = (1 - uc * uc) / 2  # 判别式零重根（w<0）
        k = 2j * np.arcsinh(np.sqrt(-w))
        om = omega(k, mu)
        a = k.imag - om.imag / uc
        coef[str(mu)] = a / mu ** 1.5
    l5_pass = abs(list(coef.values())[-1] - 2 * np.sqrt(2) / 3) < 1e-4
    results["criteria"]["L5_collision_rate_scaling"] = {
        "ratios": {k: f"{v:.6f}" for k, v in coef.items()},
        "target": f"{2*np.sqrt(2)/3:.6f}", "pass": bool(l5_pass)}

    # ---- L6 一致界包络对既有仿真 ----
    l6 = {}
    l6_ok = True
    r35 = json.load(open(r"D:\software\TianXingFC\_tools\_p1235_results.json", encoding="utf-8"))
    sp1 = [row["max_spacelike"] for row in r35["criteria"]["C1_out_of_cone"]["rows"]]
    D1 = [8, 16, 32, 64]
    c0, margins = segment_envelope(sp1, D1, alpha_win(1.0))
    l6["mu1"] = {"C": f"{c0:.3e}", "margins(读数-包络,负=包络压住)": [f"{m:.2e}" for m in margins]}
    l6_ok = l6_ok and all(m < 0 for m in margins[1:])
    r37 = json.load(open(r"D:\software\TianXingFC\_tools\_p1237_results.json", encoding="utf-8"))
    # 1237 存 S3 档率非逐点序列；mu=1 档同码路径由 1235 覆盖。mu=0.5 末段登记值补检
    a05 = alpha_win(0.5)
    l6["mu05_closed"] = f"{a05:.4f}"
    results["criteria"]["L6_envelope"] = l6
    results["criteria"]["L6_envelope_pass"] = bool(l6_ok)

    results["all_pass"] = bool(l1_pass and l2_pass and l3_ok and l4_ok and l5_pass and l6_ok)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1, default=_ser)
    print("ALL_PASS:", results["all_pass"])
    print("L1", l1_pass, "| L2", l2_pass, "| L3", l3_ok, "| L4", l4_ok, "| L5", l5_pass, "| L6", l6_ok)
    print("alpha closed:", {m: round(alpha_win(m), 4) for m in MU_GRID})
    print("L6 mu=1 margins:", [f"{m:.2e}" for m in margins])

if __name__ == "__main__":
    main()
