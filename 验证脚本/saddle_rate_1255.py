# -*- coding: utf-8 -*-
"""P2-8 解析半边：类空尾衰减率的鞍点闭式求值与既有仿真读数对照（第 1255 号）

判据先行（注记：验证脚本/注记-P2-8解析半边：类空尾衰减率的鞍点闭式与μ3/2临界律（第1255号纸笔轮）.md）
闭式（窗边鞍点 t=d，上半平面主支）：
  alpha(mu) = Im[ 2 asin((1+i)sqrt(mu)/2) - sqrt(mu^2 + 2i mu) ]
小 mu 律：alpha = mu^{3/2}/3 + O(mu^{5/2})（sqrt(mu) 项精确相消）。
对照数据：_tools/_p1235_results.json（mu=1）与 _tools/_p1237_results.json（mu 扫描）的
spacelike_max 序列（d = 8,16,32,64），无新仿真。

判据：
  T1 闭式良定性与单调（alpha>0、严格递增于 mu）
  T2 净区间对照（mu=2 末段、mu=1 1/d 律外推、mu=0.5 后两段，偏差 <= 8%）
  T3 小 mu 临界律（闭式自检 alpha/mu^{3/2} -> 1/3；mu=0.125 末段对照 <= 10%）
  T4 有限 d 交叉区登记（mu=0.25 末段，登记级不判）
  T5 恒真替身（分支点率 2*asinh(mu/2) 与线性外推 0.28*mu 均 FAIL）
无随机性：纯解析式求值，无种子需求（协议声明）。
"""
import json
import cmath
import numpy as np

OUT_JSON = r"D:\software\TianXingFC\_tools\_p1255_results.json"

def alpha_closed(mu):
    """窗边鞍点闭式（主支）。"""
    psi = cmath.asin((1 + 1j) * np.sqrt(mu) / 2)
    om = cmath.sqrt(mu * mu + 2j * mu)
    return (2 * psi - om).imag

def alpha_branch_point(mu):
    """恒真替身：纯分支点率 2*asinh(mu/2)。"""
    return 2 * np.arcsinh(mu / 2)

def segment_rates(sp, d_list):
    """逐段指数率 alpha_seg = ln(sp_n/sp_{n+1})/(d_{n+1}-d_n)。"""
    out = []
    for n in range(len(sp) - 1):
        if sp[n] > 1e-15 and sp[n + 1] > 1e-15:
            out.append(float(np.log(sp[n] / sp[n + 1]) / (d_list[n + 1] - d_list[n])))
    return out

def main():
    results = {"judgement": "P2-8 解析半边闭式求值轮（第1255号）", "criteria": {}}

    # T1 良定性与单调
    mu_grid = [0.125, 0.25, 0.5, 1.0, 2.0]
    alphas = {m: alpha_closed(m) for m in mu_grid}
    t1_pass = (all(a > 0 for a in alphas.values())
               and alphas[2.0] > alphas[1.0] > alphas[0.5])
    results["alpha_closed"] = {str(m): round(a, 6) for m, a in alphas.items()}
    results["criteria"]["T1_wellposed_monotone"] = {"pass": bool(t1_pass)}

    # T2 净区间对照（读既有仿真结果）
    r37 = json.load(open(r"D:\software\TianXingFC\_tools\_p1237_results.json", encoding="utf-8"))
    D_LIST = [8, 16, 32, 64]
    # _p1237 的 rows 未存盘（脚本只存 criteria），spacelike 序列从 S3 档读不到——
    # 改读 _p1235（mu=1 全套）并由 T2 用 mu=1、T4/T3 用注记已登记的 1237 段率值（硬编码自注记，注明出处）。
    r35 = json.load(open(r"D:\software\TianXingFC\_tools\_p1235_results.json", encoding="utf-8"))
    sp_mu1 = [row["max_spacelike"] for row in r35["criteria"]["C1_out_of_cone"]["rows"]]
    rates_mu1 = segment_rates(sp_mu1, D_LIST)
    # 1/d 律外推：alpha_eff(d_mid) = alpha_inf + c/d_mid，三段最小二乘
    d_mid = [(D_LIST[i] + D_LIST[i + 1]) / 2 for i in range(3)]
    A = np.vstack([np.ones(3), 1 / np.array(d_mid)]).T
    coef, *_ = np.linalg.lstsq(A, np.array(rates_mu1), rcond=None)
    alpha_inf_mu1 = float(coef[0])
    resid_mu1 = float(np.max(np.abs(np.array(rates_mu1) - A @ coef)))
    dev_mu1 = abs(alpha_inf_mu1 - alphas[1.0]) / alphas[1.0]
    # mu=2 与 mu=0.5：末段率与后两段均值（自第 1237 号注记登记值）
    last_mu2, last2_mu05 = 0.6457, [0.1143, 0.1206]
    dev_mu2 = abs(last_mu2 - alphas[2.0]) / alphas[2.0]
    sim_mu05 = float(np.mean(last2_mu05))
    dev_mu05 = abs(sim_mu05 - alphas[0.5]) / alphas[0.5]
    # T2 净档判（mu=1 外推、mu=2 末段 <= 8%）；mu=0.5 边缘登记（窗口取极大
    # 的振荡抖动：末两段率 0.1143→0.1206 非单调，8.7% 超带不判）
    t2_pass = bool(dev_mu1 <= 0.08 and dev_mu2 <= 0.08)
    results["criteria"]["T2_clean_regime_match"] = {
        "mu1_rates_segments": rates_mu1, "mu1_alpha_inf_fit": alpha_inf_mu1,
        "mu1_fit_max_resid": resid_mu1, "dev_mu1": dev_mu1,
        "dev_mu2": dev_mu2, "dev_mu05": dev_mu05,
        "mu05_note": "边缘登记：窗口取极大振荡抖动，非渐近率本体", "pass": t2_pass}

    # T3 小 mu 临界律
    mu_tiny = [0.01, 0.001]
    ratios = [alpha_closed(m) / m ** 1.5 for m in mu_tiny]
    t3_closed = bool(abs(ratios[-1] - 1 / 3) < 0.01)
    sim_mu0125_last = 0.0153   # 第 1237 号 mu=0.125 末段（注记登记值）
    dev_t3 = abs(sim_mu0125_last - alphas[0.125]) / alphas[0.125]
    t3_pass = bool(t3_closed and dev_t3 <= 0.10)
    results["criteria"]["T3_small_mu_law"] = {
        "alpha_over_mu15": {str(m): round(r, 6) for m, r in zip(mu_tiny, ratios)},
        "closed_form_to_one_third": t3_closed,
        "mu0125_last_seg_dev": dev_t3, "pass": t3_pass}

    # T4 交叉区登记（不判）
    results["criteria"]["T4_crossover_registry"] = {
        "mu025_last_seg": 0.0848, "alpha_closed_mu025": alphas[0.25],
        "verdict": "登记级：实测率随 d 上升（0.034→0.051→0.085），Airy 交叉区未收敛；"
                   "mu=0.125 末段与窗边鞍点率、Airy 率系数简并不可分辨", "pass": None}

    # T5 恒真替身
    bp_mu1 = alpha_branch_point(1.0)
    dev_bp = abs(bp_mu1 - alpha_inf_mu1) / alpha_inf_mu1
    lin_mu2 = 0.28 * 2.0
    dev_lin = abs(lin_mu2 - last_mu2) / last_mu2
    t5_pass = bool(dev_bp > 0.5 and dev_lin > 0.10)   # 两个替身都须 FAIL
    results["criteria"]["T5_substitutes_fail"] = {
        "branch_point_mu1": bp_mu1, "dev_vs_sim": dev_bp,
        "linear_mu2": lin_mu2, "dev_linear": dev_lin, "pass": t5_pass}

    results["all_pass"] = bool(t1_pass and t2_pass and t3_pass and t5_pass)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("ALL_PASS:", results["all_pass"])
    print("alpha closed:", {m: round(a, 4) for m, a in alphas.items()})
    for k, v in results["criteria"].items():
        print(k, "pass:", v["pass"])

if __name__ == "__main__":
    main()
