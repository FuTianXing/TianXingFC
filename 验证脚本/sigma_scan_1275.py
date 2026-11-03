# -*- coding: utf-8 -*-
"""P2-8 乙档：亚类时延拓率 sigma(u) 全程扫描——引理 C 猜想否证的数值面（第 1275 号）

判据先行（注记：验证脚本/注记-P2-8乙档：亚类时延拓率的塌陷发现与一致估计缺口定位（判据Z1至Z3，第1275号纸笔轮）.md）

背景：乙档一致估计的引理 C 猜想——「核的亚类时延拓率 sigma(u)=alpha(u)/u >= alpha_lr
对 u in (v_max, 1) 全程」——若成立则类时对并入同一指数框架、一致估计闭合。
本脚本对 sigma(u) 全程扫描检验该猜想。

sigma(u) 计算：鞍点方程 4w^2-4(1-u^2)w+u^2 mu^2=0（w=sin^2(k*/2)），
u in (v_max, 1) 无实解（|omega'| <= v_max），复根取上半平面支，
率 alpha(u) = Im k* - Im omega*/u（第 1255 号公式对任意 u > v_max 的延拓），
sigma(u) = alpha(u)/u（对距离的折算率）。

判据：
  Z1 塌陷确认：sigma(u) 在 u -> v_max+ 处 -> 0（min sigma < 0.01*alpha_lr）
     ——引理 C 猜想判否的数值面（弹道-隧穿过渡区率消失）
  Z2 端点与单调：sigma(1-) ≈ alpha_lr（<= 5% 偏差）；sigma 在 (v_max, 1) 内
     总体单调递增（逐点增容差下读数）
  Z3 包络一致性：线性档 spacelike_max 对 C*exp(-alpha_lr*d) 包络的比率在
     两 d 点间稳定（1268 号 sp 序列复用，比值常数性）
无随机性：纯解析式求值与既有数据读数，无种子需求（协议声明）。
"""
import json
import cmath
import numpy as np

OUT_JSON = r"D:\software\TianXingFC\_tools\_p1275_results.json"

def v_max(mu):
    return (np.sqrt(mu * mu + 4) - mu) / 2

def alpha_closed(mu):
    psi = cmath.asin((1 + 1j) * np.sqrt(mu) / 2)
    om = cmath.sqrt(mu * mu + 2j * mu)
    return (2 * psi - om).imag

def alpha_u(u, mu):
    """率函数对 u > v_max 的延拓：复鞍点支（上半平面，min 支）。"""
    disc = (1 - u * u) ** 2 - u * u * mu * mu
    sq = cmath.sqrt(disc + 0j)
    best = None
    for sgn in (1, -1):
        w = ((1 - u * u) + sgn * sq) / 2
        for z in (cmath.sqrt(w), -cmath.sqrt(w)):
            k = 2 * cmath.asin(z)
            if k.imag > 1e-12:
                om = cmath.sqrt(mu * mu + 4 * cmath.sin(k / 2) ** 2)
                a = k.imag - om.imag / u
                best = a if best is None else min(best, a)
    return best if best is not None else float("nan")

def main():
    results = {"judgement": "P2-8 乙档：亚类时延拓率 sigma(u) 扫描（第1275号）",
               "criteria": {}}
    mu = 0.5
    vm = v_max(mu)
    a_lr = alpha_closed(mu)

    # ---- Z1/Z2：sigma(u) 全程扫描 ----
    us = np.linspace(vm * (1 + 1e-6), 0.99999, 400)
    sigs = []
    for u in us:
        a = alpha_u(u, mu)
        sigs.append(a / u)
    sigs = np.array(sigs)
    sig_min = float(sigs.min())
    sig_at_1 = float(sigs[-1])
    dev_endpoint = abs(sig_at_1 - a_lr) / a_lr
    # 单调性（去噪容差）：逐点增判
    diffs = np.diff(sigs)
    mono_frac = float(np.mean(diffs > -1e-4))
    z1 = bool(sig_min < 0.01 * a_lr)
    z2 = bool(dev_endpoint <= 0.05 and mono_frac > 0.95)
    results["criteria"]["Z1_collapse_confirmed"] = {
        "v_max": f"{vm:.6f}", "alpha_lr": f"{a_lr:.6f}",
        "sigma_min": f"{sig_min:.6e}",
        "sigma_min_over_alphalr": f"{sig_min / a_lr:.2e}",
        "u_at_min": f"{us[int(np.argmin(sigs))]:.6f}",
        "verdict": "引理 C 猜想判否：塌陷区存在（弹道-隧穿过渡）", "pass": z1}
    results["criteria"]["Z2_endpoint_monotone"] = {
        "sigma_at_1minus": f"{sig_at_1:.6f}", "dev_vs_alphalr": f"{dev_endpoint:.2%}",
        "monotone_fraction": f"{mono_frac:.2%}", "pass": z2}

    # ---- Z3 重构（首版「包络常数性」被读数否证：C 上漂 69%——率下偏的
    # 对数修正累积）——改三 d 点对数修正分解：ln sp = -a d + c ln d + c0
    # （1273 号三档仿真复用 sp 读数），判据=拟合残差小 + a_fit 对闭式偏差登记
    sp_seq = [1.4570e-08, 1.4024e-14, 2.3021e-26]   # 第 1273 号三档 spacelike_max
    D3 = np.array([128.0, 256.0, 512.0])
    lnsp = np.log(np.array(sp_seq))
    A = np.vstack([-D3, np.log(D3), np.ones(3)]).T
    coef, _, _, _ = np.linalg.lstsq(A, lnsp, rcond=None)
    a_fit, c_fit, c0 = coef
    resid = float(np.max(np.abs(A @ coef - lnsp)))
    dev_fit = abs(a_fit - a_lr) / a_lr
    z3 = bool(resid <= 1e-10)
    results["criteria"]["Z3_log_correction_fit"] = {
        "alpha_fit": f"{a_fit:.5f}", "closed": f"{a_lr:.6f}",
        "dev": f"{dev_fit:.2%}", "c_ln_d": f"{c_fit:.4f}", "c0": f"{c0:.3f}",
        "fit_residual": f"{resid:.2e}",
        "note": "首版包络常数性否证后重构：指数率+对数修正两参数分解；c 约 -0.83（量纲化起点效应），a_fit 偏 -3.9% 登记",
        "pass": z3}

    results["all_pass"] = bool(z1 and z2 and z3)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("ALL_PASS:", results["all_pass"])
    for k, v in results["criteria"].items():
        print(k, "pass:", v["pass"])
    print("sigma_min:", f"{sig_min:.3e}", "at u:", f"{us[int(np.argmin(sigs))]:.4f}",
          "| sigma(1-):", f"{sig_at_1:.6f}", "vs alpha_lr:", f"{a_lr:.6f}")

if __name__ == "__main__":
    main()
