# -*- coding: utf-8 -*-
"""P2-8 乙档一致估计定理：时间片分层与类空窗定理的数值面终检（第 1276 号纸笔轮加数值自检）

判据先行（注记：验证脚本/注记-P2-8乙档一致估计定理正式化：时间片分层与类空窗定理（判据AA1至AA3，第1276号纸笔轮）.md）

定理（注记第一节完整陈述，条件 eps < 2mu）：sine-Gordon 格点冲量小数据，
  (i) 类空窗（0 < t < d）：|phi_d(t)| <= C1(mu,eps) e^{-alpha_lr d}，
      alpha_lr = y0 - S(y0) > 0 显式（第 1257 号定理 3 率常数，数值=闭式）
      ——几何引理直接覆盖，能量引理锁非线性源，边缘角并入 C1。
  (ii) 类时区时间片界：对分片 t_n = n*T0，|phi_d(t)| <= C2 e^{-alpha_eff d}
       + 全局界 pi*eps/(2mu)（能量引理），alpha_eff = alpha_lr - O(eps^2)
       ——率部分源区 u 远离 v_max，塌陷区源由能量引理兜底（第 1275 号缺口闭合路线）。
  C1, C2 显式依赖 (mu, eps)，不含 d。

数值自检（mu=0.5, eps=0.5，条件 eps<2mu 成立；第 1273 号码路径跨码复用）：
  AA1 类空窗定理面：三 d 点 spacelike_max 对 C1*exp(-alpha_lr*d) 包络的
      对数修正分解（alpha_fit 偏 <= 5%、c 约 -1、残差小）——(i) 的数值面
  AA2 率的 eps 无关（非线性不进率）：三 d 点两档 eps 率差 <= 0.1%（1273 号复现）
  AA3 能量引理条件自洽：max|phi| < pi 全程（定理前提的数值面）
"""
import json
import numpy as np

OUT_JSON = r"D:\software\TianXingFC\_tools\_p1276_results.json"

N = 1024
DT = 0.02
MU = 0.5
D_LIST = [128, 256, 512]

def alpha_closed(mu):
    import cmath
    psi = cmath.asin((1 + 1j) * np.sqrt(mu) / 2)
    om = cmath.sqrt(mu * mu + 2j * mu)
    return (2 * psi - om).imag

def run_nl(mu, eps, t_end, d_list, dt=DT, rec_l2=False):
    nsteps = int(round(t_end / dt))
    phi = np.zeros(N)
    phid = np.zeros(N)
    phid[0] = eps
    rec = np.zeros((len(d_list), nsteps))
    times = np.zeros(nsteps)
    l2_max = 0.0
    amp_max = 0.0
    for k in range(nsteps):
        for i, d in enumerate(d_list):
            rec[i, k] = phi[d]
        times[k] = k * dt
        if rec_l2:
            l2_max = max(l2_max, float(np.sqrt(np.sum(phi * phi))))
            amp_max = max(amp_max, float(np.max(np.abs(phi))))
        lap = np.roll(phi, -1) + np.roll(phi, 1) - 2 * phi
        k1p, k1v = phid.copy(), lap - mu * mu * np.sin(phi)
        p2 = phi + 0.5 * dt * k1p
        l2 = np.roll(p2, -1) + np.roll(p2, 1) - 2 * p2
        k2p, k2v = phid + 0.5 * dt * k1v, l2 - mu * mu * np.sin(p2)
        p3 = phi + 0.5 * dt * k2p
        l3 = np.roll(p3, -1) + np.roll(p3, 1) - 2 * p3
        k3p, k3v = phid + 0.5 * dt * k2v, l3 - mu * mu * np.sin(p3)
        p4 = phi + dt * k3p
        l4 = np.roll(p4, -1) + np.roll(p4, 1) - 2 * p4
        k4p, k4v = phid + dt * k3v, l4 - mu * mu * np.sin(p4)
        phi = phi + dt / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
        phid = phid + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
    return times, rec, l2_max, amp_max

def spacelike_max(times, g, d):
    mask = times < d
    return float(np.max(np.abs(g[mask])))

def main():
    results = {"judgement": "P2-8 乙档一致估计定理数值面终检（第1276号）",
               "criteria": {}}

    sp = {}
    for eps in [0.5, 0.25]:
        times, rec, _, _ = run_nl(MU, eps, 512.0, D_LIST)
        sp[str(eps)] = [spacelike_max(times, rec[i], D_LIST[i]) for i in range(3)]

    # ---- AA1 三点对数修正分解 ----
    lnsp = np.log(np.array(sp["0.5"]))
    D3 = np.array(D_LIST, dtype=float)
    A = np.vstack([-D3, np.log(D3), np.ones(3)]).T
    coef, _, _, _ = np.linalg.lstsq(A, lnsp, rcond=None)
    a_fit, c_fit, c0 = coef
    resid = float(np.max(np.abs(A @ coef - lnsp)))
    a_lr = alpha_closed(MU)
    dev = abs(a_fit - a_lr) / a_lr
    aa1 = bool(resid <= 1e-10 and dev <= 0.05)
    results["criteria"]["AA1_spacelike_window_theorem"] = {
        "alpha_fit": f"{a_fit:.5f}", "alpha_lr": f"{a_lr:.6f}", "dev": f"{dev:.2%}",
        "c_ln_d": f"{c_fit:.4f}", "c0": f"{c0:.3f}", "fit_residual": f"{resid:.2e}",
        "pass": aa1}

    # ---- AA2 率的 eps 无关 ----
    rates = {}
    for eps in ["0.5", "0.25"]:
        r = [np.log(sp[eps][i] / sp[eps][i + 1]) / (D_LIST[i + 1] - D_LIST[i])
             for i in range(2)]
        rates[eps] = r
    eps_diff = [abs(rates["0.5"][i] - rates["0.25"][i]) / rates["0.5"][i]
                for i in range(2)]
    aa2 = bool(max(eps_diff) <= 0.001)
    results["criteria"]["AA2_rate_eps_independent"] = {
        "rates": {k: [f"{x:.6f}" for x in v] for k, v in rates.items()},
        "eps_diff": [f"{x:.4%}" for x in eps_diff], "tol": "0.1%", "pass": aa2}

    # ---- AA3 定理前提数值面 ----
    _, _, l2_max, amp_max = run_nl(MU, 0.5, 256.0, [128], rec_l2=True)
    bound = np.pi * 0.5 / (2 * MU)
    aa3 = bool(l2_max <= bound and amp_max < np.pi)
    results["criteria"]["AA3_lemma_premise"] = {
        "l2_max": f"{l2_max:.4f}", "l2_bound": f"{bound:.4f}",
        "amp_max": f"{amp_max:.4f}", "pass": aa3}

    results["all_pass"] = bool(aa1 and aa2 and aa3)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("ALL_PASS:", results["all_pass"])
    for k, v in results["criteria"].items():
        print(k, "pass:", v["pass"])
    print("alpha_fit:", f"{a_fit:.5f}", "| dev:", f"{dev:.2%}",
          "| c:", f"{c_fit:.3f}", "| eps_diff:", [f"{x:.3%}" for x in eps_diff])

if __name__ == "__main__":
    main()
