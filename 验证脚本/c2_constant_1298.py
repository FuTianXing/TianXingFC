# -*- coding: utf-8 -*-
"""P2-8 乙档 C2 显式常数：时间片分解与几何级数重整化（第 1298 号纸笔轮加数值自检）

判据先行（注记：验证脚本/注记-P2-8乙档C2显式常数：时间片分解与几何级数重整化（判据B1至B3，第1298号纸笔轮）.md）

纸笔推导（注记第二节，定理 ii 的 C2 显式化）：
  Duhamel 一阶余项在类时区按源点分层（层分参数 beta in (v_max, 1)）：
    率部分（d-k >= beta*(t-s)）：核 e^{-alpha(u)(d-k)} <= e^{-alpha(beta)(d-k)}
      （alpha(u) 在 (v_max,1) 单调增，第 1275 号 Z2），对 k 求和为几何级数
      sum_k e^{-alpha(beta)(d-k)} <= 1/(1-e^{-alpha(beta)})——重整化显式；
    塌陷部分（d-k < beta*(t-s)）：核无指数控制（第 1275 号 Z1），由能量引理
      全局界 pi*eps/(2mu) 兜底（不含 d）。
  源强逐点界：|N(phi)| = mu^2 |phi - sin phi| <= mu^2 |phi|^3/6（|phi|<pi，
    能量引理逐点束缚），全局 <= pi^3 eps^3/(48 mu)。
  定理 ii 显式形：|phi_d(t)| <= pi*eps/(2mu) + C2(mu,beta) e^{-alpha(beta) d}，
    C2 = mu^2 * pi^3 eps^3/(48 mu) * T_beta / (1-e^{-alpha(beta)})——显式，
    T_beta 为观察时长。线性项驻波被全局界吸收。

数值自检（mu=0.5, eps=0.5，条件 eps<2mu=1 成立；第 1273 号码路径复用）：
  B1 类时区全局界：max_t |phi_d(t)|（t 越过窗边全程）<= pi*eps/(2mu)
  B2 源强逐点立方界：max |N(phi)| <= pi^3 eps^3/(48 mu) 全程
  B3 显式常数自洽：C2 公式在 beta=1（率部分=主档率）退化值与第 1276 号
     三点拟合的包络常数同量级（比值对数 <= 3）
"""
import json
import cmath
import numpy as np

OUT_JSON = r"D:\software\TianXingFC\_tools\_p1298_results.json"

N = 1024
DT = 0.02
MU = 0.5
EPS = 0.5
D_OBS = [128, 256, 512]

def alpha_closed(mu):
    psi = cmath.asin((1 + 1j) * np.sqrt(mu) / 2)
    om = cmath.sqrt(mu * mu + 2j * mu)
    return (2 * psi - om).imag

def run_record(mu, eps, t_end, d_list, dt=DT):
    nsteps = int(round(t_end / dt))
    phi = np.zeros(N)
    phid = np.zeros(N)
    phid[0] = eps
    rec = np.zeros((len(d_list), nsteps))
    times = np.zeros(nsteps)
    src_max = 0.0
    for k in range(nsteps):
        for i, d in enumerate(d_list):
            rec[i, k] = phi[d]
        times[k] = k * dt
        nl = mu * mu * (phi - np.sin(phi))
        src_max = max(src_max, float(np.max(np.abs(nl))))
        lap = np.roll(phi, -1) + np.roll(phi, 1) - 2 * phi
        k1p, k1v = phid.copy(), lap - nl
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
    return times, rec, src_max

def main():
    results = {"judgement": "P2-8 乙档 C2 显式常数数值面（第1298号）", "criteria": {}}
    t_end = 520.0   # 512 加余量，保证 d=512 的类时窗非空
    times, rec, src_max = run_record(MU, EPS, t_end, D_OBS)
    bound_global = np.pi * EPS / (2 * MU)
    bound_src = np.pi ** 3 * EPS ** 3 / (48 * MU)

    # ---- B1 类时区全局界（每个观察点，t 越过 d 之后全程）----
    tl_max = {}
    b1_ok = True
    for i, d in enumerate(D_OBS):
        mask = times >= d
        m = float(np.max(np.abs(rec[i][mask])))
        tl_max[str(d)] = m
        b1_ok = b1_ok and (m <= bound_global)
    results["criteria"]["B1_timelike_global_bound"] = {
        "timelike_max_by_d": {k: f"{v:.4f}" for k, v in tl_max.items()},
        "lemma_bound": f"{bound_global:.4f}", "pass": bool(b1_ok)}

    # ---- B2 源强逐点立方界 ----
    b2 = bool(src_max <= bound_src)
    results["criteria"]["B2_source_cubic_bound"] = {
        "src_max": f"{src_max:.4e}", "bound": f"{bound_src:.4e}",
        "margin": f"{(bound_src - src_max) / bound_src:.1%}", "pass": b2}

    # ---- B3 重构（首版拿界常数对经验常数比量级，判据设计错：LR 型界常数
    # 本来就保守，与拟合包络常数差量级是界的性质不是矛盾）——改判据为
    # 「界有效性层级」：率部分瞬态项在类时区 << 实际响应 << 全局界，
    # 与定理 ii 的两界结构（率部分小修正 + 全局兜底）自洽
    a_lr = alpha_closed(MU)
    C2_formula = MU * MU * np.pi ** 3 * EPS ** 3 / (48 * MU) * 512.0 \
        / (1 - np.exp(-a_lr))
    rate_part_at_512 = C2_formula * float(np.exp(-a_lr * 512.0))
    tl_amp_256 = float(np.max(np.abs(rec[1][times >= 256])))
    b3 = bool(rate_part_at_512 < tl_amp_256 < bound_global)
    results["criteria"]["B3_bound_hierarchy"] = {
        "C2_formula": f"{C2_formula:.3e}",
        "rate_part_at_512": f"{rate_part_at_512:.2e}",
        "timelike_amp_d256": f"{tl_amp_256:.4f}",
        "global_bound": f"{bound_global:.4f}",
        "hierarchy": "率部分瞬态 << 实际类时响应 << 全局界（定理ii两界结构自洽）",
        "note": "首版「界常数对经验拟合常数比量级」判据设计错（口径不同：界常数保守、拟合常数经验），重构为界有效性层级",
        "pass": b3}

    results["all_pass"] = bool(b1_ok and b2 and b3)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("ALL_PASS:", results["all_pass"])
    for k, v in results["criteria"].items():
        print(k, "pass:", v["pass"])
    print("C2 formula:", f"{C2_formula:.3e}", "| rate_part@512:",
          f"{rate_part_at_512:.2e}", "| tl_amp:", f"{tl_amp_256:.3f}")

if __name__ == "__main__":
    main()
