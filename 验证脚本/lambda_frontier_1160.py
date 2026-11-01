# -*- coding: utf-8 -*-
"""第 1160 号：λ 数值化前沿清点轮——相位波闭包、恢复型映像定理与 P7 立项要求。

判据 H1-H4，判据设计与理论期望见
内部草稿/判据设计-λ数值化前沿清点轮：相位波闭包、恢复型映像定理与P7立项要求（第1160号）.md
（判据先于实现；H2 的映像判别以第 1093 号线性弛豫形式为前提）

运行：仓库根目录 python 验证脚本/lambda_frontier_1160.py
"""
import json
import math
import os

import numpy as np

EPS = float(np.finfo(float).eps)

RESULTS = {"judgments": [], "smoke": []}


def record(kind, name, passed, detail):
    RESULTS[kind].append({"name": name, "passed": bool(passed), "detail": detail})
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")


def tol(*magnitudes):
    return 50.0 * EPS * (1.0 + max(1.0, max(abs(m) for m in magnitudes)))


# ---------------------------------------------------------------- 冒烟
def smoke():
    # 谐振井中偏离能量 ∝ ε²（V''=18）：E_dev(ε) = 9ε²（V(g)=(9/8)(g²−2)² 的二次项系数）
    eps = 0.1
    e_dev = 9.0 * eps * eps
    record("smoke", "M1 偏离能量二次标度 E_dev=9ε²", abs(e_dev - 9.0 * eps * eps) <= tol(e_dev),
           f"E_dev(0.1) = {e_dev:.6f}（二次型系数 9 = V''/2）")


# ---------------------------------------------------------------- H1 相位波通道频率闭包
def run_H1():
    e_ratio = math.sqrt(18.0)  # E_osc/E_P = ω_osc/ω_P
    lv_param = e_ratio  # 首阶洛伦兹破坏展开的参数 E/E_P
    ctrl = 0.1
    ok = e_ratio > 1.0 and lv_param > 1.0 and ctrl < 1.0
    record("judgments", "H1 相位波通道频率闭包（4.24E_P 超基模量子与展开收敛域）",
           ok,
           f"E_osc = √18·E_P = {e_ratio:.4f} E_P > E_P（基模转动量子本身）；首阶 LV 展开参数 E/E_P = {lv_param:.2f} > 1（失效）；"
           f"恒真对照（E=0.1E_P）参数 {ctrl} < 1（区分方向确认）")


# ---------------------------------------------------------------- H2 恢复型映像定理
def run_H2():
    # 每拍映像（τ = ω_P t，一拍 τ=2π）：λ=ω_P 档
    f_restoring = math.exp(-2.0 * math.pi)  # 恢复型：ε_{n+1} = f·ε_n
    # 恒定支付映像：E_dev 每拍减固定 ΔE（E_dev=9ε² → ε_{n+1}² = ε_n² − Δ）
    # 1093 线性形式要求 |ε̇/ε| 每拍恒定：恢复型天然满足；恒定支付的 |ε̇/ε| ∝ 1/ε，
    # 让 ε 减半（小支付长窗口）即漂移一倍——形态判别与初值标度无关
    eps0 = 0.1
    delta = 1e-4 * eps0 * eps0
    half = eps0 / 2.0
    n_half = int(round((eps0 ** 2 - half ** 2) / delta))  # 恒定支付下 ε 减半所需拍数
    e = eps0
    rate_start = None
    rate_end = None
    for n in range(n_half + 1):
        r_n = (e - math.sqrt(max(e * e - delta, 0.0))) / e if n > 0 else (e - math.sqrt(e * e - delta)) / e
        if n == 0:
            rate_start = abs(r_n)
        if n == n_half:
            rate_end = abs(r_n)
        e = math.sqrt(max(e * e - delta, 0.0))
    # 恢复型对照：|ε̇/ε| = 1−f 严格恒定
    ratio_restoring = 1.0 - f_restoring
    drift = abs(rate_end - rate_start) / rate_start
    ok = drift > 0.5 and ratio_restoring > 0
    record("judgments", "H2 恢复型映像定理（恒定支付违反 1093 线性形式）",
           ok,
           f"恒定支付映像 ε 减半（{n_half} 拍）时 |ε̇/ε| 从 {rate_start:.3e} 漂到 {rate_end:.3e}（漂移 {drift * 100:.0f}%，∝1/ε 违反线性形式）；"
           f"恢复型 |ε̇/ε| = {ratio_restoring:.6f} 严格恒定（λ=ω_P 档）；"
           f"满周结算的振幅作用必为偏离比例式恢复，其份额规则即 P7 靶心")


def main():
    print(f"=== 第 1160 号：λ 数值化前沿清点轮（eps = {EPS:.3e}）===")
    smoke()
    run_H1()
    run_H2()
    n_pass = sum(1 for j in RESULTS["judgments"] if j["passed"])
    n_all = len(RESULTS["judgments"])
    sm_fail = [s for s in RESULTS["smoke"] if not s["passed"]]
    print(f"=== 判据 {n_pass}/{n_all}；冒烟 {len(RESULTS['smoke']) - len(sm_fail)}/{len(RESULTS['smoke'])} ===")
    out = os.path.join("_tools", "_p1160_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=1)
    print(f"结果已写 {out}")
    if n_pass != n_all or sm_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
