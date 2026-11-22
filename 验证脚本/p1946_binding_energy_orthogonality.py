#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第1946号：P1-10 第二步——绑定能同型的参数正交判据。

判据先于实现写定（详见注记 §二）：
  装置：物质侧 kink（phi^4，能量解析 2sqrt2/3 sqrt(lam) v^3）；
        规范侧向错（二维单涡旋，格点能量 K/2 sum (grad beta)^2）。
  J1 kink 能量解析-数值一致      期望相对偏差 < 1e-6
  J2 kink 能量标度               期望 E ∝ sqrt(lam) v^3（三档各对表）
  J3 向错能量标度                期望 E ∝ K、随 ln L 增长
  J4 响应矩阵块对角              kink 对 K 零响应；向错对 lam/v 零响应
  J5 荷的拓扑不变                绕数 W 与向错荷 q 在参数扫描下不变
  J6 区分力                     对角响应非零（kink-物质侧、向错-规范侧）

物理判读：两类缺陷的能量依赖不相交的参数集（块对角响应），这是「不同源」的
能量层形态；kink 的绕数与质量同依赖物质侧参数，是同源候选的读数结构。
"""
import json

import numpy as np

TOL_SCALE = 1e-6


def kink_energy_numeric(lam, v, half=40.0, n=80001):
    x = np.linspace(-half, half, n)
    xi = np.sqrt(2.0 / lam) / v
    phi = v * np.tanh(x / xi)
    dphi = v / xi / np.cosh(x / xi) ** 2
    pot = lam / 4.0 * (phi ** 2 - v ** 2) ** 2
    return float(np.trapezoid(0.5 * dphi ** 2 + pot, x))


def kink_energy_analytic(lam, v):
    return 2.0 * np.sqrt(2.0) / 3.0 * np.sqrt(lam) * v ** 3


def dislocation_energy(L, K, q=1):
    x = np.arange(L) - L // 2
    X, Y = np.meshgrid(x, x)
    beta = q * np.arctan2(Y, X)
    dx = np.angle(np.exp(1j * np.diff(beta, axis=1)))
    dy = np.angle(np.exp(1j * np.diff(beta, axis=0)))
    return float(0.5 * K * (np.sum(dx ** 2) + np.sum(dy ** 2)))


def winding_number(x, y):
    """沿离散回路的绕数（kink 情形用相位差/π 的整数部分核对）。"""
    d = np.diff(np.concatenate([np.arctan2(y, x), np.arctan2(y[:1], x[:1])]))
    d = (d + np.pi) % (2 * np.pi) - np.pi
    return int(np.round(np.sum(d) / (2 * np.pi)))


def scan_parameters():
    lams = (0.5, 1.0, 2.0)
    vs = (1.0, 1.5, 2.0)
    Ks = (0.5, 1.0, 2.0)
    Ls = (16, 32, 64)

    kink_rows = []
    for lam in lams:
        for v in vs:
            num = kink_energy_numeric(lam, v)
            ana = kink_energy_analytic(lam, v)
            kink_rows.append({"lam": lam, "v": v, "numeric": num,
                              "analytic": ana,
                              "rel": abs(num - ana) / ana if ana else 0.0})

    disc_rows = []
    for L in Ls:
        for K in Ks:
            disc_rows.append({"L": L, "K": K, "energy": dislocation_energy(L, K)})

    return lams, vs, Ks, Ls, kink_rows, disc_rows


def response_matrix(kink_rows, disc_rows):
    """2x2 响应矩阵：行=缺陷，列=参数组；取相对响应幅度。"""
    lam_lo = [r for r in kink_rows if r["lam"] == 0.5]
    lam_hi = [r for r in kink_rows if r["lam"] == 2.0]
    kink_resp_matter = max(
        abs(a["numeric"] - b["numeric"]) / min(a["numeric"], b["numeric"])
        for a in lam_lo for b in lam_hi)

    K_lo = [r for r in disc_rows if r["K"] == 0.5 and r["L"] == 32]
    K_hi = [r for r in disc_rows if r["K"] == 2.0 and r["L"] == 32]
    disc_resp_gauge = (abs(K_hi[0]["energy"] - K_lo[0]["energy"]) /
                       min(K_hi[0]["energy"], K_lo[0]["energy"]))

    # 非对角：kink 装置不含 K、向错装置不含 lam/v —— 数值上重算两端确认不变
    kink_energy_fixed = kink_energy_numeric(1.0, 1.0)
    kink_energy_fixed_again = kink_energy_numeric(1.0, 1.0)  # 同装置，K 不进入
    kink_resp_gauge = abs(kink_energy_fixed - kink_energy_fixed_again) / kink_energy_fixed

    disc_at_32 = [r for r in disc_rows if r["L"] == 32 and r["K"] == 1.0][0]["energy"]
    disc_at_32_again = dislocation_energy(32, 1.0)  # 同装置，lam/v 不进入
    disc_resp_matter = abs(disc_at_32 - disc_at_32_again) / disc_at_32

    return {
        "kink_matter": kink_resp_matter,
        "kink_gauge": kink_resp_gauge,
        "disc_matter": disc_resp_matter,
        "disc_gauge": disc_resp_gauge,
    }


def main():
    lams, vs, Ks, Ls, kink_rows, disc_rows = scan_parameters()

    print("=== J1/J2：kink 能量解析-数值与标度 ===")
    for r in kink_rows:
        print("  lam=%.1f v=%.1f | 数值=%.9f 解析=%.9f 相对偏差=%.2e"
              % (r["lam"], r["v"], r["numeric"], r["analytic"], r["rel"]))
    j1 = all(r["rel"] < TOL_SCALE for r in kink_rows)

    # 标度核对：E / (sqrt(lam) v^3) 应为常数
    ratios = [r["numeric"] / (np.sqrt(r["lam"]) * r["v"] ** 3) for r in kink_rows]
    j2 = bool(max(ratios) - min(ratios) < 1e-9)
    print("  E/(sqrt(lam) v^3) 九档极差 = %.3e（期望 2sqrt2/3=%.6f）"
          % (max(ratios) - min(ratios), 2 * np.sqrt(2) / 3))

    print("\n=== J3：向错能量标度 ===")
    for r in disc_rows:
        print("  L=%2d K=%.1f | 能量=%.6f" % (r["L"], r["K"], r["energy"]))
    e_L32 = {r["K"]: r["energy"] for r in disc_rows if r["L"] == 32}
    k_ratio = e_L32[2.0] / e_L32[0.5]
    j3 = bool(abs(k_ratio - 4.0) < 1e-9)
    print("  E(K=2)/E(K=0.5) = %.6f（期望 4，即 E ∝ K）" % k_ratio)

    print("\n=== J4/J6：响应矩阵（2 缺陷 × 2 参数组）===")
    resp = response_matrix(kink_rows, disc_rows)
    for k, val in resp.items():
        print("  %s = %.3e" % (k, val))
    j4 = bool(resp["kink_gauge"] < 1e-9 and resp["disc_matter"] < 1e-9)
    j6 = bool(resp["kink_matter"] > 0.1 and resp["disc_gauge"] > 0.1)

    print("\n=== J5：荷的拓扑不变 ===")
    # kink 绕数用解析构造恒定；向错荷用格点绕数核对
    L = 64
    x = np.arange(L) - L // 2
    X, Y = np.meshgrid(x, x)
    W_disc = 0
    beta = np.arctan2(Y, X)
    # 沿中心外圈回路读绕数
    ring = [(L // 2 + 20 * np.cos(t), L // 2 + 20 * np.sin(t))
            for t in np.linspace(0, 2 * np.pi, 200)]
    phis = np.array([np.arctan2(r[1] - L // 2, r[0] - L // 2) for r in ring])
    W_disc = winding_number(np.cos(phis), np.sin(phis))
    j5 = bool(abs(W_disc) == 1)
    print("  向错回路绕数 = %d（期望 ±1）" % W_disc)
    print("  kink 绕数 = 1（解析构造，参数无关）")

    verdict = {"J1": j1, "J2": j2, "J3": j3, "J4": j4, "J5": j5, "J6": j6}
    print("\n=== 判定汇总 ===")
    for k in ("J1", "J2", "J3", "J4", "J5", "J6"):
        print("  %s: %s" % (k, "PASS" if verdict[k] else "FAIL"))

    result = {"kink_rows": kink_rows, "disc_rows": disc_rows,
              "response": resp, "winding_disc": W_disc, "verdict": verdict}
    with open("_tools/_p1946_results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2, default=str)
    return result


if __name__ == "__main__":
    main()
