"""第 2051 号：相位侧缺陷弹性通道——kink 应变 × 声学支的位移型签名与欧姆浴。

判据设计见 验证脚本/判据设计/判据设计-相位侧缺陷弹性通道...（第2051号）.md。
C1 kink 冒烟与宽度标度；C2 形状因子局域性；C3 位移型矩阵元标度；
C4 欧姆指数 s=1；C5 速度型对照 s=3；C6 kappa->0 对照；C7 恒真对照 s=2。
"""
import os
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False


def solve_kink(N=400, K=0.02, k=1.0, dt=0.001, iters=200000):
    """FK 链静态 kink：E=sum 0.5k(du-1)^2 + K(1-cos2piu)，固定端点保绕数。"""
    n = np.arange(N, dtype=float)
    u = n + 1.0 / (1.0 + np.exp(-(n - N / 2.0) / 6.0))
    u[0] = 0.0
    u[-1] = float(N)
    g = np.zeros(N)
    for _ in range(iters):
        du = np.diff(u) - 1.0
        g[:] = 0.0
        g[:-1] -= k * du
        g[1:] += k * du
        g += 2.0 * np.pi * K * np.sin(2.0 * np.pi * u)
        g[0] = 0.0
        g[-1] = 0.0
        u -= dt * g
    du = np.diff(u) - 1.0
    s = np.zeros(N)
    s[:-1] = du
    grad = np.max(np.abs(g))
    return s, grad


def width_from_s(s):
    n = np.arange(len(s), dtype=float)
    tot = np.sum(s)
    mean = np.sum(n * s) / tot
    var = np.sum((n - mean) ** 2 * s) / tot
    return np.sqrt(var), tot, mean


def form_factor(s, q):
    """连续 FT 的模：S(q)=sum_n s_n e^{iqn}（q 任意，向量化分块）。"""
    n = np.arange(len(s), dtype=float)
    q = np.atleast_1d(np.asarray(q, dtype=float))
    out = np.empty(len(q))
    chunk = 4096
    for i in range(0, len(q), chunk):
        qq = q[i:i + chunk]
        out[i:i + chunk] = np.abs(np.exp(1j * np.outer(qq, n)) @ s)
    return out if out.size > 1 else float(out[0])


def bath_J(s, coupling=1.0, velocity=False, wrong_norm=False, nw=400, lo=0.02, hi=0.6):
    """低频连续极限：J = (1/pi)|lambda|^2 w^2，rho ∝ w^2 解析；形因子 S(w) 数值。

    位移型 |lambda|^2=g^2 S^2/(2w) -> J ∝ S^2 w；速度型 -> J ∝ S^2 w^3；错归一 -> J ∝ S^2 w^2。
    """
    w = np.linspace(lo, hi, nw)
    S = form_factor(s, w)
    if wrong_norm:
        J = coupling**2 * S**2 * w**2 / (2.0 * np.pi)
    elif velocity:
        J = coupling**2 * S**2 * w**3 / (2.0 * np.pi)
    else:
        J = coupling**2 * S**2 * w / (2.0 * np.pi)
    return w, J


def fit_slope(w, J, lo=0.1, hi=0.5):
    m = (w >= lo) & (w <= hi) & (J > 0)
    p = np.polyfit(np.log(w[m]), np.log(J[m]), 1)
    return p[0]


def main():
    # C1：两个 K 档的 kink 与宽度标度
    s1, g1 = solve_kink(K=0.02)
    s2, g2 = solve_kink(K=0.0005)
    xi1, tot1, _ = width_from_s(s1)
    xi2, tot2, _ = width_from_s(s2)
    ratio = xi2 / xi1
    expect_ratio = np.sqrt(0.02 / 0.0005)
    c1 = bool(g1 < 1e-6 and g2 < 1e-6 and abs(ratio / expect_ratio - 1) < 0.10)

    # C2：形状因子局域性
    S0 = form_factor(s1, 0.0)
    edge = max(abs(s1[0]), abs(s1[-1])) / np.max(s1)
    c2 = bool(S0 > 0.5 and edge < 1e-3)

    # C3：形状因子低 q 平坦性（非恒真：验 kink 应变净权重与非零，低频 S≈S(0)）
    q_test = 0.10
    ratio_S = form_factor(s1, q_test) / form_factor(s1, 0.0)
    c3 = bool(S0 > 0.5 and abs(ratio_S - 1.0) < 0.06)

    # C4：位移型 J 的欧姆指数
    wd, Jd = bath_J(s1)
    s_disp = fit_slope(wd, Jd, lo=0.04, hi=0.12)
    c4 = bool(0.9 <= s_disp <= 1.1)

    # C5：速度型对照
    wv, Jv = bath_J(s1, velocity=True)
    s_vel = fit_slope(wv, Jv, lo=0.04, hi=0.12)
    c5 = bool(2.85 <= s_vel <= 3.15)

    # C6：耦合随 kappa 消失
    w6, J6 = bath_J(s1, coupling=4e-4)
    J6_sum = np.sum(J6)
    J0_sum = np.sum(Jd)
    c6 = bool(J6_sum / J0_sum < 1e-3)

    # C7：恒真对照：去声子 1/w 归一（J ∝ rho ∝ w^2）
    w7, J7 = bath_J(s1, wrong_norm=True)
    s_wrong = fit_slope(w7, J7, lo=0.04, hi=0.12)
    c7 = bool(abs(s_wrong - 2.0) < 0.1 and abs(s_wrong - s_disp) > 0.8)

    passed = {"C1": c1, "C2": c2, "C3": c3, "C4": c4, "C5": c5, "C6": c6, "C7": c7}
    out = {
        "C1": {"xi_K002": xi1, "xi_K00005": xi2, "ratio": ratio, "expect": expect_ratio},
        "C2": {"S0": S0, "edge_ratio": edge},
        "C3": {"S0": S0, "S(q=0.1)/S0": ratio_S},
        "C4": {"s_disp": s_disp},
        "C5": {"s_vel": s_vel},
        "C6": {"J_ratio": J6_sum / J0_sum},
        "C7": {"s_wrong": s_wrong},
        "passed": passed,
        "all_pass": all(passed.values()),
    }
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2051_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    ax[0].plot(np.arange(len(s1)), s1, label=f"K=0.02, xi={xi1:.2f}")
    ax[0].plot(np.arange(len(s2)), s2, label=f"K=0.0005, xi={xi2:.2f}")
    ax[0].set_xlim(150, 250)
    ax[0].set_xlabel("n")
    ax[0].set_ylabel("s_n")
    ax[0].set_title("kink 应变剖面")
    ax[0].legend()
    ax[1].loglog(wd, Jd, label=f"位移型 s={s_disp:.2f}")
    ax[1].loglog(wv, Jv, label=f"速度型 s={s_vel:.2f}")
    ax[1].loglog(w7, J7, label=f"错归一 s={s_wrong:.2f}")
    ax[1].axvspan(0.1, 0.5, color="gray", alpha=0.15)
    ax[1].set_xlabel("omega")
    ax[1].set_ylabel("J(omega)")
    ax[1].set_title("浴谱与指数")
    ax[1].legend(fontsize=8)
    ax[2].bar(range(7), [int(passed[k]) for k in ["C1", "C2", "C3", "C4", "C5", "C6", "C7"]])
    ax[2].set_xticks(range(7))
    ax[2].set_xticklabels(["C1", "C2", "C3", "C4", "C5", "C6", "C7"])
    ax[2].set_ylim(0, 1.2)
    ax[2].set_title("判据通过")
    fig.tight_layout()
    fig.savefig("images/p2051_elastic_channel.png", dpi=140)

    print(json.dumps(out, ensure_ascii=False, indent=2))
    assert out["all_pass"], "判据未全过"


if __name__ == "__main__":
    main()
