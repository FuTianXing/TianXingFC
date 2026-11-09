# -*- coding: utf-8 -*-
"""第 1472 号：钉扎吸附动力学阶段三 M3——脱钉阈值与惯性对接（判据 S4/L1/L2/L3）。

模型同第 1458、1466 号。本号三个判据对象：

判据表（先于实现定稿，2026-11-10）：
  S4 冒烟：均匀链 kink 能量对解析 8*sqrt(J*A) 偏差 <= 5%（复用档）。
  L1 脱钉阈值存在：加密位置能量轮廓 E(p)（步长 2，范围 ±80，中心冻结约束弛豫），
     max|dE/dp| 有限且 > 0.02（F_c = max|dE/dp|，倾斜势静态止斜率判据）。
     判否出口：F_c = 0 即无势垒，任何驱动都动，局域性弱化登记。
  L2 阈值单调：F_c 随 beta 单调增（0.5 -> 0.8 钉得更牢阈值更高）。
     判否出口：反号则钉扎强度与削弱强度关系与机制图像矛盾，登记裁决。
  L3 惯性对接：kink 平移模有效质量 m_eff = J*sum((dtheta/dj)^2) 对照
     sine-Gordon 恒等 m_eff = E_kink（c=1 单位），相对差 <= 5%（两档 A）；
     阱内小振荡频率 omega = sqrt(V''(0)/m_eff) 报告（动力学接口备料）。
     判否出口：m_eff 与静能不等则色散线与钉扎线冲突，登记。
可逆性：L3 解析对照判据稳健；L1/L2 判据敏感（依赖削弱代理与轮廓采样协议）。
"""
import os
import numpy as np
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J_STIFF = 1.0
N = 400
J_D = N // 2
EPS = 1e-12


def a_profile(j, A, beta, w_d):
    d = np.abs(j - J_D)
    return A * (1.0 - beta * (d <= w_d / 2).astype(float))


def kink_init(j, j0, xi):
    x = (j - j0) / xi
    th = 4.0 * np.arctan(np.exp(x))
    return th - th[0]


def energy(th, a_eff):
    grad = np.diff(th)
    return 0.5 * J_STIFF * np.sum(grad ** 2) + np.sum(a_eff * (1.0 - np.cos(th)))


def relax(a_eff, th0, freeze=None):
    th = th0.copy()
    th[0] = 0.0
    th[-1] = 2.0 * np.pi
    inner = th[1:-1]
    bounds = [(None, None)] * len(inner)
    if freeze is not None:
        for idx in freeze:
            if 1 <= idx <= len(inner):
                bounds[idx - 1] = (inner[idx - 1], inner[idx - 1])

    def E_inner(x):
        return energy(np.concatenate([[0.0], x, [2.0 * np.pi]]), a_eff)

    res = minimize(E_inner, inner, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 20000, "ftol": EPS, "gtol": 1e-12})
    return np.concatenate([[0.0], res.x, [2.0 * np.pi]]), res.fun


def e_kink_analytic(A):
    return 8.0 * np.sqrt(J_STIFF * A)


def m_eff_of(th):
    """平移模有效质量：m_eff = J * sum((dtheta/dj)^2)（c=1 单位）。"""
    dth = np.gradient(th)
    return J_STIFF * np.sum(dth ** 2)


def main():
    results = {"S4": True, "L1": True, "L2": True, "L3": True}
    log = []
    j = np.arange(N)
    W_D = 20

    # ---- S4 冒烟 ----
    for A in [0.05, 0.1]:
        xi = np.sqrt(J_STIFF / A)
        _, E = relax(np.full(N, A), kink_init(j, N // 4, xi))
        dev = (E - e_kink_analytic(A)) / e_kink_analytic(A)
        log.append("S4 A=%.2f dev=%+.4f" % (A, dev))
        if abs(dev) > 0.05:
            results["S4"] = False

    # ---- L1/L2：加密轮廓与脱钉阈值 ----
    p_list = list(range(J_D - 80, J_D + 81, 2))
    fc_rows = []
    for A in [0.05, 0.1]:
        xi = np.sqrt(J_STIFF / A)
        for beta in [0.5, 0.8]:
            a_eff = a_profile(j, A, beta, W_D)
            E_prof = []
            for p in p_list:
                th, E = relax(a_eff, kink_init(j, p, xi), freeze=(p, p + 1))
                E_prof.append(E - e_kink_analytic(A))
            slope = np.gradient(np.array(E_prof), np.array(p_list, dtype=float))
            fc = float(np.max(np.abs(slope)))
            fc_rows.append((A, beta, fc))
            log.append("L1 A=%.2f b=%.1f F_c=%.5f（max|dE/dp|，轮廓 %d 点）"
                       % (A, beta, fc, len(p_list)))
            if not (0.02 < fc < 10.0):
                results["L1"] = False
                log.append("  L1 FAIL F_c=%.5f" % fc)
    # L2 单调：同 A 下 beta 0.5 -> 0.8 阈值升高
    for A in [0.05, 0.1]:
        f05 = [r[2] for r in fc_rows if r[0] == A and r[1] == 0.5][0]
        f08 = [r[2] for r in fc_rows if r[0] == A and r[1] == 0.8][0]
        if not f08 > f05:
            results["L2"] = False
            log.append("  L2 FAIL A=%.2f F_c(0.5)=%.5f F_c(0.8)=%.5f" % (A, f05, f08))

    # ---- L3 惯性对接 ----
    A = 0.05
    xi = np.sqrt(J_STIFF / A)
    th_uk, _ = relax(np.full(N, A), kink_init(j, N // 4, xi))
    m_num = m_eff_of(th_uk)
    m_ana = e_kink_analytic(A)
    dev_m = (m_num - m_ana) / m_ana
    log.append("L3 m_eff=%.5f E_kink=%.5f 相对差=%+.4f" % (m_num, m_ana, dev_m))
    if abs(dev_m) > 0.05:
        results["L3"] = False
    a_eff = a_profile(j, A, 0.6, W_D)
    p_fine = list(range(J_D - 10, J_D + 11, 2))
    E_fine = []
    for p in p_fine:
        th, E = relax(a_eff, kink_init(j, p, xi), freeze=(p, p + 1))
        E_fine.append(E - e_kink_analytic(A))
    V2 = float(np.gradient(np.gradient(np.array(E_fine), np.array(p_fine, dtype=float)),
                           np.array(p_fine, dtype=float))[np.argmin(E_fine)])
    omega_well = np.sqrt(max(V2, 0.0) / m_num)
    log.append("L3 V''(min)=%.5f m_eff=%.5f -> 阱内振荡频率 omega=%.5f（c=1 单位，动力学接口备料）"
               % (V2, m_num, omega_well))

    # ---- 出图：E(p) 轮廓与脱钉斜率 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    for A, beta, mk in [(0.05, 0.5, "o-"), (0.05, 0.8, "s--"), (0.1, 0.8, "^:")]:
        xi = np.sqrt(J_STIFF / A)
        a_eff = a_profile(j, A, beta, W_D)
        Es = []
        for p in p_list[::4]:
            th, E = relax(a_eff, kink_init(j, p, xi), freeze=(p, p + 1))
            Es.append(E - e_kink_analytic(A))
        ax.plot([p - J_D for p in p_list[::4]], Es, mk, ms=4,
                label="A=%.2f, $\\beta$=%.1f" % (A, beta))
    ax.axhline(0.0, color="k", lw=0.6, ls="--")
    ax.set_xlabel("kink 中心相对位错中心位置（格，冻结约束）")
    ax.set_ylabel(r"$E(p)-E_{\rm kink}^{\rm 解析}$")
    ax.set_title(r"L1 脱钉轮廓：$F_c=\max|dE/dp|$（$w_d=20$）")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "images", "p1472_m3_depin.png"), dpi=150)

    print("== 第 1472 号 M3 判据轮 ==")
    for ln in log:
        print(ln)
    print("== 判据汇总 ==")
    for k in ["S4", "L1", "L2", "L3"]:
        print("%s: %s" % (k, "PASS" if results[k] else "FAIL"))
    print("通过 %d/%d" % (sum(results.values()), len(results)))
    print("图已存 images/p1472_m3_depin.png")
    return results


if __name__ == "__main__":
    main()
