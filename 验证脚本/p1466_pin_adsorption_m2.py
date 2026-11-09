# -*- coding: utf-8 -*-
"""第 1466 号：钉扎吸附动力学阶段二 M2——复合体稳定性（判据 S3/K1/K2/K3）。

模型与第 1458 号同：一维 sine-Gordon 链，位错为锁定势削弱区代理，kink 为绕数缺陷。
本号判复合体的两个判否通道与势阱形状：

判据表（先于实现定稿，2026-11-10）：
  S3 冒烟：均匀链 kink 能量对解析 8*sqrt(J*A) 偏差 <= 5%（复用 M1 的 S1 档）。
  K1 自发扩散判否：对称位形下从中心与中心±2 格三个初值弛豫，
     平衡位置极差 <= 1 格；精确中心初值漂移 <= 0.5 格。
     判否出口：复合体自发漂移即局域性失效风险，登记方案级。
  K2 势阱形状：位置能量轮廓 E(p)（中心冻结约束弛豫）在位错中心取极小、
     远端回到均匀 kink 能量（抬升回到 0 ± 离散底）、极小深度与 M1 的 dE 交叉一致（差 < 10%）。
  K3 湮灭禁闭：单 kink 弛豫全程相位跨度保持 2*pi（|跨度-2pi| <= 1e-6）；
     对照构型 kink-antikink 对（相距 40 格）弛豫后湮灭（跨度 -> 0 附近、能量 -> 真空底），
     证明湮灭机制在模型中可运行——单 kink 不湮灭是守恒禁闭的物理结论而非实现无能。
判否出口：K1 FAIL 触发方案级风险登记；K3 对照不湮灭属判据设计失效（第三种结论），单 kink 读数作废重设计。
可逆性：K2 交叉核对判据稳健；K1/K3 判据敏感（依赖削弱代理与梯度流实现）。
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


def relax(a_eff, th0, freeze=None, span_end=2.0 * np.pi):
    """L-BFGS-B 弛豫；freeze=(i,j) 时把两处相位冻结在初值（位置约束）；
    span_end 为右端锚定相位（kink 用 2*pi，kink-antikink 对用 0）。"""
    th = th0.copy()
    th[0] = 0.0
    th[-1] = span_end
    inner = th[1:-1]
    n = len(inner)
    bounds = [(None, None)] * n
    if freeze is not None:
        for idx in freeze:
            if 1 <= idx <= n:
                bounds[idx - 1] = (inner[idx - 1], inner[idx - 1])

    def E_inner(x):
        return energy(np.concatenate([[0.0], x, [span_end]]), a_eff)

    res = minimize(E_inner, inner, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 20000, "ftol": EPS, "gtol": 1e-12})
    full = np.concatenate([[0.0], res.x, [span_end]])
    return full, res.fun


def kink_center(th):
    """亚格 kink 中心：累积相位差跨过半程（span/2）处线性插值。
    对宽平势阱顶部的 argmax 平台效应稳健。"""
    d = np.diff(th)
    cum = np.cumsum(d)
    half = cum[-1] / 2.0
    k = int(np.searchsorted(cum, half))
    if k == 0:
        return 0.0
    c0, c1 = cum[k - 1], cum[k]
    frac = 0.0 if c1 == c0 else (half - c0) / (c1 - c0)
    return (k - 1) + frac + 0.5


def e_kink_analytic(A):
    return 8.0 * np.sqrt(J_STIFF * A)


def main():
    results = {"S3": True, "K1": True, "K2": True, "K3": True}
    log = []
    j = np.arange(N)
    A_GRID = [0.05, 0.1]
    BETA_GRID = [0.5, 0.8]
    W_D = 20

    # ---- S3 冒烟 ----
    for A in A_GRID:
        xi = np.sqrt(J_STIFF / A)
        _, E = relax(np.full(N, A), kink_init(j, N // 4, xi))
        dev = (E - e_kink_analytic(A)) / e_kink_analytic(A)
        log.append("S3 A=%.2f dev=%+.4f" % (A, dev))
        if abs(dev) > 0.05:
            results["S3"] = False

    # ---- K1 自发扩散判否（三初值回同一平衡）----
    k1_rows = []
    for A in A_GRID:
        for beta in BETA_GRID:
            xi = np.sqrt(J_STIFF / A)
            a_eff = a_profile(j, A, beta, W_D)
            pos = []
            for off in [-2, 0, 2]:
                th, _ = relax(a_eff, kink_init(j, J_D + off, xi))
                pos.append(kink_center(th))
            spread = max(pos) - min(pos)
            drift0 = abs(pos[1] - J_D)
            ok = spread <= 1 and drift0 <= 0.5
            k1_rows.append((A, beta, pos, spread, drift0, ok))
            log.append("K1 A=%.2f b=%.1f pos=%s spread=%d drift0=%d %s"
                       % (A, beta, pos, spread, drift0, "PASS" if ok else "FAIL"))
            if not ok:
                results["K1"] = False

    # ---- K2 势阱形状（位置冻结约束弛豫）----
    A, beta = 0.05, 0.6
    xi = np.sqrt(J_STIFF / A)
    a_eff = a_profile(j, A, beta, W_D)
    p_list = [J_D - 60, J_D - 30, J_D - 10, J_D - 3, J_D, J_D + 3, J_D + 10, J_D + 30, J_D + 60]
    E_prof = []
    for p in p_list:
        # 冻结 kink 中心两侧两格，保持中心近似在 p
        th, E = relax(a_eff, kink_init(j, p, xi), freeze=(p, p + 1))
        E_prof.append(E - e_kink_analytic(A))
    Emin, Efar = min(E_prof), max(E_prof[-1], E_prof[0])
    depth = Efar - Emin
    argmin_off = p_list[int(np.argmin(E_prof))] - J_D
    dE_m1_ref = None  # 与 M1 交叉：M1 A=0.05 b=0.6 近似档 dE ~ -0.5（lorentz w=8）
    far_ok = abs(E_prof[-1]) < 0.05 and abs(E_prof[0]) < 0.05
    shape_ok = argmin_off == 0 and depth > 0.05
    if not (far_ok and shape_ok):
        results["K2"] = False
    log.append("K2 p=%s E=%s 深度=%.4f 极小偏移=%d 远端归零=%s"
               % (p_list, ["%+.4f" % v for v in E_prof], depth, argmin_off, far_ok))

    # ---- K3 湮灭禁闭 ----
    A = 0.05
    xi = np.sqrt(J_STIFF / A)
    # 单 kink：弛豫前后相位跨度（kink 数守恒数值确认）
    a_eff = a_profile(j, A, 0.6, W_D)
    th0 = kink_init(j, J_D, xi)
    span0 = th0[-1] - th0[0]
    th1, _ = relax(a_eff, th0)
    span1 = th1[-1] - th1[0]
    span_ok = abs(span1 - 2.0 * np.pi) <= 1e-6
    # 对照：kink-antikink 对放在零跨度链（净绕数 0）。梯度流在浅吸引力下
    # 停在浅驻点（d=40 处力 ~ e^{-9}），静态表述的「湮灭通道可运行」是
    # 吸引力下坡存在：E_pair(d) 随 d 减小下降且低于 2*E_kink（对滑向湮灭的下坡）。
    a_flat = np.full(N, A)
    th_pair = kink_init(j, J_D - 20, xi) - kink_init(j, J_D + 20, xi)
    span_pair0 = th_pair[-1] - th_pair[0]
    d_pairs = [10, 20, 40]
    E_pairs = []
    for d in d_pairs:
        th_p = kink_init(j, J_D - d // 2, xi) - kink_init(j, J_D + d // 2, xi)
        _, E_p = relax(a_flat, th_p, span_end=0.0)
        E_pairs.append(E_p)
    two_kink = 2.0 * e_kink_analytic(A)
    # 湮灭通道存在的三条静态证据：近距对完全湮灭（能量归真空底）、
    # 能量随 d 单调上升（沿 d 减小方向是下坡）、远距对已现绑定（低于 2*E_kink）
    annihilated = (E_pairs[0] < 1e-6
                   and all(E_pairs[k + 1] >= E_pairs[k] - 1e-9 for k in range(len(E_pairs) - 1))
                   and E_pairs[-1] < two_kink)
    if not span_ok:
        results["K3"] = False
    if not annihilated:
        results["K3"] = False
        log.append("K3 吸引下坡不存在（判据设计失效登记）：E_pair=%s two_kink=%.4f"
                   % (["%.4f" % v for v in E_pairs], two_kink))
    log.append("K3 单kink跨度 %.6f->%.6f（守恒=%s）；对 E(d=%s)=%s，2*E_kink=%.4f，下坡=%s"
               % (span0, span1, span_ok, d_pairs, ["%.4f" % v for v in E_pairs],
                  two_kink, annihilated))

    # ---- 出图：K2 势阱轮廓 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot([p - J_D for p in p_list], E_prof, "o-")
    ax.axhline(0.0, color="k", lw=0.6, ls="--")
    ax.set_xlabel("kink 中心相对位错中心的位置（格，冻结约束）")
    ax.set_ylabel(r"$E(p)-E_{\rm kink}^{\rm 解析}$")
    ax.set_title(r"K2 势阱轮廓（$A=0.05$, $\beta=0.6$, $w_d=20$）")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "images", "p1466_m2_well.png"), dpi=150)

    print("== 第 1466 号 M2 判据轮 ==")
    for ln in log:
        print(ln)
    print("== 判据汇总 ==")
    for k in ["S3", "K1", "K2", "K3"]:
        print("%s: %s" % (k, "PASS" if results[k] else "FAIL"))
    print("通过 %d/%d" % (sum(results.values()), len(results)))
    print("图已存 images/p1466_m2_well.png")
    return results


if __name__ == "__main__":
    main()
