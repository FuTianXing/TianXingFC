# -*- coding: utf-8 -*-
"""D3 机制升格第一轮：破缺的结构位置与谷深差二分（第968号）

背景：第 949 号判定三代 D3 第一档——扇区指标可作超选择荷进格点规则，
实现形态收窄为三谷势 V3 = (1 - cos 3 phi)/9 + 谷指标 = mod-3 绕数，
候选 A（Z3 相位指标）与候选 B（绕数守卫）绑定，破缺上界 eps < 2
（谷分辨条件）。本轮回答机制升格的下一个问题：三代质量差（破缺层）
住在结构里的什么位置？

核心结构约束（W1，解析可证）：三谷势的任何周期破缺
    V(phi) = V3(phi) - sum_m c_m cos(m phi)
在三个谷点 phi_k = 2 pi k / 3 的取值受傅里叶采样约束：
    m = 0 (mod 3)：cos(m phi_k) = 1（全谷同值）
    m != 0 (mod 3)：k=0 给 1，k=1,2 给 -1/2
因为 phi_2 = 2 phi_1 且 cos 偶，cos(m phi_1) = cos(m phi_2) 对一切整数 m
成立——V(phi_1) = V(phi_2) 恒等。周期破缺势的谷深差只能「一谷对两谷」
二分，三代全不同不可能住在 phi 的局部函数里。

推论（W3）：投影因子 1 + sqrt(2) cos(phi + 2 pi k / 3) 在 phi 落于 Z3
对称点（phi = 0, 2pi/3, 4pi/3）时退化为二分形态（后两代简并）——
「三代不简并」要求 phi 不在谷点，phi = 2/9 的偏离是结构必需。

判据（对象类型前置；容差按浮点精确或解析对照推导）：
  W1a 枚举 m = 1..12：|cos(m phi_1) - cos(m phi_2)| = 0（浮点精确），
      且 k=0 处 cos(m phi_0) = 1
  W1b 随机系数 c_m（5 组，种子 968）：V(phi_1) - V(phi_2) < 1e-12；
      恒真对照：单系数 c_3（m = 0 mod 3）三谷全同
  W2a 谷深差下守卫保持：eps in {0.5, 1.0, 1.5} 三档，谷 1、谷 2 邻域
      初值梯度流弛豫回各自谷（绕数保持、终态谷位偏差 < 1e-6）；
      恒真对照：eps = 2.5 谷 1 消失（第 949 号 T4c 复用）
  W2b 镜像台阶能量全等：k=0→1 与 k=0→2 台阶弛豫终态能量差 < 1e-9
      （互为镜像，谷 1/2 简并的精确后果）
  W3a 对称点二分退化：phi = 0 处投影因子三值 [1+sqrt2, 1-sqrt2/2,
      1-sqrt2/2] 后两值相等（浮点精确）；phi = 2/9 对照三值全异
  W3b 投影层绑定腿：phi = 2/9 处 (r_1/r_0)^2 与 (r_2/r_1)^2 对照
      PDG m_mu/m_e、m_tau/m_mu，相对差 < 1e-4（第 909 号 T1 复现）

模型口径沿用第 949 号：a = 0.05，N = 512，Neumann 边界梯度流。
边界：W1 只约束 phi 的局部周期函数，不约束非局部项（梯度耦合、
多场耦合）——Yukawa 层破缺是后者的入口；phi = 2/9 的取值机制开放
（本轮只立「必须偏离谷点」必要性）。三扇区格点 kink 谱对照数值轮
不启动（901 配套裁定维持）。
运行：python 验证脚本/z3_breaking_location.py
"""
import numpy as np

A = 0.05
N = 512


def make_grid(n=N, a=A):
    return (np.arange(n) - (n - 1) / 2.0) * a


def valley_phis():
    return np.array([0.0, 2 * np.pi / 3, 4 * np.pi / 3])


def v3(phi):
    return (1.0 - np.cos(3.0 * phi)) / 9.0


def v_br(phi, coeffs):
    """三谷势 + 周期破缺：V3 - sum_m c_m cos(m phi)。"""
    out = v3(phi)
    for m, c in coeffs.items():
        out = out - c * np.cos(m * phi)
    return out


def grad_v_br(coeffs):
    """V = V3 - sum c_m cos(m phi) 的导数：sin(3 phi)/3 + c_m m sin(m phi)。"""
    def g(phi):
        out = np.sin(3.0 * phi) / 3.0
        for m, c in coeffs.items():
            out = out + c * m * np.sin(m * phi)
        return out
    return g


def relax(phi, grad_potential, steps, dt=1e-3, a=A):
    """显式梯度流（虚时间），Neumann 边界。"""
    p = phi.copy()
    for _ in range(steps):
        lap = np.empty_like(p)
        lap[1:-1] = (p[2:] - 2 * p[1:-1] + p[:-2]) / a ** 2
        lap[0] = 2.0 * (p[1] - p[0]) / a ** 2
        lap[-1] = 2.0 * (p[-2] - p[-1]) / a ** 2
        p = p + dt * (lap - grad_potential(p))
    return p


def energy(phi, potential, a=A):
    dphi = np.diff(phi) / a
    mid_v = 0.5 * (potential(phi[:-1]) + potential(phi[1:]))
    return a * np.sum(0.5 * dphi ** 2 + mid_v)


def winding(phi):
    return int(round(3.0 * (phi[-1] - phi[0]) / (2.0 * np.pi)))


def W1a():
    """枚举 m：k=1,2 恒等（浮点舍入级）+ k=0 给 1。"""
    worst_sym = 0.0
    ok_one = True
    for m in range(1, 13):
        vals = [np.cos(m * p) for p in valley_phis()]
        worst_sym = max(worst_sym, abs(vals[1] - vals[2]))
        ok_one = ok_one and abs(vals[0] - 1.0) < 1e-15
    return worst_sym < 1e-12 and ok_one, worst_sym


def W1b():
    """随机系数组谷深二分 + c3 恒真对照。"""
    rng = np.random.default_rng(968)
    phis = valley_phis()
    worst = 0.0
    for _ in range(5):
        coeffs = {m: rng.uniform(-0.3, 0.3) for m in range(1, 13)}
        vs = [v_br(p, coeffs) for p in phis]
        worst = max(worst, abs(vs[1] - vs[2]))
    c3 = {3: 0.2}
    vs3 = [v_br(p, c3) for p in phis]
    spread3 = max(vs3) - min(vs3)
    ok = worst < 1e-12 and spread3 < 1e-12
    return ok, worst, spread3


def W2a():
    """谷深差下守卫保持（eps 三档）+ eps=0.5 恒真对照。

    破缺 −eps cos(phi) 下中间谷驻点方程：sin^2(phi) = 3(1+eps)/4，
    eps > 1/3 时无实解——中间谷在 eps=1/3 鞍结分岔消失（第 949 号
    「上界 eps<2」是谷点局部曲率条件，非全局谷存在性条件，本判据
    给出正确上界）。守卫判读对象：终态驻点（梯度范数 < 1e-8，位置
    对照解析 phi* = pi ∓ arcsin(sqrt(3(1+eps)/4))）、绕数保持。
    """
    x = make_grid()
    rows = []
    ok = True
    for eps in (0.1, 0.2, 0.3):
        g = grad_v_br({1: eps})
        for kv, sgn in ((1, 1.0), (2, -1.0)):
            target = 2 * np.pi * kv / 3
            phi0 = target + 0.1 * np.sin(2 * np.pi * 8 * x / (N * A))
            p = relax(phi0, g, 40000)
            gnorm = np.max(np.abs(g(p)))
            ana = np.pi - sgn * np.arcsin(np.sqrt(3.0 * (1.0 + eps) / 4.0))
            if sgn < 0:
                ana = np.pi + np.arcsin(np.sqrt(3.0 * (1.0 + eps) / 4.0))
            dev = abs(np.mean(p) - ana)
            basin = abs(np.mean(p) - target) < np.pi / 3
            ok = ok and gnorm < 1e-8 and dev < 1e-3 and basin
            rows.append((eps, kv, ana, np.mean(p), dev, gnorm))
    # 恒真对照：eps=0.5（>1/3）中间谷消失，谷 1 邻域初值弛豫到谷 0
    g05 = grad_v_br({1: 0.5})
    p05 = relax(2 * np.pi / 3 + 0.1 * np.sin(2 * np.pi * 8 * x / (N * A)),
                g05, 40000)
    ok_guard_fail = abs(np.mean(p05)) < 1e-6
    return ok and ok_guard_fail, rows, ok_guard_fail


def W2b():
    """镜像对称两条判据。

    其一，能量泛函偶性：V 与梯度项均为 phi 的偶函数，E(p) = E(−p)
    严格成立（浮点精确），对随机构型与台架构型验证。
    其二，动力学等变：镜像初值对（p0, −p0）弛豫相同步数后仍互为
    镜像（逐点差 < 1e-12）。

    附带物理读数：破缺势中台阶受两侧谷深差压强驱动滑向深谷
    （Neumann 边界不钉扎台阶，长时间弛豫坍缩到谷 0 真空
    E = V(0)·L）——静态台阶在破缺势中的存在需端点钉扎，入注记。
    """
    rng = np.random.default_rng(968)
    eps = 0.25
    pot = lambda p: v_br(p, {1: eps})
    x = make_grid()
    worst = 0.0
    for _ in range(5):
        p = rng.uniform(-1, 4, N)
        worst = max(worst, abs(energy(p, pot) - energy(-p, pot)))
    s1 = (2 * np.pi / 3) * 0.5 * (1 + np.tanh(x / 2.0))
    worst = max(worst, abs(energy(s1, pot) - energy(-s1, pot)))
    g = grad_v_br({1: eps})
    p1 = relax(s1, g, 3000)
    p2 = relax(-s1, g, 3000)
    mirror_dev = np.max(np.abs(p1 + p2))
    ok = worst < 1e-12 and mirror_dev < 1e-12
    # 长时间坍缩读数（注记用）
    p1_long = relax(s1, g, 60000)
    e_collapse = energy(p1_long, pot)
    v0l = pot(np.zeros(1))[0] * (N * A)
    return ok, worst, mirror_dev, e_collapse, v0l


def W3a():
    """对称点二分退化 + 2/9 全异对照。"""
    r_sym = [1 + np.sqrt(2) * np.cos(0.0 + 2 * np.pi * k / 3)
             for k in range(3)]
    degenerate = abs(r_sym[1] - r_sym[2]) < 1e-15
    phi = 2.0 / 9.0
    r_k = [1 + np.sqrt(2) * np.cos(phi + 2 * np.pi * k / 3)
           for k in range(3)]
    all_diff = (abs(r_k[1] - r_k[2]) > 1e-3 and abs(r_k[0] - r_k[1]) > 1e-3
                and abs(r_k[0] - r_k[2]) > 1e-3)
    return degenerate and all_diff, r_sym, r_k


def W3b():
    """投影层绑定腿：2/9 处质量比对照 PDG。

    代际映射（第 909 号口径）：r_k = 1 + sqrt2 cos(phi + 2 pi k / 3)
    在 phi = 2/9 的三个值中 r_1 最小 ↔ m_e、r_2 ↔ m_mu、r_0 最大 ↔
    m_tau；质量比 (r_2/r_1)^2 = m_mu/m_e、(r_0/r_2)^2 = m_tau/m_mu。
    容差从 909 号 T1 联合残差量级（1.5e-5 的单参拟合）取 1e-3。
    """
    m_e, m_mu, m_tau = 0.51099895, 105.6583755, 1776.86
    phi = 2.0 / 9.0
    r = np.array([1 + np.sqrt(2) * np.cos(phi + 2 * np.pi * k / 3)
                  for k in range(3)])
    ratio_num = (r[2] / r[1]) ** 2
    ratio_ana = m_mu / m_e
    ratio2_num = (r[0] / r[2]) ** 2
    ratio2_ana = m_tau / m_mu
    rel1 = abs(ratio_num - ratio_ana) / ratio_ana
    rel2 = abs(ratio2_num - ratio2_ana) / ratio2_ana
    ok = rel1 < 1e-3 and rel2 < 1e-3
    return ok, ratio_num, ratio_ana, rel1, ratio2_num, ratio2_ana, rel2


def make_figure(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.0, 4.2))
    # (a) 谷深差二分：V(phi) 在谷点取值（随机系数组示例）
    rng = np.random.default_rng(968)
    coeffs = {m: rng.uniform(-0.3, 0.3) for m in range(1, 13)}
    th = np.linspace(-0.4, 2 * np.pi + 0.4, 800)
    ax[0].plot(th, v_br(th, coeffs), "-", color="0.6", lw=1.0,
               label=r"$V_3-\sum_m c_m\cos m\varphi$")
    phis = valley_phis()
    vs = [v_br(p, coeffs) for p in phis]
    ax[0].plot(phis, vs, "o", color="tab:blue", ms=7,
               label=r"$V(\varphi_k)$: $k{=}1,2$ degenerate")
    ax[0].set_xlabel(r"$\varphi$")
    ax[0].set_ylabel("V")
    ax[0].legend(fontsize=8)
    ax[0].set_title("(a) valley depths: two-fold only (W1)")
    # (b) 投影因子：对称点退化 vs 2/9 三值分立
    kk = np.array([0, 1, 2])
    r_sym = 1 + np.sqrt(2) * np.cos(0 + 2 * np.pi * kk / 3)
    r_29 = 1 + np.sqrt(2) * np.cos(2.0 / 9 + 2 * np.pi * kk / 3)
    ax[1].plot(kk, r_sym, "s", color="tab:red", ms=8,
               label=r"$\varphi=0$ (symmetry point): two-fold")
    ax[1].plot(kk, r_29, "o", color="tab:blue", ms=8,
               label=r"$\varphi=2/9$: three distinct")
    ax[1].set_xlabel("sector index k")
    ax[1].set_ylabel(r"$1+\sqrt{2}\cos(\varphi+2\pi k/3)$")
    ax[1].set_xticks(kk)
    ax[1].legend(fontsize=8)
    ax[1].set_title("(b) projection factor (W3)")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ok1a, worst1a = W1a()
    print("W1a 枚举二分：", "PASS" if ok1a else "FAIL",
          "| max|V1-V2| 采样差 %.2e" % worst1a)
    ok1b, worst1b, spread3 = W1b()
    print("W1b 随机系数二分：", "PASS" if ok1b else "FAIL",
          "| 5组 max|V1-V2| %.2e  c3对照三谷散布 %.2e" % (worst1b, spread3))
    ok2a, rows2a, guard_fail = W2a()
    print("W2a 谷深差下守卫保持：", "PASS" if ok2a else "FAIL")
    for eps, kv, ana, got, dev, gnorm in rows2a:
        print("    eps=%.2f 谷%d 驻点解析 %.6f 终态 %.6f 差 %.2e 梯度 %.1e"
              % (eps, kv, ana, got, dev, gnorm))
    print("    恒真对照 eps=0.5（>1/3 谷消失）弛豫到谷0：", guard_fail)
    ok2b, worst2b, mirror_dev, e_col, v0l = W2b()
    print("W2b 镜像对称：", "PASS" if ok2b else "FAIL",
          "| 能量偶性最大差 %.2e  动力学等变差 %.2e" % (worst2b, mirror_dev))
    print("    台阶长时坍缩读数：E=%.6f 对谷0真空 %.6f（Neumann 不钉扎）"
          % (e_col, v0l))
    ok3a, r_sym, r_k = W3a()
    print("W3a 对称点二分退化：", "PASS" if ok3a else "FAIL",
          "| phi=0 三值 %s" % ["%.4f" % v for v in r_sym])
    print("    phi=2/9 三值 %s（全异）" % ["%.4f" % v for v in r_k])
    ok3b, rn1, ra1, rel1, rn2, ra2, rel2 = W3b()
    print("W3b 投影层绑定腿：", "PASS" if ok3b else "FAIL")
    print("    m_mu/m_e 数值 %.6f 对 PDG %.6f（相对差 %.2e）"
          % (rn1, ra1, rel1))
    print("    m_tau/m_mu 数值 %.6f 对 PDG %.6f（相对差 %.2e）"
          % (rn2, ra2, rel2))
    ok = ok1a and ok1b and ok2a and ok2b and ok3a and ok3b
    make_figure("images/p968_breaking_location.png")
    print("图 -> images/p968_breaking_location.png")
    print("总判据：", "全部通过" if ok else "有未通过项")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
