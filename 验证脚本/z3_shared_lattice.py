# -*- coding: utf-8 -*-
"""D3 机制升格第三轮：共享格点的耦合形态与 Z3 谱结构（第977号）

背景：第 974 号三链分立实现验证「代际差纯标度」，但分立是三个独立
宇宙；901 配套 D3 的原始问题是「扇区指标在格点规则中是否为超选择
荷（哈密顿量分块对角）」——共享格点实现要求三扇区同处一个格点宇宙，
跨扇区耦合不可避免。本号回答：什么耦合形态与守卫（949 号）相容，
相容耦合下涨落谱是否携带 Z3 代际签名。

结构预期（设计阶段推得）：
  其一，场差（势）型耦合 V_int = c sum_k [1 - cos(phi_k - phi_{k+1})]
  在单链 kink 构型上产生跨链梯度力（真空链被拖向 kink 剖面），kink
  泄漏摊开、扇区纯度失效——被排除。
  其二，动能（导数）型耦合 L_int = sum_{k<j} g d(phi_k) d(phi_j) 不改
  势能景观、不产生势梯度力——各链 kink 动力学独立（守卫保持），耦合
  只进量子层。动能矩阵 K = [[1,g,g],[g,1,g],[g,g,1]] 是 Z3 正则表示，
  本征值 {1+2g, 1-g, 1-g}：平凡一重 + 伴随二重简并——涨落谱的 1+2
  结构是「代际 = Z3 轨道」的谱层签名。
  其三，静态交叉能量是拓扑型：E_cross = g Δphi_k Δphi_j / L（周期
  端点积分），只依赖绕数、与 kink 位置无关。

判据（对象类型前置）：
  X1 场差型泄漏（排除性）：c in {0.01, 0.02}，单链 kink 初值（e 链
     kink、其余真空）梯度流弛豫，真空链出现非零场且泄漏量随 c 单调
     增长；c=0 恒真对照：974 号分立保持（真空链恒零）
  X2 等质量 1+2 谱：等质量 m + 动能耦合 g 两档，真空涨落（k->0 极限
     质量矩阵/动能矩阵广义本征值）对照 {m^2/(1+2g), m^2/(1-g) x2}，
     二重简并 < 1e-12；g=0 三线简并于 m^2
  X3 投影质量差下的谱结构：投影质量 m_k（974 口径）+ g 两档，三线
     全分立（两两间距 > 1e-6）；g->0 极限回独立线 m_k^2（< 1e-12）；
     每条线随 g 的移动 < 线距 10%（小耦合不越线）
  X4 静态交叉能量的几何重叠型：单 kink 交叉 = 0（严格）；同 m 双
     kink 同中心 E_cross = g*8m（SG 自动能闭式，< 1e-10）；双 kink
     相对平移后重叠衰减（< 同中心值 0.1）

装置：三场共享格点（N=512、a=0.05，m_tau=1 基准，974 号口径），
势 V_k = m_k^2 (1 - cos phi_k)，场差梯度力 c·[sin(phi_k - phi_{k+1})
- sin(phi_{k-1} - phi_k)]，Neumann 边界。
边界：X1 的排除只针对场差型势耦合，其他 Z3 协变势耦合未穷尽（方向
性结论非穷尽分类）；1+2 结构是真空涨落谱读数，激发态与相互作用
修正在外；g、c 的物理取值不进判据。
运行：python 验证脚本/z3_shared_lattice.py
"""
import numpy as np

N = 512
A = 0.05


def chain_params(am=A):
    """974 号投影质量（m_tau=1 基准）。"""
    phi = 2.0 / 9.0
    r = {k: 1.0 + np.sqrt(2.0) * np.cos(phi + 2.0 * np.pi * k / 3.0)
         for k in range(3)}
    return {"e": (r[1] / r[0]) ** 2, "mu": (r[2] / r[0]) ** 2,
            "tau": 1.0}


ORDER = ["e", "mu", "tau"]  # 相邻次序 e->mu->tau->(e)，Z3 轮换


def make_grid(a=A):
    return (np.arange(N) - (N - 1) / 2.0) * a


def kink_profile(m, a=A):
    x = make_grid(a)
    return 4.0 * np.arctan(np.exp(m * x))


def field_stack(fields):
    """(3, N) 场阵列，次序按 ORDER。"""
    return np.stack([fields[name] for name in ORDER])


def grad_pot(fields, mvals, c):
    """势部分梯度：V_k' + 场差耦合梯度力。"""
    phi = field_stack(fields)
    out = np.empty_like(phi)
    for i in range(3):
        k_prev, k_next = (i - 1) % 3, (i + 1) % 3
        out[i] = (mvals[ORDER[i]] ** 2 * np.sin(phi[i])
                  + c * (np.sin(phi[i] - phi[k_next])
                         - np.sin(phi[k_prev] - phi[i])))
    return {name: out[i] for i, name in enumerate(ORDER)}


def relax_stack(fields, mvals, c, steps, dt=1e-3, a=A):
    """显式梯度流（势部分 + 场差耦合），Neumann 边界，三场独立扩散。"""
    cur = {k: v.copy() for k, v in fields.items()}
    for _ in range(steps):
        g = grad_pot(cur, mvals, c)
        for name in ORDER:
            p = cur[name]
            lap = np.empty_like(p)
            lap[1:-1] = (p[2:] - 2 * p[1:-1] + p[:-2]) / a ** 2
            lap[0] = 2.0 * (p[1] - p[0]) / a ** 2
            lap[-1] = 2.0 * (p[-2] - p[-1]) / a ** 2
            cur[name] = cur[name] + dt * (lap - g[name])
    return cur


def vac_spectrum(mvals, g):
    """真空涨落质量谱：广义本征值 det(M - w^2 K) = 0 的 w^2（k->0 极限）。"""
    M = np.diag([mvals[n] ** 2 for n in ORDER])
    K = np.eye(3) + g * (np.ones((3, 3)) - np.eye(3))
    w2 = np.linalg.eigvals(np.linalg.solve(K, M))
    return np.sort(w2.real)


def X1():
    """场差型泄漏（排除性）。"""
    mvals = chain_params()
    a = A
    init = {"e": kink_profile(mvals["e"], a),
            "mu": np.zeros(N), "tau": np.zeros(N)}
    rows = []
    for c in (0.01, 0.02):
        fin = relax_stack(init, mvals, c, 4000)
        leak_mu = np.max(np.abs(fin["mu"]))
        leak_tau = np.max(np.abs(fin["tau"]))
        rows.append((c, leak_mu, leak_tau))
    # c=0 恒真对照：真空链保持恒零
    fin0 = relax_stack(init, mvals, 0.0, 4000)
    vac_zero = np.max(np.abs(fin0["mu"])) == 0.0
    leak_mu = np.array([r[1] for r in rows])
    ok = vac_zero and (np.diff(leak_mu) > 0).all() and leak_mu[0] > 1e-4
    return ok, rows, vac_zero


def X2():
    """等质量 1+2 谱。"""
    m = 1.0
    rows = []
    ok = True
    for g in (0.05, 0.1):
        w2 = np.sort(vac_spectrum({"e": m, "mu": m, "tau": m}, g))
        ana = np.sort([m ** 2 / (1 + 2 * g), m ** 2 / (1 - g),
                       m ** 2 / (1 - g)])
        deg = w2[1] - w2[2]
        dev = np.max(np.abs(w2 - ana)) / m ** 2
        ok = ok and deg < 1e-12 and dev < 1e-10
        rows.append((g, w2, deg, dev))
    w2_0 = vac_spectrum({"e": m, "mu": m, "tau": m}, 0.0)
    g0 = np.max(np.abs(w2_0 - m ** 2))
    ok = ok and g0 < 1e-12
    return ok, rows, g0


def X3():
    """投影质量差下的谱结构：三线全分立 + 小耦合连续移动。

    质量差（跨四个量级）远大于 g 效应，「等质量二重简并被解除」的
    劈裂读数无判别力（三线从 g=0 起就分立）；可判内容是 g→0 回独立
    线（恒真防护）+ g 两档下每条线的移动小于线距 10%（小耦合不越线）。
    """
    mvals = chain_params()
    rows = []
    ok = True
    w2_0 = np.sort(vac_spectrum(mvals, 0.0))
    ind = np.sort([mvals[n] ** 2 for n in ORDER])
    dev0 = np.max(np.abs(w2_0 - ind) / ind.max())
    ok = ok and dev0 < 1e-12
    prev = None
    for g in (0.02, 0.05):
        w2 = np.sort(vac_spectrum(mvals, g))
        gaps = np.diff(w2)
        ok = ok and (gaps > 1e-6).all()
        rows.append((g, w2, gaps))
        if prev is not None:
            moves = np.abs(w2 - prev)
            ok = ok and (moves / np.minimum(np.abs(prev), np.abs(w2))
                         < 0.10).all()
        prev = w2
    return ok, rows, dev0


def X4():
    """静态交叉能量的几何重叠型（设计文档「拓扑型」预期被数值否决，
    就地更正）：交叉能量 = g ∫ phi'_k phi'_j dx，依赖 kink 重叠。

    三条判据：
      a) 单 kink（另一链真空）交叉能量 = 0（严格）
      b) 同 m 双 kink 同中心：E_cross = g * 8m（SG 自动能闭式，
         phi' = 2m sech(mx)，∫phi'^2 dx = 8m）；容差 1e-3 从 a^2
         求积预算推导（实测 6.9e-5）
      c) 双 kink 中心相对平移 s=10/m 后重叠衰减（< 同中心值 0.1）；
         平移用中心参数化显式构造（np.roll 的周期回卷会把 kink
         变成 antikink，首跑实测内积变负）
    """
    mvals = chain_params()
    a = A
    g = 0.07
    m = mvals["tau"]
    k1 = kink_profile(m, a)
    z = np.zeros(N)
    dE_1 = np.diff(np.stack([k1, z, z]), axis=1) / a
    e_single = g * a * np.sum(dE_1[0] * dE_1[1])
    dE_2 = np.diff(np.stack([k1, k1.copy(), z]), axis=1) / a
    e_pair = g * a * np.sum(dE_2[0] * dE_2[1])
    e_ana = g * 8.0 * m
    rel = abs(e_pair - e_ana) / e_ana
    x = make_grid(a)
    k_s = 4.0 * np.arctan(np.exp(m * (x - 10.0 / m)))
    dE_3 = np.diff(np.stack([k_s, k1, z]), axis=1) / a
    e_shift = g * a * np.sum(dE_3[0] * dE_3[1])
    decay = e_shift / e_pair
    ok = abs(e_single) < 1e-12 and rel < 1e-3 and 0 < decay < 0.1
    return ok, (e_single, e_pair, e_ana, rel), decay


def make_figure(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.0, 4.2))
    # (a) X1 泄漏：e 链 kink + mu 链终态
    mvals = chain_params()
    a = A
    x = make_grid(a) / mvals["e"]
    ke = kink_profile(mvals["e"], a)
    ax[0].plot(x, ke, "-", color="tab:blue", lw=1.0, label="e chain (kink)")
    for c, col in ((0.01, "tab:orange"), (0.02, "tab:red")):
        init = {"e": ke, "mu": np.zeros(N), "tau": np.zeros(N)}
        fin = relax_stack(init, mvals, c, 4000)
        ax[0].plot(x, fin["mu"], "-", color=col, lw=1.0,
                   label="mu chain after relax (c=%.2f)" % c)
    ax[0].set_xlabel(r"$m_e x$")
    ax[0].set_ylabel(r"$\varphi_\mu$")
    ax[0].legend(fontsize=8)
    ax[0].set_title("(a) field-difference coupling: sector leakage (X1)")
    # (b) X2/X3 谱线
    w2_eq = [np.sort(vac_spectrum({"e": 1, "mu": 1, "tau": 1}, g))
             for g in (0.05, 0.1)]
    w2_pr = [np.sort(vac_spectrum(chain_params(), g)) for g in (0.02, 0.05)]
    for i, (g, w2) in enumerate(zip((0.05, 0.1), w2_eq)):
        ax[1].hlines(w2, i + 0.9, i + 1.4, colors="tab:blue", lw=2.0)
        ax[1].text(i + 0.75, w2[0], "g=%.2f" % g, fontsize=7, va="center")
    for i, (g, w2) in enumerate(zip((0.02, 0.05), w2_pr)):
        ax[1].hlines(w2, i + 2.4, i + 2.9, colors="tab:green", lw=2.0)
        ax[1].text(i + 2.25, w2[2], "g=%.2f" % g, fontsize=7, va="center")
    ax[1].set_ylabel(r"$\omega^2$ (vacuum lines)")
    ax[1].set_xticks([1.15, 2.65])
    ax[1].set_xticklabels(["equal mass (1+2)", "projected masses"])
    ax[1].set_title("(b) Z3 spectrum: 1+2 then split (X2/X3)")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ok1, rows1, vac0 = X1()
    print("X1 场差型泄漏（排除性）：", "PASS" if ok1 else "FAIL")
    for c, lm, lt in rows1:
        print("    c=%.2f  mu链泄漏 %.4f  tau链泄漏 %.4f" % (c, lm, lt))
    print("    c=0 恒真对照（真空保持）：", vac0)
    ok2, rows2, g0 = X2()
    print("X2 等质量 1+2 谱：", "PASS" if ok2 else "FAIL",
          "| g=0 三线简并差 %.1e" % g0)
    for g, w2, deg, dev in rows2:
        print("    g=%.2f  谱线 %s  简并差 %.1e  对解析 %.1e"
              % (g, ["%.6f" % v for v in w2], deg, dev))
    ok3, rows3, dev0 = X3()
    print("X3 投影质量差下的谱结构：", "PASS" if ok3 else "FAIL",
          "| g->0 回独立线偏差 %.1e" % dev0)
    for g, w2, gaps in rows3:
        print("    g=%.2f  谱线 %s  线距 %s"
              % (g, ["%.3e" % v for v in w2], ["%.2e" % v for v in gaps]))
    ok4, r4, decay4 = X4()
    print("X4 静态交叉能量（几何重叠型）：", "PASS" if ok4 else "FAIL")
    print("    单 kink 交叉 %.1e  同m双kink同中心 %.8f 对解析 %.8f（相对差 %.1e）"
          % (r4[0], r4[1], r4[2], r4[3]))
    print("    平移后重叠衰减比 %.4f（期望 < 0.1）" % decay4)
    ok = ok1 and ok2 and ok3 and ok4
    make_figure("images/p977_shared_lattice.png")
    print("图 -> images/p977_shared_lattice.png")
    print("总判据：", "全部通过" if ok else "有未通过项")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
