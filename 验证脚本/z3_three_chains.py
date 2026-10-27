# -*- coding: utf-8 -*-
"""D3 机制升格第二轮：三链分立实现与代际差纯标度（第974号）

背景：第 968 号定理证明破缺不能住在势函数层（周期破缺势的谷深差只能
二分），须外溢到投影/耦合层。三代谱论文 §6.5 给出耦合形态
kappa^(k) ∝ [1+sqrt(2)cos(phi+2pi k/3)]^4。本号把三扇区格点实现的
最小形态——三链分立实现——立起来跑判据：三条独立 sine-Gordon 链，
各自质量参数 m_k ∝ r_k^2（r_k 为 phi=2/9 投影值），验证「代际差纯
标度」结构主张的装置级成立。

理论期望：三链的无量纲装置参数精确相同（L*m_k = 25.6、a*m_k = 0.05、
kink 宽度 1/m_k 覆盖 25.6 个），离散修正同级且在比值/无量纲读数中
相消——三代链的无量纲动力学全同、只差质量标度。

判据（对象类型前置）：
  Z1 质量标度：每链 kink 能量 E_k 对 8 m_k；E_k/(8 m_k) 三链互等
     （离散修正因子随 (a*m_k) 精确相同而相消），对 1 的偏差按 870 号
     -1/9 系数预算记录；恒真对照：(a*m) 加倍档偏差按 (am)^2 增 4 倍
  Z2 质量比：E_mu/E_e、E_tau/E_mu 对照投影值 (r_2/r_1)^2、(r_0/r_2)^2
     （phi=2/9 输入，968 号 W3b 同源），相对差 < 1e-2
  Z3 PT 锚点标度同构：每链 kink 背景涨落谱（-D2 + m_k^2 cos(phi_K)，
     cos phi_K = 1 - 2 sech^2(m_k x)）阈值间隙 lambda_1 - m_k^2，
     无量纲化后三链互等；每链 L*m_k 两档（25.6/51.2）间隙比 ≈ 4
     （O(L^-2) 指纹，951 号）
  Z4 占据谱互等：每链紧致场占据 <N>_k（913 号读数式，
     omega_k = sqrt(m_k^2 + (2 sin(k a_k/2)/a_k)^2)），三链互等且
     对照 888 号 5.4298（同无量纲装置）——三代链粒子数含量相同

质量参数映射（第 909/968 号口径）：r_k = 1+sqrt(2)cos(2/9+2pi k/3)，
k=1 ↔ e（r 最小）、k=2 ↔ mu、k=0 ↔ tau；m_k = r_k^2/r_0^2，
m_tau = 1 基准（共同标度任意，不进判据）。
装置：N = 512，a_k = 0.05/m_k，V_k = m_k^2 (1 - cos phi)。
边界：三链分立是最小形态（901 配套「分块对角」的字面实现），链间
耦合与非对角破缺不在本判据面；判过只支撑低能 SG 扇区的形状-标度
分工，不外推强耦合扇区。m_e 链谱间隙绝对值 ~1e-9（相对 m_e^2 为
1e-3 量级），双精度可读。
运行：python 验证脚本/z3_three_chains.py
"""
import numpy as np

N = 512
AM = 0.05


def r_projection(phi):
    """三代投影值：k=1↔e、k=2↔mu、k=0↔tau（909 号代际映射）。"""
    r = {k: 1.0 + np.sqrt(2.0) * np.cos(phi + 2.0 * np.pi * k / 3.0)
         for k in range(3)}
    return r


def chain_params(phi=2.0 / 9.0, am=AM):
    """三链质量参数与格点（m_tau=1 基准）。"""
    r = r_projection(phi)
    m = {"e": (r[1] / r[0]) ** 2, "mu": (r[2] / r[0]) ** 2, "tau": 1.0}
    out = {}
    for name, mk in m.items():
        a = am / mk
        L = N * a
        out[name] = dict(m=mk, a=a, L=L)
    return out


def make_grid(p):
    return (np.arange(N) - (N - 1) / 2.0) * p["a"]


def kink_profile(p):
    """链 k 的精确静态 kink（宽 1/m_k）。"""
    x = make_grid(p)
    return 4.0 * np.arctan(np.exp(p["m"] * x))


def energy(phi, p):
    """非周期梯形能量 H = ∫ [phi'^2/2 + m^2(1-cos phi)] dx。"""
    a = p["a"]
    m = p["m"]
    dphi = np.diff(phi) / a
    mid_v = 0.5 * (m ** 2 * (1 - np.cos(phi[:-1]))
                   + m ** 2 * (1 - np.cos(phi[1:])))
    return a * np.sum(0.5 * dphi ** 2 + mid_v)


def nbar(field, p):
    """913 号读数式：<N> = sum_k omega_k |f~_k|^2 / (2L)，omega 含 m_k。"""
    a, L, m = p["a"], p["L"], p["m"]
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=a)
    om = np.sqrt(m ** 2 + (2.0 * np.sin(k * a / 2.0) / a) ** 2)
    f2 = np.abs(a * np.fft.fft(field)) ** 2
    return (om * f2).sum() / (2.0 * L)


def pt_gap(p, L_factor=1.0):
    """kink 背景涨落谱：-D2 + m^2 cos(phi_K(x))，返回 (lambda_0, lambda_1)。

    cos(4 arctan e^{mx}) = 1 - 2 sech^2(mx)（951 号 PT 势的 m 缩放形）。
    """
    a = p["a"]
    m = p["m"]
    L = p["L"] * L_factor
    n = int(round(L / a))
    x = (np.arange(n) - (n - 1) / 2.0) * a
    phiK = 4.0 * np.arctan(np.exp(m * x))
    e = np.eye(n)
    D2 = (np.roll(e, -1, axis=0) - 2.0 * e + np.roll(e, 1, axis=0)) / a ** 2
    V = m ** 2 * np.cos(phiK)
    lam = np.linalg.eigvalsh(-D2 + np.diag(V))
    return lam[0], lam[1]


def Z1():
    """三链 kink 能量标度 + (am) 加倍恒真对照。

    判据对象是三链互等（离散修正因子随 (a*m_k) 精确相同而逐位相消）；
    对 1 的偏差是求积格式量（非周期梯形，870 号 (am)^2 标度），只验
    其随 (am)^2 的标度指纹（加倍档偏差 4 倍），不作符号与系数断言。
    """
    rows = []
    for name, p in chain_params().items():
        e = energy(kink_profile(p), p)
        rows.append((name, e, 8.0 * p["m"], e / (8.0 * p["m"])))
    ratios = np.array([r[3] for r in rows])
    spread = ratios.max() - ratios.min()
    # (am) 加倍档：|偏差| 按 (am)^2 增 4 倍
    p_tau2 = dict(m=1.0, a=2 * AM, L=N * 2 * AM)
    dev2 = energy(kink_profile(p_tau2), p_tau2) / 8.0 - 1.0
    dev1 = rows[2][3] - 1.0
    fp = dev2 / dev1 if abs(dev1) > 1e-12 else 0.0
    ok = spread < 1e-6 and abs(dev1) < 1e-3 and abs(fp - 4.0) < 0.5
    return ok, rows, spread, (dev1, dev2, fp)


def Z2():
    """质量比装置级复现。"""
    ps = chain_params()
    e_e = energy(kink_profile(ps["e"]), ps["e"])
    e_mu = energy(kink_profile(ps["mu"]), ps["mu"])
    e_tau = energy(kink_profile(ps["tau"]), ps["tau"])
    r = r_projection(2.0 / 9.0)
    ana_mu_e = (r[2] / r[1]) ** 2
    ana_tau_mu = (r[0] / r[2]) ** 2
    num_mu_e = e_mu / e_e
    num_tau_mu = e_tau / e_mu
    rel1 = abs(num_mu_e - ana_mu_e) / ana_mu_e
    rel2 = abs(num_tau_mu - ana_tau_mu) / ana_tau_mu
    # 恒真对照：投影输入换对称点 phi=0，比值塌缩二分（968 号 W3a）
    ps_sym = chain_params(phi=0.0)
    r_sym = r_projection(0.0)
    ratio_sym = ((r_sym[2] / r_sym[0]) ** 2 if False else
                 (r_sym[1] / r_sym[0]) ** 2)
    sym_degenerate = abs(r_sym[1] - r_sym[2]) < 1e-12
    ok = rel1 < 1e-2 and rel2 < 1e-2 and sym_degenerate
    return ok, (num_mu_e, ana_mu_e, rel1), (num_tau_mu, ana_tau_mu, rel2), \
        sym_degenerate


def Z3():
    """PT 锚点标度同构：无量纲间隙互等 + L 两档 O(L^-2) 指纹。"""
    rows = []
    ok = True
    for name, p in chain_params().items():
        l0, l1 = pt_gap(p)
        gap1 = (l1 - p["m"] ** 2) / p["m"] ** 2
        l0b, l1b = pt_gap(p, L_factor=2.0)
        gap2 = (l1b - p["m"] ** 2) / p["m"] ** 2
        fingerprint = gap1 / gap2
        ok = ok and 3.5 < fingerprint < 4.5
        rows.append((name, gap1, gap2, fingerprint))
    gaps = np.array([r[1] for r in rows])
    ok = ok and (gaps.max() - gaps.min()) / np.abs(gaps).mean() < 1e-2
    return ok, rows


def Z4():
    """占据谱互等：三链 <N> 对照 888 号 5.4298。"""
    psi_of = lambda phi: np.exp(1j * phi) - 1.0
    vals = []
    for name, p in chain_params().items():
        vals.append((name, nbar(psi_of(kink_profile(p)), p)))
    nums = np.array([v[1] for v in vals])
    spread = (nums.max() - nums.min()) / nums.mean()
    ref = 5.429757
    rel_ref = abs(nums.mean() - ref) / ref
    ok = spread < 1e-2 and rel_ref < 1e-2
    return ok, vals, spread, rel_ref


def make_figure(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.0, 4.2))
    # (a) 三链 kink 剖面（各自格点，横轴无量纲 m*x）
    ps = chain_params()
    for name, col in (("e", "tab:blue"), ("mu", "tab:orange"),
                      ("tau", "tab:green")):
        p = ps[name]
        x = make_grid(p) * p["m"]
        ax[0].plot(x, kink_profile(p), "-", color=col, lw=1.2,
                   label="%s chain (m=%.4g)" % (name, p["m"]))
    ax[0].set_xlabel(r"$m_k x$")
    ax[0].set_ylabel(r"$\varphi$")
    ax[0].legend(fontsize=8)
    ax[0].set_title("(a) three chains, one shape (Z1)")
    # (b) 质量读数 vs 投影
    r = r_projection(2.0 / 9.0)
    names = ["e", "mu", "tau"]
    mk = np.array([ps[n]["m"] for n in names])
    ek = np.array([energy(kink_profile(ps[n]), ps[n]) for n in names])
    ax[1].loglog(mk, ek, "o", color="tab:blue",
                 label="numeric kink energy")
    mfit = np.linspace(mk.min(), mk.max(), 50)
    ax[1].loglog(mfit, 8 * mfit, "-", color="0.6", label=r"$8m_k$")
    ax[1].set_xlabel(r"$m_k$")
    ax[1].set_ylabel(r"$E_{\rm kink}$")
    ax[1].legend(fontsize=8)
    ax[1].set_title("(b) masses on one line (Z1/Z2)")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ok1, rows1, spread1, conv = Z1()
    print("Z1 质量标度：", "PASS" if ok1 else "FAIL",
          "| 三链 E/(8m) 极差 %.2e" % spread1)
    for name, e, ana, ratio in rows1:
        print("    %s链 E=%.8f  8m=%.8f  E/(8m)-1=%.2e"
              % (name, e, ana, ratio - 1))
    print("    (am)加倍标度指纹：|偏差|比 %.3f（期望 4）" % conv[2])
    ok2, r2a, r2b, sym = Z2()
    print("Z2 质量比：", "PASS" if ok2 else "FAIL")
    print("    m_mu/m_e 数值 %.4f 对投影 %.4f（相对差 %.2e）"
          % (r2a[0], r2a[1], r2a[2]))
    print("    m_tau/m_mu 数值 %.4f 对投影 %.4f（相对差 %.2e）"
          % (r2b[0], r2b[1], r2b[2]))
    print("    对称点恒真对照（二分退化）：", sym)
    ok3, rows3 = Z3()
    print("Z3 PT 锚点标度同构：", "PASS" if ok3 else "FAIL")
    for name, g1, g2, fp in rows3:
        print("    %s链 gap1=%.3e gap2=%.3e 指纹比 %.3f"
              % (name, g1, g2, fp))
    ok4, vals4, spread4, rel4 = Z4()
    print("Z4 占据谱互等：", "PASS" if ok4 else "FAIL",
          "| 三链极差 %.2e  对 888 号 5.4298 相对差 %.2e"
          % (spread4, rel4))
    for name, v in vals4:
        print("    %s链 <N>=%.6f" % (name, v))
    ok = ok1 and ok2 and ok3 and ok4
    make_figure("images/p974_three_chains.png")
    print("图 -> images/p974_three_chains.png")
    print("总判据：", "全部通过" if ok else "有未通过项")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
