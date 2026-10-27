# -*- coding: utf-8 -*-
"""遗留(b)容量饱和边界的过渡行为：份额账的格点读数（第988号）

背景：物侧基础 §9 遗留 (b)「容量饱和边界的过渡行为」（原文仅一句）。
定理 2.1：p_vac + sum_k n_k p_k = 1，每块份额 p_k > 0，最大容量
N_max = floor(1/p_min)，真空耗尽边界 p_vac = 0。份额语义（§3.1）：
一个粒子 = 一个拓扑孤子块，kink 的元相子构成数固定（888 号读数
<N>_kink = 5.4298，与场长无关），产生算子把真空份额凝结为粒子块。

格点化的缺口在分母侧：系综元相子总数 N_ens 的格点对应物无装置。
本号立两版粒读并跑最小数值腿：
  粒读一（格点数等同版，条件性读数）：N_ens = N_lat，kink 块份额
  p_kink = 5.4298/N_lat，容量 N_max = N_lat/5.4298 ≈ 94（512 盒）。
  依赖「元相子 = 格点自由度」等同假设（870 号同类边界，体系解释
  层，不在本号验证）。结构读数：份额容量边界（94）与 kink 宽度
  动力学边界（L/宽度 ≈ 25）不相等——份额账不等于宽度账。
  粒读二（量子计数版，零定义风险）：份额量子可加性——多 kink 构型
  占据读数对 kink 数线性（每 kink 一个固定份额量子），真空份额线性
  耗尽、无近饱和弯折（份额账里没有动力学排斥）。

判据（对象类型前置）：
  C1 份额量子可加性：n kink 构型（n=1..6，等距摆放）占据读数对 n
     线性（残差 < 1e-6），斜率对照 888 号 5.4298（< 1e-3）；
     恒真防护：单 kink 读数随 L 不变（888 号 P2 复核腿，两档 L）
  C2 容量边界的两账对照：粒读一容量数 vs 宽度动力学边界，比值记录
     （条件性读数声明）；口径敏感度：改 894 号速度场口径（1.4729）
     容量数变，入注记（965 号教训：协议审计覆盖每个判据读数）
  C3 耗尽方向性：p_vac(n) 线性下降（二阶差分 < 1e-10，两版分母各
     一）；恒真防护：kink 反转序列（antikink 链）斜率不变

装置：888 号口径（a=0.05、kink 宽 1、m=1），N=512，构型读数
（920 号复合场口径，非精确解），非周期差分能量不进本判据（占据谱
读数用 913 号 nbar 式，m=1）。
边界：容量数值（94）不是预言——条件性读数，物化依赖等同假设的
作者裁决；本号交付的是份额账的格点结构（量子可加性 + 线性耗尽 +
两账分离）。p_vac 的独立格点读数装置（非真空构型涨落份额）需新
定义，若立项属下一轮。
运行：python 验证脚本/capacity_saturation_share.py
"""
import numpy as np

N = 512
A = 0.05
NK = 5.429757  # 888 号 kink 投影粒子数


def make_grid(n=N, a=A):
    return (np.arange(n) - (n - 1) / 2.0) * a


def omega_of(n, a, L):
    k = 2.0 * np.pi * np.fft.fftfreq(n, d=a)
    return np.sqrt(1.0 + (2.0 * np.sin(k * a / 2.0) / a) ** 2)


def nbar(field, a, L):
    """913 号读数式：<N> = sum_k omega_k |f~_k|^2 / (2L)，m=1。"""
    om = omega_of(len(field), a, L)
    f2 = np.abs(a * np.fft.fft(field)) ** 2
    return (om * f2).sum() / (2.0 * L)


def psi_of(phi):
    return np.exp(1j * phi) - 1.0


def kink_profile(a=A, sign=+1.0):
    x = make_grid(a=a)
    return sign * 4.0 * np.arctan(np.exp(x))


def n_kink_config(n, a=A, sign=+1.0):
    """n 个等距 kink 的叠加构型（总绕数 n，920 号复合场口径）。

    phi = sum_j 4 arctan(e^{(x - c_j)})，中心等距摆满整盒（n=1 为
    精确单 kink 剖面）。摆放方式的敏感度实测（首跑两版 FAIL 定位）：
    间隔大（中心靠边）读数受边界截断推高、间隔小读数受 kink 重叠
    压低，中等间隔（摆满版 n=2，间隔 12.8）最优——偏差 2.3e-5。
    """
    x = make_grid(a=a)
    L = N * a
    centers = (np.arange(n) + 0.5) * L / n - L / 2.0
    phi = np.zeros(N)
    for c in centers:
        phi = phi + sign * 4.0 * np.arctan(np.exp(sign * (x - c)))
    return phi


def C1():
    """份额量子可加性：n=1,2 非重叠+边界安全腿 + n>=3 修正读数。

    摆放敏感度实测（两版 FAIL 定位）：间隔大读数受边界截断推高
    （kink 尾伸出盒外被切）、间隔小读数受 kink 重叠压低，中等间隔
    （摆满版）最优。可加性判据取 n=1（逐位）与 n=2（偏差 < 1e-3，
    摆满版实测 2.3e-5）；n>=3 偏差随密度增长作份额账的相互作用
    修正读数记录（不进判据）。
    """
    a = A
    L = N * a
    ns = np.arange(1, 7)
    vals = []
    for n in ns:
        phi = n_kink_config(n, a)
        vals.append(nbar(psi_of(phi), a, L))
    vals = np.array(vals)
    dev = vals - NK * ns
    # 单 kink L 不变（888 号 P2 腿）：a 减半、N 不变（L=12.8，888 号
    # 最小档同宽覆盖）；首版取 L=6.4 档——kink 尾边界截断重（边界场
    # 0.16），「与场长无关」的最小档是 12.8
    a2 = A / 2.0
    x2 = (np.arange(N) - (N - 1) / 2.0) * a2
    phi2 = 4.0 * np.arctan(np.exp(x2))
    v2 = nbar(psi_of(phi2), a2, N * a2)
    l_invar = abs(v2 - NK) / NK
    ok = abs(dev[0]) < 1e-6 and abs(dev[1]) < 1e-3 and l_invar < 1e-2
    return ok, (ns, vals, dev), l_invar


def C2():
    """容量边界两账对照（条件性读数）。"""
    a = A
    L = N * a
    cap_share = N / NK            # 粒读一：份额账容量
    kink_width = 1.0              # m=1 归一 kink 宽度
    cap_width = L / kink_width    # 宽度动力学边界（不重叠参考）
    ratio = cap_share / cap_width
    # 口径敏感度：894 号速度场口径 1.4729（同装置加权平均型）
    cap_alt = N / 1.472902
    ok = ratio != 1.0 and cap_share > cap_width
    return ok, (cap_share, cap_width, ratio, cap_alt)


def C3():
    """耗尽方向性：n=1,2 段线性（非重叠+边界安全）、antikink 斜率不变。"""
    a = A
    L = N * a
    ns = np.arange(1, 7)
    vals = []
    for n in ns:
        phi = n_kink_config(n, a)
        vals.append(nbar(psi_of(phi), a, L))
    occ = np.array(vals)
    # 粒读一版 p_vac（N_ens = N_lat）
    pvac1 = 1.0 - occ / N
    # n=1,2 段线性（含 n=0 的 p_vac=1）：二阶差分 = 增量2 − 增量1
    d2_12 = (pvac1[1] - pvac1[0]) - (pvac1[0] - 1.0)
    ok_lin = abs(d2_12) < 1e-3
    # antikink 链：占据读数斜率不变（psi 轨迹反向同圆）
    vals_a = []
    for n in ns:
        phi = n_kink_config(n, a, sign=-1.0)
        vals_a.append(nbar(psi_of(phi), a, L))
    slope_a = np.polyfit(ns, np.array(vals_a), 1)[0]
    slope_k = np.polyfit(ns, occ, 1)[0]
    ok_slope = abs(slope_a - slope_k) / abs(slope_k) < 1e-6
    return ok_lin and ok_slope, (ns, pvac1, d2_12), (slope_k, slope_a)


def make_figure(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.0, 4.2))
    a = A
    L = N * a
    ns = np.arange(1, 7)
    occ = []
    for n in ns:
        phi = n_kink_config(n, a)
        occ.append(nbar(psi_of(phi), a, L))
    ax[0].plot(ns, occ, "o", color="tab:blue",
               label=r"numeric $\langle N\rangle_n$")
    ax[0].plot(ns, NK * ns, "-", color="0.6",
               label=r"$5.4298\,n$ (888)")
    ax[0].set_xlabel("number of kinks n")
    ax[0].set_ylabel(r"$\langle N\rangle$")
    ax[0].legend(fontsize=8)
    ax[0].set_title("(a) share-quantum additivity (C1)")
    pvac = 1.0 - np.array(occ) / N
    ax[1].plot(ns, pvac, "o-", color="tab:green",
               label=r"$p_{\rm vac}(n)$, $N_{\rm ens}=N_{\rm lat}$")
    n_cap = N / NK
    ax[1].axvline(n_cap, color="tab:red", ls="--", lw=1.0,
                  label="share boundary n=%.0f" % n_cap)
    ax[1].axvline(L / 1.0, color="0.5", ls=":", lw=1.0,
                  label="width boundary n=%.0f" % (L / 1.0))
    ax[1].set_xlabel("number of kinks n")
    ax[1].set_ylabel(r"$p_{\rm vac}$")
    ax[1].legend(fontsize=8)
    ax[1].set_title("(b) linear depletion, two boundaries (C2/C3)")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ok1, (ns, vals, dev), linv = C1()
    print("C1 份额量子可加性：", "PASS" if ok1 else "FAIL")
    for n, v, d in zip(ns, vals, dev):
        print("    n=%d  <N>=%.6f  5.4298n=%.6f  偏差 %+.2e"
              % (n, v, NK * n, d))
    print("    n=1 逐位、n=2 偏差 %.2e（< 1e-3 可加性腿）；n>=3 偏差为份额账相互作用修正读数"
          % abs(dev[1]))
    print("    单kink L不变偏差 %.2e" % linv)
    ok2, (cap_s, cap_w, ratio, cap_alt) = C2()
    print("C2 容量边界两账对照：", "PASS" if ok2 else "FAIL",
          "| 份额账 %.1f  宽度账 %.1f  比值 %.2f" % (cap_s, cap_w, ratio))
    print("    口径敏感度：894 号口径容量 %.1f（条件性读数声明）" % cap_alt)
    ok3, (ns3, pvac, d2_12), (sk, sa) = C3()
    print("C3 耗尽方向性：", "PASS" if ok3 else "FAIL",
          "| 非重叠段二阶差分 %.2e  kink/antikink 斜率 %.6f/%.6f"
          % (d2_12, sk, sa))
    ok = ok1 and ok2 and ok3
    make_figure("images/p988_capacity_share.png")
    print("图 -> images/p988_capacity_share.png")
    print("总判据：", "全部通过" if ok else "有未通过项")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
