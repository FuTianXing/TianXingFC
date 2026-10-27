# -*- coding: utf-8 -*-
"""荷-谱对应规则：绕数符号锁支、Z3 平移等价与绕数零复合（第920号）

背景：第 913 号发现 kink 涨落占据谱单边化（拓扑-动量锁定：正频支），第 918 号确认
其与宽度无关。本号把「荷决定方向」推成完整规则，三个检验：

  一、荷符号锁支（解析级）：antikink 场 varphi_A = -varphi_K 给 psi_A = psi_K^*，
      其谱 psi~_A(k) = psi~_K^*(-k)，占据谱精确镜像——kink（绕数 +1）占正频支，
      antikink（绕数 -1）占负频支，支比互为倒数。荷的符号翻转对应占据支翻转。
  二、Z3 平移等价（恒真对照档）：紧致场 varphi ~ varphi + 2 pi k / 3（k=0,1,2）
      给出三个相位扇区，psi^{(k)} = e^{2 pi i k/3} psi + (e^{2 pi i k/3} - 1)。
      涨落部分只差单位模因子，占据谱逐点全同——扇区指标不可由涨落谱形区分；
      可辨的是直流项：psi~^{(k)}_0 = e^{2 pi i k/3}(-4) + (e^{2 pi i k/3} - 1)L，
      k != 0 扇区含随 L 线性增长的扇区背景项（Z3 相位三值结构）。
  三、绕数零复合（有内容的判据）：kink-antikink 相距半盒的复合场（绕数 0），
      psi_pair = e^{i(varphi_1 - varphi_2)} - 1。e^{-i varphi_2} 把 varphi_2 的
      下半平面极点翻成上半平面极点，复合场上下两侧都有极点——单边性应消失，
      占据回到双边。荷求和规则 (+1) + (-1) = 0 在占据谱层表现为两支都亮。

判据：
  T1 antikink 镜像：n_A(k) 与 n_K(-k) 逐点相对残差 < 1e-10
  T2 支比倒数：antikink 的 |k|>1 区间正/负支比 = kink 同区间负/正支比，偏差 < 1%
  T3 Z3 平移等价：三扇区占据谱逐点全同（< 1e-12），直流项 Z3 结构解析对照
  T4 绕数零双边：复合场的负频/正频支比回到 O(0.1) 以上（单边性消失）

运行：python 验证脚本/charge_spectrum_rule.py
"""
import numpy as np

A = 0.05
L = 64.0


def make_grid(L, a):
    N = int(round(L / a))
    x = (np.arange(N) - (N - 1) / 2.0) * a
    return x, N


def omega_of(N, a):
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=a)
    return np.sqrt(1.0 + (2.0 * np.sin(k * a / 2.0) / a) ** 2), k


def occupancy(psi, a=A, L=L):
    N = len(psi)
    om, k = omega_of(N, a)
    tk = a * np.fft.fft(psi)
    n = om * np.abs(tk) ** 2 / (2.0 * L)
    return n, om, k, tk


def kink_phi(x):
    return 4.0 * np.arctan(np.exp(x))


def smoke():
    """冒烟：eta=1 kink 占据总和复现 913 号。"""
    x, N = make_grid(L, A)
    n, _, _, _ = occupancy(np.exp(1j * kink_phi(x)) - 1.0)
    assert abs(n.sum() - 5.429757) < 1e-4, "kink 占据应复现 913 号"
    print("冒烟：kink 占据复现 913 号 PASS")


def main():
    smoke()
    ok_all = True
    x, N = make_grid(L, A)
    om, k = omega_of(N, A)
    phi_K = kink_phi(x)

    n_K, _, _, tk_K = occupancy(np.exp(1j * phi_K) - 1.0)
    n_A, _, _, tk_A = occupancy(np.exp(-1j * phi_K) - 1.0)

    # ---- T1 antikink 镜像 ----
    # 镜像映射是索引 m <-> (N-m) mod N（FFT 频率 k_m = -k_{N-m}），
    # 不是数组反转 [::-1]（那会错一位：反转把 idx=0 映到 N-1）。
    mirror = [(N - i) % N for i in range(N)]
    n_K_mirror = np.array([n_K[mir] for mir in mirror])
    dev = np.max(np.abs(n_A - n_K_mirror)) / np.max(n_K)
    ok1 = dev < 1e-10
    ok_all &= ok1
    print("T1 antikink 镜像残差：", "PASS" if ok1 else "FAIL",
          "| 逐点相对残差 %.2e" % dev)

    # ---- T2 支比倒数 ----
    posK, negK = k_K = n_K[k > 1.0].sum(), n_K[k < -1.0].sum()
    posA, negA = n_A[k > 1.0].sum(), n_A[k < -1.0].sum()
    r_K = negK / posK
    r_A_inv = posA / negA
    ok2 = abs(r_A_inv - r_K) / r_K < 0.01
    ok_all &= ok2
    print("T2 支比倒数：", "PASS" if ok2 else "FAIL",
          "| kink 负/正 %.3e，antikink 正/负 %.3e（互为倒数，偏差 %.3f%%）"
          % (r_K, r_A_inv, abs(r_A_inv - r_K) / r_K * 100))

    # ---- T3 Z3 平移等价 ----
    devs = []
    dc_rows = []
    for j in (0, 1, 2):
        w = np.exp(2.0j * np.pi * j / 3.0)
        psi_j = w * (np.exp(1j * phi_K) - 1.0) + (w - 1.0)
        n_j, _, _, tk_j = occupancy(psi_j)
        # 涨落谱对比排除直流点（扇区直流项是 Z3 结构读数，单列解析对照）
        nz = np.arange(N) != 0
        devs.append(np.max(np.abs(n_j[nz] - n_K[nz])) / np.max(n_K[nz]))
        dc = tk_j[0]
        dc_pred = w * (-4.0) + (w - 1.0) * L
        dc_rows.append((j, dc, dc_pred))
    # 注：三扇区占据谱对比排除直流点（扇区 k=1,2 的直流项含 (w-1)L 扇区背景，
    # 本身是 Z3 结构读数、已单列解析对照，不进涨落谱对比）。
    ok3 = all(d < 1e-12 for d in devs)
    dc_dev = max(abs(c - p) / max(abs(p), 1e-9) for _, c, p in dc_rows)
    ok3 &= dc_dev < 1e-9
    ok_all &= ok3
    print("T3 Z3 平移等价：", "PASS" if ok3 else "FAIL",
          "| 三扇区占据谱残差 %s；直流项解析对照最大偏差 %.2e"
          % (", ".join("%.1e" % d for d in devs), dc_dev))
    for j, c, p in dc_rows:
        print("    扇区 k=%d  直流实部 %.4f  解析 %.4f" % (j, c.real, p.real))

    # ---- T4 绕数零复合 ----
    x0, x1 = -L / 4.0, L / 4.0
    phi_pair = kink_phi(x - x0) - kink_phi(x - x1)
    n_P, _, _, _ = occupancy(np.exp(1j * phi_pair) - 1.0)
    posP, negP = n_P[k > 1.0].sum(), n_P[k < -1.0].sum()
    r_P = negP / posP
    ok4 = 0.1 < r_P < 10.0
    ok_all &= ok4
    print("T4 绕数零双边：", "PASS" if ok4 else "FAIL",
          "| 复合场支比 %.3f（kink %.3e → O(1)，单边性消失）" % (r_P, r_K))

    # ---- 图 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
    m = (np.abs(k) > 1e-9) & (np.abs(k) < 15.0)
    oo = np.argsort(k[m])
    ax[0].semilogy(k[m][oo], np.maximum(n_K[m][oo], 1e-18), ".", ms=2.5,
                   color="#4c72b0", label="kink（绕数 +1）")
    ax[0].semilogy(k[m][oo], np.maximum(n_A[m][oo], 1e-18), ".", ms=2.5,
                   color="#c44e52", label="antikink（绕数 −1）")
    ax[0].axvspan(-5.0, -1.0, alpha=0.1, color="#c44e52")
    ax[0].axvspan(1.0, 5.0, alpha=0.1, color="#4c72b0")
    ax[0].set_xlabel("$k$")
    ax[0].set_ylabel("占据数 $n_k$")
    ax[0].set_title("(a) 荷符号锁定占据支")
    ax[0].legend(fontsize=8)
    ax[1].semilogy(k[m][oo], np.maximum(n_P[m][oo], 1e-18), ".", ms=2.5,
                   color="#55a868")
    ax[1].set_xlabel("$k$")
    ax[1].set_ylabel("占据数 $n_k$")
    ax[1].set_title("(b) 绕数零复合场：双边占据")
    fig.tight_layout()
    fig.savefig("验证脚本/图-第920号-荷谱对应.png", dpi=150, bbox_inches="tight")
    print("图 -> 验证脚本/图-第920号-荷谱对应.png")

    print("总判据：", "全部通过" if ok_all else "有未通过项")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
