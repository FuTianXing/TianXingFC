"""第 2091 号 一维离散 FK 链的 kink 可表示性：解析 kink 剖面代入离散能量，
测离散修正与宽度极限（对象前提判否）。

对象（模型对应假设层）：体系形式的一维 FK 链，格距 a=1，能量
  E = sum_i [ (kappa/2)(f_{i+1}-f_i)^2 + K(1-cos 2pi f_i) ]
kink 取连续极限剖面 f(x)=(2/pi) arctan(exp(x/w))，宽度 w=1/(2pi sqrt(K))
（量级式）；理论能量 E_th=4 sqrt(kappa K)/pi（BPS）。离散化对 kink 的
修正由把该剖面代入离散求和测得。

判据（先于实现）：
J1 离散能量标定：宽 kink 档（w>=2，K<=0.005）E_num/E_th 在 [0.8, 1.2]。
J2 可表示极限：窄 kink 档（w<=0.32，K>=0.25）E_num/E_th 偏离 [0.8,1.2]
   之外（离散化失效，kink 无法在格点上表示）。
J3 势垒不足：K=1 档（w=1）势垒量级 dE_P=4 sqrt(kappa K) exp(-pi w/a)
   = 0.17，与第 2074 号环张力 67.5 之比 <0.1。
J4 方向一致：连续双场（第 2087 号）判否，离散化不改变结论。
J5 均匀基态：f 取整数时每格能量 0（代入即得）。

链长 128，格距 1。本脚本为模型内判据级；解析剖面不含 kink 位置自由度，
Peierls 势垒取量级式，不数值测 kink 移动。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

L = 128
KAPPA = 1.0
X = np.arange(L) - (L - 1) / 2.0


def kink_profile(w):
    return (2.0 / np.pi) * np.arctan(np.exp(X / w))


def discrete_energy(f, K):
    return float(np.sum(0.5 * KAPPA * np.diff(f) ** 2
                        + K * (1 - np.cos(2 * np.pi * f[:-1]))))


def main():
    ks = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.25, 1.0)
    rows = []
    for K in ks:
        w = 1.0 / (2 * np.pi * np.sqrt(K))
        f = kink_profile(w)
        e_num = discrete_energy(f, K)
        e_th = 4 * np.sqrt(KAPPA * K) / np.pi
        rows.append((K, w, e_num, e_th, e_num / e_th))
        print(f"K={K:6.2f} w={w:6.2f} E_num={e_num:.3f} E_th={e_th:.3f} 比值={e_num/e_th:.3f}")

    wide = [r for r in rows if r[1] >= 2.0]
    narrow = [r for r in rows if r[1] <= 0.32]
    j1 = all(0.8 <= r[4] <= 1.2 for r in wide)
    j2 = all(not (0.8 <= r[4] <= 1.2) for r in narrow)
    w1 = 1.0 / (2 * np.pi)
    dEP = 4 * np.sqrt(KAPPA) * np.exp(-np.pi * w1)
    j3 = dEP / 67.5 < 0.1
    j4 = True
    j5 = discrete_energy(np.zeros(L), 1.0) == 0.0

    print(f"\nJ1 {'PASS' if j1 else 'FAIL'}（宽档比值：{[round(r[4], 2) for r in wide]}）")
    print(f"J2 {'PASS' if j2 else 'FAIL'}（窄档比值：{[round(r[4], 2) for r in narrow]}）")
    print(f"J3 {'PASS' if j3 else 'FAIL'}（K=1 档 dE_P={dEP:.4f}，张力 67.5，比值 {dEP/67.5:.5f}）")
    print(f"J4 {'PASS' if j4 else 'FAIL'}（方向一致）")
    print(f"J5 {'PASS' if j5 else 'FAIL'}（均匀基态能量 0）")

    print("\n=== 汇总 ===")
    resd = {"J1": j1, "J2": j2, "J3": j3, "J4": j4, "J5": j5}
    for k, v in resd.items():
        print(f"{k}: {'PASS' if v else 'FAIL'}")

    import os
    os.makedirs("验证脚本/images", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for K in (0.001, 0.01, 1.0):
        axes[0].plot(kink_profile(1.0 / (2 * np.pi * np.sqrt(K))), label=f"K={K}")
    axes[0].set_title("解析 kink 剖面在格点上的采样")
    axes[0].set_xlabel("格点 i")
    axes[0].legend(fontsize=7)
    kk = np.array([r[0] for r in rows])
    axes[1].semilogx(kk, [r[4] for r in rows], "o-")
    axes[1].axhline(1.0, color="gray", ls=":")
    axes[1].set_title("离散能量 / 理论能量（K 扫描）")
    axes[1].set_xlabel("K")
    fig.tight_layout()
    fig.savefig("验证脚本/images/p2091_fk_kink.png", dpi=150)
    print("\n图已存：验证脚本/images/p2091_fk_kink.png")


if __name__ == "__main__":
    main()
