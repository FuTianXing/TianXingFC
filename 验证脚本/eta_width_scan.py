# -*- coding: utf-8 -*-
"""单边性的宽度扫描：kink 家族 varphi = 4 arctan(exp(eta x)) 的占据谱（第918号）

背景：第 913 号发现 kink 涨落占据谱单边化（拓扑-动量锁定）：psi = 4i e^x/(1-i e^x)^2
的极点在 x = -i pi/2 + 2 pi i n 竖排成列（929 号口径：e^x 的 2 pi i 周期性），
负频支按 e^{-3 pi |k|/4} 高阶压低而非严格为零，占据谱单边化。
本号把宽度参数 eta 扫三档，检验单边性的普适性与标度律。

解析预期：
  一、极点位置：psi_eta = 4i e^{eta x}/(1-i e^{eta x})^2 的极点在 e^{eta x} = -i，
      即 x = -i pi/(2 eta)——极点仍在下半平面（任意 eta > 0），单边性应普适；
      极点距离 d = pi/(2 eta) 随 eta 增大而减小（kink 变窄，谱变宽）。
  二、占据谱特征尺度：正频支衰减 exp(-2 d k) = exp(-pi k / eta)，
      特征动量 k_90（累计占据 90% 分位）应正比于 eta；判 k_90/eta 三档相对展宽。
  三、k~4 局域结构（913 号登记的留数干涉候选）：极点链 x = -i n pi/(2 eta)
      的干涉结构位置应随 eta 缩放，判 k_peak/eta 三档稳定性。
  四、总占据随 eta 变化本身是新读数（888/913 号口径固定 eta = 1），不设判据。

判据：
  S1 恒真对照：eta = 1 档复现 913 号读数（占据总和 5.429757、支比量级 2.85e-4）
  S2 单边性普适：三档 eta 的 |k| > kc 区间负频/正频支比 < 1e-3
     （kc 取 2*eta：低 k 直流背景宽度随 eta 缩放，取两倍宽度外纯极点区）
  S3 特征尺度标度：k_90/eta 三档相对展宽 < 15%（首版 k_1e 被低 k 直流背景主导判否，改分位动量）
  S4 干涉结构标度：k_peak/eta 三档相对展宽 < 15%（留数干涉候选的标度检验）

运行：python 验证脚本/eta_width_scan.py
"""
import numpy as np

A = 0.05
ETAS = (0.5, 1.0, 2.0)
L = 64.0


def make_grid(L, a):
    N = int(round(L / a))
    x = (np.arange(N) - (N - 1) / 2.0) * a
    return x, N


def omega_of(N, a):
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=a)
    return np.sqrt(1.0 + (2.0 * np.sin(k * a / 2.0) / a) ** 2), k


def kink_eta(L, N, eta):
    x, _ = make_grid(L, A)
    return 4.0 * np.arctan(np.exp(eta * x))


def occupancy_eta(eta, L=L, a=A):
    N = int(round(L / a))
    x, _ = make_grid(L, a)
    phi = 4.0 * np.arctan(np.exp(eta * x))
    psi = np.exp(1j * phi) - 1.0
    om, k = omega_of(N, a)
    tk = a * np.fft.fft(psi)
    n = om * np.abs(tk) ** 2 / (2.0 * L)
    return n, om, k, L


def smoke():
    """冒烟：eta=1 档复现 913 号。"""
    n, om, k, L = occupancy_eta(1.0)
    tot = n.sum()
    assert abs(tot - 5.429757) < 1e-4, "eta=1 应复现 913 号读数，实测 %r" % tot
    print("冒烟：eta=1 复现 913 号读数 PASS")


def main():
    smoke()
    ok_all = True
    rows = []
    for eta in ETAS:
        n, om, k, L = occupancy_eta(eta)
        kc = 2.0 * eta
        pos = k > kc
        neg = k < -kc
        tot_pos = n[pos].sum()
        tot_neg = n[neg].sum()
        ratio = tot_neg / tot_pos
        # 特征尺度：正频支（|k|>2eta 极点区）累计占据 90% 分位动量
        pos_mask = k > 2.0 * eta
        kp = k[pos_mask]
        np_ = n[pos_mask]
        o = np.argsort(kp)
        kp, np_ = kp[o], np_[o]
        cum = np.cumsum(np_) / np_.sum()
        k1e = kp[np.searchsorted(cum, 0.9)]
        # k 峰结构：3*eta 到 5*eta 带内最大
        band = (kp > 3.0 * eta) & (kp < 5.0 * eta)
        kpeak = kp[band][np.argmax(np_[band])] if band.sum() else np.nan
        rows.append((eta, tot_pos, ratio, k1e, kpeak))
        print("eta=%.2f  正频支(|k|>%.1f) %.6f  负频支 %.3e  支比 %.2e  k_90=%.3f  k_peak=%.3f"
              % (eta, kc, tot_pos, tot_neg, ratio, k1e, kpeak))

    # S1 恒真对照：同区间口径（|k|>1，913 号原口径）下 eta=1 复现 913 号支比
    n1, om1, k1, L1 = occupancy_eta(1.0)
    ratio_913cal = n1[(k1 < -1.0)].sum() / n1[(k1 > 1.0)].sum()
    ok1 = abs(ratio_913cal - 2.85e-4) / 2.85e-4 < 0.2
    ok_all &= ok1
    print("S1 eta=1 同区间复现 913 号支比：", "PASS" if ok1 else "FAIL",
          "| |k|>1 口径支比 %.2e 对 2.85e-4" % ratio_913cal)

    # S2 单边性普适
    ok2 = all(r[2] < 1e-3 for r in rows)
    ok_all &= ok2
    print("S2 单边性普适（三档支比 < 1e-3）：", "PASS" if ok2 else "FAIL",
          "| %s" % ", ".join("%.2e" % r[2] for r in rows))

    # S3 特征尺度标度
    k90_norm = np.array([r[3] / r[0] for r in rows])
    sp3 = (k90_norm.max() - k90_norm.min()) / k90_norm.mean()
    ok3 = sp3 < 0.15
    ok_all &= ok3
    print("S3 特征尺度 k_90/eta 标度：", "PASS" if ok3 else "FAIL",
          "| 三档 %s，相对展宽 %.4f" % (", ".join("%.3f" % v for v in k90_norm), sp3))

    # S4 干涉结构标度
    kpk_norm = np.array([r[4] / r[0] for r in rows])
    sp4 = (kpk_norm.max() - kpk_norm.min()) / kpk_norm.mean()
    ok4 = sp4 < 0.15
    ok_all &= ok4
    print("S4 干涉结构 k_peak/eta 标度：", "PASS" if ok4 else "FAIL",
          "| 三档 %s，相对展宽 %.4f" % (", ".join("%.3f" % v for v in kpk_norm), sp4))

    # 图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
    colors = {0.5: "#55a868", 1.0: "#4c72b0", 2.0: "#c44e52"}
    for eta in ETAS:
        n, om, k, L = occupancy_eta(eta)
        m = (np.abs(k) > 1e-9) & (k > -0.2) & (k < 8.0 * max(ETAS) / 2.0)
        oo = np.argsort(k[m])
        ax[0].semilogy(k[m][oo], np.maximum(n[m][oo], 1e-18), ".", ms=2.5,
                       color=colors[eta], label="$\\eta$=%.1f" % eta)
    ax[0].set_xlabel("$k$")
    ax[0].set_ylabel("占据数 $n_k$")
    ax[0].set_title("(a) 宽度扫描下的占据谱（正频支）")
    ax[0].legend(fontsize=8)
    etas = np.array([r[0] for r in rows])
    ax[1].plot(etas, [r[3] for r in rows], "o-", label="$k_{90}$")
    ax[1].plot(etas, [r[4] for r in rows], "s-", label="$k_{\\rm peak}$")
    ax[1].plot(etas, etas * kpk_norm.mean(), "--", color="0.6", lw=1,
               label="$\\eta\\times$常数（标度预言）")
    ax[1].set_xlabel("$\\eta$")
    ax[1].set_ylabel("特征动量")
    ax[1].set_title("(b) 特征动量随宽度的标度")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("验证脚本/图-第918号-宽度扫描.png", dpi=150, bbox_inches="tight")
    print("图 -> 验证脚本/图-第918号-宽度扫描.png")

    print("总判据：", "全部通过" if ok_all else "有未通过项")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
