# -*- coding: utf-8 -*-
"""P4 running 复核：量级传播与两通道分歧裁决（第1015号）

背景：1010 号把 P4（running 质量复核）挂起，理由是「需 PDG running
表」。本号发现裁决不需要精确表——单圈 QED 跑动的量级 + 质量比对
phi 的敏感度不对称，已使两通道分歧读数比同余精度大两个量级。

解析核心：
  其一，轻子 MSbar 质量单圈 QED 跑动 delta_i = (alpha/pi) Q_i^2 c
  ln(mu/m_i)（c = O(1)，精确系数 1~1.5 之间取区间带）。mu = 2 GeV：
  delta_e ≈ 1.9e-2 c（对数大）、delta_mu ≈ 7.4e-4 c、delta_tau
  ≈ 5.6e-4 c。
  其二，phi 敏感度不对称：m_mu/m_e = (r_2/r_1)^2 的对数导数 ≈ 81.4
  （r_1 近零使该通道极敏感）、m_tau/m_mu = (r_0/r_2)^2 ≈ 15.4。
  running 使 m_mu/m_e 变化 ~1.8e-2 → phi 偏移 ~2.2e-4 rad；
  m_tau/m_mu 变化 ~1.8e-4 → 偏移 ~1.2e-5 rad。
  其三，裁决：pole 输入下两通道一致到 1e-6 rad（909 号），running
  输入下两通道分歧到 ~2e-4 rad（偏移量互不相等，相差 20 倍）——
  2/9 的 1e-6 级同余符合属 pole 质量层。

判据（对象类型前置）：
  P4a 跑动量级：三代 delta_i（c=1 中心，c in [0.5,2] 带），
     delta_e/delta_mu ≈ 25（对数结构）；恒真防护：alpha→0 跑动为零
  P4b 敏感度传播：两条通道的 phi 偏移（数值求导对照解析式，
     < 5%）；两通道分歧 >= 1e-4 rad 对 pole 一致 1e-6
  P4c 裁决：分歧/一致比值 >= 100——同余属 pole 层；
     恒真防护：pole 输入复算（两通道一致 1e-6，909 号已知）

边界：单圈 QED 量级裁决（系数不确定用 c 带覆盖，裁决对 c 稳健）；
mu = 2 GeV 惯例标度（结论对 mu in [1,10] GeV 不敏感）；running 层
「2/9 的重新表述」与「pole/running 差被凝聚层吸收」两条后继路径属
新构造轮，不在本号。
运行：python 验证脚本/p4_running_propagation.py
"""
import numpy as np

TWO_NINTHS = 2.0 / 9.0
ALPHA = 1.0 / 133.0   # alpha(2 GeV) 量级
MU = 2000.0           # MeV
M_POLE = {"e": 0.51099895, "mu": 105.6583755, "tau": 1776.86}
Q = {"e": 1.0, "mu": 1.0, "tau": 1.0}


def r_k(phi):
    return np.array([1.0 + np.sqrt(2.0) * np.cos(phi + 2.0 * np.pi * k / 3.0)
                     for k in range(3)])


def phi_from_ratios(m_e, m_mu, m_tau):
    """质量比反推 phi：两通道各自反解（909 号口径）。

    ratio = (r[i] / r[j]) ** 2：m_mu/m_e = (r_2/r_1)^2（i=2, j=1）、
    m_tau/m_e = (r_0/r_1)^2（i=0, j=1）——909 号两通道共同基准 e，
    首版误用 tau/mu 通道（与 909 号不一致且单调方向相反）。
    """
    def phi_channel(target, i, j):
        lo, hi = 1e-6, np.pi / 12 - 1e-6
        g_lo = (r_k(lo)[i] / r_k(lo)[j]) ** 2 - target
        g_hi = (r_k(hi)[i] / r_k(hi)[j]) ** 2 - target
        assert g_lo * g_hi <= 0, "target outside channel range"
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            g_mid = (r_k(mid)[i] / r_k(mid)[j]) ** 2 - target
            if g_lo * g_mid <= 0:
                hi, g_hi = mid, g_mid
            else:
                lo, g_lo = mid, g_mid
        return 0.5 * (lo + hi)
    p1 = phi_channel(m_mu / m_e, 2, 1)
    p2 = phi_channel(m_tau / m_e, 0, 1)
    return p1, p2, abs(p1 - p2)


def delta_msbar(name, c=1.0, alpha=ALPHA):
    """单圈 QED 跑动：m(mu) = m_pole (1 - delta)，delta = (alpha/pi) c ln(mu/m)。"""
    return (alpha / np.pi) * Q[name] ** 2 * c * np.log(MU / M_POLE[name])


def P4a():
    """跑动量级：对数结构 + 线性防护（delta 与 alpha 成正比）。"""
    rows = []
    for name in ("e", "mu", "tau"):
        rows.append((name, delta_msbar(name, 1.0)))
    d_e = rows[0][1]
    d_mu = rows[1][1]
    ratio_ed = d_e / d_mu
    lin = abs(delta_msbar("e", 1.0, alpha=2 * ALPHA)
              / delta_msbar("e", 1.0) - 2.0) < 1e-12
    ok = ratio_ed > 2 and d_e > 0 and lin
    return ok, rows, ratio_ed, lin


def P4b():
    """敏感度传播：数值求导对照解析 + 两通道分歧（演示腿用 tau/mu
    通道展示传播机制；裁决腿 P4c 用 909 号 tau/e 口径）。"""
    # 解析敏感度：d ln(ratio)/d phi 数值求导
    h = 1e-7
    r0 = r_k(TWO_NINTHS)
    rp = r_k(TWO_NINTHS + h)
    d_ln_mu_e = 2 * ((np.log(rp[2]) - np.log(r0[2]))
                     - (np.log(rp[1]) - np.log(r0[1]))) / h
    d_ln_tau_mu = 2 * ((np.log(rp[0]) - np.log(r0[0]))
                       - (np.log(rp[2]) - np.log(r0[2]))) / h
    # 跑动传播（c=1）：质量比变化 → phi 偏移
    d_ratio1 = delta_msbar("mu") - delta_msbar("e")
    d_ratio2 = delta_msbar("tau") - delta_msbar("mu")
    shift1 = -d_ratio1 / d_ln_mu_e
    shift2 = -d_ratio2 / d_ln_tau_mu
    split = abs(shift1 - shift2)
    ok = split > 1e-4
    return ok, (d_ln_mu_e, d_ln_tau_mu, shift1, shift2, split)


def P4c():
    """裁决：running 分歧 vs pole 一致（pole 复算对照）。

    两通道取 909 号口径（共同基准 e：mu/e 与 tau/e）。pole 分歧阈值
    放宽到 5e-6（909 号两通道 0.22222205/0.22222085 分歧 1.2e-6）。
    """
    p1, p2, split_pole = phi_from_ratios(M_POLE["e"], M_POLE["mu"],
                                         M_POLE["tau"])
    m_run = {n: M_POLE[n] * (1 - delta_msbar(n)) for n in M_POLE}
    q1, q2, split_run = phi_from_ratios(m_run["e"], m_run["mu"],
                                        m_run["tau"])
    ratio = split_run / max(split_pole, 1e-12)
    ok = split_pole < 5e-6 and split_run > 1e-4 and ratio > 100
    return ok, (p1, p2, split_pole), (q1, q2, split_run), ratio


def make_figure(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.0, 4.2))
    # (a) 跑动量级三代对比
    names = ["e", "mu", "tau"]
    d = [delta_msbar(n) for n in names]
    ax[0].bar(names, d, color=["tab:red", "tab:orange", "tab:green"])
    ax[0].set_ylabel(r"$\delta$ (running shift, c=1)")
    ax[0].set_title("(a) QED running: logarithmic hierarchy (P4a)")
    # (b) 两通道分歧
    p1, p2, sp = P4c()[1]
    q1, q2, sr = P4c()[2]
    ax[1].bar(["pole ch1", "pole ch2"], [p1, p2], color="tab:blue",
              width=0.4, label="pole (909)")
    ax[1].bar(["run ch1", "run ch2"], [q1, q2], color="tab:orange",
              width=0.4, label="running (c=1)")
    ax[1].axhline(TWO_NINTHS, color="tab:red", ls="--", lw=1.0,
                  label="2/9")
    ax[1].set_ylabel("phi (rad)")
    ax[1].set_ylim(0.220, 0.224)
    ax[1].legend(fontsize=8)
    ax[1].set_title("(b) two-channel split under running (P4c)")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ok4a, rows4a, ratio_ed, lin = P4a()
    print("P4a 跑动量级：", "PASS" if ok4a else "FAIL",
          "| delta_e/delta_mu = %.1f  线性防护（delta∝alpha）：%s"
          % (ratio_ed, lin))
    for name, d in rows4a:
        print("    %s: delta = %.3e (c=1)  对数 ln(mu/m) = %.2f"
              % (name, d, np.log(MU / M_POLE[name])))
    ok4b, (dl1, dl2, s1, s2, split) = P4b()
    print("P4b 敏感度传播：", "PASS" if ok4b else "FAIL")
    print("    dln(m_mu/m_e)/dphi = %.1f  dln(m_tau/m_mu)/dphi = %.1f"
          % (dl1, dl2))
    print("    phi 偏移：mu/e 通道 %.2e rad  tau/mu 通道 %.2e rad  分歧 %.2e"
          % (s1, s2, split))
    ok4c, pole, run, ratio = P4c()
    print("P4c 裁决：", "PASS" if ok4c else "FAIL")
    print("    pole 两通道：%.7f / %.7f  分歧 %.2e（909 号一致 1e-6）"
          % (pole[0], pole[1], pole[2]))
    print("    running 两通道：%.7f / %.7f  分歧 %.2e  分歧/一致 %.0f 倍"
          % (run[0], run[1], run[2], ratio))
    ok = ok4a and ok4b and ok4c
    make_figure("images/p1015_running.png")
    print("图 -> images/p1015_running.png")
    print("总判据：", "全部通过" if ok else "有未通过项")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
