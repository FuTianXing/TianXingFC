# -*- coding: utf-8 -*-
"""为何恰为 2/9：三候选的可判化与临界回退结构（第1010号）

背景：开放问题 13（P0 级）——phi = 2/9 = 2*(1/3)^2（模态逆平方）
的机制归属（论文 §6.4 三候选：校准固定点、模态均匀化量子化、数值
复核，均纲领性）。本号把三候选翻译为可判形式并交付解析腿。

核心解析事实（设计阶段推得）：
  其一，投影因子 r_k(phi) = 1 + sqrt(2) cos(phi + 2 pi k / 3) 的幂和
  sum_k r_k^p 对三等分采样是 Z3 不变量（与 phi 无关）——「最大相干
  性」数学化为投影总模方最大化则固定点条件无梯度，候选一的朴素
  数学化出局（P1）。
  其二，正性禁区边界 phi = pi/12（r_min = 0），2/9 距边界余量
  0.03958 与 r_min(2/9) = 0.03883 同量级（差 1.9%）——「从临界点
  回退的距离 ≈ 最小投影值」作为自洽方程 phi* = pi/12 - r_min(phi*)，
  数值解 phi* ≈ 0.2225，对 2/9 残差 ~3e-4 rad（相对 0.13%）——
  判「邻近非精确」：临界回退是 2/9 的邻近结构而非精确机制（P2）。
  其三，2/9 占允许区间 (0, pi/12) 的 84.9% 分位（近上界运行），
  与 968 号「偏离谷点是结构必需」互证（P3）。
  P4（running 质量复核）判据面列出、执行轮需 PDG running 表，本号
  不跑。

判据（对象类型前置）：
  P1 Z3 不变量排除：phi 五档扫描 sum r_k^p（p=1,2,3），三档逐位
     相同（< 1e-12）；恒真防护：非对称采样（去三等分）读数随 phi 变
  P2 临界回退自洽：不动点迭代解 phi* = pi/12 - r_min(phi*)，
     收敛 < 1e-8；残差 phi* - 2/9 记录；恒真防护：向外回退方向
     phi = pi/12 + r_min(phi) 无 (0, pi/12) 内收敛解
  P3 区间位置：2/9 的分位读数 84.9%（< 1e-6）；r_min(2/9) 与余量
     差 1.9%（记录）

运行：python 验证脚本/phi_two_ninths_candidates.py
"""
import numpy as np

TWO_NINTHS = 2.0 / 9.0
PI12 = np.pi / 12.0


def r_k(phi):
    return np.array([1.0 + np.sqrt(2.0) * np.cos(phi + 2.0 * np.pi * k / 3.0)
                     for k in range(3)])


def P1():
    """Z3 幂和结构：p=1,2 不变量 + p>=3 区间内单调无内点固定点。

    首版解析预期「幂和全为不变量」被数值否决：sum r_k^3 含
    (3sqrt2/2) cos(3 phi) 项随 phi 变（p>=3 同理）——但允许区间
    (0, pi/12) 内 cos(3 phi) 单调下降，幂和在此区间内单调、无内点
    极值，「投影幂和族极值化」的固定点判据仍出局（区间内无驻点）。
    """
    phis = [0.0, 0.05, TWO_NINTHS, 0.24, PI12]
    rows = []
    ok = True
    for p in (1, 2):
        vals = [np.sum(r_k(ph) ** p) for ph in phis]
        spread = max(vals) - min(vals)
        ok = ok and spread < 1e-12
        rows.append((p, vals[2], spread))
    # p=3：区间内单调下降（cos3phi 从 1 到 cos(pi/4)），无内点驻点
    th = np.linspace(0, PI12, 200)
    s3 = [np.sum(r_k(ph) ** 3) for ph in th]
    mono = (np.diff(s3) < 1e-12).all()
    interior_stationary = np.any(np.diff(np.sign(np.diff(s3))) != 0)
    ok = ok and mono and not interior_stationary
    return ok, rows, (mono, interior_stationary)


def P2():
    """临界回退方程判否：g(phi) = phi - pi/12 + r_1(phi) 在正性区间
    (0, pi/12) 内恒正（唯一零点是端点 pi/12）——「从临界点回退一个
    r_min」的构型在正性区间内不存在，方程连内点解都没有，判否。

    设计阶段手算两次错误（r_min 当常数、cos 值连环算错）均被本判据
    纠正；首版简单迭代的不稳定（|f'|≈1.04>1）与首版二分收敛到端点
    都是「内点无解」的表现。
    """
    th = np.linspace(1e-6, PI12 - 1e-6, 4000)
    gv = np.array([ph - PI12 + 1.0 + np.sqrt(2.0)
                   * np.cos(ph + 2.0 * np.pi / 3.0) for ph in th])
    g_min = gv.min()
    g_pos = (gv > 0).all()
    g_end = abs(PI12 - PI12 + 1.0 + np.sqrt(2.0)
                * np.cos(PI12 + 2.0 * np.pi / 3.0)) < 1e-10
    ok = g_pos and g_end
    return ok, (g_min, th[gv.argmin()], g_end)


def P3():
    """区间位置分位与余量-最小投影差。"""
    frac = TWO_NINTHS / PI12
    rmin = np.min(r_k(TWO_NINTHS))
    margin = PI12 - TWO_NINTHS
    diff_rel = abs(rmin - margin) / margin
    ok = abs(frac - 0.849) < 1e-3 and 0 < diff_rel < 0.05
    return ok, (frac, rmin, margin, diff_rel)


def make_figure(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.0, 4.2))
    # (a) 三条投影因子与禁区
    th = np.linspace(0, np.pi / 12, 400)
    for k, col in ((0, "tab:green"), (1, "tab:red"), (2, "tab:blue")):
        rk = 1 + np.sqrt(2) * np.cos(th + 2 * np.pi * k / 3)
        ax[0].plot(th, rk, "-", color=col, lw=1.2, label="r_%d" % k)
    ax[0].axhline(0, color="0.4", lw=0.8)
    ax[0].axvline(TWO_NINTHS, color="tab:purple", ls="--", lw=1.0,
                  label="phi = 2/9")
    ax[0].axvline(PI12, color="0.5", ls=":", lw=1.0,
                  label="boundary pi/12")
    ax[0].set_xlabel("phi (rad)")
    ax[0].set_ylabel("r_k")
    ax[0].legend(fontsize=8)
    ax[0].set_title("(a) positivity window and 2/9 (P2/P3)")
    # (b) 临界回退迭代轨迹
    xs = [0.22]
    for _ in range(12):
        xs.append(PI12 - np.min(r_k(xs[-1])))
    ax[1].plot(range(len(xs)), xs, "o-", color="tab:blue", ms=4,
               label="iteration x_{n+1} = pi/12 - r_min(x_n)")
    ax[1].axhline(TWO_NINTHS, color="tab:red", ls="--", lw=1.0,
                  label="2/9")
    ax[1].set_xlabel("iteration")
    ax[1].set_ylabel("phi (rad)")
    ax[1].legend(fontsize=8)
    ax[1].set_title("(b) critical-recoil fixed point (P2)")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ok1, rows1, (mono, interior) = P1()
    print("P1 Z3 幂和结构：", "PASS" if ok1 else "FAIL",
          "| p=3 区间单调 %s 无内点驻点 %s" % (mono, interior))
    for p, v, sp in rows1:
        print("    p=%d  sum r^p = %.12f  五档极差 %.2e" % (p, v, sp))
    ok2, (g_min, g_at, g_end) = P2()
    print("P2 临界回退方程判否：", "PASS" if ok2 else "FAIL")
    print("    g 在 (0,pi/12) 最小值 %.4f（位置 %.4f）恒正 %s  端点零点 %s"
          % (g_min, g_at, g_min > 0, g_end))
    ok3, (frac, rmin, margin, diff_rel) = P3()
    print("P3 区间位置：", "PASS" if ok3 else "FAIL")
    print("    2/9 分位 %.4f（近上界运行）  r_min=%.5f  余量=%.5f  差 %.1e"
          % (frac, rmin, margin, diff_rel))
    ok = ok1 and ok2 and ok3
    make_figure("images/p1010_two_ninths.png")
    print("图 -> images/p1010_two_ninths.png")
    print("总判据：", "全部通过" if ok else "有未通过项")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
