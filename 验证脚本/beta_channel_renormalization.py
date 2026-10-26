# -*- coding: utf-8 -*-
"""β 通道重整化与链系数判定（第901号）

背景：第 898 号量出 kink 裸零点能差对 ln(1/a) 的斜率是 -1/pi；第 900 号量出真空涨落
<phi^2> 的斜率是 1/(2pi)，按其标准链 delta m^2 = (m^2 beta^2 / 4) <phi^2> 折算，质量
反项只抵消一半，减除后剩 -1/(2pi)，故裁决先补 beta 通道。

本号补 beta 通道并把链系数账算清。理论期望（三重来源）：
  一、四阶收缩配对数：V4 = -(m^2 beta^2/24) phi^4 的一次收缩给 6<phi^2>phi^2，
      即 delta m^2 = -(m^2 beta^2/2)<phi^2>，系数是 1/2 不是 1/4（900 号链漏一半）。
  二、DHN 有限性：单圈 kink 修正 -m/pi 紫外有限，全部对数发散须由质量反项吸收，
      故 delta M_mass 的紫外斜率必为 +1/pi；结合 <phi^2> 斜率 1/(2pi) 反推系数 1/2。
  三、Coleman：1+1 维 sine-Gordon 单圈 beta 不跑动（四阶顶点鱼图紫外有限），
      beta 通道不承载缺环。

判据：
  T1 beta 通道空：鱼图积分 (1/L) sum_p 1/w_p^4 对 ln(1/a) 的斜率为零；
     对照档 tadpole 线积分 (1/2L) sum_k 1/w_k 斜率 = 1/(2pi)（900 号实测，区分力对照）
  T2 固定质量下紫外斜率与质量无关：m^2 取 {0.5, 1.0, 2.0} 三档固定值，
     <phi^2> 的对数斜率同为 1/(2pi)（ln m 只进常数不进斜率）
     T2b 对照读数：跑动自洽质量 m_eff^2 = 1 - (beta^2/2)<phi^2>_meff 下斜率
     偏离且随 beta 单调增大——证明减除口径必须固定质量（与 898 号 kink 谱同口径）
  T3 正确链减除后复现 DHN：Delta M_phys(a) = Delta M_bare(a) + 2<phi^2>(a)
     三档偏差 < 0.5%、两细档 < 0.05% 且单调下降（格点误差约 a^1.7，容差按此预算）
  T4 恒真对照（区分力证明）：按 900 号旧链（系数 1/4，delta M = <phi^2>），
     剩余斜率应为 -1/(2pi)、有限部分应为 C + b0（不等于 -1/pi）——判否演示
  T5 红外稳定：L 三档的 Delta M_phys 展宽 < 0.5%

运行：python 验证脚本/beta_channel_renormalization.py
"""
import numpy as np

L = 64.0
AA = (0.1, 0.05, 0.025)
DHN = -1.0 / np.pi
TWO_PI_INV = 1.0 / (2.0 * np.pi)


def grid(L, a):
    N = int(round(L / a))
    x = (np.arange(N) - (N - 1) / 2.0) * a
    return x, N


def free_spectrum(N, a, m2=1.0):
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=a)
    return np.sqrt(m2 + (2.0 * np.sin(k * a / 2.0) / a) ** 2)


def hessian_eigs(phi, a):
    """周期三对角 Hessian 的全部本征值（取正根）。符号约定沿第 898 号订正后的形式。"""
    N = len(phi)
    d = 2.0 / a ** 2 + np.cos(phi)
    off = -np.ones(N - 1) / a ** 2
    H = np.diag(d) + np.diag(off, 1) + np.diag(off, -1)
    H[0, -1] += -1.0 / a ** 2
    H[-1, 0] += -1.0 / a ** 2
    w = np.linalg.eigvalsh(H)
    return np.sqrt(np.maximum(w, 0.0))


def kink_field(L, a):
    x, _ = grid(L, a)
    return 4.0 * np.arctan(np.exp(x))


def delta_bare(L, a):
    """第 898 号的裸零点能差（同格点同态数相减）。"""
    _, N = grid(L, a)
    ks = hessian_eigs(kink_field(L, a), a)
    fr = free_spectrum(N, a)
    return 0.5 * (ks.sum() - fr.sum())


def phisq(L, a, m2=1.0):
    """真空涨落 <phi^2> = (1/2L) sum_k 1/w_k，第 900 号的量，可带自洽质量。"""
    _, N = grid(L, a)
    om = free_spectrum(N, a, m2=m2)
    return (1.0 / om).sum() / (2.0 * L)


def solve_meff(beta, L, a, iters=200):
    """自洽质量 m_eff^2 = 1 - (beta^2/2) <phi^2>_meff，不动点迭代。无正解返回 None。"""
    m2 = 1.0
    for _ in range(iters):
        m2_new = 1.0 - beta ** 2 / 2.0 * phisq(L, a, m2=m2)
        if m2_new <= 0.0:
            return None
        if abs(m2_new - m2) < 1e-13:
            return m2_new
        m2 = m2_new
    return m2


def fish_integral(L, a):
    """四阶顶点鱼图的格点积分 (1/L) sum_p 1/w_p^4（比例常数不重要，只看对数斜率）。"""
    _, N = grid(L, a)
    om = free_spectrum(N, a)
    return (1.0 / om ** 4).sum() / L


def line_integral(L, a):
    """tadpole 线积分 (1/2L) sum_k 1/w_k，即 <phi^2>（区分力对照档）。"""
    return phisq(L, a)


def log_slope(vals, aa):
    out = []
    for i in range(len(aa) - 1):
        out.append((vals[i + 1] - vals[i]) / np.log(aa[i] / aa[i + 1]))
    return out


def smoke():
    """冒烟检查：真空档恒零、kink 恰一个零模（898 号构型自检）。"""
    _, N = grid(L, 0.05)
    ks = hessian_eigs(np.zeros(N), 0.05)
    fr = free_spectrum(N, 0.05)
    d0 = 0.5 * (ks.sum() - fr.sum())
    assert abs(d0) < 1e-8, "真空档两谱应相同，实测 %r" % d0
    kk = hessian_eigs(kink_field(L, 0.05), 0.05)
    nz = int((kk < 1e-6).sum())
    assert nz == 1, "kink 谱应恰一个零模，实测 %d 个" % nz


def main():
    smoke()
    print("冒烟检查：真空档恒零、kink 单零模 PASS")
    ok_all = True

    # ---- T1 beta 通道空：鱼图紫外有限 ----
    fish = [fish_integral(L, a) for a in AA]
    s_fish = log_slope(fish, AA)
    line = [line_integral(L, a) for a in AA]
    s_line = log_slope(line, AA)
    ok1 = all(abs(s) < 0.02 for s in s_fish) and all(
        abs(s - TWO_PI_INV) / TWO_PI_INV < 0.01 for s in s_line)
    ok_all &= ok1
    print("T1 beta 通道空（鱼图斜率→0）：", "PASS" if ok1 else "FAIL",
          "| 鱼图三档 %s，斜率 %s；对照 tadpole 斜率 %s（目标 %.6f）"
          % (", ".join("%.4f" % v for v in fish),
             ", ".join("%+.5f" % s for s in s_fish),
             ", ".join("%.6f" % s for s in s_line), TWO_PI_INV))

    # ---- T2 固定质量下紫外斜率与质量无关 ----
    m2s = (0.5, 1.0, 2.0)
    ok2 = True
    rows = []
    for m2 in m2s:
        pv = [phisq(L, a, m2=m2) for a in AA]
        sl = log_slope(pv, AA)
        dev = max(abs(s - TWO_PI_INV) / TWO_PI_INV for s in sl)
        rows.append("m^2=%.1f 斜率=%s 偏差%.4f%%"
                    % (m2, ", ".join("%.6f" % s for s in sl), dev * 100))
        ok2 &= dev < 0.01
    ok_all &= ok2
    print("T2 固定质量紫外斜率仍 1/(2pi)：", "PASS" if ok2 else "FAIL", "| " + "; ".join(rows))

    # ---- T2b 对照读数：跑动自洽质量（不判账，只记可分辨性） ----
    betas = (0.5, 0.75, 1.0)
    rows = []
    for b in betas:
        m2r = [solve_meff(b, L, a) for a in AA]
        if any(m is None for m in m2r):
            rows.append("beta=%.2f 无正解" % b)
            continue
        pv = [phisq(L, a, m2=m) for a, m in zip(AA, m2r)]
        sl = log_slope(pv, AA)
        dev = max(abs(s - TWO_PI_INV) / TWO_PI_INV for s in sl)
        m2sl = log_slope(m2r, AA)
        rows.append("beta=%.2f m_eff^2=%s（漂移斜率 %s）账斜率偏差 %.2f%%"
                    % (b, ", ".join("%.4f" % m for m in m2r),
                       ", ".join("%+.5f" % s for s in m2sl), dev * 100))
    print("T2b 跑动质量对照（偏差应随 beta 增大）：", " | ".join(rows))

    # ---- T3 正确链减除后复现 DHN ----
    bare = [delta_bare(L, a) for a in AA]
    pv1 = [phisq(L, a) for a in AA]
    phys = [b + 2.0 * p for b, p in zip(bare, pv1)]
    devs = [abs(v - DHN) / abs(DHN) for v in phys]
    ok3 = all(d < 0.005 for d in devs) and devs[-1] < 0.0005 and devs[-2] < 0.0005 \
        and all(phys[i + 1] > phys[i] for i in range(len(phys) - 1))
    ok_all &= ok3
    print("T3 正确链复现 DHN -1/pi：", "PASS" if ok3 else "FAIL",
          "| 裸差 %s；<phi^2> %s；物理 %s（目标 %.6f，偏差 %s）"
          % (", ".join("%.6f" % b for b in bare),
             ", ".join("%.6f" % p for p in pv1),
             ", ".join("%.6f" % v for v in phys), DHN,
             ", ".join("%.4f%%" % (d * 100) for d in devs)))

    # ---- T4 恒真对照：旧链（系数 1/4）判否演示 ----
    old = [b + p for b, p in zip(bare, pv1)]
    resid_slope = log_slope(old, AA)
    target_resid = -TWO_PI_INV
    ok4 = all(abs(s - target_resid) / abs(target_resid) < 0.02 for s in resid_slope) \
        and all(abs(v - DHN) / abs(DHN) > 0.5 for v in old)
    ok_all &= ok4
    print("T4 旧链判否演示（区分力证明）：", "PASS" if ok4 else "FAIL",
          "| 旧链物理值 %s，剩余斜率 %s（目标 %.6f）；均不等于 DHN 且剩余斜率对上 -1/(2pi)"
          % (", ".join("%.6f" % v for v in old),
             ", ".join("%+.6f" % s for s in resid_slope), target_resid))

    # ---- T5 红外稳定 ----
    LLs = (32.0, 64.0, 128.0)
    vals = []
    for LL in LLs:
        b = delta_bare(LL, 0.05)
        p = phisq(LL, 0.05)
        vals.append(b + 2.0 * p)
    spread = (max(vals) - min(vals)) / abs(np.mean(vals))
    ok5 = spread < 0.005
    ok_all &= ok5
    print("T5 红外稳定（L 三档）：", "PASS" if ok5 else "FAIL",
          "| %s，相对展宽 %.5f%%" % (", ".join("%.6f" % v for v in vals), spread * 100))

    print("总判据：", "全部通过" if ok_all else "有未通过项")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
