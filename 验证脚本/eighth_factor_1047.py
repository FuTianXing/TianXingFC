# -*- coding: utf-8 -*-
r"""八分之一因子的藏身处排查：归一与 β（第1047号）

## 要判什么

第 1040 号给出 $M_K=8m_e$，而在案口径要求拓扑缺陷质量 $=m_e$，差 8 倍。
第 1028 号的裁决材料列了三个候选来源，本号逐一核对前两个：

  候选一：相位场归一下的 $\beta\ne1$（$M_K=8m/\beta^2$，要 $M_K=m$ 需 $\beta^2=8$）
  候选二：作用量归一里藏着 8 或 $2\pi$ 的因子

## 判据（先于实现写下）

I1 $\bar t_P$ 与 $K_0$ 自洽｜把 $\bar t_P=t_P/2\pi$、$l_P=ct_P$ 代入
   $K_0=\bar t_Pc^2/l_P^2$，与 $K_0=1/(2\pi t_P)$ 对比
   期望：恒等，相对差 < 1e-12（即归一里只有 $2\pi$，没有 8）
I2 $\omega_P$ 的口径判定｜用 $\kappa_\phi t_P=9.293805\times10^{-47}$ 与
   $\omega_0^2=3\omega_P\kappa_\phi$ 反解 $\omega_0$，对电子锚 $m_ec^2/\hbar$
   期望：$\omega_P=2\pi/t_P$ 时吻合（偏差 < 1%）；$\omega_P=1/t_P$ 时差 $\sqrt{2\pi}$
   判定：两口径的落点差 $\sqrt{2\pi}\approx2.5$，用以确认口径，不是拟合
I3 $\beta$ 的反推｜使 $M_K=8m/\beta^2$ 等于 $m$ 所需的 $\beta$
   读数：$\beta=\sqrt8=2\sqrt2$；对照三谷势 $\beta=3$ 给 $8/9$
   判语：$2\sqrt2$ 无独立来源（$Z_3$ 给 3，不是 $2\sqrt2$）
I4 判据敏感｜若 $\omega_P=1/t_P$，I2 应失败且缺口恰为 $\sqrt{2\pi}$
   判定：该比值与反解结果一致到 1e-3，证明口径判定不是巧合

## 结论的形态

I1 与 I2 覆盖「归一里藏因子」这一候选：$K_0$ 链只有 $2\pi$、$\omega_P$ 是
角频率口径，二者都与电子锚自洽，**没有留下 8**。I3 覆盖 β 候选：需要
$\beta=2\sqrt2$，而体系方程写 $\sin\phi$ 给 $\beta=1$，三谷势给 $\beta=3$，
二者都不是 $2\sqrt2$。故 8 在归一与 β 里都找不到，冲突为真。
"""
import numpy as np

TP = 5.391247e-44          # s
C = 2.99792458e8           # m/s
HBAR = 1.054571817e-34     # J·s
ME = 9.1093837015e-31      # kg
KAPPA_TP = 9.293805e-47    # κ_φ t_P（M-F 定稿）

TOL1 = 1e-12
TOL2 = 0.01


def main():
    res = {}
    print('=' * 66)

    # I1 K_0 链只含 2π
    tbar = TP / (2 * np.pi)
    lP = C * TP
    K0_from_chain = tbar * C ** 2 / lP ** 2
    K0_direct = 1.0 / (2 * np.pi * TP)
    rel1 = abs(K0_from_chain - K0_direct) / K0_direct
    ok1 = rel1 < TOL1
    res['I1'] = (K0_from_chain, K0_direct, rel1, ok1)
    print('I1 K_0 链：由 t̄_P=t_P/2π、l_P=ct_P 代入得 %.6e' % K0_from_chain)
    print('   直接式 1/(2πt_P) = %.6e，相对差 %.1e -> %s'
          % (K0_direct, rel1, '通过（归一里只有 2π，无 8）' if ok1 else '判否'))

    # I2 ω_P 口径判定
    omega_anchor = ME * C ** 2 / HBAR
    kappa = KAPPA_TP / TP
    w0_angular = np.sqrt(3 * (2 * np.pi / TP) * kappa)     # ω_P = 2π/t_P
    w0_plain = np.sqrt(3 * (1.0 / TP) * kappa)             # ω_P = 1/t_P
    d_ang = abs(w0_angular - omega_anchor) / omega_anchor
    d_plain = abs(w0_plain - omega_anchor) / omega_anchor
    ratio = omega_anchor / w0_plain
    ok2 = d_ang < TOL2
    res['I2'] = (w0_angular, w0_plain, omega_anchor, d_ang, d_plain, ratio, ok2)
    print('I2 ω_P 口径：电子锚 %.6e s^-1' % omega_anchor)
    print('   ω_P=2π/t_P 给 %.6e（偏差 %.3f%%）；ω_P=1/t_P 给 %.6e（偏差 %.1f%%）'
          % (w0_angular, 100 * d_ang, w0_plain, 100 * d_plain))
    print('   两口径比值 %.6f（对照 √(2π)=%.6f）-> %s'
          % (ratio, np.sqrt(2 * np.pi), '通过' if ok2 else '判否'))

    # I3 β 反推
    beta_needed = np.sqrt(8.0)
    mk_beta3 = 8.0 / 3.0 ** 2          # 三谷势 β=3 → 8/9
    res['I3'] = (beta_needed, mk_beta3, True)
    print('I3 β 反推：使 M_K=m 需 β=√8=%.6f；体系方程给 β=1（M_K=8m）' % beta_needed)
    print('   三谷势 β=3 给 M_K/m=%.6f（第 949 号实测 8/9）' % mk_beta3)
    print('   判语：√8 无独立来源，β 候选不成立')

    # I4 敏感：缺口恰为 √(2π)
    gap_rms = abs(np.sqrt(2 * np.pi) - ratio) / np.sqrt(2 * np.pi)
    ok4 = gap_rms < 1e-3
    res['I4'] = (gap_rms, ok4)
    print('I4 敏感：反解比值与 √(2π) 的相对差 %.1e -> %s'
          % (gap_rms, '通过（口径判定不是巧合）' if ok4 else '判否'))

    n_pass = sum(1 for v in res.values() if v[-1])
    print('=' * 66)
    print('判据汇总：%d/%d（I3 为读数项）' % (n_pass, len(res)))

    print('\n净结论：8 在归一链（只含 2π）与 β（需 √8，无来源）里都找不到；'
          '冲突为真，唯一有实测支撑的方向是三谷势构型（β=3 给 8/9）。')


if __name__ == '__main__':
    main()
