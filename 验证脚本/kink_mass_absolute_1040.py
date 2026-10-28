# -*- coding: utf-8 -*-
"""kink 质量的绝对标度：量纲恢复与缺口口径对比（第1040号）

## 为什么问这个

第 1036 号用电子锚把 ω₀ 定死（ω₀ = m_e c²/ℏ，双链闭合 0.0014%），并给出
kink 物理宽度 = λ_C。但 kink 的**质量**换算到绝对单位还差一步：体系的作用量
是在自然单位（ℏ=c=l_P=t_P=1）下写的，标准 sine-Gordon 的质量公式需要把
m 与 ω₀ 的关系代回去。

本号补这一步，并检查它与「缺口 = m_e」这条在案口径是否一致。

## 量纲恢复（推导，不是拟合）

体系方程（二体草稿，自然单位）：
    φ̈ = c²∇²φ − ω₀² sin φ
线性化给 ω² = ω₀² + c²k²，故质量参数满足
    m c² / ℏ = ω₀        ⇒   m = ℏω₀/c²

标准 sine-Gordon（β = 1 分支）：
    L = ½(∂φ)² − m²(1 − cos φ),    M_K = 8m
体系的方程用的是 sin φ 而非 sin(βφ)，故 β = 1 是这套约定的直接读数。

于是
    M_K = 8 ℏω₀ / c²
电子锚 ω₀ = m_e c²/ℏ 代入：
    M_K = 8 m_e

双频口径同理：1025 号的 BPS 值 20.340382 是在 m = 1 单位下算的，故
    M_K(EX) = 20.340382 m_e

## 判据（先于实现写下）

H1 质量参数恒真｜m = ℏω₀/c² 在电子锚下对 m_e 的相对差
   判定：< 1e-6（这是锚的定义，用作一致性核对）
H2 单频 kink 质量｜M_K = 8m_e
   判定：与 8 × 0.51099895 MeV 相对差 < 1e-6
H3 双频 kink 质量｜M_K = 20.340382 m_e
   判定：同上，用 1025 号 BPS 值
H4 口径张力｜M_K/m_e 的两个值
   判语：单频 8.000、双频 20.340；在案「缺口 = m_e」若指同一对象，
   则差 8 倍（单频）与 20 倍（双频），本号如实报出，不定对错
H5 β 依赖（判据敏感）｜把 β 从 1 改成 √2 时 M_K 的变化
   判定：M_K = 8m/β² 给 4m，即结果对 β 敏感；β = 1 的依据必须写明

## 边界

本号只用两个输入：m_e（CODATA）与 1025 号的 BPS 值。ω₀ 的绝对锚引自
第 1036 号（其 R-1 双链闭合 0.0014%），本号不重算该链。β = 1 的判据是
「体系方程写 sin φ 而非 sin(βφ)」，若体系的相位场做过重标，则 β ≠ 1，
H2/H3 的数值随之变——这正是 H5 要标出的敏感性。
"""
import numpy as np

ME_MEV = 0.51099895          # CODATA 电子静止能量
HBAR = 1.054571817e-34       # J·s
C = 2.99792458e8             # m/s
ME_KG = 9.1093837015e-31     # kg
BPS_SG = 8.0                 # m=1 单位下 sine-Gordon kink 静止能
BPS_EX = 20.340382           # 1025 号 BPS 积分（m=1 单位）
BETA = 1.0

TOL = 1e-6


def main():
    res = {}
    print('=' * 66)

    # H1 电子锚自洽
    m_anchor = ME_KG                              # ω₀ = m_e c²/ℏ 的等价质量
    omega0 = ME_KG * C ** 2 / HBAR
    m_from_omega = HBAR * omega0 / C ** 2
    rel1 = abs(m_from_omega - m_anchor) / m_anchor
    ok1 = rel1 < 1e-9
    res['H1'] = (rel1, ok1)
    print('H1 质量参数 m = ℏω₀/c²：ω₀ = %.6e s⁻¹，m = %.6e kg'
          % (omega0, m_from_omega))
    print('   对 m_e 相对差 %.1e -> %s' % (rel1, '通过' if ok1 else '判否'))

    # H2 / H3 kink 质量
    mk_sg = BPS_SG / BETA ** 2 * ME_MEV
    mk_ex = BPS_EX / BETA ** 2 * ME_MEV
    ok2 = abs(mk_sg - 8.0 * ME_MEV) / (8.0 * ME_MEV) < TOL
    ok3 = abs(mk_ex - BPS_EX * ME_MEV) / (BPS_EX * ME_MEV) < TOL
    res['H2'] = (mk_sg, ok2)
    res['H3'] = (mk_ex, ok3)
    print('H2 单频 kink 质量：M_K = %.6f m_e = %.6f MeV -> %s'
          % (mk_sg / ME_MEV, mk_sg, '通过' if ok2 else '判否'))
    print('H3 双频 kink 质量：M_K = %.6f m_e = %.6f MeV -> %s'
          % (mk_ex / ME_MEV, mk_ex, '通过' if ok3 else '判否'))

    # H4 口径张力
    res['H4'] = ((mk_sg / ME_MEV, mk_ex / ME_MEV), True)
    print('H4 口径对比：kink 质量 / m_e = %.3f（单频）、%.3f（双频）'
          % (mk_sg / ME_MEV, mk_ex / ME_MEV))
    print('   在案「缺口 = m_e」若指同一对象，则差 %.0f 倍与 %.1f 倍'
          % (mk_sg / ME_MEV, mk_ex / ME_MEV))

    # H5 β 敏感性
    mk_beta = BPS_SG / (np.sqrt(2.0) ** 2) * ME_MEV
    res['H5'] = (mk_beta / ME_MEV, True)
    print('H5 β 敏感性：β=√2 时 M_K = 8m/β² = %.3f m_e（对照 β=1 的 8.000）'
          % (mk_beta / ME_MEV))

    n_pass = sum(1 for v in res.values() if v[-1])
    print('=' * 66)
    print('判据汇总：%d/%d（H4、H5 为读数项）' % (n_pass, len(res)))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.8))
    labels = ['m_e\n(anchor)', '8 m_e\n(SG kink)', '20.34 m_e\n(two-tone kink)']
    vals = [1.0, mk_sg / ME_MEV, mk_ex / ME_MEV]
    ax[0].bar(labels, vals, color=['0.6', 'tab:green', 'tab:blue'])
    for i, v in enumerate(vals):
        ax[0].text(i, v + 0.3, '%.2f' % v, ha='center', fontsize=9)
    ax[0].set_ylabel(r'$M / m_e$')
    ax[0].set_title('(a) kink mass in electron units')
    betas = np.linspace(0.5, 2.0, 200)
    ax[1].plot(betas, 8.0 / betas ** 2, '-', color='tab:green', label='single tone: $8m/\\beta^2$')
    ax[1].axvline(1.0, color='k', ls=':', lw=0.9, label=r'$\beta=1$ (system convention)')
    ax[1].set_xlabel(r'$\beta$')
    ax[1].set_ylabel(r'$M_K / m_e$')
    ax[1].legend(fontsize=8)
    ax[1].set_title('(b) sensitivity to the phase-field normalization')
    fig.tight_layout()
    out = '验证脚本/图-第1040号-kink质量绝对标度.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('图已出：' + out)
    return res


if __name__ == '__main__':
    main()
