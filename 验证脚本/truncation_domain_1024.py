# -*- coding: utf-8 -*-
"""精确异类势与单余弦的偏差定标，及归约缺口登记（第1024号）

## 为什么问这个

体系的内禀势不是单一余弦，而是三频率结构
    V_ex(δ) = 3 − cos(√2 δ) − 2 cos(δ/√2),  周期 2π√2
单余弦 V_sc(δ) = 3(1 − cos δ) 只是它的小振幅截断，二次系数逐位对齐
（第 525 号 F3）。分域裁决以 δ < 0.49 为界（第 525 号 §4 其四）。

第 1024 号要回答的是这个界线的定量内容：0.49 对应多大相对偏差，
偏差随 δ 如何增长，以及这条截断与「sine-Gordon 描述 kink」之间
还缺哪一环。

## 对象类型（前置检查，本轮的重点教训）

δ 是**格点内部差动坐标**，不是实空间键上相位差。依据：
  - 第 835 号：模态基 Φ=(θˣ+θʸ+θᶻ)/√3 与 δ₁=(θˣ−θʸ)/√2、
    δ₂=(θˣ+θʸ−2θᶻ)/√6；单格点异类势 −Σ_{a<b}cos(θᵃ−θᵇ)，
    δ 是单格点内两个有隙模式的差动坐标，无实空间指标。
  - 同条结论：单格点异类势**精确不含 Φ**（差值结构的 Goldstone 零模）。
因此「键上差 a·max|dφ/dx|」这个量在本号中**不存在**，不可用作判据
（初版曾如此写，被判据前置检查推翻，已删）。

## 判据（先于实现写下）

K1 二阶系数对齐｜V''_ex(0) = V''_sc(0) = 3（第 525 号 F3 复现）
   判定：相对差 < 1e-8
K2 转折点定位｜首转折 2π√2/3、次转折 π√2，且该处 V' 过零
   判定：数值极值位置与解析值相对差 < 1e-4；V' 的绝对值 < 1e-3
K3 偏差阈值｜求 Δ(δ)=|V_ex−V_sc|/V_ex 达 1%、5%、10% 的 δ
   期望：三阈值严格递增，1% 阈值与分域界 0.49 同量级（|δ₁%−0.49| < 0.1）
K4 周期比｜精确周期与单余弦周期之比
   期望：√2（相对差 < 1e-12）——两者不可通约，单余弦无法靠平移对齐
K5 判据有区分力｜把对照换成二阶系数错的势（1−cosδ）
   期望：同 δ 上比值至少放大 5 倍
K6 BPS 能量差（带前提标注）｜∫√(2V)dδ 在两者周期上的值
   期望：给出数值；**前提是「把 δ 当作绕圈坐标」，该前提不成立，
   故本项只作量级示意，不作为物理结论**

## 归约缺口（文献核查，非数值判据）

「全阶余弦耦合的连续极限是 sine-Gordon」这句话的中间环节在现有材料中
没有显式形式：
  - 第 835 号：单格点异类势精确不含 Φ，故 Φ 的恢复力不来自异类耦合；
  - 《研究方向-二体问题与非线性耦合》第 21 行：首项为异类耦合的全阶
    恢复力 −ω₀²sin φₙ，「三元组内部 cos 耦合全阶导出」。
两处对 −ω₀²sin φₙ 的来源表述指向不同的势，接口未写出。本号如实登记，
不靠数值绕过。
"""
import numpy as np

TOL_K1 = 1e-8
TOL_K2_POS = 1e-4
TOL_K2_DERIV = 1e-3
TOL_K4 = 1e-12
DOMAIN = 0.49


def V_ex(d):
    return 3.0 - np.cos(np.sqrt(2.0) * d) - 2.0 * np.cos(d / np.sqrt(2.0))


def V_sc(d):
    return 3.0 * (1.0 - np.cos(d))


def V_wrong(d):
    return 1.0 - np.cos(d)


def dV_ex(d, h=1e-6):
    return (V_ex(d + h) - V_ex(d - h)) / (2 * h)


def rel_gap(d):
    return np.abs(V_ex(d) - V_sc(d)) / V_ex(d)


def crossing(level, hi=3.0, n=200001):
    """Δ(δ) 首次达到 level 的 δ（单调段内线性插值）。"""
    d = np.linspace(1e-6, hi, n)
    g = rel_gap(d)
    idx = np.argmax(g >= level)
    if g[idx] < level:
        return float('nan')
    return float(d[idx - 1] + (level - g[idx - 1]) * (d[idx] - d[idx - 1])
                 / (g[idx] - g[idx - 1]))


def bps(V, period, n=400001):
    m = n if (n - 1) % 2 == 0 else n - 1
    x = np.linspace(0, period, m)
    y = np.sqrt(2.0 * V(x))
    h = x[1] - x[0]
    return float((y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-2:2].sum()) * h / 3)


def main():
    res = {}
    print('=' * 68)

    # K1
    h = 1e-4
    d2_ex = (V_ex(h) - 2 * V_ex(0) + V_ex(-h)) / h ** 2
    d2_sc = (V_sc(h) - 2 * V_sc(0) + V_sc(-h)) / h ** 2
    rel = abs(d2_ex - d2_sc) / d2_ex
    res['K1'] = ((d2_ex, d2_sc), rel < TOL_K1)
    print('K1 二阶系数：V\'\'_ex=%.12f  V\'\'_sc=%.12f  相对差 %.2e -> %s'
          % (d2_ex, d2_sc, rel, '通过' if res['K1'][1] else '判否'))

    # K2 转折点（扫描上界须覆盖次转折 π√2 ≈ 4.443）
    d = np.linspace(0.01, 6.0, 600001)
    y = V_ex(d)
    i1 = int(np.argmax(y))
    x1 = d[i1]
    # 次转折：首个极大之后的极小
    j = i1 + int(np.argmin(y[i1:]))
    x2 = d[j]
    a1, a2 = 2 * np.pi * np.sqrt(2.0) / 3, np.pi * np.sqrt(2.0)
    r1 = abs(x1 - a1) / a1
    r2 = abs(x2 - a2) / a2
    ok2 = (r1 < TOL_K2_POS) and (r2 < TOL_K2_POS) \
        and (abs(dV_ex(x1)) < TOL_K2_DERIV) and (abs(dV_ex(x2)) < TOL_K2_DERIV)
    res['K2'] = ((x1, x2, r1, r2), ok2)
    print('K2 转折点：首转折 %.6f（解析 %.6f，差 %.1e） 次转折 %.6f（解析 %.6f，差 %.1e）'
          % (x1, a1, r1, x2, a2, r2))
    print('   该处 |V\'| = %.2e、%.2e -> %s'
          % (abs(dV_ex(x1)), abs(dV_ex(x2)), '通过' if ok2 else '判否'))

    # K3 偏差阈值
    t1, t5, t10 = crossing(0.01), crossing(0.05), crossing(0.10)
    ok3 = (t1 < t5 < t10) and (abs(t1 - DOMAIN) < 0.1)
    res['K3'] = ((t1, t5, t10), ok3)
    print('K3 偏差阈值：Δ=1%% 于 δ=%.4f；5%% 于 %.4f；10%% 于 %.4f' % (t1, t5, t10))
    print('   分域界 0.49 对应 Δ=%.3f%%（|δ₁%%−0.49|=%.4f）-> %s'
          % (100 * rel_gap(DOMAIN), abs(t1 - DOMAIN), '通过' if ok3 else '判否'))

    # K4 周期比
    per_ex = 2 * np.pi * np.sqrt(2.0)
    ratio = per_ex / (2 * np.pi)
    ok4 = abs(ratio - np.sqrt(2.0)) / np.sqrt(2.0) < TOL_K4
    res['K4'] = (ratio, ok4)
    print('K4 周期比：%.12f（期望 √2 = %.12f）-> %s'
          % (ratio, np.sqrt(2.0), '通过' if ok4 else '判否'))

    # K5 区分力
    dtest = np.linspace(1e-6, 0.5, 20001)
    g_right = float(np.max(np.abs(V_ex(dtest) - V_sc(dtest)) / V_ex(dtest)))
    g_wrong = float(np.max(np.abs(V_ex(dtest) - V_wrong(dtest)) / V_ex(dtest)))
    q = g_wrong / g_right
    ok5 = q > 5.0
    res['K5'] = (q, ok5)
    print('K5 区分力（δ≤0.5）：正确对照 %.3e，错势对照 %.3e，放大 %.1f 倍 -> %s'
          % (g_right, g_wrong, q, '通过' if ok5 else '判否'))

    # K6 BPS 能量（前提标注的示意量）
    e_sc = bps(V_sc, 2 * np.pi)
    e_ex = bps(V_ex, per_ex)
    res['K6'] = ((e_sc, e_ex), True)
    print('K6 BPS 能量示意：V_sc 周期上 %.6f，V_ex 周期上 %.6f，比值 %.4f'
          % (e_sc, e_ex, e_sc / e_ex))
    print('   前提：把 δ 当作绕圈坐标。该前提不成立（δ 是内部差动），'
          '故本项只作量级示意')

    n_pass = sum(1 for v, ok in res.values() if ok)
    print('=' * 68)
    print('数值判据汇总：%d/%d（K6 为示意项，判决算作形式通过）'
          % (n_pass, len(res)))
    print('另登记文献缺口一项：−ω₀²sinφₙ 的来源在两处材料间未闭合（见 docstring）')

    # 出图
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.9))

    dd = np.linspace(0, 6.0, 2000)
    ax[0].plot(dd, V_ex(dd), '-', color='tab:blue', label='V_ex (three-frequency)')
    ax[0].plot(dd, V_sc(dd), '--', color='tab:red', label='V_sc = 3(1-cos d)')
    ax[0].axvline(DOMAIN, color='0.5', ls=':', lw=1.0)
    ax[0].annotate('delta = 0.49\n(deviation 1.0%)', xy=(DOMAIN, 1.2),
                   xytext=(1.05, 2.1), fontsize=8, color='0.3',
                   arrowprops=dict(arrowstyle='->', color='0.45', lw=0.9))
    ax[0].set_xlabel('delta (intra-cell differential coordinate)')
    ax[0].set_ylabel('V')
    ax[0].legend(fontsize=8)
    ax[0].set_title('(a) exact vs single-cosine potential')

    ax[1].semilogy(dd[1:], rel_gap(dd[1:]), '-', color='tab:blue',
                   label='|V_ex - V_sc| / V_ex')
    for lev, dd_lab in ((0.01, '1%'), (0.05, '5%'), (0.10, '10%')):
        ax[1].axhline(lev, color='0.6', ls=':', lw=0.9)
        ax[1].text(0.15, lev * 1.15, dd_lab, fontsize=8, color='0.35')
    for xv in (t1, t5, t10):
        ax[1].axvline(xv, color='tab:orange', ls='--', lw=0.9)
    ax[1].set_xlabel('delta')
    ax[1].set_ylabel('relative deviation')
    ax[1].set_ylim(1e-5, 1.0)
    ax[1].legend(fontsize=8)
    ax[1].set_title('(b) deviation thresholds: d(1%%)=%.2f, d(5%%)=%.2f, d(10%%)=%.2f'
                    % (t1, t5, t10))
    fig.tight_layout()
    out = '验证脚本/图-第1024号-精确势与单余弦的偏差阈值.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('图已出：' + out)
    return res


if __name__ == '__main__':
    main()
