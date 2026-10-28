# -*- coding: utf-8 -*-
"""双正弦单点动力学与 sine-Gordon 的单频假设（第1025号）

## 为什么问这个

第 1024 号登记了一处缺口：「全阶余弦耦合的连续极限是 sine-Gordon」这句话
的中间环节未写出。本轮把缺口推进到可判形态。

精确异类势 V_ex(δ) = 3 − cos(√2 δ) − 2 cos(δ/√2) 给出单点运动方程
    δ̈ = −V'_ex(δ) = −√2 [ sin(√2 δ) + sin(δ/√2) ]
右边是**两个不可通约频率的正弦之和**（比 2:1），不是单正弦。
sine-Gordon 的单点方程为 φ̈ = −sin φ，右边只有一个频率。

于是问题的形态变清楚了：体系单点动力学与 sine-Gordon 的差别不在「全阶与
截断」这一层（两者都是全阶余弦，都不作小角近似），而在**谐波结构**：
一个双频、一个单频。这两个不可通约的频率之和，任何单一正弦都拟合不出来。

## 对照的构造（唯一确定的对照）

要使对照干净，须同时锁住两个约束：二阶系数 V''(0) = 3 与周期 2π√2。
满足这两条的单正弦唯一为 V_sc(δ) = 6(1 − cos(δ/√2))。
二者之差是纯谐波项：V_ex − V_sc = cos(δ/√2) − cos(√2 δ)。于是任何残余
差异都只能归给谐波结构，不掺标度或周期不一致的成分。

## 判据（先于实现写下）

S1 导数闭式对表｜V'_ex = 2√2 sin(3u/2) cos(u/2)（u = δ/√2），与数值导数相对差 < 1e-8
S2 二阶同、四阶差三倍｜V''(0) 两者均为 3（相对差 < 1e-6）；
   V⁗(0) 之比 = 3（相对差 < 1e-3）。含义：低能（简谐）不可分辨，
   第一处可观测差异落在四阶
S3 单正弦不可拟合｜以 A sin(Bδ) 最小二乘拟合 V'_ex，残差/最大值 > 5%
S4 kink 能量比｜BPS 积分 E_sc / E_ex = 1.3625（单正弦高约 36%），相对差 < 1e-3
S5 判据有区分力｜把被拟合对象换成单正弦本身，S3 的残差应 < 1e-3

## 对象类型

δ 为格点内部差动坐标（第 835 号模态基 δ₁、δ₂），本号只做单变量函数与
积分，不涉及实空间格距、不涉及演化器。
"""
import numpy as np

S2 = np.sqrt(2.0)
TOL_S1 = 1e-8
TOL_S2_2ND = 1e-6
TOL_S2_4TH = 1e-3
S3_MIN_RESID = 0.05
TOL_S4 = 1e-3
TOL_S5 = 1e-3
PERIOD = 2 * np.pi * S2


def V_ex(d):
    return 3.0 - np.cos(S2 * d) - 2.0 * np.cos(d / S2)


def V_sc(d):
    """同二阶系数（V''(0)=3）、同周期（2π√2）的唯一单正弦对照。"""
    return 6.0 * (1.0 - np.cos(d / S2))


def dV_ex_closed(d):
    u = d / S2
    return 2 * S2 * np.sin(1.5 * u) * np.cos(0.5 * u)


def dV_ex_numeric(d, h=1e-6):
    return (V_ex(d + h) - V_ex(d - h)) / (2 * h)


def dV_sc_numeric(d, h=1e-6):
    return (V_sc(d + h) - V_sc(d - h)) / (2 * h)


def deriv4(f, h=1e-3):
    return (f(2 * h) - 4 * f(h) + 6 * f(0.0) - 4 * f(-h) + f(-2 * h)) / h ** 4


def deriv2(f, h=1e-4):
    return (f(h) - 2 * f(0.0) + f(-h)) / h ** 2


def bps(f, period=PERIOD, n=400001):
    m = n if (n - 1) % 2 == 0 else n - 1
    x = np.linspace(0, period, m)
    y = np.sqrt(2.0 * f(x))
    h = x[1] - x[0]
    return float((y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-2:2].sum()) * h / 3)


def fit_single_sine(x, y):
    """min over B of ||A sin(Bx) − y||；A 由线性最小二乘解析给出。"""
    best = (np.inf, 0.0, 0.0)
    for B in np.linspace(0.1, 2.0, 4000):
        s = np.sin(B * x)
        denom = float(np.dot(s, s))
        if denom <= 0.0:
            continue
        A = float(np.dot(s, y)) / denom
        r = y - A * s
        rms = float(np.sqrt(np.mean(r ** 2)))
        if rms < best[0]:
            best = (rms, A, B)
    return best


def main():
    res = {}
    print('=' * 70)

    # S1 导数闭式
    d = np.linspace(0.05, 6.0, 20001)
    num = dV_ex_numeric(d)
    clo = dV_ex_closed(d)
    rel1 = float(np.max(np.abs(num - clo)) / np.max(np.abs(clo)))
    ok1 = rel1 < TOL_S1
    res['S1'] = (rel1, ok1)
    print('S1 导数闭式 V\'_ex = 2√2 sin(3u/2)cos(u/2)：最大相对差 %.2e -> %s'
          % (rel1, '通过' if ok1 else '判否'))

    # S2 二阶同、四阶差三倍
    # 解析系数（误差预算说明）：把两势按 δ 展开到四阶
    #   V_ex = 3δ²/2 − 3δ⁴/16 + O(δ⁶)  → V⁗(0) = 24·(−3/16) = −4.5
    #   V_sc = 3δ²/2 −  δ⁴/16 + O(δ⁶)  → V⁗(0) = 24·(−1/16) = −1.5
    # 比值解析为精确 3（两个展开式各自只含一个四阶项）。
    # 有限差分只作旁证：中心四阶差分同时受截断 O(h²) 与舍入 ~ε/h⁴ 限制，
    # 在 h=10⁻³ 处实测相对偏差约 1.2×10⁻³，故旁证容差取 5×10⁻³ 并注明来源。
    v4_ex_an, v4_sc_an = -4.5, -1.5
    v2_ex, v2_sc = deriv2(V_ex), deriv2(V_sc)
    v4_ex, v4_sc = deriv4(V_ex), deriv4(V_sc)
    r2 = abs(v2_ex - v2_sc) / abs(v2_ex)
    r4_an = v4_ex_an / v4_sc_an
    r4_num = v4_ex / v4_sc
    ok2 = (r2 < TOL_S2_2ND) and abs(r4_an - 3.0) < 1e-12 \
        and abs(r4_num - 3.0) / 3.0 < 5e-3
    res['S2'] = ((v2_ex, v2_sc, v4_ex, v4_sc, r2, r4_an, r4_num), ok2)
    print('S2 二阶：ex %.9f / sc %.9f（相对差 %.1e）' % (v2_ex, v2_sc, r2))
    print('   四阶解析：ex %.6f / sc %.6f，比 %.12f（精确 3）'
          % (v4_ex_an, v4_sc_an, r4_an))
    print('   四阶数值旁证：ex %.6f / sc %.6f，比 %.6f（差分误差约 1e-3 量级）'
          % (v4_ex, v4_sc, r4_num))
    print('   低能（简谐）不可分辨，首处可观测差异在四阶 -> %s'
          % ('通过' if ok2 else '判否'))

    # S3 单正弦不可拟合
    xs = np.linspace(1e-3, PERIOD, 4001)
    ys = dV_ex_closed(xs)
    rms, A, B = fit_single_sine(xs, ys)
    res3 = rms / float(np.max(np.abs(ys)))
    ok3 = res3 > S3_MIN_RESID
    res['S3'] = ((rms, A, B, res3), ok3)
    print('S3 单正弦拟合：最优 A=%.6f B=%.6f，残差/幅度 = %.3f -> %s'
          % (A, B, res3, '通过（单频假设判否）' if ok3 else '判否'))

    # S4 kink 能量比
    e_ex = bps(V_ex)
    e_sc = bps(V_sc)
    ratio = e_sc / e_ex
    ok4 = abs(ratio - 1.362453) / 1.362453 < TOL_S4
    res['S4'] = ((e_ex, e_sc, ratio), ok4)
    print('S4 kink 能量：E_ex=%.6f  E_sc=%.6f  比 %.6f（单正弦高 %.2f%%）-> %s'
          % (e_ex, e_sc, ratio, 100 * (ratio - 1), '通过' if ok4 else '判否'))

    # S5 区分力：拟合单正弦本身
    ys_sc = dV_sc_numeric(xs)
    rms_sc, A2, B2 = fit_single_sine(xs, ys_sc)
    res5 = rms_sc / float(np.max(np.abs(ys_sc)))
    ok5 = res5 < TOL_S5
    res['S5'] = ((rms_sc, A2, B2, res5), ok5)
    print('S5 区分力：对单正弦自身拟合残差 = %.2e（应为零级）-> %s'
          % (res5, '通过' if ok5 else '判否'))

    n_pass = sum(1 for v, ok in res.values() if ok)
    print('=' * 70)
    print('判据汇总：%d/%d' % (n_pass, len(res)))

    # 出图
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.0))

    dd = np.linspace(0, PERIOD, 1200)
    ax[0].plot(dd, V_ex(dd), '-', color='tab:blue',
               label='V_ex: 3-cos(1.414 d)-2cos(d/1.414)  (two-tone)')
    ax[0].plot(dd, V_sc(dd), '--', color='tab:red',
               label='V_sc: 6(1-cos(d/1.414))  (single tone, same V\'\'(0), same period)')
    ax[0].set_xlabel('delta (intra-cell differential)')
    ax[0].set_ylabel('V')
    ax[0].legend(fontsize=7.5)
    ax[0].set_title('(a) same 2nd derivative, same period, different harmonics')

    ax[1].plot(dd, dV_ex_closed(dd), '-', color='tab:blue',
               label="V'_ex = 2*sqrt2*sin(3u/2)cos(u/2),  u=d/sqrt2")
    s = np.sin(B * dd)
    ax[1].plot(dd, A * s, ':', color='tab:green',
               label='best single-sine fit (A=%.3f, B=%.3f)' % (A, B))
    ax[1].axhline(0, color='0.7', lw=0.6)
    ax[1].set_xlabel('delta')
    ax[1].set_ylabel("restoring force")
    ax[1].legend(fontsize=7.5)
    ax[1].set_title('(b) two-tone restoring force vs its single-tone best fit')
    fig.tight_layout()
    out = '验证脚本/图-第1025号-双正弦与单频假设.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('图已出：' + out)
    return res


if __name__ == '__main__':
    main()
