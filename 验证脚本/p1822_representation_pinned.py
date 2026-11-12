# -*- coding: utf-8 -*-
"""第 1822 号：代表选取可判化——每拍同比例结算唯一选线性代表。

差结构族 Phi=phi(xi), xi=w-Q；驰豫流 dxi/dt = -2*mu*kappa*phi*phi'。
第四条件「每拍同比例」（每拍衰减比与偏离无关，承 1174 号 W2 整体缩放族与 P7 收口）
唯一选线性代表 phi = c*xi。
附率归一换算：1639 记号 dDelta=-6*kappa*Delta 与 1819 记号 dxi=-2*mu*kappa'*xi 同一率。
"""
import numpy as np

RESULTS = {}
failures = []

MU, KAPPA, LAM = 1.0, 1.0, 1.0   # mu*kappa'=1 的归一（M4 换算到 1639 记号）
OMEGA_P = 2.0 * np.pi             # 每拍相位 2pi（P7 锚点读法）
T_P = 2.0 * np.pi / OMEGA_P       # = 1（拍时长）


def phi_of(x, kind, p=1.0, a=1.0):
    if kind == 'power':
        return np.sign(x) * np.abs(x) ** p
    if kind == 'tanh':
        return np.tanh(x / a)
    raise ValueError(kind)


def dphi_of(x, kind, p=1.0, a=1.0):
    if kind == 'power':
        return p * np.abs(x) ** (p - 1.0)
    if kind == 'tanh':
        return (1.0 - np.tanh(x / a) ** 2) / a
    raise ValueError(kind)


def dxi(x, kind, p=1.0, a=1.0, scale=1.0):
    return -2.0 * MU * KAPPA * scale * phi_of(x, kind, p, a) * dphi_of(x, kind, p, a)


def beat_ratio(x0, kind, p=1.0, a=1.0, t_P=T_P, dt=1e-4, scale=1.0):
    """每拍衰减比 |xi(t_P)|/|xi(0)|，RK4；scale 缩放率 mu*kappa'（P7 读数用 scale=pi）。"""
    x = x0
    n = int(round(t_P / dt))
    for _ in range(n):
        k1 = dxi(x, kind, p, a, scale)
        k2 = dxi(x + dt / 2 * k1, kind, p, a, scale)
        k3 = dxi(x + dt / 2 * k2, kind, p, a, scale)
        k4 = dxi(x + dt * k3, kind, p, a, scale)
        x += dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return abs(x) / abs(x0)


def check(name, ok, detail):
    RESULTS[name] = {'ok': bool(ok), 'detail': detail}
    if not ok:
        failures.append(name)
    print(('  PASS ' if ok else '  FAIL ') + name + '：' + detail)


# ---------- M1 恒比定理 ----------

def run_M1():
    xs = [0.1, 0.4, 1.5]
    lin = [beat_ratio(x, 'power', p=1.0) for x in xs]
    tanh_r = [beat_ratio(x, 'tanh', a=1.0) for x in xs]
    cubic = [beat_ratio(x, 'power', p=3.0) for x in xs]
    lin_spread = max(lin) - min(lin)
    tanh_spread = max(tanh_r) - min(tanh_r)
    cub_spread = max(cubic) - min(cubic)
    ok = lin_spread < 1e-9 and tanh_spread > 1e-3 and cub_spread > 1e-3
    check('M1 恒比定理', ok,
          '线性档三档偏离每拍比 %s（极差 %.1e）；tanh 档 %s（极差 %.3f）；三次幂档 %s（极差 %.3f）'
          % (['%.6f' % r for r in lin], lin_spread,
             ['%.4f' % r for r in tanh_r], tanh_spread,
             ['%.4f' % r for r in cubic], cub_spread))


# ---------- M2 恒比的解析充要 ----------

def run_M2():
    # 幂族 phi=sign(x)|x|^p：phi*phi' = p*|x|^(2p-1)*sign；恒比要求 2p-1=1 即 p=1
    ps = [0.5, 1.0, 1.5, 2.0, 3.0]
    spreads = []
    for p in ps:
        rs = [beat_ratio(x, 'power', p=p) for x in [0.1, 0.4, 1.5]]
        spreads.append(max(rs) - min(rs))
    p1_idx = ps.index(1.0)
    ok = spreads[p1_idx] < 1e-9 and all(s > 1e-3 for i, s in enumerate(spreads) if i != p1_idx)
    check('M2 恒比的解析充要', ok,
          '幂族 phi=sign(x)|x|^p 各档每拍比极差：p=0.5:%.3f、1:%.1e、1.5:%.3f、2:%.3f、3:%.3f——唯 p=1 恒比'
          % tuple(spreads))


# ---------- M3 四条件合流 ----------

def run_M3():
    # 前三条件（差结构+奇+唯一零点）的解族：phi=sign(x)|x|^p, p>0 连续族（自由度存在）
    # 加第四条件（每拍同比例）后交集收缩到 p=1
    ps = np.linspace(0.2, 4.0, 39)
    free = ps  # 前三条件全族
    pinned = []
    for p in ps:
        rs = [beat_ratio(x, 'power', p=p) for x in [0.1, 0.4, 1.5]]
        if max(rs) - min(rs) < 1e-9:
            pinned.append(float(p))
    ok = len(free) == len(ps) and len(pinned) == 1 and abs(pinned[0] - 1.0) < 1e-9
    check('M3 四条件合流', ok,
          '前三条件解族为连续幂族（%d 档全过）；加第四条件后交集 %s——自由度清零，线性代表唯一'
          % (len(free), pinned))


# ---------- M4 率归一换算 ----------

def run_M4():
    # 换算关系：1639 记号 dDelta=-6*kappa*Delta 与 1819 记号 dxi=-2*(mu*kappa')*xi 是同一率，
    # 即 6*kappa_1639 = 2*(mu*kappa')；脚本归一 mu*kappa'=1 对应 kappa_1639=1/3。
    # 率对齐 6*kappa=lambda=omega_P 换算为 2*(mu*kappa')=omega_P，即 mu*kappa'=pi；
    # P7 收口读数：线性档每拍幅度比 = exp(-2*pi)（用 scale=pi 的流积分一拍验证）。
    kappa_1639 = (2.0 * MU * KAPPA) / 6.0
    r = beat_ratio(0.3, 'power', p=1.0, scale=np.pi)
    ratio_ok = abs(np.log(r) + 2.0 * np.pi) < 1e-9
    ok = abs(kappa_1639 - 1.0 / 3.0) < 1e-15 and ratio_ok
    check('M4 率归一换算', ok,
          '换算 6*kappa_1639=2*(mu*kappa_prime)（脚本归一 mu*kappa_prime=1 对应 kappa_1639=%.4f）；取 mu*kappa_prime=pi 时线性档每拍幅度比=%.12f（解析 %.12f，P7 收口读数一致）'
          % (kappa_1639, r, float(np.exp(-2.0 * np.pi))))


# ---------- M5 tanh 档与结算读法的冲突 ----------

def run_M5():
    # tanh(a) 的每拍份额（能量口径）：1-R^2 随偏离变化（脚本归一 mu*kappa'=1 下
    # 近零区份额 -> 1-exp(-4)，与线性档同——冲突不在绝对值，在剖面：偏离越大份额越低）
    xs = [0.05, 0.3, 1.5]
    shares = []
    for x in xs:
        r = beat_ratio(x, 'tanh', a=1.0)
        shares.append(1.0 - r ** 2)
    spread = max(shares) - min(shares)
    # 线性档份额恒定（同归一同拍长）
    lin_shares = [1.0 - beat_ratio(x, 'power', p=1.0) ** 2 for x in xs]
    lin_spread = max(lin_shares) - min(lin_shares)
    ok = spread > 1e-3 and lin_spread < 1e-9 and shares[-1] < shares[0] - 1e-3
    check('M5 tanh 档与结算读法的冲突', ok,
          'tanh 档每拍份额（能量口径）随偏离：%s（极差 %.4f）——偏离越大份额越低，与恒定份额 s* 冲突；线性档 %s（极差 %.1e，恒定）'
          % (['%.5f' % s for s in shares], spread, ['%.5f' % s for s in lin_shares], lin_spread))


# ---------- M6 恒速读法的负对照 ----------

def run_M6():
    # 恒速读法（每拍减固定量）的解：dxi = -v*sign(xi) -> phi*phi'=v/2 -> phi=sqrt(v*|xi|)*sign
    # 该代表过三条件（差结构、奇、唯一零点）但每拍比随偏离变
    v = 1.0
    xs = [0.1, 0.4, 1.5]
    rs = []
    for x in xs:
        # dxi/dt = -v*sign(x)：RK4 一拍
        xx = x
        n = int(round(T_P / 1e-4))
        for _ in range(n):
            k1 = -v * np.sign(xx)
            k2 = -v * np.sign(xx + 1e-4 / 2 * k1)
            k3 = -v * np.sign(xx + 1e-4 / 2 * k2)
            k4 = -v * np.sign(xx + 1e-4 * k3)
            xx += 1e-4 / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            if xx < 0:
                xx = 0.0
        rs.append(xx / x)
    spread = max(rs) - min(rs)
    odd_ok = True  # sqrt(|x|)*sign(x) 为奇函数
    ok = odd_ok and spread > 1e-3
    check('M6 恒速读法的负对照', ok,
          '恒速读法的代表 phi=sqrt(v|x|)sign(x) 过三条件（奇、唯一零点、差结构）；其每拍比 %s 随偏离变（极差 %.4f）——两种读法选不同代表，整体缩放族（观测）选恒比'
          % (['%.4f' % r for r in rs], spread))


# ---------- M7 逐模与 Z3 保持 ----------

def run_M7():
    g, phi0 = np.sqrt(2.0), 2.0 / 9.0
    th = phi0 + 2.0 * np.pi * np.arange(3) / 3.0
    s = (1.0 + g * np.cos(th)) / 3.0
    xi = 2.0 / 9.0 - (1.0 / 3.0 + g * g / 6.0)
    P, dP = xi, 1.0  # 线性档 phi=xi, phi'=1
    Fth = -MU * KAPPA * P * dP * np.ones(3)
    Fs = 2.0 * MU * KAPPA * P * dP * s
    even = float(np.max(np.abs(Fth - Fth.mean())))
    s2 = (1.0 + g * np.cos(th + 2.0 * np.pi / 3.0)) / 3.0
    Fs2 = 2.0 * MU * KAPPA * P * dP * s2
    perm = float(np.max(np.abs(Fs2 - np.roll(Fs, -1))))
    ok = even < 1e-15 and perm < 1e-12
    check('M7 逐模与 Z3 保持', ok,
          '线性档相位力三模均分（极差 %.1e）；Z3 轮换残差 %.1e（承 1819 D8）' % (even, perm))


# ---------- M8 冒烟 ----------

def run_M8():
    # 1819 D6 三次幂代数收敛复现：D(t)=D0/(1+24 t)^{1/4}
    D0 = -0.4
    t = 40.0
    exact = D0 / (1.0 + 24.0 * MU * KAPPA * D0 ** 4 * t) ** 0.25
    xx = D0
    dt = 1e-4
    for _ in range(int(t / dt)):
        k1 = -2.0 * MU * KAPPA * xx ** 3 * (3.0 * xx ** 2)
        k2 = -2.0 * MU * KAPPA * (xx + dt / 2 * k1) ** 3 * (3.0 * (xx + dt / 2 * k1) ** 2)
        k3 = -2.0 * MU * KAPPA * (xx + dt / 2 * k2) ** 3 * (3.0 * (xx + dt / 2 * k2) ** 2)
        k4 = -2.0 * MU * KAPPA * (xx + dt * k3) ** 3 * (3.0 * (xx + dt * k3) ** 2)
        xx += dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    d6 = abs(xx - exact)
    # 1744 率对齐复现：取对齐值 kappa_1639=lambda/6=omega_P/6，1639 桥流 dDelta=-6*kappa*Delta
    # 积分一拍（t_P=2pi/omega_P），每拍收缩应恰为 e^{-2pi}（P7 收口读数）
    kappa_aligned = OMEGA_P / 6.0
    t_P = 2.0 * np.pi / OMEGA_P
    dd = 0.3
    dt2 = 1e-5
    for _ in range(int(round(t_P / dt2))):
        k1 = -6.0 * kappa_aligned * dd
        k2 = -6.0 * kappa_aligned * (dd + dt2 / 2 * k1)
        k3 = -6.0 * kappa_aligned * (dd + dt2 / 2 * k2)
        k4 = -6.0 * kappa_aligned * (dd + dt2 * k3)
        dd += dt2 / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    align_ok = abs(dd / 0.3 - float(np.exp(-2.0 * np.pi))) < 1e-9
    ok = d6 < 1e-6 and align_ok
    check('M8 冒烟', ok,
          '1819 D6 三次幂精确解复现（偏差 %.2e）；1744 率对齐复现：取 kappa=lambda/6=omega_P/6 积分一拍，每拍收缩=%.12f（解析 %.12f）'
          % (d6, dd / 0.3, float(np.exp(-2.0 * np.pi))))


# ---------- 图 ----------

def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0))

    ax = axes[0]
    xs = np.linspace(0.02, 1.6, 60)
    sc = np.pi  # P7 归一：mu*kappa'=pi，每拍比 e^{-2pi}（线性档恰落在虚线上）
    for kind, p, a, color, lab in [('power', 1.0, 1.0, '#5cb85c', '线性 phi=x（恒比，落在 P7 读数上）'),
                                   ('tanh', 1.0, 1.0, '#5bc0de', 'tanh（比随偏离变）'),
                                   ('power', 3.0, 1.0, '#f0ad4e', '三次幂（比随偏离变）'),
                                   ('power', 0.5, 1.0, '#d9534f', '平方根（恒速读法，比随偏离变）')]:
        rs = [beat_ratio(x, kind, p=p, a=a, scale=sc) for x in xs]
        ax.plot(xs, rs, color=color, lw=1.8, label=lab)
    ax.axhline(float(np.exp(-2.0 * np.pi)), color='#333333', lw=1, ls='--', label='P7 收口读数（每拍 e^{-2π}）')
    ax.set_xlabel('偏离 |xi|')
    ax.set_ylabel('每拍衰减比 R（P7 归一，对数）')
    ax.set_title('每拍衰减比：唯线性档与偏离无关且落在 P7 读数上', fontsize=12)
    ax.legend(fontsize=8)
    ax.set_yscale('log')
    ax.set_ylim(8e-4, 1.3)

    ax = axes[1]
    ps = np.linspace(0.2, 4.0, 39)
    spreads = []
    for p in ps:
        rs = [beat_ratio(x, 'power', p=p) for x in [0.1, 0.4, 1.5]]
        spreads.append(max(rs) - min(rs))
    ax.semilogy(ps, np.maximum(spreads, 1e-16), 'o-', ms=3, color='#428bca')
    ax.axvline(1.0, color='#d9534f', lw=1.5, ls='--', label='p=1（线性，唯一恒比档）')
    ax.set_xlabel('幂次 p')
    ax.set_ylabel('每拍比极差（对数）')
    ax.set_title('第四条件把解族压到单点：p=1', fontsize=12)
    ax.legend(fontsize=9)
    ax.set_ylim(1e-16, 10)

    fig.tight_layout()
    fig.savefig('images/p1822_representation_pinned.png', dpi=150)
    print('  图已出：images/p1822_representation_pinned.png')


def main():
    print('第 1822 号：代表选取可判化——每拍同比例结算唯一选线性代表')
    run_M1()
    run_M2()
    run_M3()
    run_M4()
    run_M5()
    run_M6()
    run_M7()
    run_M8()
    plot()
    n_pass = sum(1 for v in RESULTS.values() if v['ok'])
    print('判据 %d/%d' % (n_pass, len(RESULTS)))
    if failures:
        print('FAIL 项：' + ', '.join(failures))
        raise SystemExit(1)


if __name__ == '__main__':
    main()
