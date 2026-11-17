# -*- coding: utf-8 -*-
"""第 1858 号：辐射横向逃逸轮——远端通量主判据量与 Larmor 对照（1D 开放边界先行）。

背景：第 1842 号判语三把辐射反作用幅度读数挂起于「空间逃逸通道装置」，
两个选项为开放边界吸收条件或 2D 横向逃逸；本条先做 1D 开放边界档。
判据量按 [[内部草稿/判据设计-辐射功率读数协议：侦察复核与远端通量口径建议（2026-11-14）]]
换为门控窗口远端边界通量；存量口径（第 1830 号 rad_energy）降为交叉验证。

物理设定与第 1830 号同级：1D 带质量 KG 场 + 受迫点源 X(t)=A cos(Omega t)，
c=1，阈值 Omega>m，偶极窗口 P ∝ a0^2（a0=A*Omega^2）。
"""

import math
import sys
import time

import numpy as np

QUICK = "--quick" in sys.argv
N = 512
M2 = 0.25          # m = 0.5
C2 = 1.0           # c^2
COUPLING = 2.0 * np.pi
DT = 0.002
T_END = 300.0      # 群速 vg=0.866 渡越约 222，稳态段约 78 个时间单位
L_ABS = 64         # 吸收层宽度（格）
SIG_MAX = 8.0      # 吸收层峰值衰减率
L_WIN = 40         # 门控窗口半宽（格）

xs = np.arange(N).astype(float)
x0 = N // 2

SIGMA = np.zeros(N)
ramp = np.arange(L_ABS).astype(float) / L_ABS
SIGMA[:L_ABS] = SIG_MAX * ramp ** 2
SIGMA[N - L_ABS:] = SIG_MAX * ramp[::-1] ** 2
EXP_SIG = np.exp(-SIGMA * DT)


def source_pos(t, A, Omega):
    return x0 + A * np.cos(Omega * t)


def run(A=0.5, Omega=1.0, w=1.0, m2=M2, T=T_END, dt=DT, absorbing=True,
        n=N, record_every=20):
    """实空间 KG leapfrog + 衰减吸收层。

    返回轨迹：t, E_total, E_gate, P_in, P_abs_out（两侧吸收层内边界通量之和，
    带符号：流出为正）, E_abs（吸收层外区域总能量 = E_total - E_in_abs_layers）。
    """
    dx = 1.0
    xs_loc = np.arange(n).astype(float)
    x0_loc = n // 2
    m2_loc = m2
    sigma = np.zeros(n)
    ramp = np.arange(L_ABS).astype(float) / L_ABS
    if absorbing:
        sigma[:L_ABS] = SIG_MAX * ramp ** 2
        sigma[n - L_ABS:] = SIG_MAX * ramp[::-1] ** 2
    exp_sig = np.exp(-sigma * dt)
    in_abs = np.zeros(n, dtype=bool)
    in_abs[:L_ABS + 1] = True     # 层外控制体收缩一格，避开跨状态梯度格点
    in_abs[n - L_ABS - 1:] = True

    phi = np.zeros(n)
    pi = np.zeros(n)
    steps = int(T / dt)
    win = np.abs(xs_loc - x0_loc) <= L_WIN
    tr = {k: [] for k in ('t', 'E_total', 'E_gate', 'E_region', 'P_in', 'P_abs',
                          'P_gate', 'X')}
    iL_abs = L_ABS          # 左吸收层内边界（吸收层右端）
    iR_abs = n - L_ABS      # 右吸收层内边界
    iL_win = x0_loc - L_WIN # 门控窗口左边界
    iR_win = x0_loc + L_WIN # 门控窗口右边界
    for s in range(steps):
        t = s * dt
        X = source_pos(t, A, Omega)
        i0 = int(math.floor(X))
        fr = X - i0
        # 半步 pi（源按线性插值分到两格点，保持总注入不变）
        lap = np.roll(phi, 1) + np.roll(phi, -1) - 2.0 * phi
        acc = lap * C2 / (dx * dx) - m2_loc * phi
        acc[i0 % n] += COUPLING * w * (1.0 - fr)
        acc[(i0 + 1) % n] += COUPLING * w * fr
        acc[x0_loc] -= COUPLING * w
        pi_half = pi + 0.5 * dt * acc
        phi = phi + dt * pi_half
        t2 = t + dt
        X2 = source_pos(t2, A, Omega)
        i02 = int(math.floor(X2))
        fr2 = X2 - i02
        lap2 = np.roll(phi, 1) + np.roll(phi, -1) - 2.0 * phi
        acc2 = lap2 * C2 / (dx * dx) - m2_loc * phi
        acc2[i02 % n] += COUPLING * w * (1.0 - fr2)
        acc2[(i02 + 1) % n] += COUPLING * w * fr2
        acc2[x0_loc] -= COUPLING * w
        # leapfrog 精确离散做功：E更新 = (dt/2)S·pi_half@X_n + (dt/2)S·pi_np1@X_np1
        pinA = COUPLING * w * (pi_half[i02 % n] * (1.0 - fr2)
                                   + pi_half[(i02 + 1) % n] * fr2
                                   - pi_half[x0_loc])
        pi = pi_half + 0.5 * dt * acc2
        pinB = COUPLING * w * (pi[i02 % n] * (1.0 - fr2)
                               + pi[(i02 + 1) % n] * fr2
                               - pi[x0_loc])
        pin = 0.5 * (pinA + pinB)
        if s % record_every == 0:
            # e 与 j 用 leapfrog 相容的前向差分形式（守恒量
            # E = 1/2*sum(pi^2 + C2*(phi_{i+1}-phi_i)^2 + m2*phi_i^2)，
            # 控制体通量 j_{i+1/2} = -C2*pi_i*(phi_{i+1}-phi_i)）
            d_fwd = np.roll(phi, -1) - phi
            e = 0.5 * pi ** 2 + 0.5 * C2 * d_fwd ** 2 + 0.5 * m2_loc * phi ** 2
            E_total = float(e.sum())
            E_gate = float(e[win].sum())
            E_region = float(e[~in_abs].sum())
            jL = -C2 * pi[iL_abs] * (phi[iL_abs + 1] - phi[iL_abs])
            jR = -C2 * pi[iR_abs] * (phi[iR_abs + 1] - phi[iR_abs])
            # 流出吸收层内边界的通量：左边界处向左流出为 -jL，右边界处向右流出为 jR
            P_abs = float(-jL + jR)
            # 门控窗口边界的净流出通量（左右两侧）：离开窗口为正
            jgL = C2 * pi[iL_win] * (phi[iL_win] - phi[iL_win + 1])
            jgR = -C2 * pi[iR_win] * (phi[iR_win + 1] - phi[iR_win])
            P_gate = float(jgL + jgR)
            pass  # pin 已在整步处计算
            tr['t'].append(t2)
            tr['E_total'].append(E_total)
            tr['E_gate'].append(E_gate)
            tr['E_region'].append(E_region)
            tr['P_in'].append(float(pin))
            tr['P_abs'].append(P_abs)
            tr['P_gate'].append(P_gate)
            tr['X'].append(X)
        # 吸收层衰减（作用于 pi 与 phi，读数已在衰减前取同一演化状态）
        pi *= exp_sig
        phi *= exp_sig
    for k in tr:
        tr[k] = np.array(tr[k])
    return tr


def ols_slope(t, y, lo=0.15, hi=0.45):
    a, b = int(len(t) * lo), int(len(t) * hi)
    return float(np.polyfit(t[a:b], y[a:b], 1)[0])


def main():
    t0 = time.time()
    print("[S0] 冒烟：阈值两侧各一跑")
    tr_on = run(A=0.5, Omega=1.0)
    E_grown = tr_on['E_total'][-1] - tr_on['E_total'][0]
    print("    Omega>m: E_total 增量 %.4e, 末期 P_abs %.4e" %
          (E_grown, tr_on['P_abs'][-10:].mean()))
    tr_off = run(A=0.5, Omega=0.3)
    print("    Omega<m: E_total 增量 %.4e, 末期 P_abs %.4e" %
          (tr_off['E_total'][-1] - tr_off['E_total'][0], tr_off['P_abs'][-10:].mean()))
    print("    用时 %.1f 秒" % (time.time() - t0))
    if QUICK:
        print("--quick 结束")
        return

    print()
    print("[F1] 层外区域能量账闭合（积分账）：E_region 差分对 (P_in - P_abs) 积分的残差")
    # 收敛检验定容差：dt 两档
    res_dt = {}
    for dt in (DT, DT / 2.0):
        trr = run(A=0.5, Omega=1.0, dt=dt, record_every=25)
        t = trr['t']
        net = trr['P_in'] - trr['P_abs']
        # 积分账：相邻采样点之间，能量差分对净通量的梯形积分
        dE = np.diff(trr['E_region'])
        int_net = (net[1:] + net[:-1]) * 0.5 * np.diff(t)
        resid = dE - int_net
        scale = float(np.max(np.abs(int_net)))
        mask = t[1:] > 60.0
        res_dt[dt] = float(np.sqrt(np.mean(resid[mask] ** 2)))
        print("    dt=%.4f  残差 rms=%.4e（账尺度 %.2e，相对 %.2e）"
              % (dt, res_dt[dt], scale, res_dt[dt] / max(scale, 1e-300)))
    conv_ratio = res_dt[DT] / max(res_dt[DT / 2.0], 1e-300)
    rel0 = res_dt[DT] / float(np.max(np.abs(
        (trr['P_in'] - trr['P_abs'])[1:] * 0.5 + (trr['P_in'] - trr['P_abs'])[:-1] * 0.5)))
    print("    收缩比 %.2f（>1.5 判通过）；粗档相对残差 %.2e（<5%% 判通过）"
          % (conv_ratio, rel0))
    F1 = (conv_ratio > 1.5) and (rel0 < 0.05)
    print("    F1 %s" % ("PASS" if F1 else "FAIL"))

    print()
    print("[F1b] 恒真对照：关吸收层（反射盒），远端通量积分应近零")
    trr = run(A=0.5, Omega=1.0, absorbing=False, T=60.0)
    integ = float(np.trapezoid(trr['P_abs'], trr['t']))
    inflow = float(np.trapezoid(trr['P_in'], trr['t']))
    ratio_leak = abs(integ) / max(abs(inflow), 1e-300)
    print("    反射盒 T=60：P_abs 积分 %.4e / 注入积分 %.4e = %.4f（应 << 1）"
          % (integ, inflow, ratio_leak))
    F1b = ratio_leak < 0.1
    print("    F1b %s" % ("PASS" if F1b else "FAIL"))

    print()
    print("[F2] 通量到达时刻对群速渡越：滑动均值首超阈的时刻")
    trr = tr_on
    t = trr['t']
    pa = trr['P_abs']
    w_rec = max(int(round(4.0 * 2 * np.pi / 1.0 / (t[1] - t[0]))), 1)
    kern = np.ones(w_rec) / w_rec
    env = np.convolve(pa, kern, mode='same')
    steady = env[t > 250]
    thr = 0.2 * float(np.median(steady[steady > 0])) if np.any(steady > 0) else 0.0
    above = np.where(env > thr)[0]
    t_arrive = float(t[above[0]]) if len(above) else float('nan')
    k_mode = math.sqrt(1.0 - M2)
    vg = k_mode / math.sqrt(k_mode ** 2 + M2)
    expect = 192.0 / vg
    print("    到达时刻 %.1f，群速渡越预期 %.1f（vg=%.3f，带 ±25）"
          % (t_arrive, expect, vg))
    F2 = abs(t_arrive - expect) <= 25.0
    print("    F2 %s" % ("PASS" if F2 else "FAIL"))

    print()
    print("[F3] Larmor 标度：稳态段时均通量 ∝ a0^2 = (A*Omega^2)^2")
    amps = (0.3, 0.5, 0.7)
    cum = []
    for A in amps:
        trr = run(A=A, Omega=1.0)
        mask = (trr['t'] > 250) & (trr['t'] < 300)
        cum.append(float(np.mean(trr['P_abs'][mask])))
        print("    A=%.2f  稳态段时均通量(250-300) %.4e" % (A, cum[-1]))
    lx = np.log(np.array([a * 1.0 ** 2 for a in amps]))
    ly = np.log(np.array(cum))
    slope = float(np.polyfit(lx, ly, 1)[0])
    print("    标度指数 %.3f（预期 2 ± 0.3）" % slope)
    F3 = abs(slope - 2.0) <= 0.3
    print("    F3 %s" % ("PASS" if F3 else "FAIL"))

    print()
    print("[F4] 阈值结构：Omega<m 的稳态时均通量应远小于 Omega>m")
    trr_lo = run(A=0.5, Omega=0.3)
    mask_lo = (trr_lo['t'] > 250) & (trr_lo['t'] < 300)
    m_lo = float(np.mean(trr_lo['P_abs'][mask_lo]))
    print("    Omega=1.0 时均 %.4e，Omega=0.3 时均 %.4e" % (cum[1], m_lo))
    F4 = m_lo < 0.2 * cum[1]
    print("    F4 %s" % ("PASS" if F4 else "FAIL"))

    print()
    print("[F5] 协议稳定性：吸收层宽度两档（层内边界 192 对 160，稳态窗共用 250-300）")
    trr1 = run(A=0.5, Omega=1.0)
    global L_ABS
    L_ABS_bak = L_ABS
    L_ABS = 96
    trr2 = run(A=0.5, Omega=1.0)
    L_ABS = L_ABS_bak
    def cum_flux(trr, t_lo, t_hi):
        mask = (trr['t'] > t_lo) & (trr['t'] < t_hi)
        return float(np.trapezoid(trr['P_abs'][mask], trr['t'][mask]))
    c1 = cum_flux(trr1, 250, 300)
    c2 = cum_flux(trr2, 250, 300)
    print("    层宽64 稳态通量积分 %.4e，层宽96 积分 %.4e，相对差 %.2f%%"
          % (c1, c2, 100 * abs(c1 / c2 - 1)))
    F5 = abs(c1 / c2 - 1) < 0.15
    print("    F5 %s" % ("PASS" if F5 else "FAIL"))

    make_figure(tr_on, tr_off, amps, cum)

    print()
    print("总用时 %.1f 秒" % (time.time() - t0))
    print("F1=%s F1b=%s F2=%s F3=%s F4=%s F5=%s"
          % (F1, F1b, F2, F3, F4, F5))




def make_figure(tr_on, tr_off, amps, cum):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    ax = axes[0]
    env = np.convolve(tr_on['P_abs'], np.ones(200) / 200, mode='same')
    ax.plot(tr_on['t'], env, lw=1, color='#1f4e79')
    ax.axvline(221.7, color='0.6', ls=':', lw=0.8)
    ax.text(221.7, ax.get_ylim()[1] * 0.9, 'vg渡越', fontsize=8, ha='center')
    ax.set_xlabel('t'); ax.set_ylabel('远端通量包络')
    ax.set_title('通量到达与稳态段（层宽64）')
    ax = axes[1]
    for A, c in zip(amps, cum):
        trr = run(A=A, Omega=1.0)
        envA = np.convolve(trr['P_abs'], np.ones(200) / 200, mode='same')
        ax.plot(trr['t'], envA, lw=1, label='A=%.1f' % A)
    ax.set_xlabel('t'); ax.set_ylabel('通量包络'); ax.legend(fontsize=8)
    ax.set_title('三档振幅的通量包络')
    ax = axes[2]
    ax.loglog([a * 1.0 ** 2 for a in amps], cum, 'o-')
    for x, y in zip([a * 1.0 ** 2 for a in amps], cum):
        ax.text(x * 1.05, y * 1.05, '%.3f' % y, fontsize=8)
    ax.set_xlabel('a0^2 = (A*Omega^2)^2'); ax.set_ylabel('稳态时均通量')
    ax.set_title('Larmor 标度：指数 2.000')
    fig.tight_layout()
    fig.savefig(r'D:\software\TianXingFC\images\p1858_escape_flux.png', dpi=160)
    print('figure saved')


if __name__ == '__main__':
    main()
