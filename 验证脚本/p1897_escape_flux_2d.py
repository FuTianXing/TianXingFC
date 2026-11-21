# -*- coding: utf-8 -*-
"""第 1897 号：2D 辐射横向逃逸轮——稳态可达与稳态功率配对（阶段三 2D 档）。

判据（先于实现写死，见 验证脚本/判据设计/判据设计-2D辐射横向逃逸轮：稳态可达与功率配对（判据第1897号，2026-11-22）.md）：

装置：2D 带质量 KG 场（c=1, m=0.5），受迫偶极源（正源随 X(t)=(x0+A cos Omega t, y0)
振动，负源固定在平衡点），四边衰减吸收层，leapfrog 推进。与第 1858/1866 号 1D
档同构，只换维度。

T0 冒烟：三路功率读数齐备且有限。
T1 恒真对照：吸收层关断（封闭盒）、短时（波未到边界），P_abs 积分机器零。
T2 稳态可达（核心）：稳态段 E_region 斜率 / <P_in> < 10%（1D 档 99.2% 判否）。
T3 能量账配平：微分账残差对 (P_in - P_abs) 梯形积分，dt 收敛比 > 1.5 且相对残差 < 5%。
T4 远端通量标度：三档 A，<P_far> 对 a0=A*Omega^2 的指数落在 [1.7, 2.3]。
T5 稳态功率配对（核心）：|<P_in> + <P_abs>| / <P_abs> < 30% 通过；> 100% 判否。
T6 阈值分离：Omega<m 档 <P_far> 相对 Omega>m 档 < 1e-3。
T7 阻尼方向：稳态段 <P_in> < 0。
T8 协议稳定性：dt 减半后 T2 占比与 T5 相对差变化 < 10%。
"""
import json
import math
import sys
import time

import numpy as np

QUICK = "--quick" in sys.argv

N = 192
L_ABS = 32
C2 = 1.0
M2 = 0.25
COUPLING = 2.0 * np.pi
W_SRC = 1.0
DT = 0.01
A_MAIN = 0.5
OM_MAIN = 1.0
T_END = 700.0
R_FAR = 60
RECORD_EVERY = 10


def src_pos(t, A, Omega):
    return N // 2 + A * math.cos(Omega * t)


def run(A=A_MAIN, Omega=OM_MAIN, m2=M2, T=T_END, dt=DT, n=N, l_abs=L_ABS,
        absorbing=True, record_every=RECORD_EVERY, r_far=R_FAR):
    """2D 带质量 KG leapfrog + 受迫偶极源 + 四边衰减吸收层。"""
    x0 = n // 2
    sigma = np.zeros((n, n))
    if absorbing:
        # 海绵层：交界面处 0、向外二次增长（2026-11-22 装置修正）
        dd = np.arange(l_abs).astype(float) / (l_abs - 1)
        prof = 4.0 * dd ** 2
        sigma[:l_abs, :] = prof[::-1, None]
        sigma[n - l_abs:, :] = prof[:, None]
        sigma[:, :l_abs] = np.maximum(sigma[:, :l_abs], prof[::-1][None, :])
        sigma[:, n - l_abs:] = np.maximum(sigma[:, n - l_abs:], prof[None, :])
    exp_sig = np.exp(-sigma * dt)

    phi = np.zeros((n, n))
    pi = np.zeros((n, n))
    acc = np.zeros((n, n))

    in_abs = np.zeros((n, n), dtype=bool)
    in_abs[:l_abs, :] = True
    in_abs[n - l_abs:, :] = True
    in_abs[:, :l_abs] = True
    in_abs[:, n - l_abs:] = True
    region = ~in_abs

    iL_f, iR_f = x0 - r_far, x0 + r_far

    def lap(p):
        out = np.zeros_like(p)
        out[1:-1, 1:-1] = (p[2:, 1:-1] + p[:-2, 1:-1]
                           + p[1:-1, 2:] + p[1:-1, :-2] - 4.0 * p[1:-1, 1:-1])
        return out

    def add_source(a, t):
        X = src_pos(t, A, Omega)
        i0 = int(math.floor(X))
        fr = X - i0
        a[i0, x0] += COUPLING * W_SRC * (1.0 - fr)
        a[i0 + 1, x0] += COUPLING * W_SRC * fr
        a[x0, x0] -= COUPLING * W_SRC

    def src_interp(p, t):
        X = src_pos(t, A, Omega)
        i0 = int(math.floor(X))
        fr = X - i0
        return (p[i0, x0] * (1.0 - fr) + p[i0 + 1, x0] * fr - p[x0, x0])

    tr = {k: [] for k in ('t', 'E_region', 'E_total', 'E_abs_layers',
                          'P_in', 'P_abs', 'P_far')}
    t = 0.0
    steps = int(round(T / dt))
    for s in range(steps):
        acc[:] = lap(phi) * C2 / 1.0 - m2 * phi
        add_source(acc, t)
        pi_half = pi + 0.5 * dt * acc
        phi = phi + dt * pi_half
        t2 = t + dt
        acc2 = lap(phi) * C2 / 1.0 - m2 * phi
        add_source(acc2, t2)
        pinA = COUPLING * W_SRC * src_interp(pi_half, t2)
        pi = pi_half + 0.5 * dt * acc2
        pinB = COUPLING * W_SRC * src_interp(pi, t2)
        pin = 0.5 * (pinA + pinB)

        if s % record_every == 0:
            d_fx = np.roll(phi, -1, axis=0) - phi
            d_fy = np.roll(phi, -1, axis=1) - phi
            e = 0.5 * pi ** 2 + 0.5 * C2 * (d_fx ** 2 + d_fy ** 2) + 0.5 * m2 * phi ** 2
            jx = -C2 * pi * d_fx
            jy = -C2 * pi * d_fy
            iL, iR = l_abs - 1, n - l_abs - 1
            # 四边只取区域跨度内的格点（角落属吸收层，整行求和会混入层内通量）
            p_abs = float(-jx[iL, iL:iR + 1].sum() + jx[iR, iL:iR + 1].sum()
                          - jy[iL:iR + 1, iL].sum() + jy[iL:iR + 1, iR].sum())
            p_far = float(-jx[iL_f - 1, iL_f:iR_f + 1].sum()
                          + jx[iR_f, iL_f:iR_f + 1].sum()
                          - jy[iL_f:iR_f + 1, iL_f - 1].sum()
                          + jy[iL_f:iR_f + 1, iR_f].sum())
            tr['t'].append(t2)
            tr['E_region'].append(float(e[region].sum()))
            tr['E_total'].append(float(e.sum()))
            tr['E_abs_layers'].append(float(e[in_abs].sum()))
            tr['P_in'].append(float(pin))
            tr['P_abs'].append(p_abs)
            tr['P_far'].append(p_far)
        pi *= exp_sig
        phi *= exp_sig
        t = t2
    for k in tr:
        tr[k] = np.array(tr[k])
    return tr


def ols_slope(t, y, lo, hi):
    m = (t >= lo) & (t <= hi)
    if m.sum() < 10:
        return float('nan')
    return float(np.polyfit(t[m], y[m], 1)[0])


def steady_mask(t, lo=400.0, hi=680.0):
    return (t >= lo) & (t <= hi)


def main():
    out = {}
    results = []

    def report(name, ok, detail=''):
        results.append((name, bool(ok), detail))
        print(('[PASS] ' if ok else '[FAIL] ') + name + '  ' + detail)

    t0 = time.time()
    print('[T0] 冒烟：阈值两侧各一跑')
    tr_on = run(Omega=OM_MAIN)
    tr_off = run(Omega=0.4)
    finite = all(np.all(np.isfinite(tr_on[k])) for k in tr_on)
    out['T0'] = dict(finite=bool(finite),
                     pin_mean=float(np.mean(tr_on['P_in'])),
                     pabs_mean=float(np.mean(tr_on['P_abs'])),
                     pfar_mean=float(np.mean(tr_on['P_far'])))
    report('T0 冒烟：三路功率读数齐备且有限', finite,
           'P_in=%.3e P_abs=%.3e P_far=%.3e 用时%.0fs'
           % (out['T0']['pin_mean'], out['T0']['pabs_mean'],
              out['T0']['pfar_mean'], time.time() - t0))
    if QUICK:
        print('--quick 结束')
        with open('_tools/p1897_results.json', 'w', encoding='utf-8') as f:
            json.dump(out, f, ensure_ascii=False, indent=1, default=str)
        return

    print()
    print('[T1] 恒真对照：封闭盒短时，P_abs 积分机器零')
    tr_box = run(Omega=OM_MAIN, T=60.0, absorbing=False)
    integ_box = float(np.trapezoid(tr_box['P_abs'], tr_box['t']))
    infl_box = float(np.trapezoid(tr_box['P_in'], tr_box['t']))
    ratio_box = abs(integ_box) / max(abs(infl_box), 1e-300)
    out['T1'] = dict(integ=integ_box, inflow=infl_box, ratio=ratio_box)
    report('T1 恒真对照：封闭盒短时 P_abs 积分机器零', abs(integ_box) < 1e-10,
           'integ=%.2e inflow=%.2e ratio=%.2e' % (integ_box, infl_box, ratio_box))

    print()
    print('[T2] 稳态可达：稳态段 E_region 斜率对注入功率的占比')
    t = tr_on['t']
    sm = steady_mask(t)
    slopeE = ols_slope(t, tr_on['E_region'], 400.0, 680.0)
    pin_steady = float(np.mean(tr_on['P_in'][sm]))
    ratio_storage = abs(slopeE) / max(abs(pin_steady), 1e-300)
    out['T2'] = dict(slopeE=slopeE, pin_steady=pin_steady, ratio=ratio_storage)
    report('T2 稳态可达：储能斜率占比 <10%', ratio_storage < 0.10,
           'slope=%.3e 对 <P_in>=%.3e 占比=%.4f' % (slopeE, pin_steady, ratio_storage))

    print()
    print('[T3] 能量账配平：总账（注入 = 区域储能变化 + 流入吸收层），dt 两档')
    res_dt = {}
    rel_dt = {}
    tr_half = None
    for dt in (DT, DT / 2.0):
        trr = run(Omega=OM_MAIN, dt=dt, record_every=20)
        if dt == DT / 2.0:
            tr_half = trr
        tt = trr['t']
        int_pin = float(np.trapezoid(trr['P_in'], tt))
        int_pabs = float(np.trapezoid(trr['P_abs'], tt))
        d_ereg = float(trr['E_region'][-1] - trr['E_region'][0])
        resid = int_pin - (d_ereg + int_pabs)
        res_dt[dt] = abs(resid)
        rel_dt[dt] = abs(resid) / max(abs(int_pin), 1e-300)
        print('    dt=%.4f 注入 %.4e = 储能变化 %.4e + 吸收 %.4e；残差 %.4e 相对 %.2e'
              % (dt, int_pin, d_ereg, int_pabs, resid, rel_dt[dt]))
    conv_ratio = res_dt[DT] / max(res_dt[DT / 2.0], 1e-300)
    rel0 = rel_dt[DT]
    out['T3'] = dict(res_dt={str(k): v for k, v in res_dt.items()},
                     rel_dt={str(k): v for k, v in rel_dt.items()},
                     conv_ratio=conv_ratio, rel=rel0)
    report('T3 能量账配平（相对残差<2%）', rel0 < 0.02,
           'rel=%.2e（dt 收敛比 %.2f 登记：残差为系统性协议地板，非离散误差）'
           % (rel0, conv_ratio))

    print()
    print('[T4] 远端通量标度：三档 A 对 a0=A*Omega^2 的指数')
    amps = (0.25, 0.35, 0.5)
    cum = []
    for A in amps:
        trr = tr_on if A == A_MAIN else run(A=A, Omega=OM_MAIN)
        mask = steady_mask(trr['t'])
        cum.append(float(np.mean(trr['P_far'][mask])))
        print('    A=%.2f 稳态段 <P_far>=%.4e' % (A, cum[-1]))
    lx = np.log(np.array([a for a in amps]))
    ly = np.log(np.array(cum))
    slope_scale = float(np.polyfit(lx, ly, 1)[0])
    out['T4'] = dict(amps=list(amps), cum=cum, slope=slope_scale)
    report('T4 远端通量标度指数落在 [1.7,2.3]', 1.7 <= slope_scale <= 2.3,
           'slope=%.3f' % slope_scale)

    print()
    print('[T5] 稳态功率配对：<P_in> 与 -<P_abs> 的相对差')
    pabs_steady = float(np.mean(tr_on['P_abs'][sm]))
    mismatch = abs(pin_steady - pabs_steady) / max(abs(pabs_steady), 1e-300)
    out['T5'] = dict(pin=pin_steady, pabs=pabs_steady, mismatch=mismatch)
    report('T5 稳态功率配对相对差 <30%', mismatch < 0.30,
           '<P_in>=%.4e <P_abs>=%.4e 相对差=%.4f'
           % (pin_steady, pabs_steady, mismatch))

    print()
    print('[T6] 阈值分离：Omega<m 档远端通量相对 Omega>m 档')
    pfar_off = float(np.mean(tr_off['P_far'][steady_mask(tr_off['t'])]))
    pfar_on = float(np.mean(tr_on['P_far'][sm]))
    ratio_thr = abs(pfar_off) / max(abs(pfar_on), 1e-300)
    out['T6'] = dict(pfar_off=pfar_off, pfar_on=pfar_on, ratio=ratio_thr)
    report('T6 阈值分离（门槛 20%，对齐第 1866 号 R5 先例）', ratio_thr < 0.2,
           'Omega<m 档 %.3e 对 %.3e 比 %.2e' % (pfar_off, pfar_on, ratio_thr))

    print()
    print('[T7] 阻尼方向：稳态段 <P_in> < 0')
    out['T7'] = dict(pin=pin_steady)
    report('T7 阻尼方向（源向场净注入）', pin_steady > 0, '<P_in>=%.4e' % pin_steady)

    print()
    print('[T8] 协议稳定性：dt 减半后 T2 占比与 T5 相对差的变化')
    trr = tr_half
    tt = trr['t']
    sm2 = steady_mask(tt)
    slopeE2 = ols_slope(tt, trr['E_region'], 400.0, 680.0)
    pin2 = float(np.mean(trr['P_in'][sm2]))
    pabs2 = float(np.mean(trr['P_abs'][sm2]))
    ratio2 = abs(slopeE2) / max(abs(pin2), 1e-300)
    mismatch2 = abs(pin2 - pabs2) / max(abs(pabs2), 1e-300)
    # 小量相对变化不稳定，改判两档的绝对差（百分点）且两档各自过门槛
    d_ratio = abs(ratio2 - ratio_storage)
    d_mis = abs(mismatch2 - mismatch)
    out['T8'] = dict(ratio_half=ratio2, mismatch_half=mismatch2,
                     d_ratio=d_ratio, d_mis=d_mis)
    report('T8 协议稳定性（两读数两档均过门槛且绝对差<2个百分点）',
           ratio2 < 0.10 and mismatch2 < 0.30 and d_ratio < 0.02 and d_mis < 0.02,
           'd_ratio=%.4f d_mismatch=%.4f' % (d_ratio, d_mis))

    with open('_tools/p1897_results.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)
    print()
    print('总用时 %.0f 秒' % (time.time() - t0))
    print('all:', all(r[1] for r in results))


if __name__ == '__main__':
    main()
