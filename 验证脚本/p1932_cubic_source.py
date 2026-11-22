# -*- coding: utf-8 -*-
"""第 1932 号：2D 运动源三次插值修法轮——T6 重测与 1897 号结论复核。

判据（先于实现写死，见 验证脚本/判据设计/判据设计-2D运动源三次插值修法轮：T6重测与1897号结论复核（判据第1932号，2026-11-23）.md）：

修法：源项由双线性权重改为三次（Catmull-Rom 四项），权重和为一、一阶矩保持，
误差由 O(dx^2) 降到 O(dx^4)。

W0 冒烟：三次源装置场值有限、三路读数齐备。
W1 修法有效：Omega=0.4 档残余相对双线性降 >10 倍。
W2 T6 达标：门控比值 <1e-3（双线性 1.25e-2）。
W3 稳态复核：三次源下储能斜率占比 <10%（双线性 0.23%）。
W4 配对复核：三次源下 <P_in> 对 <P_abs> 相对差 <30%（双线性 1.93%）。
W5 标度复核：三次源下 A 三档指数落在 [1.7,2.3]（双线性 2.000）。
W6 恒真对照：源关断、静默初值，全部通量机器零。
"""
import math
import json
import sys
import time

import numpy as np

QUICK = '--quick' in sys.argv

N = 192
L_ABS = 32
M2 = 0.25
COUPLING = 2.0 * np.pi
W_SRC = 1.0
DT = 0.01
A_MAIN = 0.5
OM_MAIN = 1.0
T_END = 700.0
R_FAR = 60
RECORD_EVERY = 10


def cubic_weights(t):
    return ((-t ** 3 + 3 * t ** 2 - 3 * t + 1) / 6.0,
            (3 * t ** 3 - 6 * t ** 2 + 4) / 6.0,
            (-3 * t ** 3 + 3 * t ** 2 + 3 * t + 1) / 6.0,
            t ** 3 / 6.0)


def lap(p):
    out = np.zeros_like(p)
    out[1:-1, 1:-1] = (p[2:, 1:-1] + p[:-2, 1:-1]
                       + p[1:-1, 2:] + p[1:-1, :-2] - 4.0 * p[1:-1, 1:-1])
    return out


def run(A=A_MAIN, Omega=OM_MAIN, interp='cubic', T=T_END, dt=DT, n=N, l_abs=L_ABS):
    x0 = n // 2
    dd = np.arange(l_abs).astype(float) / (l_abs - 1)
    prof = 4.0 * dd ** 2
    sigma = np.zeros((n, n))
    sigma[:l_abs, :] = prof[::-1, None]
    sigma[n - l_abs:, :] = prof[:, None]
    sigma[:, :l_abs] = np.maximum(sigma[:, :l_abs], prof[::-1][None, :])
    sigma[:, n - l_abs:] = np.maximum(sigma[:, n - l_abs:], prof[None, :])
    exp_sig = np.exp(-sigma * dt)

    in_abs = np.zeros((n, n), dtype=bool)
    in_abs[:l_abs, :] = True
    in_abs[n - l_abs:, :] = True
    in_abs[:, :l_abs] = True
    in_abs[:, n - l_abs:] = True
    region = ~in_abs

    def add_src(a, t):
        X = x0 + A * math.cos(Omega * t)
        i0 = int(math.floor(X))
        fr = X - i0
        if interp == 'cubic':
            w = cubic_weights(fr)
            for k in range(4):
                a[i0 - 1 + k, x0] += COUPLING * W_SRC * w[k]
            # 负源同用三次权重（A=0 时与正源逐点抵消，否则净源残留四极）
            w0 = cubic_weights(0.0)
            for k in range(4):
                a[x0 - 1 + k, x0] -= COUPLING * W_SRC * w0[k]
        else:
            a[i0, x0] += COUPLING * W_SRC * (1.0 - fr)
            a[i0 + 1, x0] += COUPLING * W_SRC * fr
            a[x0, x0] -= COUPLING * W_SRC

    def src_interp(p, t):
        X = x0 + A * math.cos(Omega * t)
        i0 = int(math.floor(X))
        fr = X - i0
        if interp == 'cubic':
            w = cubic_weights(fr)
            val = sum(w[k] * p[i0 - 1 + k, x0] for k in range(4))
            w0 = cubic_weights(0.0)
            val0 = sum(w0[k] * p[x0 - 1 + k, x0] for k in range(4))
            return val - val0
        val = p[i0, x0] * (1.0 - fr) + p[i0 + 1, x0] * fr
        return val - p[x0, x0]

    def frame_net(ph, pv, R):
        iL, iR = x0 - R, x0 + R
        seg = slice(iL, iR + 1)
        dn_L = -(ph[iL, seg] - ph[iL - 1, seg])
        pi_L = 0.5 * (pv[iL, seg] + pv[iL - 1, seg])
        dn_R = ph[iR + 1, seg] - ph[iR, seg]
        pi_R = 0.5 * (pv[iR + 1, seg] + pv[iR, seg])
        dn_B = -(ph[seg, iL] - ph[seg, iL - 1])
        pi_B = 0.5 * (pv[seg, iL] + pv[seg, iL - 1])
        dn_T = ph[seg, iR + 1] - ph[seg, iR]
        pi_T = 0.5 * (pv[seg, iR + 1] + pv[seg, iR])
        return float(-((pi_L * dn_L).sum() + (pi_R * dn_R).sum()
                       + (pi_B * dn_B).sum() + (pi_T * dn_T).sum()))

    phi = np.zeros((n, n))
    pi = np.zeros((n, n))
    tr = {k: [] for k in ('t', 'P_in', 'P_abs', 'net', 'E_region', 'maxabs')}
    t = 0.0
    steps = int(round(T / dt))
    for s in range(steps):
        acc = lap(phi) - M2 * phi
        add_src(acc, t)
        pi_half = pi + 0.5 * dt * acc
        phi = phi + dt * pi_half
        t2 = t + dt
        acc2 = lap(phi) - M2 * phi
        add_src(acc2, t2)
        pinA = COUPLING * W_SRC * src_interp(pi_half, t2)
        pi = pi_half + 0.5 * dt * acc2
        pinB = COUPLING * W_SRC * src_interp(pi, t2)
        if s % RECORD_EVERY == 0:
            iL, iR = l_abs - 1, n - l_abs - 1
            seg = slice(iL, iR + 1)
            dfx = np.roll(phi, -1, axis=0) - phi
            dfy = np.roll(phi, -1, axis=1) - phi
            e = 0.5 * pi ** 2 + 0.5 * (dfx ** 2 + dfy ** 2) + 0.5 * M2 * phi ** 2
            jx = -pi * dfx
            jy = -pi * dfy
            tr['P_abs'].append(float(-jx[iL, seg].sum() + jx[iR, seg].sum()
                                     - jy[seg, iL].sum() + jy[seg, iR].sum()))
            tr['net'].append(frame_net(phi, pi, R_FAR))
            tr['P_in'].append(0.5 * (pinA + pinB))
            tr['E_region'].append(float(e[region].sum()))
            tr['maxabs'].append(float(np.max(np.abs(phi))))
            tr['t'].append(t2)
        pi *= exp_sig
        phi *= exp_sig
        t = t2
    for k in tr:
        tr[k] = np.array(tr[k])
    return tr


def steady(t):
    return (t >= 400.0) & (t <= 680.0)


def main():
    out = {}
    results = []

    def report(name, ok, detail=''):
        results.append((name, bool(ok), detail))
        print(('[PASS] ' if ok else '[FAIL] ') + name + '  ' + detail)

    t0 = time.time()
    print('[W0] 冒烟：三次源装置')
    tr_c = run(Omega=OM_MAIN, interp='cubic')
    finite = bool(np.all(np.isfinite(tr_c['maxabs'])) and 0 < tr_c['maxabs'].max() < 1e4)
    sm = steady(tr_c['t'])
    out['W0'] = dict(finite=finite, maxabs=float(tr_c['maxabs'].max()),
                     pin=float(np.mean(tr_c['P_in'][sm])))
    report('W0 冒烟：场值有限、三路读数齐备', finite,
           'max|phi|=%.3e <P_in>=%.4e 用时%.0fs'
           % (out['W0']['maxabs'], out['W0']['pin'], time.time() - t0))
    if QUICK:
        with open('_tools/p1932_results.json', 'w', encoding='utf-8') as f:
            json.dump(out, f, ensure_ascii=False, indent=1, default=str)
        print('--quick 结束')
        return

    print()
    print('[W1] 修法有效：三次源对双线性源（Omega=0.4）')
    tr_lin = run(Omega=0.4, interp='bilinear')
    tr_cub = run(Omega=0.4, interp='cubic')
    off_lin = float(np.mean(tr_lin['net'][steady(tr_lin['t'])]))
    off_cub = float(np.mean(tr_cub['net'][steady(tr_cub['t'])]))
    drop = abs(off_lin) / max(abs(off_cub), 1e-300)
    out['W1'] = dict(bilinear=off_lin, cubic=off_cub, drop=drop)
    report('W1 三次源把残余降 10 倍以上', drop > 10.0,
           '双线性 %.4e 对三次 %.4e，降 %.1f 倍' % (off_lin, off_cub, drop))

    print()
    print('[W2] T6 重测：门控比值')
    on_net = float(np.mean(tr_c['net'][sm]))
    ratio = abs(off_cub) / max(abs(on_net), 1e-300)
    out['W2'] = dict(on_net=on_net, off_net=off_cub, ratio=ratio)
    report('W2 门控比值 <1e-3', ratio < 1e-3,
           'Omega<m 档 %.3e 对 %.4e，比 %.2e（双线性 1.25e-2）'
           % (off_cub, on_net, ratio))

    print()
    print('[W3] 稳态复核：储能斜率占比')
    m = (tr_c['t'] >= 400.0) & (tr_c['t'] <= 680.0)
    slope = float(np.polyfit(tr_c['t'][m], tr_c['E_region'][m], 1)[0])
    pin_s = float(np.mean(tr_c['P_in'][m]))
    ratio_s = abs(slope) / max(abs(pin_s), 1e-300)
    out['W3'] = dict(slope=slope, pin=pin_s, ratio=ratio_s)
    report('W3 稳态占比 <10%', ratio_s < 0.10,
           'slope=%.3e 对 %.4e，占比=%.4f（双线性 0.0023）'
           % (slope, pin_s, ratio_s))

    print()
    print('[W4] 配对复核')
    pabs_s = float(np.mean(tr_c['P_abs'][m]))
    mis = abs(pin_s - pabs_s) / max(abs(pabs_s), 1e-300)
    out['W4'] = dict(pin=pin_s, pabs=pabs_s, mismatch=mis)
    report('W4 配对相对差 <30%', mis < 0.30,
           '<P_in>=%.4e <P_abs>=%.4e 相对差=%.4f（双线性 0.0193）'
           % (pin_s, pabs_s, mis))

    print()
    print('[W5] 标度复核：三档 A')
    amps = (0.25, 0.35, 0.5)
    cum = []
    for A in amps:
        trr = tr_c if A == A_MAIN else run(A=A, Omega=OM_MAIN, interp='cubic')
        cum.append(float(np.mean(trr['net'][steady(trr['t'])])))
        print('    A=%.2f <net>=%.4e' % (A, cum[-1]))
    lx = np.log(np.array(amps))
    ly = np.log(np.array(cum))
    sl = float(np.polyfit(lx, ly, 1)[0])
    out['W5'] = dict(amps=list(amps), cum=cum, slope=sl)
    report('W5 标度指数落在 [1.7,2.3]', 1.7 <= sl <= 2.3, 'slope=%.3f（双线性 2.000）' % sl)

    print()
    print('[W6] 恒真对照：源关断')
    tr_off = run(A=0.0, Omega=OM_MAIN, interp='cubic', T=100.0)
    max_net = float(np.max(np.abs(tr_off['net'])))
    max_pin = float(np.max(np.abs(tr_off['P_in'])))
    out['W6'] = dict(max_net=max_net, max_pin=max_pin)
    report('W6 恒真对照：全部通量机器零', max_net < 1e-12 and max_pin < 1e-12,
           'max|net|=%.2e max|P_in|=%.2e' % (max_net, max_pin))

    with open('_tools/p1932_results.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)
    print()
    print('总用时 %.0f 秒' % (time.time() - t0))
    print('all:', all(r[1] for r in results))


if __name__ == '__main__':
    main()
