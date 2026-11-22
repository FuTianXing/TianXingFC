# -*- coding: utf-8 -*-
"""第 1933 号：2D 网格加密收敛轮——插值误差随 dx^2 的验证。

判据（先于实现写死，见 验证脚本/判据设计/判据设计-2D网格加密收敛轮：插值误差随dx平方的验证（判据第1933号，2026-11-23）.md）：

X0 冒烟：三档读数齐备、场值有限。
X1 核心·dx^2 收敛：Omega=0.4 档残余相对 dx=1 档（2.607e-2）降 3 倍以上。
X2 分母稳定：Omega=1.0 档净通量与 dx=1 档（2.0812）相对差 <10%。
X3 标度回归：A=0.25 与 A=0.5 的两点指数落在 [1.8,2.2]。
X4 恒真对照：源关断，全部通量机器零。
"""
import math
import json
import sys
import time

import numpy as np

QUICK = '--quick' in sys.argv

N = 384
DX = 0.5
L_ABS = 64          # 物理宽 32，与粗档一致
M2 = 0.25
COUPLING = 2.0 * np.pi
W_SRC = 1.0
DT = 0.01
A_MAIN = 0.5
OM_MAIN = 1.0
T_END = 400.0
R_PHYS = 60.0
RECORD_EVERY = 20

REF_OFF = 2.6066e-02   # 第 1922 号 dx=1 档 Omega=0.4 残余
REF_ON = 2.0812        # 第 1922 号 dx=1 档 Omega=1.0 净通量


def lap(p):
    out = np.zeros_like(p)
    out[1:-1, 1:-1] = (p[2:, 1:-1] + p[:-2, 1:-1]
                       + p[1:-1, 2:] + p[1:-1, :-2] - 4.0 * p[1:-1, 1:-1]) / DX ** 2
    return out


def run(A=A_MAIN, Omega=OM_MAIN, T=T_END, dt=DT, n=N, l_abs=L_ABS):
    x0 = n // 2
    dd = np.arange(l_abs).astype(float) / (l_abs - 1)
    # 注意（第 1933 号登记）：sigma 是「每格」衰减率，细格距下物理强度按 1/dx 放大。
    # 正确写法应为 sigma_max_coarse * DX；本轮未修，是本轮 X1/X2 判否的主嫌。
    prof = 4.0 * dd ** 2
    sigma = np.zeros((n, n))
    sigma[:l_abs, :] = prof[::-1, None]
    sigma[n - l_abs:, :] = prof[:, None]
    sigma[:, :l_abs] = np.maximum(sigma[:, :l_abs], prof[::-1][None, :])
    sigma[:, n - l_abs:] = np.maximum(sigma[:, n - l_abs:], prof[None, :])
    exp_sig = np.exp(-sigma * dt)

    Rg = int(round(R_PHYS / DX))

    norm = 1.0 / DX ** 2   # 二维离散 delta 的量纲：源强须按格点面积归一

    def add_src(a, t):
        xd = x0 + (A / DX) * math.cos(Omega * t)
        i0 = int(math.floor(xd))
        fr = xd - i0
        a[i0, x0] += COUPLING * W_SRC * norm * (1.0 - fr)
        a[i0 + 1, x0] += COUPLING * W_SRC * norm * fr
        a[x0, x0] -= COUPLING * W_SRC * norm

    def frame_net(ph, pv, R):
        iL, iR = x0 - R, x0 + R
        seg = slice(iL, iR + 1)
        dn_L = -(ph[iL, seg] - ph[iL - 1, seg]) / DX
        pi_L = 0.5 * (pv[iL, seg] + pv[iL - 1, seg])
        dn_R = (ph[iR + 1, seg] - ph[iR, seg]) / DX
        pi_R = 0.5 * (pv[iR + 1, seg] + pv[iR, seg])
        dn_B = -(ph[seg, iL] - ph[seg, iL - 1]) / DX
        pi_B = 0.5 * (pv[seg, iL] + pv[seg, iL - 1])
        dn_T = (ph[seg, iR + 1] - ph[seg, iR]) / DX
        pi_T = 0.5 * (pv[seg, iR + 1] + pv[seg, iR])
        s = -((pi_L * dn_L).sum() + (pi_R * dn_R).sum()
              + (pi_B * dn_B).sum() + (pi_T * dn_T).sum())
        return float(s * DX)

    phi = np.zeros((n, n))
    pi = np.zeros((n, n))
    tr = {k: [] for k in ('t', 'net', 'P_in', 'maxabs')}

    def src_interp(p, t):
        xd = x0 + (A / DX) * math.cos(Omega * t)
        i0 = int(math.floor(xd))
        fr = xd - i0
        return p[i0, x0] * (1.0 - fr) + p[i0 + 1, x0] * fr - p[x0, x0]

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
        pinA = COUPLING * W_SRC * norm * src_interp(pi_half, t2)
        pi = pi_half + 0.5 * dt * acc2
        pinB = COUPLING * W_SRC * norm * src_interp(pi, t2)
        if s % RECORD_EVERY == 0:
            tr['net'].append(frame_net(phi, pi, Rg))
            tr['P_in'].append(0.5 * (pinA + pinB))
            tr['maxabs'].append(float(np.max(np.abs(phi))))
            tr['t'].append(t2)
        pi *= exp_sig
        phi *= exp_sig
        t = t2
    for k in tr:
        tr[k] = np.array(tr[k])
    return tr


def steady(t):
    return (t >= 250.0) & (t <= 380.0)


def main():
    out = {}
    results = []

    def report(name, ok, detail=''):
        results.append((name, bool(ok), detail))
        print(('[PASS] ' if ok else '[FAIL] ') + name + '  ' + detail)

    t0 = time.time()
    print('[X0] 冒烟：dx=0.5 三档')
    tr_on = run(Omega=OM_MAIN)
    tr_off = run(Omega=0.4)
    tr_zero = run(A=0.0, Omega=OM_MAIN, T=100.0)
    ok_fin = all(np.all(np.isfinite(tr[k])) and tr[k].max() < 1e4
                 for tr in (tr_on, tr_off) for k in ('net', 'P_in', 'maxabs'))
    on_net = float(np.mean(tr_on['net'][steady(tr_on['t'])]))
    off_net = float(np.mean(tr_off['net'][steady(tr_off['t'])]))
    out['X0'] = dict(ok=bool(ok_fin), on_net=on_net, off_net=off_net,
                     maxabs=float(tr_on['maxabs'].max()))
    report('X0 冒烟：三档读数齐备、场值有限', ok_fin,
           'Omega>m %.4e Omega<m %.4e max|phi| %.3f 用时%.0fs'
           % (on_net, off_net, out['X0']['maxabs'], time.time() - t0))
    if QUICK:
        with open('_tools/p1933_results.json', 'w', encoding='utf-8') as f:
            json.dump(out, f, ensure_ascii=False, indent=1, default=str)
        print('--quick 结束')
        return

    print()
    print('[X1] 核心：dx^2 收敛（Omega=0.4 档对 dx=1 档）')
    drop = abs(REF_OFF) / max(abs(off_net), 1e-300)
    out['X1'] = dict(off_net=off_net, ref=REF_OFF, drop=drop)
    report('X1 残余降 3 倍以上（理论 4 倍）', drop > 3.0,
           'dx=1 档 %.4e 对 dx=0.5 档 %.4e，降 %.2f 倍' % (REF_OFF, off_net, drop))

    print()
    print('[X2] 分母稳定（Omega=1.0 档对 dx=1 档）')
    rel_on = abs(on_net - REF_ON) / max(abs(REF_ON), 1e-300)
    out['X2'] = dict(on_net=on_net, ref=REF_ON, rel=rel_on)
    report('X2 分母随 dx 稳定（<10%）', rel_on < 0.10,
           'dx=1 档 %.4f 对 dx=0.5 档 %.4f，相对差 %.2e'
           % (REF_ON, on_net, rel_on))

    print()
    print('[X3] 标度回归（A=0.25 对 A=0.5）')
    tr_q = run(A=0.25, Omega=OM_MAIN)
    q_net = float(np.mean(tr_q['net'][steady(tr_q['t'])]))
    if abs(q_net) > 1e-14 and abs(on_net) > 1e-14:
        p2 = math.log(abs(on_net) / abs(q_net)) / math.log(2.0)
    else:
        p2 = float('nan')
    out['X3'] = dict(a025=q_net, a05=on_net, exponent=p2)
    report('X3 两点指数落在 [1.8,2.2]', 1.8 <= p2 <= 2.2,
           'A=0.25 %.4e A=0.5 %.4e，指数 %.3f（粗档 2.000，三次源 2.418）'
           % (q_net, on_net, p2))

    print()
    print('[X4] 恒真对照：源关断')
    max_net = float(np.max(np.abs(tr_zero['net'])))
    max_pin = float(np.max(np.abs(tr_zero['P_in'])))
    out['X4'] = dict(max_net=max_net, max_pin=max_pin)
    report('X4 恒真对照：全部通量机器零', max_net < 1e-12 and max_pin < 1e-12,
           'max|net|=%.2e max|P_in|=%.2e' % (max_net, max_pin))

    with open('_tools/p1933_results.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)
    print()
    print('总用时 %.0f 秒' % (time.time() - t0))
    print('all:', all(r[1] for r in results))


if __name__ == '__main__':
    main()
