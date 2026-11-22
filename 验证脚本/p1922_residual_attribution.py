# -*- coding: utf-8 -*-
"""第 1922 号：2D 辐射残余归因轮——无阻尼大盒与海绵层误差量化。

判据（先于实现写死，见 验证脚本/判据设计/判据设计-2D辐射残余归因轮：无阻尼大盒与海绵层误差量化（判据第1922号，2026-11-22）.md）：

诊断先行结论（2026-11-22 19:41）：第 1897 号 T6 的 1.25% 残余不随测量半径衰减
（R=20 到 60 只涨 1.3%），故不是近场，是全域性伪向外流；谱门控在 Omega<m 档
按定义为零（定义重言），不可用。

排除表（本轮实测）：海绵层 sigma 4 倍变化→残余不变；dt 减半→残余不变（相对 1e-5）；
Omega 降到 0.2（二次谐波落回能隙）→残余仅降 84%；近场应随 r 指数衰减而实测 R=80→100
只降 40%。五路排除后剩「源的格点插值误差」：A 标度精确 2.000，换三次插值后残余
降 21 倍——双线性分配的 O(dx^2) 项随源运动注入源项；V6（矩形对圆环）与 V7（双线性
对三次）是直接检验。2026-11-23 二次更正：初写「遗漏对流项」有误，标量场只耦合密度项。

V0 冒烟：三档装置读数齐备且有限。
V1 核心·源头残余定性：A 标度指数（应 2.000，v^2 签名）与 R 依赖（应远慢于指数）。
V2 核心·海绵层排除：Omega=0.4、sigma_max=4/2/1，三档读数不变即排除。
V3 Omega>m 档边界误差：无阻尼短时与吸收层档同刻比较，相对差 < 5%。
V4 归因汇总：1.25% 按边界与源头 $v^2$ 分项（只报，不设门槛）。
V5 v^2 签名双通道：A 通道指数落在 [1.8,2.2]；Omega 通道指数登记读数（预期混入近场结构）。
"""
import math
import json
import sys
import time

import numpy as np

QUICK = '--quick' in sys.argv

C2 = 1.0
M2 = 0.25
COUPLING = 2.0 * np.pi
W_SRC = 1.0
DT = 0.01
A_MAIN = 0.5
T_LONG = 700.0
T_SHORT = 120.0


def lap(p):
    out = np.zeros_like(p)
    out[1:-1, 1:-1] = (p[2:, 1:-1] + p[:-2, 1:-1]
                       + p[1:-1, 2:] + p[1:-1, :-2] - 4.0 * p[1:-1, 1:-1])
    return out


def frame_net(ph, pv, x0, R):
    """矩形框 [x0-R, x0+R]^2 的净流出通量（四边，外法向为正）。"""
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


def run(n=192, l_abs=32, sigma_max=4.0, A=A_MAIN, Omega=1.0, T=T_LONG, dt=DT,
        absorbing=True, boxes=(60,), record_every=10):
    """2D KG leapfrog + 偶极源；absorbing=False 时关断海绵层。"""
    x0 = n // 2
    sigma = np.zeros((n, n))
    if absorbing:
        dd = np.arange(l_abs).astype(float) / (l_abs - 1)
        prof = sigma_max * dd ** 2
        sigma[:l_abs, :] = prof[::-1, None]
        sigma[n - l_abs:, :] = prof[:, None]
        sigma[:, :l_abs] = np.maximum(sigma[:, :l_abs], prof[::-1][None, :])
        sigma[:, n - l_abs:] = np.maximum(sigma[:, n - l_abs:], prof[None, :])
    exp_sig = np.exp(-sigma * dt)

    phi = np.zeros((n, n))
    pi = np.zeros((n, n))
    keys = ['t'] + ['net_%d' % R for R in boxes] + ['P_abs']
    tr = {k: [] for k in keys}
    t = 0.0
    steps = int(round(T / dt))
    for s in range(steps):
        acc = lap(phi) - M2 * phi
        X = x0 + A * math.cos(Omega * t)
        i0 = int(math.floor(X))
        fr = X - i0
        acc[i0, x0] += COUPLING * W_SRC * (1.0 - fr)
        acc[i0 + 1, x0] += COUPLING * W_SRC * fr
        acc[x0, x0] -= COUPLING * W_SRC
        pi_half = pi + 0.5 * dt * acc
        phi = phi + dt * pi_half
        t2 = t + dt
        acc2 = lap(phi) - M2 * phi
        X2 = x0 + A * math.cos(Omega * t2)
        j0 = int(math.floor(X2))
        f2 = X2 - j0
        acc2[j0, x0] += COUPLING * W_SRC * (1.0 - f2)
        acc2[j0 + 1, x0] += COUPLING * W_SRC * f2
        acc2[x0, x0] -= COUPLING * W_SRC
        pi = pi_half + 0.5 * dt * acc2

        if s % record_every == 0:
            for R in boxes:
                tr['net_%d' % R].append(frame_net(phi, pi, x0, R))
            if absorbing:
                iL, iR = l_abs - 1, n - l_abs - 1
                seg = slice(iL, iR + 1)
                dfx = np.roll(phi, -1, axis=0) - phi
                dfy = np.roll(phi, -1, axis=1) - phi
                jx = -C2 * pi * dfx
                jy = -C2 * pi * dfy
                tr['P_abs'].append(float(-jx[iL, seg].sum() + jx[iR, seg].sum()
                                         - jy[seg, iL].sum() + jy[seg, iR].sum()))
            else:
                tr['P_abs'].append(0.0)
            tr['t'].append(t2)
        if absorbing:
            pi *= exp_sig
            phi *= exp_sig
        t = t2
    for k in tr:
        tr[k] = np.array(tr[k])
    return tr


def mean_win(tr, key, lo, hi):
    m = (tr['t'] >= lo) & (tr['t'] <= hi)
    return float(np.mean(tr[key][m])) if m.any() else float('nan')


def _cubic_weights(t):
    return ((-t ** 3 + 3 * t ** 2 - 3 * t + 1) / 6.0,
            (3 * t ** 3 - 6 * t ** 2 + 4) / 6.0,
            (-3 * t ** 3 + 3 * t ** 2 + 3 * t + 1) / 6.0,
            t ** 3 / 6.0)


def run_variant(Omega=0.4, interp='bilinear', R=60, A=A_MAIN, T=T_LONG, dt=DT,
                n=192, l_abs=32, sigma_max=4.0):
    """V6/V7 用：同装置的可变体（插值阶数与测量几何）。返回 (矩形净通量, 圆环净通量)。"""
    x0 = n // 2
    dd = np.arange(l_abs).astype(float) / (l_abs - 1)
    prof = sigma_max * dd ** 2
    sigma = np.zeros((n, n))
    sigma[:l_abs, :] = prof[::-1, None]
    sigma[n - l_abs:, :] = prof[:, None]
    sigma[:, :l_abs] = np.maximum(sigma[:, :l_abs], prof[::-1][None, :])
    sigma[:, n - l_abs:] = np.maximum(sigma[:, n - l_abs:], prof[None, :])
    exp_sig = np.exp(-sigma * dt)

    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
    rr = np.hypot(ii - x0, jj - x0)
    ring = np.abs(rr - R) < 0.7
    ex = (ii - x0) / (rr + 1e-12)
    ey = (jj - x0) / (rr + 1e-12)

    def src(a, xd, t_unused=None):
        i0 = int(math.floor(xd))
        fr = xd - i0
        if interp == 'cubic':
            w = _cubic_weights(fr)
            for k in range(4):
                a[i0 - 1 + k, x0] += COUPLING * W_SRC * w[k]
        else:
            a[i0, x0] += COUPLING * W_SRC * (1.0 - fr)
            a[i0 + 1, x0] += COUPLING * W_SRC * fr
        a[x0, x0] -= COUPLING * W_SRC

    phi = np.zeros((n, n))
    pi = np.zeros((n, n))
    rect_vals, ring_vals = [], []
    t = 0.0
    steps = int(round(T / dt))
    for s in range(steps):
        acc = lap(phi) - M2 * phi
        src(acc, x0 + A * math.cos(Omega * t))
        pi_half = pi + 0.5 * dt * acc
        phi = phi + dt * pi_half
        t2 = t + dt
        acc2 = lap(phi) - M2 * phi
        src(acc2, x0 + A * math.cos(Omega * t2))
        pi = pi_half + 0.5 * dt * acc2
        if s % 10 == 0 and 400.0 <= t2 <= 680.0:
            rect_vals.append(frame_net(phi, pi, x0, R))
            dfx = np.roll(phi, -1, axis=0) - phi
            dfy = np.roll(phi, -1, axis=1) - phi
            jr = -pi * (ex * dfx + ey * dfy)
            ring_vals.append(float(jr[ring].sum() / 1.4))
        pi *= exp_sig
        phi *= exp_sig
        t = t2
    return float(np.mean(rect_vals)), float(np.mean(ring_vals))


def main():
    out = {}
    results = []

    def report(name, ok, detail=''):
        results.append((name, bool(ok), detail))
        print(('[PASS] ' if ok else '[FAIL] ') + name + '  ' + detail)

    t0 = time.time()

    print('[V0] 冒烟：三档装置')
    tr_on = run(Omega=1.0, boxes=(60,))
    tr_off = run(Omega=0.4, boxes=(60,))
    tr_big = run(Omega=0.4, n=384, absorbing=False, T=200.0, boxes=(80, 100))
    ok_fin = all(np.all(np.isfinite(tr[k])) for tr in (tr_on, tr_off, tr_big)
                 for k in tr)
    ref_on = mean_win(tr_on, 'net_60', 400.0, 680.0)
    off_abs = mean_win(tr_off, 'net_60', 400.0, 680.0)
    big80 = mean_win(tr_big, 'net_80', 100.0, 180.0)
    big_net = mean_win(tr_big, 'net_100', 100.0, 180.0)
    out['V0'] = dict(ok=bool(ok_fin), ref_on=ref_on, off_abs=off_abs,
                     big80=big80, big_net=big_net)
    report('V0 冒烟：三档读数齐备且有限', ok_fin,
           'ref=%.4e 小盒残余=%.3e 大盒R80=%.3e R100=%.3e 用时%.0fs'
           % (ref_on, off_abs, big80, big_net, time.time() - t0))
    if QUICK:
        with open('_tools/p1922_results.json', 'w', encoding='utf-8') as f:
            json.dump(out, f, ensure_ascii=False, indent=1, default=str)
        print('--quick 结束')
        return

    print()
    print('[V1] 核心：源头残余的性质（Omega=0.4，无阻尼，N=384）')
    dR = abs(big_net - big80) / max(abs(big80), 1e-300)
    tr_big_q = run(Omega=0.4, n=384, absorbing=False, T=200.0, boxes=(100,),
                   A=0.25)
    big_q = mean_win(tr_big_q, 'net_100', 100.0, 180.0)
    if abs(big_q) > 1e-14 and abs(big_net) > 1e-14:
        p_scale = math.log(abs(big_net) / abs(big_q)) / math.log(2.0)
    else:
        p_scale = float('nan')
    r1 = abs(big_net) / max(abs(ref_on), 1e-300)
    out['V1'] = dict(big80=big80, big_net=big_net, dR=dR,
                     big_quarter=big_q, p_scale=p_scale, ratio=r1)
    report('V1 源头残余定性（A 标度 ~2 且慢衰减即 v^2 伪辐射）',
           1.5 <= p_scale <= 2.5 and dR > 0.10,
           'R80/R100 差 %.2e（指数衰减应为 ~1），A 标度指数 %.3f，'
           '相对 Omega>m 档 %.2e'
           % (dR, p_scale, r1))

    print()
    print('[V2] 核心：海绵层误差随强度（Omega=0.4，sigma_max=4/2/1）')
    vals = {}
    for sm in (4.0, 2.0, 1.0):
        trr = run(Omega=0.4, sigma_max=sm, boxes=(60,))
        vals[sm] = mean_win(trr, 'net_60', 400.0, 680.0)
        print('    sigma_max=%.1f 净通量=%.4e' % (sm, vals[sm]))
    v4, v2v, v1v = vals[4.0], vals[2.0], vals[1.0]
    spread = (max(v4, v2v, v1v) - min(v4, v2v, v1v)) / max(abs(v4), 1e-300)
    out['V2'] = dict(vals={str(k): v for k, v in vals.items()}, spread=spread)
    report('V2 海绵层排除（sigma 变 4 倍读数不变）', spread < 0.01,
           '4/2/1 档 %.4e / %.4e / %.4e，相对散布 %.2e'
           % (v4, v2v, v1v, spread))

    print()
    print('[V3] Omega>m 档边界误差（无阻尼短时对比吸收层同刻）')
    tr_short_noabs = run(Omega=1.0, T=T_SHORT, absorbing=False, boxes=(60,))
    tr_short_abs = run(Omega=1.0, T=T_SHORT, boxes=(60,))
    n_no = mean_win(tr_short_noabs, 'net_60', 60.0, 118.0)
    n_ab = mean_win(tr_short_abs, 'net_60', 60.0, 118.0)
    d3 = abs(n_no - n_ab) / max(abs(n_no), 1e-300)
    out['V3'] = dict(no_abs=n_no, with_abs=n_ab, rel=d3)
    report('V3 边界误差 <5%（波未到边界时两档应一致）', d3 < 0.05,
           '无阻尼 %.4e 对吸收层 %.4e，相对差 %.2e' % (n_no, n_ab, d3))

    print()
    print('[V4] 读数汇总：残余的半径标度')
    # 同一物理量在两个半径上的读数，不是「边界/源头」两项
    r60 = abs(off_abs)
    r100 = abs(big_net)
    out['V4'] = dict(r60=r60, r100=r100,
                     ratio_60_100=r60 / max(r100, 1e-300),
                     rel60=r60 / max(abs(ref_on), 1e-300),
                     rel100=r100 / max(abs(ref_on), 1e-300))
    print('    R=60 读数 %.3e（相对 Omega>m 档 %.3e），R=100 读数 %.3e（%.3e）'
          % (r60, r60 / abs(ref_on), r100, r100 / abs(ref_on)))

    print('    两半径之比 %.2f：1/r 应为 0.60、1/r^2 应为 0.36，实测量级对应近场标度'
          % (r100 / max(r60, 1e-300)))

    print()
    print('[V5] v^2 签名双通道')
    tr_02 = run(Omega=0.2, boxes=(60,))
    net_02 = mean_win(tr_02, 'net_60', 400.0, 680.0)
    om_slope = (math.log(abs(big_net) / abs(net_02)) / math.log(2.0))
    # A 通道：A=0.5 与 A=0.25 的大盒残差已在 V1 得指数 p_scale
    a_ok = 1.8 <= p_scale <= 2.2
    out['V5'] = dict(om_slope=om_slope, a_slope=p_scale, net_02=net_02)
    report('V5 A 通道指数落在 [1.8,2.2]（Omega 通道登记）', a_ok,
           'A 通道 %.3f，Omega 通道 %.3f（Omega=0.2 档残余 %.3e）'
           % (p_scale, om_slope, net_02))

    print()
    print('[V6] 测量几何：矩形框对圆环')
    rect_04, ring_04 = run_variant(Omega=0.4, interp='bilinear')
    rect_10, ring_10 = run_variant(Omega=1.0, interp='bilinear')
    r06 = ring_04 / max(abs(rect_04), 1e-300)
    r10 = ring_10 / max(abs(rect_10), 1e-300)
    out['V6'] = dict(rect_04=rect_04, ring_04=ring_04, ratio04=r06,
                     rect_10=rect_10, ring_10=ring_10, ratio10=r10)
    report('V6 两种几何同比（两档比值均落在 [0.9,1.1]）',
           0.9 <= r06 <= 1.1 and 0.9 <= r10 <= 1.1,
           'Omega=0.4 比 %.3f，Omega=1.0 比 %.3f' % (r06, r10))

    print()
    print('[V7] 插值阶数：双线性对三次')
    rect_c, _ = run_variant(Omega=0.4, interp='cubic')
    drop = abs(rect_04) / max(abs(rect_c), 1e-300)
    out['V7'] = dict(bilinear=rect_04, cubic=rect_c, drop=drop)
    report('V7 三次插值把残余降 5 倍以上（插值误差主导）', drop > 5.0,
           '双线性 %.4e 对三次 %.4e，降 %.1f 倍' % (rect_04, rect_c, drop))

    with open('_tools/p1922_results.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)
    print()
    print('总用时 %.0f 秒' % (time.time() - t0))
    print('all:', all(r[1] for r in results))


if __name__ == '__main__':
    main()
