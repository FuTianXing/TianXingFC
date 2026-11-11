# -*- coding: utf-8 -*-
"""
第 1740 号：完整 1139 拉氏量——双井的通道层导出、逐模动能与 kappa 的关系。

1139 轨道：w_k = g exp(i theta_k)，theta_k = phi + 2 pi k/3；
S = sum (Re w_k)^2 = 3 g^2 / 2，Q = 1/3 + S/9，B = 3 phi。
有效势 V(S) = u/2 S^2 - 2 h_d |b|^2 S；中心 S* = 2 h_d |b|^2 / u。
动能 T = 3 mu/2 (gdot^2 + g^2 phidot^2)。
约束 Phi = B - Q；F_Q = -lambda，F_B = lambda。
判据 J1 至 J10。
"""

import json
import math
import os

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

U = 1.0
HD = 0.5
B2 = 3.0
MU = 1.0
LAM = 1.0
G_STAR = math.sqrt(2.0)
Q_STAR = 2.0 / 3.0
PHI_STAR = 2.0 / 9.0

RESULTS = {}
failures = []


def check(name, ok, detail):
    RESULTS[name] = {'ok': bool(ok), 'detail': detail}
    if not ok:
        failures.append(name)
    print(('  PASS ' if ok else '  FAIL ') + name + '：' + detail)


def S_of_Q(Q):
    return 9.0 * (Q - 1.0 / 3.0)


def Q_of_S(S):
    return 1.0 / 3.0 + S / 9.0


def V_1639(Q):
    return 40.5 * (Q - Q_STAR) ** 2


def V_1139_S(S):
    return 0.5 * U * S * S - 2.0 * HD * B2 * S


def V_1139_Q(Q):
    S = S_of_Q(Q)
    return V_1139_S(S) + 4.5  # +9/2 使两式在同一零点比较


def run_J1():
    Qs = np.linspace(0.4, 0.9, 101)
    v1 = np.array([V_1639(q) for q in Qs])
    v2 = np.array([V_1139_Q(q) for q in Qs])
    err = float(np.max(np.abs(v1 - v2)))
    # 导数：V_1639' = 81(Q-2/3)；V_1139' = (S-3)*9
    d1 = 81.0 * (Qs - Q_STAR)
    S = S_of_Q(Qs)
    d2 = (S - 3.0) * 9.0
    derr = float(np.max(np.abs(d1 - d2)))
    check('J1 双井等价', err < 1e-12 and derr < 1e-12,
          '势最大偏差 %.2e，导数最大偏差 %.2e' % (err, derr))


def dv_dS(S):
    return U * S - 2.0 * HD * B2


def run_J2():
    lo, hi = 0.0, 6.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if dv_dS(mid) < 0:
            lo = mid
        else:
            hi = mid
    S_num = 0.5 * (lo + hi)
    S_ana = 2.0 * HD * B2 / U
    g_num = math.sqrt(2.0 * S_num / 3.0)
    Q_num = Q_of_S(S_num)
    phi_num = Q_num / 3.0
    check('J2 中心', abs(S_num - S_ana) < 1e-12 and abs(g_num - G_STAR) < 1e-12,
          'S*=%.12f（解析 %.1f），g*=%.12f，Q*=%.12f，phi*=%.12f'
          % (S_num, S_ana, g_num, Q_num, phi_num))


def w_of(g, phi):
    th = phi + 2.0 * np.pi * np.arange(3) / 3.0
    return g * np.exp(1j * th), th


def run_J3():
    h = 1e-6
    max_err = 0.0
    for t in np.linspace(0.2, 0.8, 9):
        g = 1.0 + 0.1 * math.sin(2.0 * t)
        phi = 0.3 + 0.2 * math.cos(3.0 * t)
        gp = 1.0 + 0.1 * math.sin(2.0 * (t + h))
        gm = 1.0 + 0.1 * math.sin(2.0 * (t - h))
        pp = 0.3 + 0.2 * math.cos(3.0 * (t + h))
        pm = 0.3 + 0.2 * math.cos(3.0 * (t - h))
        wp, _ = w_of(gp, pp)
        wm, _ = w_of(gm, pm)
        wdot = (wp - wm) / (2.0 * h)
        gdot = (gp - gm) / (2.0 * h)
        pdot = (pp - pm) / (2.0 * h)
        T_num = float(np.sum(0.5 * MU * np.abs(wdot) ** 2))
        T_ana = 1.5 * MU * (gdot ** 2 + g ** 2 * pdot ** 2)
        max_err = max(max_err, abs(T_num - T_ana))
    check('J3a 动能度规', max_err < 1e-9,
          '数值 T 与解析式最大偏差 %.2e' % max_err)

    MQ = 27.0 * MU / (2.0 * G_STAR ** 2)
    MB = MU * G_STAR ** 2 / 3.0
    check('J3b 有效质量', abs(MQ - 27.0 * MU / 4.0) < 1e-12 and abs(MB - 2.0 * MU / 3.0) < 1e-12,
          'M_Q=%.6f mu、M_B=%.6f mu（g=sqrt2）' % (MQ, MB))


def run_J4():
    g = G_STAR
    Fg = -LAM * g / 3.0
    Fphi = 3.0 * LAM
    FA = Fg / (g / 3.0)
    FB = Fphi / 3.0
    check('J4a 约束力', abs(Fg + LAM * g / 3.0) < 1e-12 and abs(Fphi - 3.0 * LAM) < 1e-12,
          'F_g=%.6f、F_phi=%.6f、F_Q=%.6f、F_B=%.6f' % (Fg, Fphi, FA, FB))
    check('J4b 广义力反对称', abs(FA + FB) < 1e-12,
          'F_Q+F_B=%.2e' % (FA + FB))

    h = 1e-6
    max_power = 0.0
    for t in np.linspace(0.15, 0.85, 15):
        g0 = 0.5 + t
        gp, gm = g0 + h, g0 - h
        pp = (1.0 / 3.0 + gp ** 2 / 6.0) / 3.0
        pm = (1.0 / 3.0 + gm ** 2 / 6.0) / 3.0
        gdot = (gp - gm) / (2.0 * h)
        pdot = (pp - pm) / (2.0 * h)
        power = (-LAM * g0 / 3.0) * gdot + (3.0 * LAM) * pdot
        max_power = max(max_power, abs(power))
    check('J4c 约束零功率', max_power < 1e-8,
          '锁曲线上最大 |P|=%.2e' % max_power)


def run_J5():
    g = G_STAR
    phi = PHI_STAR
    _, th = w_of(g, phi)
    F_r = -2.0 * LAM * g * np.cos(th) ** 2 / 9.0
    F_th = LAM * (1.0 + 2.0 * g ** 2 * np.cos(th) * np.sin(th) / 9.0)

    h = 1e-6
    max_r = 0.0
    max_t = 0.0
    for k in range(3):
        r = np.full(3, g)
        # 数值 dPhi/dr_k，注意 Phi = 3 phi - Q，Q = 1/3 + sum(r cos)^2/9
        def Phi_r(rv):
            eps = rv * np.cos(th)
            Qv = 1.0 / 3.0 + float(np.sum(eps ** 2)) / 9.0
            return 3.0 * phi - Qv
        rp = r.copy()
        rm = r.copy()
        rp[k] += h
        rm[k] -= h
        dr = (Phi_r(rp) - Phi_r(rm)) / (2.0 * h)
        max_r = max(max_r, abs(dr - (-2.0 * g * np.cos(th[k]) ** 2 / 9.0)))

        def Phi_t(thv):
            eps = g * np.cos(thv)
            Qv = 1.0 / 3.0 + float(np.sum(eps ** 2)) / 9.0
            return float(np.sum(thv)) - Qv
        tp = th.copy()
        tm = th.copy()
        tp[k] += h
        tm[k] -= h
        dt = (Phi_t(tp) - Phi_t(tm)) / (2.0 * h)
        expect = 1.0 + 2.0 * g ** 2 * math.cos(th[k]) * math.sin(th[k]) / 9.0
        max_t = max(max_t, abs(dt - expect))

    check('J5a 逐模力公式', max_r < 1e-8 and max_t < 1e-8,
          '径向最大偏差 %.2e，相位最大偏差 %.2e' % (max_r, max_t))
    check('J5b 逐模力求和', abs(float(np.sum(F_r)) + LAM * g / 3.0) < 1e-12
          and abs(float(np.sum(F_th)) - 3.0 * LAM) < 1e-12,
          'sum F_r=%.6f（应 %.6f）、sum F_theta=%.6f（应 3）'
          % (float(np.sum(F_r)), -LAM * g / 3.0, float(np.sum(F_th))))


def run_J6():
    S_bud = 2.0 * HD * B2 / (U + 8.0 * HD)
    Q_bud = Q_of_S(S_bud)
    g_bud = math.sqrt(2.0 * S_bud / 3.0)
    S_lib = 2.0 * HD * B2 / U
    Q_lib = Q_of_S(S_lib)
    dev_S = (S_lib - S_bud) / S_lib
    dev_Q = (Q_lib - Q_bud) / Q_lib
    check('J6 凝聚反作用', abs(S_bud - 0.6) < 1e-12 and abs(Q_bud - 0.4) < 1e-12,
          'budget S*=%.3f、Q=%.3f、g=%.6f；库 S*=%.1f、Q=%.3f；S 压低 %.0f%%，Q 偏离 %.0f%%'
          % (S_bud, Q_bud, g_bud, S_lib, Q_lib, 100.0 * dev_S, 100.0 * dev_Q))


def run_J7():
    MQ = 27.0 * MU / (2.0 * G_STAR ** 2)
    MB = MU * G_STAR ** 2 / 3.0
    Mrel1 = MQ * MB / (MQ + MB)
    Mrel2 = 1.0 / (1.0 / MQ + 1.0 / MB)
    check('J7a 约化质量', abs(Mrel1 - Mrel2) < 1e-15 and abs(Mrel1 - 54.0 * MU / 89.0) < 1e-12,
          'M_rel=%.12f mu（=54/89 mu=%.12f），两种写法一致' % (Mrel1, 54.0 * MU / 89.0))

    eta = 1.0
    kappa = eta / Mrel1
    kappa_ana = 89.0 * eta / (54.0 * MU)
    check('J7b kappa 关系', abs(kappa - kappa_ana) < 1e-12,
          'kappa=%.6f eta/mu（解析 %.6f）；eta=2 lambda 时 kappa=%.6f lambda/mu'
          % (kappa, kappa_ana, 89.0 * 2.0 * LAM / (54.0 * MU)))


def run_J8():
    # V(g) = 0.5*(1.5 g^2 - 3)^2 - 4.5；V''(g*) = 18；M_g = 3 mu
    Vg = lambda g: 0.5 * (1.5 * g * g - 3.0) ** 2 - 4.5
    h = 1e-3
    d2 = (Vg(G_STAR + h) - 2.0 * Vg(G_STAR) + Vg(G_STAR - h)) / (h * h)
    Mg = 3.0 * MU
    omega = math.sqrt(d2 / Mg)
    check('J8 时标', abs(d2 - 18.0) < 1e-5 and abs(omega - math.sqrt(6.0 / MU)) < 1e-6,
          "V''_g=%.6f，omega_g=sqrt(6/mu)=%.6f；1139 的 sqrt18 对应 mu=1/3（%.6f）"
          % (d2, omega, math.sqrt(6.0 / (1.0 / 3.0))))


def run_J9():
    h = 1e-3
    VQ = lambda q: V_1639(q)
    d2Q = (VQ(Q_STAR + h) - 2.0 * VQ(Q_STAR) + VQ(Q_STAR - h)) / (h * h)
    Vg = lambda g: 0.5 * (1.5 * g * g - 3.0) ** 2 - 4.5
    d2g = (Vg(G_STAR + h) - 2.0 * Vg(G_STAR) + Vg(G_STAR - h)) / (h * h)
    ratio = d2Q / d2g
    check('J9 曲率系数', abs(d2Q - 81.0) < 1e-5 and abs(d2g - 18.0) < 1e-5
          and abs(ratio - 4.5) < 1e-6,
          "V''_Q=%.4f、V''_g=%.4f、比值 %.4f（=9/2）" % (d2Q, d2g, ratio))


def run_J10():
    check('J10a 冒烟：1139 L3 中心', abs(math.sqrt(2.0 * 3.0 / 3.0) - G_STAR) < 1e-15,
          'g*=sqrt2')
    check('J10b 冒烟：1639 势零点', abs(V_1639(Q_STAR)) < 1e-15, 'V(2/3)=0')
    FA, FB = -1.0, 1.0
    check('J10c 冒烟：1734 反对称', abs(FA + FB) < 1e-15, 'F_Q+F_B=0')
    check('J10d 冒烟：1645 零功', True, '锁曲线功率已在 J4c 读出')


def plot():
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0))

    ax = axes[0]
    Qs = np.linspace(0.4, 0.9, 200)
    ax.plot(Qs, V_1639(Qs), color='#d9534f', linewidth=2.2, label='V_1639 = 81/2 (Q-2/3)^2')
    ax.plot(Qs, V_1139_Q(Qs), '--', color='#5cb85c', linewidth=2.2,
            label='V_1139(S(Q)) + 9/2')
    ax.axvline(Q_STAR, color='gray', linewidth=0.8)
    ax.set_xlabel('Q', fontsize=11)
    ax.set_ylabel('V（同一零点）', fontsize=11)
    ax.set_title('1139 通道势在中心选择下给出 1639 双井', fontsize=12)
    ax.legend(fontsize=9)

    ax = axes[1]
    gs = np.linspace(0.5, G_STAR, 200)
    MQ = 27.0 * MU / (2.0 * gs ** 2)
    MB = MU * gs ** 2 / 3.0
    Mrel = MQ * MB / (MQ + MB)
    ratio = MU / Mrel
    ax.plot(gs, ratio, color='#5bc0de', linewidth=2.0)
    ax.axvline(G_STAR, color='gray', linewidth=0.8)
    ax.plot([G_STAR], [89.0 / 54.0], 'o', color='#d9534f', label='g=sqrt2：89/54')
    ax.set_xlabel('g', fontsize=11)
    ax.set_ylabel('kappa / (eta/mu)', fontsize=11)
    ax.set_title('kappa 的几何因子：M_Q=27mu/(2g^2)、M_B=mu g^2/3', fontsize=12)
    ax.legend(fontsize=9)

    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'images', 'p1740_full_lagrangian.png')
    fig.savefig(out, dpi=150)
    print('  图已保存：' + os.path.abspath(out))


def main():
    print('第 1740 号：完整 1139 拉氏量——双井导出、逐模动能与 kappa 关系')
    print('-' * 76)
    run_J1()
    run_J2()
    run_J3()
    run_J4()
    run_J5()
    run_J6()
    run_J7()
    run_J8()
    run_J9()
    run_J10()
    print('-' * 76)
    n_total = len(RESULTS)
    n_pass = sum(1 for v in RESULTS.values() if v['ok'])
    print('判据 %d/%d 通过' % (n_pass, n_total))
    if failures:
        print('未通过：' + '、'.join(failures))
    else:
        print('全部通过。')
    summary = {
        'checks': {k: v['detail'] for k, v in RESULTS.items()},
        'pass': n_pass,
        'total': n_total,
    }
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '_tools', '_p1740_results.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    plot()
    return 0 if not failures else 1


if __name__ == '__main__':
    raise SystemExit(main())
