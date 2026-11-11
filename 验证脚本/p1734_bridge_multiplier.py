# -*- coding: utf-8 -*-
"""
第 1734 号：桥的逐模约束力与交换对称的约束层起源。

三模系统 w_k = s_k exp(i theta_k)，份额 s_k=(1+g cos theta_k)/3，
相位 theta_k=phi+2 pi k/3；两侧读数 A=sum s_k^2、B=sum theta_k=3 phi。
约束 Phi=B-cA，乘子 lambda：
  F_sk = -2 c lambda s_k,  F_thk = lambda
  F_A = -c lambda,        F_B = lambda
交换反对称 F_A=-F_B 当且仅当 c=1。
判据 H1 至 H10。
"""

import json
import os

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

RESULTS = {}
failures = []


def check(name, ok, detail):
    RESULTS[name] = {'ok': bool(ok), 'detail': detail}
    if not ok:
        failures.append(name)
    print(('  PASS ' if ok else '  FAIL ') + name + '：' + detail)


def orbit(g, phi):
    th = phi + 2.0 * np.pi * np.arange(3) / 3.0
    s = (1.0 + g * np.cos(th)) / 3.0
    return s, th


def A_of(s):
    return float(np.sum(s * s))


def B_of(th):
    return float(np.sum(th))


def Phi(s, th, c):
    return B_of(th) - c * A_of(s)


def per_mode_forces(s, c, lam):
    return -2.0 * c * lam * s, np.full(3, lam)


def reduced_forces(g, phi, c, lam):
    s, th = orbit(g, phi)
    Fs, Fth = per_mode_forces(s, c, lam)
    Fg = float(np.sum(Fs * np.cos(th) / 3.0))
    Fphi = float(np.sum(Fth))
    return Fg, Fphi, Fs, Fth, s, th


def num_dPhi_ds(s, th, c, k, h=1e-6):
    sp = s.copy()
    sm = s.copy()
    sp[k] += h
    sm[k] -= h
    return (Phi(sp, th, c) - Phi(sm, th, c)) / (2.0 * h)


def num_dPhi_dth(s, th, c, k, h=1e-6):
    tp = th.copy()
    tm = th.copy()
    tp[k] += h
    tm[k] -= h
    return (Phi(s, tp, c) - Phi(s, tm, c)) / (2.0 * h)


def run_H1_H3():
    lam = 1.0
    c = 1.0
    err_s = 0.0
    err_th = 0.0
    for g in [0.5, 1.0, np.sqrt(2.0)]:
        s, th = orbit(g, 2.0 / 9.0)
        Fs, Fth = per_mode_forces(s, c, lam)
        for k in range(3):
            err_s = max(err_s, abs(num_dPhi_ds(s, th, c, k) - Fs[k] / lam * lam))
            err_th = max(err_th, abs(num_dPhi_dth(s, th, c, k) - Fth[k]))
    check('H1 逐模力分布', err_s < 1e-8 and err_th < 1e-8,
          '径向最大偏差 %.2e，相位最大偏差 %.2e' % (err_s, err_th))

    err_g = 0.0
    err_phi = 0.0
    for g in [0.5, 1.0, np.sqrt(2.0)]:
        Fg, Fphi, _, _, _, _ = reduced_forces(g, 2.0 / 9.0, c, lam)
        err_g = max(err_g, abs(Fg - (-c * lam * g / 3.0)))
        err_phi = max(err_phi, abs(Fphi - 3.0 * lam))
    check('H2 约化力', err_g < 1e-8 and err_phi < 1e-12,
          'F_g 偏差 %.2e，F_phi 偏差 %.2e' % (err_g, err_phi))

    g = np.sqrt(2.0)
    Fg, Fphi, _, _, _, _ = reduced_forces(g, 2.0 / 9.0, c, lam)
    FA = Fg / (g / 3.0)
    FB = Fphi / 3.0
    check('H3 广义力与反对称', abs(FA + FB) < 1e-12 and abs(FA + lam) < 1e-12,
          'F_A=%.12f、F_B=%.12f、残差 %.2e' % (FA, FB, abs(FA + FB)))
    return FA, FB


def run_H4():
    lam = 1.0
    g = np.sqrt(2.0)
    rows = []
    for c in [0.5, 1.0, 2.0]:
        Fg, Fphi, _, _, _, _ = reduced_forces(g, 2.0 / 9.0, c, lam)
        FA = Fg / (g / 3.0)
        FB = Fphi / 3.0
        res = abs(FA + FB)
        expect = abs(1.0 - c) * lam
        rows.append((c, FA, FB, res, expect))
        ok = abs(res - expect) < 1e-12
        check('H4%c 系数 c=%.1f' % ('abc'[[0.5, 1.0, 2.0].index(c)], c), ok,
              'F_A=%.3f、F_B=%.3f、残差 %.3f（预期 %.3f）' % (FA, FB, res, expect))
    return rows


def run_H5():
    lam = 1.0
    c = 1.0
    g = np.sqrt(2.0)
    phi = 2.0 / 9.0
    s, th = orbit(g, phi)
    Fs, Fth = per_mode_forces(s, c, lam)
    s2, th2 = orbit(g, phi + 2.0 * np.pi / 3.0)
    Fs2, Fth2 = per_mode_forces(s2, c, lam)
    perm_err = float(np.max(np.abs(Fs2 - np.roll(Fs, -1))))
    phase_err = float(np.max(np.abs(Fth2 - Fth)))
    check('H5a Z3 协变', perm_err < 1e-14 and phase_err < 1e-15,
          '径向置换残差 %.2e、相位力残差 %.2e' % (perm_err, phase_err))

    eps = 0.1
    Fs_pref = Fs.copy()
    Fs_pref[0] -= eps * lam
    Fs2_pref = Fs2.copy()
    Fs2_pref[0] -= eps * lam
    cov_err = float(np.max(np.abs(Fs2_pref - np.roll(Fs_pref, -1))))
    check('H5b 偏向一个模的负对照', cov_err > 1e-3,
          '偏向约束的协变残差 %.3f（=eps*lambda 量级）' % cov_err)


def run_H6():
    lam = 1.0
    c = 1.0
    n = 401
    t = np.linspace(0.0, 1.0, n)
    gs = 0.5 + t  # 0.5 -> 1.5
    phis = c * (1.0 / 3.0 + gs ** 2 / 6.0) / 3.0
    h = 1e-6
    max_power = 0.0
    for i in range(2, n - 2):
        gp = 0.5 + (t[i] + h)
        gm = 0.5 + (t[i] - h)
        phi_p = c * (1.0 / 3.0 + gp ** 2 / 6.0) / 3.0
        phi_m = c * (1.0 / 3.0 + gm ** 2 / 6.0) / 3.0
        sp, thp = orbit(gp, phi_p)
        sm, thm = orbit(gm, phi_m)
        s0, th0 = orbit(gs[i], phis[i])
        sdot = (sp - sm) / (2.0 * h)
        thdot = (thp - thm) / (2.0 * h)
        Fs, Fth = per_mode_forces(s0, c, lam)
        power = float(np.sum(Fs * sdot) + np.sum(Fth * thdot))
        max_power = max(max_power, abs(power))
    check('H6 约束零净功', max_power < 1e-8,
          '约束路径上最大 |P|=%.2e' % max_power)


def run_H7():
    lam = 1.0
    c = 1.0
    g = np.sqrt(2.0)
    phi = 2.0 / 9.0
    s, th = orbit(g, phi)
    Fs, Fth = per_mode_forces(s, c, lam)
    F = np.concatenate([Fs, Fth])
    h = 1e-6
    max_dir = 0.0
    rng = np.random.default_rng(20261112)
    for _ in range(20):
        d = rng.normal(size=6)
        d /= np.linalg.norm(d)
        qp_s = s + h * d[:3]
        qm_s = s - h * d[:3]
        qp_th = th + h * d[3:]
        qm_th = th - h * d[3:]
        deriv = (Phi(qp_s, qp_th, c) - Phi(qm_s, qm_th, c)) / (2.0 * h)
        max_dir = max(max_dir, abs(float(np.dot(F, d)) - lam * deriv))
    check('H7a 约束力为约束梯度', max_dir < 1e-8,
          '20 个随机方向的最大偏差 %.2e' % max_dir)

    # 约束面切向零功：F 与任意切向 t（grad Phi · t = 0）正交
    grad = np.concatenate([-2.0 * c * lam * s, np.full(3, lam)])
    Fvec = np.concatenate([Fs, Fth])
    rng2 = np.random.default_rng(1734)
    max_tan = 0.0
    for _ in range(20):
        v = rng2.normal(size=6)
        t = v - (float(np.dot(v, grad)) / float(np.dot(grad, grad))) * grad
        max_tan = max(max_tan, abs(float(np.dot(Fvec, t))))
    check('H7b 约束面切向零功', max_tan < 1e-12,
          '20 个切向的最大 |F·t|=%.2e' % max_tan)


def run_H8():
    kappa = 1.0
    dt = 1e-3
    n = 5000
    a, b = 0.8, 0.5
    v0 = 0.5 * (a - b) ** 2
    max_asym = 0.0
    for _ in range(n):
        J = kappa * (a - b)
        da = -3.0 * J
        db = 3.0 * J
        max_asym = max(max_asym, abs(da + db))
        a += dt * da
        b += dt * db
    v1 = 0.5 * (a - b) ** 2
    check('H8 耗散桥流', max_asym < 1e-15 and v1 / v0 < 1e-3,
          'dA+dB 最大 %.2e；V 末/初=%.2e' % (max_asym, v1 / v0))


def run_H9():
    lam = 1.0
    g = np.sqrt(2.0)
    out = []
    for c in [0.5, 2.0]:
        Fg, Fphi, _, _, _, _ = reduced_forces(g, 2.0 / 9.0, c, lam)
        FA = Fg / (g / 3.0)
        FB = Fphi / 3.0
        out.append((c, FA, FB))
        check('H9 c=%.1f 负对照' % c, abs(FA + FB) > 1e-3,
              'F_A=%.3f、F_B=%.3f，F_A+F_B=%.3f；不动点 %s'
              % (FA, FB, FA + FB, 'A=2B' if c == 0.5 else 'B=2A'))
    return out


def run_H10():
    h_ex = 1.0
    g = np.sqrt(2.0)
    phi = 2.0 / 9.0
    th = phi + 2.0 * np.pi * np.arange(3) / 3.0
    e_ex = -2.0 * h_ex * g * float(np.sum(np.cos(th)))
    check('H10a 冒烟：第1139号 L1 交换能零', abs(e_ex) < 1e-14,
          'E_ex=%.2e' % e_ex)

    a, b = 0.8, 0.5
    J1 = 1.0 * (a - b)
    J2 = 1.0 * (b - a)
    check('H10b 冒烟：桥流奇性', abs(J1 + J2) < 1e-15,
          'J(A,B)+J(B,A)=%.2e' % (J1 + J2))

    c = 1.0
    lam = 1.0
    s, th = orbit(g, phi)
    Fs, Fth = per_mode_forces(s, c, lam)
    # 约束面上的速度：phi=cA/3 的参数化在 g=sqrt2 处的切向
    h = 1e-6
    gp, gm = g + h, g - h
    phip = c * (1.0 / 3.0 + gp ** 2 / 6.0) / 3.0
    phim = c * (1.0 / 3.0 + gm ** 2 / 6.0) / 3.0
    sp, thp = orbit(gp, phip)
    sm, thm = orbit(gm, phim)
    sdot = (sp - sm) / (2.0 * h)
    thdot = (thp - thm) / (2.0 * h)
    power = float(np.sum(Fs * sdot) + np.sum(Fth * thdot))
    check('H10c 冒烟：第1645号硬约束零功', abs(power) < 1e-8,
          'P=%.2e' % power)


def plot(rows, neg):
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0))

    ax = axes[0]
    g = np.sqrt(2.0)
    phi = 2.0 / 9.0
    s, th = orbit(g, phi)
    lam = 1.0
    c = 1.0
    Fs, Fth = per_mode_forces(s, c, lam)
    x = np.arange(3)
    width = 0.36
    ax.bar(x - width / 2, Fs, width, color='#5bc0de', label='径向力 F_s')
    ax.bar(x + width / 2, Fth, width, color='#f0ad4e', label='相位力 F_theta')
    ax.set_xticks(x)
    ax.set_xticklabels(['k=0', 'k=1', 'k=2'])
    ax.axhline(0.0, color='gray', linewidth=0.8)
    ax.set_ylabel('力（lambda=1）')
    ax.set_title('逐模约束力：径向按份额加权，相位均分', fontsize=12)
    ax.legend(fontsize=9)

    ax = axes[1]
    cs = [r[0] for r in rows]
    res = [r[3] for r in rows]
    expect = [r[4] for r in rows]
    ax.plot(cs, res, 'o-', color='#d9534f', label='实测残差')
    ax.plot(cs, expect, 's--', color='#5cb85c', label='解析 |1-c| lambda')
    ax.axvline(1.0, color='gray', linewidth=0.8)
    ax.set_xlabel('两侧系数比 c', fontsize=11)
    ax.set_ylabel('|F_A + F_B|', fontsize=11)
    ax.set_title('交换反对称只在 c=1（差形式）成立', fontsize=12)
    ax.legend(fontsize=9)
    ax.set_xticks(cs)

    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'images', 'p1734_bridge_multiplier.png')
    fig.savefig(out, dpi=150)
    print('  图已保存：' + os.path.abspath(out))


def main():
    print('第 1734 号：桥的逐模约束力与交换对称的约束层起源')
    print('-' * 76)
    run_H1_H3()
    rows = run_H4()
    run_H5()
    run_H6()
    run_H7()
    run_H8()
    neg = run_H9()
    run_H10()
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
        'coeff_scan': rows,
        'negative': neg,
    }
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '_tools', '_p1734_results.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    plot(rows, neg)
    return 0 if not failures else 1


if __name__ == '__main__':
    raise SystemExit(main())
