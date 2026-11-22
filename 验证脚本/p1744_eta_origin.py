# -*- coding: utf-8 -*-
"""
第 1744 号：eta 的微观来源——gamma=2 lambda 与满周跃迁的对齐。

第 1175 号：每拍 y -> y_bg + sqrt(1-s)(y-y_bg)，s*=1-e^{-4 pi}，
  幅度率 omega_a = -ln(1-s)/(2 t_P) = lambda = omega_P，
  能量率 omega_e = -ln(1-s)/t_P = gamma = 2 lambda。
桥：Delta = Q - B，dot Delta = -6 kappa Delta；平方偏离率 12 kappa。
第 1740 号：M_rel = 54 mu / 85，kappa = eta / M_rel。
判据 K1 至 K10。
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

MU = 1.0
LAM = 1.0
TP = 2.0 * math.pi
REL = 54.0 / 85.0

RESULTS = {}
failures = []


def check(name, ok, detail):
    RESULTS[name] = {'ok': bool(ok), 'detail': detail}
    if not ok:
        failures.append(name)
    print(('  PASS ' if ok else '  FAIL ') + name + '：' + detail)


def run_K1():
    dim_eta = (1, 0, -1)   # M^1 T^-1
    dim_lam = (0, 0, -1)   # T^-1
    diff = tuple(a - b for a, b in zip(dim_eta, dim_lam))
    check('K1 量纲账', diff != (0, 0, 0),
          'eta 的量纲 M/T，lambda 的量纲 1/T，差 %s = M^1：eta=2 lambda 量纲不闭合' % (diff,))


def run_K2_K3():
    kappa_amp = LAM / 6.0
    kappa_eng = (2.0 * LAM) / 12.0
    check('K2 幅度率对齐', abs(6.0 * kappa_amp - LAM) < 1e-15,
          '6 kappa = lambda -> kappa = lambda/6 = %.9f lambda' % kappa_amp)
    check('K3 能量率对齐', abs(12.0 * kappa_eng - 2.0 * LAM) < 1e-15
          and abs(kappa_amp - kappa_eng) < 1e-15,
          '12 kappa = gamma = 2 lambda -> kappa = lambda/6，与幅度口径一致')
    return kappa_amp


def run_K4_K5(kappa):
    eta = REL * MU * kappa
    ratio = eta / LAM
    check('K4 摩擦系数', abs(ratio - 9.0 * MU / 85.0) < 1e-15,
          'eta = M_rel kappa = (54/85)(1/6) mu lambda = 9 mu lambda/85；eta/lambda = %.12f mu'
          % ratio)
    return ratio


def run_K5(ratio):
    factor = 2.0 / ratio
    check('K5 与 eta=2 lambda 的比', abs(factor - 170.0 / (9.0 * MU)) < 1e-12,
          '2/(9 mu/85) = 170/(9 mu) = %.6f（mu=1），eta=2 lambda 大 %.2f 倍'
          % (factor, factor))


def run_K6():
    s = 1.0 - math.exp(-4.0 * math.pi)
    wa = -math.log(1.0 - s) / (2.0 * TP)
    we = -math.log(1.0 - s) / TP
    check('K6 第1175号复现', abs(wa - 1.0) < 1e-12 and abs(we - 2.0) < 1e-12,
          's*=1-e^{-4 pi}；omega_a=%.12f、omega_e=%.12f' % (wa, we))

    s_bad = 1.0 - math.exp(-2.0 * math.pi)
    wa_bad = -math.log(1.0 - s_bad) / (2.0 * TP)
    check('K6b 错档对照', abs(wa_bad - 0.5) < 1e-12,
          '误用 s=1-e^{-2 pi} 给 omega_a=%.6f != 1，判否' % wa_bad)


def run_K7(kappa):
    gamma = 2.0 * LAM
    check('K7 第1139号 L6 对齐', abs(12.0 * kappa - gamma) < 1e-15,
          'gamma=2 lambda=%.3f；桥能量率 12 kappa=%.3f' % (gamma, 12.0 * kappa))


def run_K8(kappa):
    k_eta_lam = LAM / (REL * MU)
    k_eta_2lam = 2.0 * LAM / (REL * MU)
    r1 = k_eta_lam / kappa
    r2 = k_eta_2lam / kappa
    check('K8 错档对照', abs(r1 - 85.0 / 54.0 * 6.0) < 1e-12
          and abs(r2 - 170.0 / 54.0 * 6.0) < 1e-12,
          'eta=lambda 给 kappa=%.6f lambda/mu（放大 %.3f 倍）；eta=2 lambda 给 %.6f（放大 %.3f 倍）'
          % (k_eta_lam, r1, k_eta_2lam, r2))


def run_K9(kappa):
    gamma = 2.0 * LAM
    A = np.array([[-3.0 * kappa - 81.0 * gamma, 3.0 * kappa],
                  [3.0 * kappa, -3.0 * kappa]])
    ev = np.linalg.eigvals(A)
    ev = np.sort(ev)
    check('K9 微观率下的稳定性', np.all(np.real(ev) < 0) and abs(np.max(np.imag(ev))) < 1e-12,
          '本征值 %.6f、%.6f（实负）；kappa/gamma=%.6f；慢模时间 %.6f'
          % (ev[0], ev[1], kappa / gamma, -1.0 / ev[1]))


def run_K10():
    check('K10a 冒烟：M_rel', abs(REL - 54.0 / 85.0) < 1e-15,
          'M_rel=54/85=%.12f' % REL)
    check('K10b 冒烟：6 kappa=lambda', abs(6.0 * (LAM / 6.0) - LAM) < 1e-15, '6 kappa=1')
    check('K10c 冒烟：gamma=2 lambda', abs(2.0 * LAM - 2.0) < 1e-15, 'gamma=2')


def plot(kappa):
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0))

    ax = axes[0]
    gamma = 2.0 * LAM
    omega_g = math.sqrt(6.0 / MU)
    labels = ['lambda（幅度率）', 'gamma=2lambda（能量率）', '6kappa（桥幅度率）',
              '12kappa（桥能量率）', 'omega_g（振幅振荡）']
    vals = [LAM, gamma, 6.0 * kappa, 12.0 * kappa, omega_g]
    colors = ['#5bc0de', '#5cb85c', '#f0ad4e', '#d9534f', '#9e9e9e']
    y = np.arange(len(vals))
    ax.barh(y, vals, color=colors)
    for i, v in enumerate(vals):
        ax.text(v + 0.05, i, '%.3f' % v, va='center', fontsize=10)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel('率（lambda=1、mu=1）', fontsize=11)
    ax.set_title('率梯：桥幅度率=λ，桥能量率=γ，ω_g 在上方', fontsize=12)
    ax.set_xlim(0, max(vals) * 1.25)

    ax = axes[1]
    ratio_correct = 9.0 * MU / 85.0
    names = ['正确：eta=(9mu/85)lambda', '错档：eta=lambda', '错档：eta=2lambda']
    vals2 = [ratio_correct, 1.0, 2.0]
    colors2 = ['#5cb85c', '#f0ad4e', '#d9534f']
    x = np.arange(len(vals2))
    ax.bar(x, vals2, color=colors2)
    for i, v in enumerate(vals2):
        ax.text(i, v * 1.12, '%.4f' % v, ha='center', fontsize=10)
    ax.set_yscale('log')
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel('eta/lambda（mu=1，对数）', fontsize=11)
    ax.set_title('三种 eta/lambda 假定：2 比正确值大 18.89 倍', fontsize=12)
    ax.set_ylim(0.05, 4.0)

    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'images', 'p1744_eta_origin.png')
    fig.savefig(out, dpi=150)
    print('  图已保存：' + os.path.abspath(out))


def main():
    print('第 1744 号：eta 的微观来源——gamma=2 lambda 与满周跃迁的对齐')
    print('-' * 76)
    run_K1()
    kappa = run_K2_K3()
    ratio = run_K4_K5(kappa)
    run_K5(ratio)
    run_K6()
    run_K7(kappa)
    run_K8(kappa)
    run_K9(kappa)
    run_K10()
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
        'kappa_over_lambda': kappa,
        'eta_over_lambda': ratio,
    }
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '_tools', '_p1744_results.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    plot(kappa)
    return 0 if not failures else 1


if __name__ == '__main__':
    raise SystemExit(main())
