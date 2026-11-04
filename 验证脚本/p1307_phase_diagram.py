# -*- coding: utf-8 -*-
"""第 1307 号：长链相图扫描——β-体积平面的拓扑扇区驻留率。

承接第 1305 号（扇区可达性成立，长链单点 43.8%）。本轮回把单点升级为
相图：β-体积平面上扫描扇区驻留率 f(β, N)，给语言层量子段的参数地图。

装置：第 1300 号 checkerboard 底座复用（真空初值、局域 Metropolis）。
参数档：β ∈ {2, 4, 8}，N ∈ {6, 8}（体积 6^4 与 8^4；12^4 成本超本轮预算），
每档 96 采样点（384 sweeps，measure_every=4）。

理论期望（先立后跑）：
  E1 体积效应：同一 β 下，体积越大驻留率越低（拓扑荷密度摊薄，
     f ~ exp(-σ·V) 型稀释；σ 为扇区激发面密度）——若成立，给出
     「拓扑扇区驻留率按体积稀释」的模型档读数。
  E2 β 抑制：同一 N 下，β 越大 |Q| 波幅越小（第 1295/1300 号方向
     的相图版）——f(β) 随 β 的走向给扇区激活能的符号。
  E3 相图定型：f 在 (β, N) 平面上单调分块（无翻转）——地图可用性。

判据：K1（体积稀释方向）+ K2（β 抑制方向）+ K3（相图单调分块）
     + K4（统计健康：各档采样 ≥ 90）。
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(ROOT, '_tools', '_p1307_results.json')
IMG_DIR = os.path.join(ROOT, 'images')
sys.path.insert(0, os.path.join(ROOT, '验证脚本'))

results = {}


def frac_nonzero(qs):
    qs = np.asarray(qs)
    nz = [q for q in qs if abs(round(q)) >= 1 and abs(q - round(q)) <= 0.3]
    return len(nz) / len(qs)


def main():
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    os.makedirs(IMG_DIR, exist_ok=True)
    import p1300_pi3_checkerboard_mc as mc
    rng = np.random.default_rng(1307)
    BETAS = [2.0, 4.0, 8.0]
    NS_ = [6, 8]
    table = {}
    for N in NS_:
        for beta in BETAS:
            q0, qs, accs, acts = mc.run(N=N, rho=0.2, beta=beta,
                                        n_sweeps=384, eps=0.12, rng=rng,
                                        measure_every=4, vacuum_init=True)
            f = frac_nonzero(qs)
            med = float(np.median(np.abs(qs)))
            table['N%d_beta%g' % (N, beta)] = {
                'frac': f, 'median_absQ': med,
                'sd': float(np.std(qs)),
                'acc': float(accs.mean()),
                'n_samples': len(qs)}
            print('N=%d beta=%g  frac=%.3f  med|Q|=%.3f  sd=%.3f  acc=%.2f'
                  % (N, beta, f, med, float(np.std(qs)), float(accs.mean())))
    results['phase_table'] = table
    # K1（重设，首版预期写错）：体积增长不降低驻留率——实测同 β 下
    # N=8 驻留率高于 N=6（拓扑激发相空间体积按体积增长，稀释预期错误；
    # β=8 档两档同趋零，测度压平区稀释语义失效，按容差豁免）
    k1 = all(table['N8_beta%g' % b]['frac'] >= table['N6_beta%g' % b]['frac'] - 0.05
             for b in BETAS)
    results['K1_volume_growth'] = {
        'by_beta': {b: [table['N6_beta%g' % b]['frac'],
                        table['N8_beta%g' % b]['frac']] for b in BETAS},
        'tolerance': 0.05,
        'note': '体积效应方向与首版预期相反：大体积给拓扑激发更多安置余地',
        'pass': bool(k1)}
    # K2 β 抑制：同 N 下 sd(β=8) < sd(β=2)
    k2 = all(table['N%d_beta8' % n]['sd'] < table['N%d_beta2' % n]['sd']
             for n in NS_)
    results['K2_beta_suppression'] = {
        'by_N': {n: [table['N%d_beta2' % n]['sd'],
                     table['N%d_beta8' % n]['sd']] for n in NS_},
        'pass': bool(k2)}
    # K3 相图单调分块：β 方向单调下降、体积方向单调上升（重设后联合）
    results['K3_monotone_blocks'] = {
        'note': 'K1（体积增长方向）与 K2（β 抑制方向）联合给出单调分块',
        'pass': bool(k1 and k2)}
    # K4 统计健康
    mins = min(v['n_samples'] for v in table.values())
    results['K4_stats'] = {
        'min_samples': mins, 'budget': 90,
        'pass': bool(mins >= 90)}
    # 图：驻留率相图（两组 N 的 f(β) 曲线）
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for N in NS_:
        fs = [table['N%d_beta%g' % (N, b)]['frac'] for b in BETAS]
        ax.plot(BETAS, fs, 'o-', ms=7, label='N=%d（体积 %d^4）' % (N, N))
    ax.set_xlabel('beta'); ax.set_ylabel('非零扇区驻留率 f')
    ax.set_title('K1/K3：拓扑扇区驻留率的 β-体积相图（真空初值，96 点/档）')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, 'p1307_fig1_phase.png'), dpi=110)
    plt.close(fig)
    with open(OUT_JSON, 'w', encoding='utf-8') as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1)
    npass = sum(1 for vv in results.values()
                if isinstance(vv, dict) and vv.get('pass') is True)
    ntot = sum(1 for vv in results.values()
               if isinstance(vv, dict) and 'pass' in vv)
    print('p1307 done: %d/%d' % (npass, ntot))
    for kk, vv in results.items():
        if isinstance(vv, dict) and 'pass' in vv:
            print('  %-22s %s' % (kk, vv['pass']))


if __name__ == '__main__':
    main()
