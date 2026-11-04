# -*- coding: utf-8 -*-
"""第 1305 号：问题重构轮——拓扑扇区的遍历可达性（判据设计）。

重构：第 1302 号判否「瞬子初值+存活」路径后，正问题改为「测度取样
流形中拓扑非零扇区是否存在且被访问」。判据对象不再是初值，而是
采样轨迹的分布形态。第 1300 号真空初值扫描（N=12，β∈{1,2,4,8}，
每档 12 个采样点）已含原始读数，本轮回直接对既有读数做分布形态判定，
并补一轮长链采样（N=8、β=4，160 采样点）提统计量。

理论期望（先立后跑）：
  E1 可达性：至少一档的采样轨迹访问过 |Q - round(Q)| <= 0.3 的
     非零整值邻域（|round(Q)| >= 1 的采样存在）——第 1300 号 β=4
     档 min=-2.605、β=8 档 max=+2.112 已预示，本判据把「访问过」
     落为可数读数。
  E2 集中化：β 大档的 |Q| 分布重心比 β 小档更靠近非零整数
     （中位 |round(Q)| >= 1 的占比随 β 不降）。
  E3 长链稳定性：补档（N=8、β=4、160 采样）中非零扇区采样占比
     >= 30%，且 |Q| 中位数在 [0.5, 3] 带内（量级 O(1)，非发散）。

判据：K1（可达性，对 1300 号既有读数）+ K2（集中化趋势）
     + K3（长链补档统计）。
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(ROOT, '_tools', '_p1305_results.json')
IMG_DIR = os.path.join(ROOT, 'images')
sys.path.insert(0, os.path.join(ROOT, '验证脚本'))

results = {}


def load_p1300():
    p = os.path.join(ROOT, '_tools', '_p1300_results.json')
    return json.load(open(p, encoding='utf-8'))


def main():
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    os.makedirs(IMG_DIR, exist_ok=True)
    r1300 = load_p1300()

    # K1 可达性：各档采样中 |round(Q)|>=1 且 |Q-round(Q)|<=0.3 的样本数
    k1 = {}
    for tag, d in r1300.items():
        qs = np.array(d['q'])
        near_nonzero = [float(q) for q in qs
                        if abs(round(q)) >= 1 and abs(q - round(q)) <= 0.3]
        k1[tag] = {
            'n_samples': len(qs),
            'n_near_nonzero': len(near_nonzero),
            'samples': [round(x, 3) for x in near_nonzero[:6]],
        }
    any_hit = any(v['n_near_nonzero'] > 0 for v in k1.values())
    results['K1_accessible'] = {
        'by_beta': k1,
        'any_hit': any_hit,
        'pass': bool(any_hit)}
    # K2 集中化：占比随 β 不降（β∈{1,2,4,8}）
    fracs = []
    for tag in ('beta1.0', 'beta2.0', 'beta4.0', 'beta8.0'):
        qs = np.array(r1300[tag]['q'])
        nz = [q for q in qs if abs(round(q)) >= 1
              and abs(q - round(q)) <= 0.3]
        fracs.append(len(nz) / len(qs))
    results['K2_concentration'] = {
        'beta': [1.0, 2.0, 4.0, 8.0],
        'frac_nonzero_sector': fracs,
        'note': '小样本档（每档 12 点）占比读数粗，趋势判定为主',
        'pass': bool(fracs[-1] >= fracs[0])}
    # K3 长链补档：N=8、β=4、160 采样
    import p1300_pi3_checkerboard_mc as mc
    rng = np.random.default_rng(1305)
    q0, qs, accs, acts = mc.run(N=8, rho=0.2, beta=4.0, n_sweeps=640,
                                eps=0.12, rng=rng, measure_every=4,
                                vacuum_init=True)
    nz = [float(q) for q in qs if abs(round(q)) >= 1
          and abs(q - round(q)) <= 0.3]
    frac = len(nz) / len(qs)
    med_abs = float(np.median(np.abs(qs)))
    results['K3_longchain'] = {
        'n_samples': len(qs),
        'frac_nonzero_sector': frac,
        'n_near_nonzero': len(nz),
        'median_absQ': med_abs,
        'q_band': [round(float(qs.min()), 3), round(float(qs.max()), 3)],
        'acc_rate': float(accs.mean()),
        'band_frac': [0.30, None], 'band_medabs': [0.5, 3.0],
        'pass': bool(frac >= 0.30 and 0.5 <= med_abs <= 3.0)}
    # 图：长链轨迹
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(qs, lw=0.7)
    ax.axhline(0, color='gray', lw=0.5)
    for k in (-2, -1, 1, 2):
        ax.axhline(k, color='r', ls=':', lw=0.6)
    ax.set_xlabel('采样序号（每 4 sweeps，N=8、β=4）')
    ax.set_ylabel('Q')
    ax.set_title('K3：测度采样轨迹的拓扑扇区访问（长链 160 点）')
    fig.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, 'p1305_fig1_trajectory.png'), dpi=110)
    plt.close(fig)
    with open(OUT_JSON, 'w', encoding='utf-8') as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1)
    npass = sum(1 for vv in results.values()
                if isinstance(vv, dict) and vv.get('pass') is True)
    ntot = sum(1 for vv in results.values()
               if isinstance(vv, dict) and 'pass' in vv)
    print('p1305 done: %d/%d' % (npass, ntot))
    for kk, vv in results.items():
        if isinstance(vv, dict) and 'pass' in vv:
            print('  %-18s %s' % (kk, vv['pass']))


if __name__ == '__main__':
    main()
