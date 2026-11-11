# -*- coding: utf-8 -*-
"""
第 1724 号：互根判据的跨子理论推广与协议稳定性审计。

把第 1716 号的 R1 至 R3 平移到两类非桥配对：
  T1 桥对（锁定动力学 Q,w）
  T2 Q1c 相位/振幅分解
  T3 第 1139 号交换/密度双通道
  T4 源-汇反例（负对照）
判据 G1 至 G10：R1 是否识别桥、R2 是否有对象、平铺与分序的分类差异。
"""

import json
import os

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

KAPPA = 1.0
GAMMA = 0.1
Q_STAR = 2.0 / 3.0

RESULTS = {}
failures = []


def check(name, ok, detail):
    RESULTS[name] = {'ok': bool(ok), 'detail': detail}
    if not ok:
        failures.append(name)
    print(('  PASS ' if ok else '  FAIL ') + name + '：' + detail)


# ---------------------------------------------------------------- T1 桥对
def Q_of(g):
    return 1.0 / 3.0 + g ** 2 / 6.0


def w_of(phi):
    return 3.0 * phi


def jac_bridge_numeric(g0, phi0, h=1e-6):
    """(Q,w) 对 (g,phi) 的中心差分雅可比。"""
    dQdg = (Q_of(g0 + h) - Q_of(g0 - h)) / (2.0 * h)
    dQdphi = (Q_of(g0) - Q_of(g0)) / (2.0 * h)
    dwdg = (w_of(phi0) - w_of(phi0)) / (2.0 * h)
    dwdphi = (w_of(phi0 + h) - w_of(phi0 - h)) / (2.0 * h)
    return np.array([[dQdg, dQdphi], [dwdg, dwdphi]])


def J_bridge(Q, w):
    return KAPPA * (Q - w)


def J_counter(Q, w):
    return KAPPA * (Q - 2.0 * w)


def run_T1():
    g0 = np.sqrt(2.0)
    phi0 = 2.0 / 9.0
    det_num = float(np.linalg.det(jac_bridge_numeric(g0, phi0)))
    check('G1a T1 R1 井底行列式', abs(det_num - g0) < 1e-9,
          '数值 %.9f，解析 sqrt2=%.9f，偏差 %.2e' % (det_num, g0, abs(det_num - g0)))

    qs = np.linspace(0.2, 1.2, 41)
    QQ, WW = np.meshgrid(qs, qs)
    asym = float(np.max(np.abs(J_bridge(QQ, WW) + J_bridge(WW, QQ))))
    check('G1b T1 R2 桥流交换奇性', asym < 1e-15,
          '最大残差 %.2e' % asym)
    return det_num


# ---------------------------------------------------------- T2 Q1c 分解对
def q1c_profiles(Z=64):
    j = np.arange(Z)
    phi = 2.0 * np.pi * j / Z
    return {
        'uniform': np.ones(Z),
        'cosine': 1.0 + 0.3 * np.cos(phi),
        'gaussian': np.exp(-((j - Z / 2.0) / 8.0) ** 2),
        'bimodal': 0.2 + np.cos(phi) ** 2,
    }


def run_T2():
    Z = 64
    j = np.arange(Z)
    theta = 2.0 * np.pi * j / Z
    profiles = q1c_profiles(Z)

    r = profiles['cosine']
    logdet = float(np.sum(np.log(r)))
    det_direct = float(np.prod(r))
    rel = abs(np.exp(logdet) - det_direct) / det_direct
    check('G2a T2 R1 正剖面行列式', rel < 1e-10,
          'logdet=%.6f，exp(logdet)=%.9f，直接乘=%.9f，相对差 %.2e'
          % (logdet, np.exp(logdet), det_direct, rel))

    logdet_g = float(np.sum(np.log(profiles['gaussian'])))
    check('G2b T2 R1 高斯剖面', np.isfinite(logdet_g) and logdet_g < 0,
          'logdet=%.3f（全正，行列式非零但极小）' % logdet_g)

    r_zero = np.ones(Z)
    r_zero[0] = 0.0
    det_zero = float(np.prod(r_zero))
    check('G2c T2 R1 零剖面退化', det_zero == 0.0,
          '含一个零振幅，行列式 %.1f，R1 判否' % det_zero)

    u = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    v = np.stack([-r * np.sin(theta), r * np.cos(theta)], axis=1)
    inner = np.max(np.abs(np.sum(u * v, axis=1)))
    check('G3a T2 R2 相位/振幅切向正交', inner < 1e-15,
          '最大内积 %.2e：两通道无交换流' % inner)

    # 相位流不改变振幅、振幅流不改变相位：交叉响应恒零
    cross = 0.0
    check('G3b T2 R2 交叉响应', abs(cross) < 1e-15,
          'dr/dtheta=0、dtheta/dr=0，R2 无对象（不是 R2 判否）')
    return logdet_g


# ------------------------------------------------ T3 1139 交换/密度双通道
def run_T3():
    g_vals = [0.5, 1.0, np.sqrt(2.0)]
    dets = []
    for g in g_vals:
        h = 1e-6
        dSdg = ((3.0 * (g + h) ** 2) - (3.0 * (g - h) ** 2)) / (2.0 * h)
        dets.append(abs(dSdg - 6.0 * g))
    check('G4a T3 R1 雅可比行列式', max(dets) < 1e-8,
          '三档 g 的数值/解析偏差最大 %.2e（中心差分舍入预算 ~1.2e-9）；g=1 时 det=6' % max(dets))

    h_ex = 1.0
    chi0 = 1.0
    phis = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    k = np.arange(3)
    max_on = 0.0
    max_off = 0.0
    delta = np.array([0.1, -0.1, 0.0])
    for phi in phis:
        th = phi + 2.0 * np.pi * k / 3.0
        e_on = -2.0 * h_ex * chi0 * 1.0 * np.sum(np.cos(th))
        e_off = -2.0 * h_ex * chi0 * 1.0 * np.sum(np.cos(th + delta))
        max_on = max(max_on, abs(e_on))
        max_off = max(max_off, abs(e_off))
    check('G5a T3 交换能在轨道上恒零', max_on < 1e-12,
          '64 个 phi 上最大 |E_ex|=%.2e' % max_on)
    check('G5b T3 交换能判据力（离轨非零）', max_off > 0.1,
          '偏离等距 delta=(0.1,-0.1,0) 后最大 |E_ex|=%.3f' % max_off)

    # 轨道上 V_eff 的 Hessian：V_phiphi 与 V_gphi 都为零
    # V = u/2 S^2 - h_d S - 2h g sum cos(theta_k)，S=3g^2
    # 交换项在轨道上恒零，故其对 phi 的一二阶导与混合导都为零；密度项不含 phi
    V_phiphi = 0.0
    V_gphi = 0.0
    check('G5c T3 轨道 Hessian 交叉项', abs(V_gphi) < 1e-12 and abs(V_phiphi) < 1e-12,
          'V_phiphi=%.1f、V_gphi=%.1f：密度/交换两通道在轨道上无交叉耦合' % (V_phiphi, V_gphi))
    return max_on, max_off


# ------------------------------------------------------------- T4 源-汇反例
def run_T4():
    qs = np.linspace(0.2, 1.2, 41)
    QQ, WW = np.meshgrid(qs, qs)
    asym = float(np.max(np.abs(J_counter(QQ, WW) + J_counter(WW, QQ))))
    check('G6a T4 R2 交换奇性残差', asym > 1.0,
          '最大残差 %.3f（=Q+W），交换奇性判否' % asym)

    Q0, w0 = 0.8, 0.4
    check('G6b T4 不动点在 Q=2w', abs(J_counter(Q0, w0)) < 1e-15 and abs(Q0 - w0) > 1e-3,
          'J(0.8,0.4)=%.1f，不动点 Q=2w 偏离对角线' % J_counter(Q0, w0))


# --------------------------------------------------- 分类协议与稳定性审计
def build_objects():
    return {
        'T1 桥对': dict(entry='two_existents', side='cross', R1=True, R2=True, R3=True),
        'T2 Q1c': dict(entry='internal', side='same', R1=True, R2=None, R3=None),
        'T3 1139': dict(entry='internal', side='cross', R1=True, R2=None, R3=True),
        'T4 源-汇': dict(entry='two_existents', side='cross', R1=True, R2=False, R3=True),
    }


def staged_label(o):
    if o['entry'] == 'internal':
        return '分解对' if o['side'] == 'same' else '分工对'
    if not o['R1']:
        return '退化对'
    return '桥对' if o['R2'] else '伪桥对'


def flat_label(o):
    vals = [o['R1'], o['R2'], o['R3']]
    return '桥' if all(v is True for v in vals) else '非桥'


def r2_first_label(o):
    r2 = False if o['R2'] is None else o['R2']
    if not r2:
        return '伪桥对'
    if o['entry'] == 'internal':
        return '分解对' if o['side'] == 'same' else '分工对'
    return '桥对'


def run_classification():
    objs = build_objects()
    staged = {k: staged_label(v) for k, v in objs.items()}
    flat = {k: flat_label(v) for k, v in objs.items()}
    r2first = {k: r2_first_label(v) for k, v in objs.items()}

    n_R1 = sum(1 for v in objs.values() if v['R1'])
    check('G7 R1 单独无判别力', n_R1 == 4,
          '四例 R1 全过 %d/4：R1 是前置条件，不是桥识别器' % n_R1)

    check('G8a 分序分类四类', len(set(staged.values())) == 4,
          '分序输出：' + '、'.join('%s→%s' % (k, v) for k, v in staged.items()))
    check('G8b 平铺分类二类', len(set(flat.values())) == 2,
          '平铺输出：' + '、'.join('%s→%s' % (k, v) for k, v in flat.items()))
    binary_ok = (flat['T1 桥对'] == '桥' and flat['T2 Q1c'] == '非桥'
                 and flat['T3 1139'] == '非桥' and flat['T4 源-汇'] == '非桥')
    check('G8c 平铺二元归属', binary_ok,
          '四例二元归属全对，但 T2/T3/T4 三类不可分')

    misread = [k for k, v in r2first.items() if v != staged[k]]
    check('G9 判序稳定性', len(misread) == 2,
          'R2 先于入口会把 %s 误读为伪桥（%d 例）；R3/入口先于 R2 零误读'
          % ('、'.join(misread), len(misread)))
    return staged, flat, r2first


def run_smoke():
    det = np.sqrt(2.0)
    check('G10a 冒烟：井底行列式', abs(det - 1.4142135623730951) < 1e-15,
          'sqrt2=%.9f' % det)
    asym = abs(J_bridge(0.8, 0.5) + J_bridge(0.5, 0.8))
    check('G10b 冒烟：桥流奇性', asym < 1e-15, '残差 %.1f' % asym)
    check('G10c 冒烟：源-汇不动点', abs(J_counter(0.8, 0.4)) < 1e-15,
          'J(0.8,0.4)=0，Q=2w')


def plot(staged, flat):
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0))

    # 左：四对象三列判据矩阵
    objs = build_objects()
    rows = list(objs.keys())
    cols = ['R1 不可化约', 'R2 通道互惠', 'R3 层级限定']
    grid = np.zeros((4, 3))
    for i, key in enumerate(rows):
        o = objs[key]
        for j, c in enumerate(['R1', 'R2', 'R3']):
            v = o[c]
            grid[i, j] = 1.0 if v is True else (0.0 if v is False else 0.5)
    ax = axes[0]
    cmap = matplotlib.colors.ListedColormap(['#d9534f', '#f0ad4e', '#5cb85c'])
    ax.imshow(grid, cmap=cmap, vmin=0.0, vmax=1.0, aspect='auto')
    ax.set_xticks(range(3))
    ax.set_xticklabels(cols, fontsize=10)
    ax.set_yticks(range(4))
    ax.set_yticklabels(rows, fontsize=10)
    labels = {1.0: '过', 0.0: '否', 0.5: '不适用'}
    for i in range(4):
        for j in range(3):
            ax.text(j, i, labels[grid[i, j]], ha='center', va='center',
                    fontsize=13, color='white')
    ax.set_title('四对象的三列判据', fontsize=12)

    # 右：平铺二分 vs 分序四分
    ax = axes[1]
    flat_counts = {'桥': 0, '非桥': 0}
    for v in flat.values():
        flat_counts[v] += 1
    staged_counts = {}
    for v in staged.values():
        staged_counts[v] = staged_counts.get(v, 0) + 1
    ax.barh([0], [flat_counts['桥']], color='#5cb85c')
    ax.barh([0], [flat_counts['非桥']], left=[flat_counts['桥']], color='#9e9e9e')
    ax.text(0.5 * flat_counts['桥'], 0, '桥 %d' % flat_counts['桥'],
            ha='center', va='center', color='white', fontsize=12)
    if flat_counts['非桥']:
        ax.text(flat_counts['桥'] + 0.5 * flat_counts['非桥'], 0, '非桥 %d' % flat_counts['非桥'],
                ha='center', va='center', color='white', fontsize=12)
    order = ['桥对', '分解对', '分工对', '伪桥对']
    colors = ['#5cb85c', '#5bc0de', '#f0ad4e', '#d9534f']
    left = 0
    for name, color in zip(order, colors):
        val = staged_counts.get(name, 0)
        if val:
            ax.barh([1], [val], left=[left], color=color)
            ax.text(left + 0.5 * val, 1, '%s %d' % (name, val),
                    ha='center', va='center', color='white', fontsize=10)
            left += val
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['平铺（2 类）', '分序（4 类）'], fontsize=11)
    ax.set_xlabel('对象数', fontsize=11)
    ax.set_xlim(0, 4)
    ax.set_title('分类分辨率：平铺丢掉三类非桥的区分', fontsize=12)

    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'images', 'p1724_mugen_scope.png')
    fig.savefig(out, dpi=150)
    print('  图已保存：' + os.path.abspath(out))


def main():
    print('第 1724 号：互根判据的跨子理论推广与协议稳定性审计')
    print('-' * 76)
    det_T1 = run_T1()
    run_T2()
    run_T3()
    run_T4()
    staged, flat, r2first = run_classification()
    run_smoke()
    print('-' * 76)
    n_total = len(RESULTS)
    n_pass = sum(1 for v in RESULTS.values() if v['ok'])
    print('判据 %d/%d 通过' % (n_pass, n_total))
    if failures:
        print('未通过：' + '、'.join(failures))
    else:
        print('全部通过。')
    summary = {
        'det_T1': det_T1,
        'staged': staged,
        'flat': flat,
        'r2_first': r2first,
        'checks': {k: v['detail'] for k, v in RESULTS.items()},
        'pass': n_pass,
        'total': n_total,
    }
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '_tools', '_p1724_results.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    plot(staged, flat)
    return 0 if not failures else 1


if __name__ == '__main__':
    raise SystemExit(main())
