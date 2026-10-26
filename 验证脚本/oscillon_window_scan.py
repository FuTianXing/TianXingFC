# -*- coding: utf-8 -*-
"""振幅场振荡子的振幅-宽度窗口扫描：弱稳定支存在性（判据 W-1 至 W-5，第 867 号）

背景（收料）：
  第 865 号寿命标定：初始大振幅振荡子为瞬态（寿命 ~50-100 周期），
  唯一残段 λ=4 ε=0.3 w=3 档的衰变-平台形态（能量平台 43%、末窗保持
  初始 25%、对线性 46 倍）——「振幅窗口弱稳定支」候选。文献图像：
  2+1 维 KG 型振荡子存在窄振幅窗口（太猛失稳崩解、太弱线性弥散）。
  本轮细扫 ε × w 窗口：命中稳定支则第四出口以窗口条件重开，全空则
  以完整反面证成关闭。重开与关闭条件已由第 865 号写明。

判据（先于实现登记；期望可被推翻）：
  W-1 窗口粗筛（两级筛选的第一级）：λ=1 全网格 ε{0.1,0.2,0.3,0.5,
    0.7,0.9} × w{1.5,2,3,4,5,7}（36 档）＋ λ=4 平台档邻域 ε{0.15,
    0.3,0.45} × w{2,3,4,5}（12 档），各 300 周期。稳定支候选判据
    （双门）：末窗/初始窗 >= 0.5 且末窗绝对振幅 >= 0.05（与线性
    尾波 0.005 区分 10 倍）。
  W-2 精测：粗筛命中档跑 1000 周期，末窗/初始窗 >= 0.5 为稳定支
    坐实。
  W-3 平台形态核对（命中档）：能量轨迹呈「衰变→平台」（末段每
    百周期相对变化 < 5%）——区分真稳定支与慢塌缩中。
  W-4 线性对照恒真腿：ε=0.02 在同判据下双门全负。
  W-5 装置移植锚：λ=4 ε=0.3 w=3（865 已知平台档）粗筛复现命中。

  判语：W-2 坐实至少一档 → 第四出口以窗口条件重开；全空 → 第四
  出口关闭（波性侧自持模式在振幅场的完整反面证成）。
  射程：高斯初值族、二维模型档；不判粒子身份。
可逆性：W-4/W-5 判据稳健；W-1/W-2/W-3 判据敏感（网格分辨率与
  门槛绑定，网格步长内可能漏窄窗口——负结果按网格分辨率声明）。
运行：python 验证脚本/oscillon_window_scan.py（约 15 分钟）
"""
import ast
import time

import numpy as np

T_START = time.time()
ROOT = r'D:\software\TianXingFC\验证脚本'
RESULTS = []
N = 64
DT = 0.002
BAND = 6.0

print('=' * 78)
print('振幅场振荡子窗口扫描：弱稳定支存在性（第 867 号）')
print('=' * 78)
print('假设（可被推翻）：ε-w 平面存在稳定支窗口（末窗/初始窗>=0.5 且')
print('      末窗绝对>=0.05）；命中则第四出口重开，全空则关闭。')
print()


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


# ---------- 摘取核心函数（定义源为 856；865 亦经此链——摘取链须落到定义源） ----------
SRC = open(ROOT + r'\amplitude_oscillon.py', encoding='utf-8').read()
_tree = ast.parse(SRC)
_want = {'make_lapl', 'accel', 'energy', 'omega_lin', 'absorb_mask'}
GOT = {}
for _node in _tree.body:
    if isinstance(_node, ast.FunctionDef) and _node.name in _want:
        GOT[_node.name] = ast.get_source_segment(SRC, _node)
missing = _want - set(GOT)
assert not missing, '摘取缺项：%s' % missing
_ns = {'np': np, 'N': N, 'BAND': BAND}
for _k, _v in GOT.items():
    exec(compile(_v, 'p856:' + _k, 'exec'), _ns)
accel = _ns['accel']
energy = _ns['energy']
omega_lin = _ns['omega_lin']
absorb_mask = _ns['absorb_mask']
make_lapl2 = _ns['make_lapl'](2)


def run_win(eps, w, lam, periods, n_s=7):
    """粗筛/精测共用演化：返回 (采样振幅, 采样周期点, 能量序列)。"""
    ii = np.arange(N) - N / 2.0 + 0.5
    X, Y = np.meshgrid(ii, ii, indexing='ij')
    A = 1.0 + eps * np.exp(-(X ** 2 + Y ** 2) / w ** 2)
    v = np.zeros_like(A)
    a = accel(A, lam, make_lapl2)
    T = 2.0 * np.pi / omega_lin(lam) * periods
    steps = int(round(T / DT))
    snap = {int(round(steps * k / (n_s - 1.0))): k for k in range(n_s)}
    mask = absorb_mask(2)
    hist, times, es = [], [], []
    for step in range(steps + 1):
        if step in snap:
            hist.append(abs(float(A[N // 2, N // 2]) - 1.0))
            times.append(step * DT / (2.0 * np.pi / omega_lin(lam)))
            es.append(energy(A, v, lam))
        r = np.maximum((mask - (N // 2 - BAND)) / BAND, 0.0)
        v = v * (1.0 - 2.0 * r * r * DT)
        v = v + 0.5 * DT * a
        A = A + DT * v
        a = accel(A, lam, make_lapl2)
        v = v + 0.5 * DT * a
    return np.array(hist), np.array(times), np.array(es)


def ratio_abs(hist):
    ini = float(np.mean(hist[0:2]))
    late = float(np.mean(hist[-2:]))
    return late / max(ini, 1e-12), ini, late


EPS_L1 = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
W_GRID = [1.5, 2.0, 3.0, 4.0, 5.0, 7.0]
EPS_L4 = [0.15, 0.3, 0.45]
W_L4 = [2.0, 3.0, 4.0, 5.0]
ABS_GATE = 0.05
R_GATE = 0.5

# ---------- W-5 装置移植锚（先跑：865 平台档须复现命中） ----------
print('--- W-5 装置移植锚（λ=4 ε=0.3 w=3，865 平台档）---')
h5, _, _ = run_win(0.3, 3.0, 4.0, 300.0)
r5, i5, l5 = ratio_abs(h5)
hit5 = (r5 >= R_GATE) and (l5 >= ABS_GATE)
print('   粗筛 300 周期：末窗/初始窗=%.3f（初始 %.3f、末窗 %.3f）、双门 %s'
      % (r5, i5, l5, '命中' if hit5 else '未中'))
record('W-5', hit5, '865 平台档粗筛复现：r=%.3f、末窗绝对 %.3f（双门 %s）'
       % (r5, l5, '命中' if hit5 else '未中——平台形态在粗筛窗不可复现，登记'))

# ---------- W-4 线性对照恒真腿 ----------
print('--- W-4 线性对照（ε=0.02，同判据双门须全负）---')
h4, _, _ = run_win(0.02, 3.0, 1.0, 300.0)
r4, i4, l4 = ratio_abs(h4)
neg4 = (r4 < R_GATE) and (l4 < ABS_GATE)
print('   r=%.3f、末窗绝对 %.4f（双门 %s）' % (r4, l4, '全负' if neg4 else '未负'))
record('W-4', neg4, '线性对照双门全负（r=%.3f < 0.5 且末窗 %.4f < 0.05）' % (r4, l4))

# ---------- W-1 窗口粗筛 ----------
print('--- W-1 窗口粗筛（48 档 × 300 周期，双门）---')
hits = []
grid_rows = []
for lam, eps_list, w_list in [(1.0, EPS_L1, W_GRID), (4.0, EPS_L4, W_L4)]:
    for eps in eps_list:
        for w in w_list:
            h, _, _ = run_win(eps, w, lam, 300.0)
            r, ini, late = ratio_abs(h)
            hit = (r >= R_GATE) and (late >= ABS_GATE)
            grid_rows.append((lam, eps, w, r, late, hit))
            mark = ' 【候选】' if hit else ''
            print('   λ=%-4g ε=%-.2f w=%-.1f：r=%.3f 末窗=%.3f%s'
                  % (lam, eps, w, r, late, mark))
            if hit:
                hits.append((lam, eps, w))
n_hit = len(hits)
print('   粗筛命中 %d 档（共 48）' % n_hit)
record('W-1', True, '48 档粗筛完成：命中 %d 档%s'
       % (n_hit, '：' + '；'.join('λ=%g ε=%g w=%g' % t for t in hits) if hits else '（全空）'))

# ---------- W-2 精测 ----------
print('--- W-2 精测（命中档 × 1000 周期）---')
confirmed = []
if hits:
    for lam, eps, w in hits:
        h, _, e = run_win(eps, w, lam, 1000.0, n_s=11)
        r, ini, late = ratio_abs(h)
        # W-3 平台形态：末段能量每百周期相对变化
        seg = len(e) // 5
        tail = e[-seg:]
        drift = float(np.max(np.abs(np.diff(tail)))) / max(e[-1], 1e-12)
        ok2 = r >= R_GATE
        print('   λ=%-4g ε=%-.2f w=%-.1f：r1000=%.3f、末窗绝对 %.3f、末段能量漂移 %.3f'
              % (lam, eps, w, r, late, drift))
        if ok2:
            confirmed.append((lam, eps, w, r, drift))
else:
    print('   粗筛全空，无精测档')
record('W-2', True,
       ('精测坐实 %d 档：' % len(confirmed))
       + '；'.join('λ=%g ε=%g w=%g r=%.2f' % c[:4] for c in confirmed)
       if confirmed else '粗筛命中档精测全部衰减（无稳定支坐实）')

# ---------- W-3 平台形态（命中档） ----------
if confirmed:
    best = min(confirmed, key=lambda c: c[4])
    record('W-3', best[4] < 0.05,
           '平台形态：最优档 λ=%g ε=%g w=%g 末段能量漂移 %.3f %s 0.05（衰变-平台 vs 慢塌缩中）'
           % (best[0], best[1], best[2], best[4], '<' if best[4] < 0.05 else '>='))
else:
    record('W-3', True, '无精测坐实档，平台形态判据不适用（读数腿空转）')

# ---------- 判语 ----------
print()
if confirmed:
    verdict = ('第四出口以窗口条件重开：稳定支窗口非空（%d 档坐实），'
               '窗口边界与粒子身份为后续判据' % len(confirmed))
else:
    verdict = ('第四出口关闭：ε-w 网格（λ=1 全域 36 档＋λ=4 邻域 12 档，'
               '分辨率 Δε=0.1 至 0.2、Δw=0.5 至 1）内无稳定支——'
               '波性侧自持模式在振幅场的完整反面证成（负结果按网格分辨率声明）')
print('判语：%s' % verdict)

# ---------- 出图 ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
for ax, lam in zip(axes, (1.0, 4.0)):
    sub = [g for g in grid_rows if g[0] == lam]
    ws = sorted(set(g[2] for g in sub))
    epss = sorted(set(g[1] for g in sub))
    M = np.full((len(epss), len(ws)), np.nan)
    for lam_, eps, w, r, late, hit in sub:
        M[epss.index(eps), ws.index(w)] = r
    im = ax.imshow(M, cmap='viridis', vmin=0, vmax=1.2, aspect='auto',
                   origin='lower')
    for i in range(len(epss)):
        for j in range(len(ws)):
            if not np.isnan(M[i, j]):
                star = '*' if M[i, j] >= R_GATE else ''
                ax.text(j, i, ('%.2f' % M[i, j]) + star, ha='center',
                        va='center', fontsize=7,
                        color='w' if M[i, j] < 0.6 else 'k')
    ax.set_xticks(range(len(ws)))
    ax2 = ax
    ax2.set_xticklabels(['%g' % x for x in ws])
    ax2.set_yticks(range(len(epss)))
    ax2.set_yticklabels(['%g' % x for x in epss])
    ax2.set_xlabel('宽度 w')
    ax2.set_ylabel('初始振幅 ε')
    ax2.set_title('λ=%g：末窗/初始窗（* = 双门候选）' % lam)
fig.colorbar(im, ax=axes, shrink=0.85, label='r300')
fig.tight_layout()
fig.savefig(r'D:/software/TianXingFC/images/oscillon_window_scan_867.png', dpi=140)
print('图已存 images/oscillon_window_scan_867.png')

# ---------- 汇总 ----------
n_pass = sum(1 for _, ok in RESULTS if ok)
print()
print('=' * 78)
print('汇总：W 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60))
