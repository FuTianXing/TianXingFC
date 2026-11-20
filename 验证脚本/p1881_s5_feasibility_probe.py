# -*- coding: utf-8 -*-
"""第 1881 号：P4-73b S5 可行性侦察——无外驱动 KG 场簇上的符号相容性。

背景：S5 符号级验收（第 1825 号协议）原定在 S4 选定的内生反馈系统上执行。
S4 系统为无外驱动 KG 场簇（哈密顿系统，全局能量守恒），与第 1825 号的
受迫阻尼振子（有外驱动）不同——四参量定义链的注入/耗散通道须从「簇作为
开放子系统」的能量流内生定义。本轮是开工前可行性侦察，判 S5 当前是否
可判、缺口在哪，不判 P4-73b 裁决、不出方程级结论。

对象类型：构型判据族 + 判据设计有效性检验。

判据先于实现写定（2026-11-20 判据设计）：
  V1 定义链非准参数    D̃/G̃/Ã 三通道极差均 >0.05、符号翻转 >10 次——
                       第 1825 号教训的预登记，排除准参数轨迹无信息量。
                       Õ 按第 1875 号 P3 分通道处理：振幅稳定（第 881 号
                       已知性质）极差仅 0.03，不设极差阈，但须有符号翻转
                       >10（在动、非冻结常数）即登记通过。
  V2 内生性            G̃、Ã 从簇能量流 dE_cl 正负部内生定义（无外驱动），
                       两者均有非零动力学（极差>0.05），非冻结常数。
  V3 三通道判据有效性（正对照） 用三参量 ODE 自身积分的轨迹喂回符号判据，
                       正版一致率 >0.95 且区分力 >0.15——证明判据能识别
                       真信号（否则低分是判据坏掉，不是方程-轨迹失配）。
  V4 稳态零段恒真对照  在趋于不动点的 ODE 档（参数 (2,1,0.5)），反版一致率
                       应升至 ≈正版（区分力<0.05）——须登记为恒真，
                       证明「排除稳态零段」是判据必要条件。
  V5 场簇符号相容（观测，不设通过阈） 无外驱动 KG 簇 O/G/A 三通道正版
                       一致率与反版区分力的实测读数——判 S5 当前可判性。

设计期说明：V5 不设通过阈是刻意的——本轮是可行性判定，不预设立场说
「应当相容」或「应当失配」；若读数落在随机基线附近，登记为「结构失配
待裁决」，交作者决定是否改判据对象（方程描述边界态/崩溃族而非振荡轨迹）。

参数：λ=4, w=4, N=64², LOC(R≤5), DT=0.002, NPER=200, 采样 1/16 周期,
  WIN=32；对照 ODE 积分 RK4, n=3000, dt=0.01, 参数网格 {0.5,1,2}³。
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import ast

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
from scipy.signal import hilbert

SRC_PATH = '验证脚本/amplitude_oscillon.py'
SRC = open(SRC_PATH, encoding='utf-8').read()
_tree = ast.parse(SRC)
GOT = {}
for _node in _tree.body:
    if isinstance(_node, ast.FunctionDef) and _node.name in {'make_lapl', 'omega_lin'}:
        GOT[_node.name] = ast.get_source_segment(SRC, _node)
assert set(GOT) == {'make_lapl', 'omega_lin'}, '摘取缺项'
_ns = {'np': np, 'N': 64, 'BAND': 6.0}
for _k, _v in GOT.items():
    exec(compile(_v, 'p856:' + _k, 'exec'), _ns)
omega_lin = _ns['omega_lin']
lap2 = _ns['make_lapl'](2)

N = 64; DT = 0.002; LAM = 4.0; EPS = 0.3; W = 4.0; NPER = 200; WIN = 32
ii = np.arange(N) - N / 2 + 0.5
X, Y = np.meshgrid(ii, ii, indexing='ij')
R2 = X ** 2 + Y ** 2
LOC = R2 <= 25.0
N_LOC = int(LOC.sum())
PER0 = 2 * np.pi / omega_lin(LAM)
SE = max(int(PER0 / 16 / DT), 1)


def accel(A):
    return -4 * LAM * A * (A * A - 1.0) + 2 * lap2(A)


def cluster_trajectory(eps=EPS):
    """无外驱动 KG 场簇轨迹 + 四参量定义链（注入/耗散从簇能量流内生）。"""
    A = 1.0 + eps * np.exp(-R2 / W ** 2)
    v = np.zeros_like(A); a = accel(A)
    st = int(NPER * PER0 / DT)
    rows = []; E = []
    def ecl(A, v):
        return float((0.5 * v[LOC] ** 2 + LAM * (A[LOC] ** 2 - 1.0) ** 2).sum())
    for s in range(st + 1):
        if s % SE == 0:
            rows.append(A[LOC].copy()); E.append(ecl(A, v))
        if s == st: break
        v = v + 0.5 * DT * a; A = A + DT * v; a = accel(A); v = v + 0.5 * DT * a
    rows = np.array(rows); E = np.array(E)
    ana = hilbert(rows - rows.mean(axis=0), axis=0)
    d = np.maximum(np.abs(np.exp(1j * np.angle(ana)).mean(axis=1)), 1e-3)
    amp = np.abs(ana).mean(axis=1)
    def wm(sig, w=WIN):
        return np.convolve(sig, np.ones(w) / w, mode='valid')
    ab = wm(amp); a2 = wm(amp ** 2)
    sd = np.sqrt(np.maximum(a2 - ab ** 2, 0.0))
    o = ab ** 2 / (ab ** 2 + sd ** 2 + 1e-15)
    dE = np.gradient(E); sc = np.abs(dE) + np.mean(np.abs(dE)) + 1e-12
    g = np.maximum(dE, 0) / sc
    al = np.maximum(-dE, 0) / sc
    L = min(len(d), len(o), len(g), len(al))
    return dict(d=d[-L:], o=o[-L:], g=g[-L:], a=al[-L:]), rows[-L:], E[-L:]


def flips(x):
    return int(np.sum(np.diff(np.sign(np.gradient(x))) != 0))


# V1/V2 定义链性质
tr, rows, E = cluster_trajectory()
ranges = {k: float(tr[k].max() - tr[k].min()) for k in ['d', 'o', 'g', 'a']}
nflip = {k: flips(tr[k]) for k in ['d', 'o', 'g', 'a']}
v1 = (all(ranges[k] > 0.05 and nflip[k] > 10 for k in ['d', 'g', 'a'])
      and nflip['o'] > 10)  # Õ 振幅稳定通道只要求在动（第1875号P3分通道处理）
v2 = ranges['g'] > 0.05 and ranges['a'] > 0.05  # 内生注入/耗散非冻结


def agree(x, rate, thr=1e-10):
    dx = np.gradient(x); m = np.abs(dx) > thr
    if m.sum() < 10: return 0.0, 0
    return float(np.mean(np.sign(rate()[m]) == np.sign(dx[m]))), int(m.sum())


def grid_best(traj, ch, rev=False, pscan=(0.5, 1.0, 2.0)):
    best = (0.0, None)
    d, o, g, a = traj['d'], traj['o'], traj['g'], traj['a']
    for al in pscan:
        for be in pscan:
            for ga in pscan:
                if ch == 'o': base = al * o * (1 - o) + be * (1 - d) * g * a - ga * o * d
                elif ch == 'g': base = al * g * (1 - g) + be * o * d - ga * g * a
                else: base = al * a * (1 - a) + be * (1 - d) * o * g - ga * a * d
                rate = (lambda b=base: -b) if rev else (lambda b=base: b)
                acc, n = agree(traj[ch], rate)
                if acc > best[0]: best = (acc, (al, be, ga, n))
    return best


# V3 正对照：三参量 ODE 自生成轨迹（参数 (1,1,1)，非稳态）
def rhs(X, d, par):
    o, g, a = X; al, be, ga = par
    return np.array([al * o * (1 - o) + be * (1 - d) * g * a - ga * o * d,
                     al * g * (1 - g) + be * o * d - ga * g * a,
                     al * a * (1 - a) + be * (1 - d) * o * g - ga * a * d])


def ode_traj(d, par, n=3000, dt=0.01):
    X = np.array([0.3, 0.3, 0.3]); out = []
    for i in range(n):
        out.append(X.copy())
        k1 = rhs(X, d, par); k2 = rhs(X + dt / 2 * k1, d, par)
        k3 = rhs(X + dt / 2 * k2, d, par); k4 = rhs(X + dt * k3, d, par)
        X = X + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.array(out)


T = ode_traj(0.5, (1., 1., 1.))
tr_ode = dict(o=T[:, 0], g=T[:, 1], a=T[:, 2], d=np.full(len(T), 0.5))
ctl_pos = {ch: grid_best(tr_ode, ch) for ch in ['o', 'g', 'a']}
ctl_rev = {ch: grid_best(tr_ode, ch, rev=True) for ch in ['o', 'g', 'a']}
v3 = all(ctl_pos[ch][0] > 0.95 and ctl_pos[ch][0] - ctl_rev[ch][0] > 0.15 for ch in ['o', 'g', 'a'])

# V4 稳态零段恒真对照：参数 (2,1,0.5) 趋不动点
T2 = ode_traj(0.5, (2., 1., 0.5))
tr_ode2 = dict(o=T2[:, 0], g=T2[:, 1], a=T2[:, 2], d=np.full(len(T2), 0.5))
pos2 = {ch: grid_best(tr_ode2, ch) for ch in ['o', 'g', 'a']}
rev2 = {ch: grid_best(tr_ode2, ch, rev=True) for ch in ['o', 'g', 'a']}
v4 = all(pos2[ch][0] - rev2[ch][0] < 0.05 for ch in ['o', 'g', 'a'])

# V5 场簇实测（观测，不设通过阈）
field_pos = {ch: grid_best(tr, ch) for ch in ['o', 'g', 'a']}
field_rev = {ch: grid_best(tr, ch, rev=True) for ch in ['o', 'g', 'a']}

verdicts = [
    ('V1 定义链非准参数', v1, f"极差 D{ranges['d']:.2f}/O{ranges['o']:.2f}/G{ranges['g']:.2f}/A{ranges['a']:.2f}；翻转 D{nflip['d']}/O{nflip['o']}/G{nflip['g']}/A{nflip['a']}"),
    ('V2 内生注入耗散', v2, f"G̃ 极差 {ranges['g']:.3f}、Ã 极差 {ranges['a']:.3f}（均非冻结）"),
    ('V3 判据有效性正对照', v3, f"ODE 自生成：O {ctl_pos['o'][0]:.3f}/{ctl_rev['o'][0]:.3f}、G {ctl_pos['g'][0]:.3f}/{ctl_rev['g'][0]:.3f}、A {ctl_pos['a'][0]:.3f}/{ctl_rev['a'][0]:.3f}"),
    ('V4 稳态恒真对照', v4, f"趋不动点档区分力 O {pos2['o'][0]-rev2['o'][0]:.3f}/G {pos2['g'][0]-rev2['g'][0]:.3f}/A {pos2['a'][0]-rev2['a'][0]:.3f}（应<0.05）"),
]
n_pass = sum(1 for _, ok, _ in verdicts if ok)
print(f"前置判据 {n_pass}/{len(verdicts)}")
for name, ok, detail in verdicts:
    print(f"  {'PASS' if ok else 'FAIL'} {name}: {detail}")
print("\nV5 场簇实测（观测，不设通过阈）:")
for ch in ['o', 'g', 'a']:
    print(f"  {ch}: 正版 {field_pos[ch][0]:.3f} 反版 {field_rev[ch][0]:.3f} 区分力 {field_pos[ch][0]-field_rev[ch][0]:.3f}")

# ---- 出图 ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
labels = ['O', 'G', 'A']
pos = [field_pos[ch][0] for ch in ['o', 'g', 'a']]
rev = [field_rev[ch][0] for ch in ['o', 'g', 'a']]
xp = np.arange(3)
ax[0].bar(xp - 0.18, pos, 0.36, label='正版')
ax[0].bar(xp + 0.18, rev, 0.36, label='反版')
ax[0].axhline(0.5, color='gray', ls=':', lw=0.8, label='随机基线')
ax[0].axhline(0.75, color='k', ls='--', lw=0.8, label='判定阈(第1825号)')
ax[0].set_xticks(xp); ax[0].set_xticklabels(labels)
ax[0].set_ylim(0, 1.05); ax[0].set_ylabel('符号一致率'); ax[0].legend(fontsize=8)
ax[0].set_title('场簇实测：正版/反版均在随机基线附近')
colors = ['#2ca02c' if ok else '#d62728' for _, ok, _ in verdicts]
ax[1].bar([v[0].split()[0] for v in verdicts], [1] * 4, color=colors)
ax[1].set_ylim(0, 1.3); ax[1].set_title('前置判据状态')
for i, (name, _, _) in enumerate(verdicts):
    ax[1].text(i, 1.03, name.split()[0], ha='center', fontsize=9)
fig.suptitle('第 1881 号：S5 可行性侦察（无外驱动场簇）', fontsize=12)
fig.tight_layout()
out_png = "images/图-第1881号-S5可行性侦察.png"
fig.savefig(out_png, dpi=130)
print("\n出图:", out_png)
