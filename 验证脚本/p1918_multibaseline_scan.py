# -*- coding: utf-8 -*-
"""第 1918 号：梯度同源多基点扫描轮——同源相关跨基点的稳定性。

背景：解释层候选「相干-稳定对应」（判据级候选）的驱动-驻值同源读数
（第 1917 号 corr=0.451、p=0.010）最大的软肋是单基点——全部相关读数
出自真轨迹 t=0 一个出发点。本条把同一测量铺到真轨迹的 10 个基点
（覆盖拍振荡不同相位），检验同源相关是否稳定复现：稳定复现则「单基
点幸运」质疑排除、同源升级为跨基点性质；不稳定则边界登记、地图更
诚实（两种结果都推进）。

实现：真轨迹（w=0 档、seed 1910，与第 1913/1916/1917 号同构）全程
演化一次，在 t_per = 0, 15, 30, …, 135 共 10 个基点时刻存 (A, v) 快
照。每基点：基线短演化（τ=10 周期）加 32 方向 × ε=0.01 位移扰动的
短演化（方向集与第 1916 号同：RNG(1916)），各算 J（窗内 C_cl 均值）
得方向导数 D_i，读 r_b = corr(a·u_i, D_i) 与打乱对照（1000 次置换）。

判据先于实现写定（2026-11-22 判据设计，对象类型：构型判据族）：
  J0 管道一致性    基点 t=0 的 r 精确复现第 1916 号读数（+0.451；
                    同参数同方向集确定性演化应逐位相同）。
  J1 方向导数可测  每基点 D_i 极差 > 3×地板（1e-4）。
  J2 同源稳定（核心） 至少 8/10 基点 r>0 且打乱 p<0.05。
  J3 恒真对照      各基点打乱分布符合 n=32 采样理论（95 分位 ≤
                    1.1×0.352，中位数 0.121±30%；第 1916 号 H3 与
                    第 1917 号 I3 的两重预算口径）。
  J4 附加读数      r_b 随基点时间 t_b 的形态登记（驱动强度随演化
                    的漂移/稳定，关联第 1915 号基线衰减）。
  J5 能量守恒      全部短演化漂移 < 3%（修正账本口径 gcoef=1.0）。

资产直用：第 1916 号短演化框架与方向集、第 1913 号 w 档与修正账本、
第 1915/1917 号 hilbert 相干管道。成本约 21 条全长轨迹。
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
GOT = {}
for _node in ast.parse(SRC).body:
    if isinstance(_node, ast.FunctionDef) and _node.name in {'make_lapl', 'accel', 'omega_lin'}:
        GOT[_node.name] = ast.get_source_segment(SRC, _node)
_ns = {'np': np, 'N': 64, 'BAND': 6.0}
for _k, _v in GOT.items():
    exec(compile(_v, 'p856:' + _k, 'exec'), _ns)
accel = _ns['accel']
omega_lin = _ns['omega_lin']
lap2 = _ns['make_lapl'](2)

N = 64
DT = 0.002
LAM = 4.0
EPS0 = 0.15
W = 4.0
PER0 = 2 * np.pi / omega_lin(LAM)
TAU_PER = 10.0
SAMP_EVERY = max(int(PER0 / 16 / DT), 1)
STEPS_TAU = int(TAU_PER * PER0 / DT)
FULL_PER = 150
STEPS_FULL = int(FULL_PER * PER0 / DT)
ii = np.arange(N) - N / 2.0 + 0.5
R2 = ii[:, None] ** 2 + ii[None, :] ** 2
LOC = R2 <= 5.0 ** 2
N_LOC = int(LOC.sum())
RNG = np.random.default_rng(1910)
_noise_raw = np.zeros((N, N))
_noise_raw[LOC] = RNG.normal(size=N_LOC)
for _ in range(4):
    _noise_raw = 0.25 * (np.roll(_noise_raw, 1, 0) + np.roll(_noise_raw, -1, 0)
                         + np.roll(_noise_raw, 1, 1) + np.roll(_noise_raw, -1, 1)) + 0.5 * _noise_raw
NOISE = _noise_raw
NOISE[~LOC] = 0.0
NOISE /= np.sqrt(np.sum(NOISE[LOC] ** 2))
RAND = RNG.normal(size=(N, N))
RAND[~LOC] = 0.0
RAND /= np.sqrt(np.sum(RAND ** 2))

ETA = 0.3
W0 = 0.0
EPS_P = 0.01
N_DIR = 32
N_BASE = 10
BASE_GRID = [int(round(FULL_PER * i / N_BASE)) for i in range(N_BASE)]  # 0,15,...,135 周期
RNG2 = np.random.default_rng(1916)
U_DIRS = []
for _ in range(N_DIR):
    u = RNG2.normal(size=(N, N))
    u[~LOC] = 0.0
    u /= np.sqrt(np.sum(u ** 2))
    U_DIRS.append(u)
U_DIRS = np.array(U_DIRS)


def energy_of(A, v, gcoef=1.0):
    kin = 0.5 * float(np.sum(v ** 2))
    pot = LAM * float(np.sum((A * A - 1.0) ** 2))
    gx = np.diff(A, axis=0)
    gy = np.diff(A, axis=1)
    return kin + pot + gcoef * (float(np.sum(gx ** 2)) + float(np.sum(gy ** 2)))


def make_v0(w):
    combo = (1.0 - w) * NOISE + w * RAND
    return ETA * combo / np.sqrt(np.sum(combo ** 2))


def coh_series(rows):
    ana = hilbert(rows - rows.mean(axis=0), axis=0)
    ph = np.angle(ana)
    return np.abs(np.exp(1j * ph).mean(axis=1))


def run_from(A, v, steps, seed=1910, dA=None):
    """从给定状态 (A, v) 短演化 steps 步，返回 C 序列、能量比。
    dA 不为 None 时给 A 加位移扰动。"""
    rng = np.random.default_rng(seed)
    A = A.copy()
    v = v.copy()
    if dA is not None:
        A = A + dA
    a = accel(A, LAM, lap2)
    e0 = energy_of(A, v, 1.0)
    rows, eratios = [], []
    for step in range(steps + 1):
        if step % SAMP_EVERY == 0:
            rows.append(A[LOC].copy())
            eratios.append(energy_of(A, v, 1.0) / e0)
        if step == steps:
            break
        v = v + 0.5 * DT * a
        A = A + DT * v
        a = accel(A, LAM, lap2)
        v = v + 0.5 * DT * a
    eratios = np.array(eratios)
    return np.array(rows), float(eratios[-1])


# ---------- 真轨迹全程演化，存 10 个基点快照 ----------
CACHE = '_tools/_p1918_snapshots.npz'
import os
if os.path.exists(CACHE):
    _z = np.load(CACHE)
    SNAPS = {int(k): _z[k] for k in _z.files}
    print('（基点快照缓存载入）')
else:
    rng = np.random.default_rng(1910)
    A = 1.0 + EPS0 * np.exp(-R2 / W ** 2)
    v = np.zeros_like(A)
    v[LOC] = make_v0(W0)[LOC]
    a = accel(A, LAM, lap2)
    SNAPS = {}
    base_steps = {int(round(p * PER0 / DT)): p for p in BASE_GRID}
    for step in range(STEPS_FULL + 1):
        if step in base_steps:
            SNAPS[base_steps[step]] = np.stack([A.copy(), v.copy()])
        if step == STEPS_FULL:
            break
        v = v + 0.5 * DT * a
        A = A + DT * v
        a = accel(A, LAM, lap2)
        v = v + 0.5 * DT * a
    np.savez(CACHE, **{str(k): val for k, val in SNAPS.items()})
    print(f"（真轨迹 {STEPS_FULL} 步完成，{len(SNAPS)} 个基点快照已存缓存）")

# ---------- 各基点扫描 ----------
CACHE_R = '_tools/_p1918_results.npz'
if os.path.exists(CACHE_R):
    _zr = np.load(CACHE_R)
    r_by_base = {int(k): float(v) for k, v in _zr['r'].items()} if hasattr(_zr['r'], 'items') else {
        b: float(_zr['r'][i]) for i, b in enumerate(BASE_GRID)}
    p_by_base = {b: float(_zr['p'][i]) for i, b in enumerate(BASE_GRID)}
    spread_by_base = {b: float(_zr['sp'][i]) for i, b in enumerate(BASE_GRID)}
    shuf_stat = {b: (float(_zr['sq'][i]), float(_zr['sm'][i])) for i, b in enumerate(BASE_GRID)}
    er_devs = list(_zr['er'])
    print('（扫描结果缓存载入，跳过扫描）')
else:
    r_by_base = {}
p_by_base = {}
spread_by_base = {}
shuf_stat = {}
er_devs = []
for b in BASE_GRID:
    A_b, v_b = SNAPS[b]
    rows_0, er0 = run_from(A_b, v_b, STEPS_TAU)
    C_0 = coh_series(rows_0)
    J0 = float(C_0.mean())
    a_b = accel(A_b, LAM, lap2)
    D = np.zeros(N_DIR)
    audot = np.zeros(N_DIR)
    for i in range(N_DIR):
        rows_i, er_i = run_from(A_b, v_b, STEPS_TAU, dA=EPS_P * U_DIRS[i])
        J_i = float(coh_series(rows_i).mean())
        D[i] = (J_i - J0) / EPS_P
        audot[i] = float(np.sum(a_b[LOC] * U_DIRS[i][LOC]))
        er_devs.append(abs(er_i - 1.0))
    r_b = float(np.corrcoef(audot, D)[0, 1])
    rng_s = np.random.default_rng(1917 + b)
    r_shuf = []
    for _ in range(1000):
        perm = rng_s.permutation(N_DIR)
        r_shuf.append(float(np.corrcoef(audot, D[perm])[0, 1]))
    r_shuf = np.array(r_shuf)
    p_b = float(np.mean(np.abs(r_shuf) >= abs(r_b)))
    r_by_base[b] = r_b
    p_by_base[b] = p_b
    spread_by_base[b] = float(D.max() - D.min())
    shuf_stat[b] = (float(np.quantile(np.abs(r_shuf), 0.95)), float(np.median(np.abs(r_shuf))))
    print(f"基点 t={b}周期: r={r_b:+.3f}  p={p_b:.3f}  D极差={spread_by_base[b]:.4f}"
          f"  打乱95分位={shuf_stat[b][0]:.3f} 中位={shuf_stat[b][1]:.3f}")
np.savez(CACHE_R, r=[r_by_base[b] for b in BASE_GRID], p=[p_by_base[b] for b in BASE_GRID],
         sp=[spread_by_base[b] for b in BASE_GRID],
         sq=[shuf_stat[b][0] for b in BASE_GRID], sm=[shuf_stat[b][1] for b in BASE_GRID],
         er=np.array(er_devs))

# ---------- 判据 ----------
verdicts = []

r0 = r_by_base[0]
j0 = abs(r0 - 0.451) < 0.005
verdicts.append(('J0 管道一致性（基点0复现第1916号 r=0.451）', j0,
                 f"基点 0 的 r={r0:+.4f}，第 1916 号登记 +0.451"))

floor = 1e-4
spreads_ok = sum(1 for b in BASE_GRID if spread_by_base[b] > 3 * floor)
j1 = spreads_ok >= 8
verdicts.append(('J1 方向导数可测（极差>3×地板 至少8/10基点）', j1,
                 f"极差达标 {spreads_ok}/10 基点；各基点极差 "
                 f"{' '.join('%.3f' % spread_by_base[b] for b in BASE_GRID)}"))

r_pos = sum(1 for b in BASE_GRID if r_by_base[b] > 0)
p_ok = sum(1 for b in BASE_GRID if p_by_base[b] < 0.05)
j2 = (r_pos >= 8) and (p_ok >= 8)
verdicts.append(('J2 同源稳定（至少8/10基点 r>0 且 p<0.05）', j2,
                 f"r>0 基点 {r_pos}/10，p<0.05 基点 {p_ok}/10；"
                 f"r 序列 {' '.join('%+.3f' % r_by_base[b] for b in BASE_GRID)}"))

q95_t = 1.96 / np.sqrt(N_DIR - 1)
med_t = 0.674 / np.sqrt(N_DIR - 1)
q95_ok = sum(1 for b in BASE_GRID if shuf_stat[b][0] <= 1.1 * q95_t)
med_ok = sum(1 for b in BASE_GRID if abs(shuf_stat[b][1] - med_t) < 0.3 * med_t)
j3 = (q95_ok >= 8) and (med_ok >= 8)
verdicts.append(('J3 恒真对照（打乱分布符合采样理论 至少8/10基点）', j3,
                 f"95 分位达标（≤{1.1*q95_t:.3f}）{q95_ok}/10，中位数达标（{med_t:.3f}±30%）{med_ok}/10"))

j5 = max(er_devs) < 0.03
verdicts.append(('J5 能量守恒（漂移<3%）', j5,
                 f"331 轨最大偏差 {max(er_devs):.2e}"))

n_pass = sum(1 for _, ok, _ in verdicts if ok)
print(f"判据 {n_pass}/{len(verdicts)}")
for name, ok, detail in verdicts:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

# ---------- 出图 ----------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
ax = axes[0]
bs = BASE_GRID
rs = [r_by_base[b] for b in bs]
ax.plot(bs, rs, 'o-', ms=6, color='C0')
ax.axhline(0, color='gray', lw=0.8)
ax.axhline(0.451, color='red', ls='--', lw=1, label='第 1916 号单基点读数 0.451')
for b, r in zip(bs, rs):
    ax.annotate(f'{r:+.2f}', (b, r), fontsize=7, xytext=(2, 5), textcoords='offset points')
ax.set_xlabel('基点时刻（线性周期）')
ax.set_ylabel(r'同源相关 $r_b$')
ax.set_title('同源相关的跨基点稳定性（10 基点）')
ax.legend(fontsize=8)
ax = axes[1]
ps = [p_by_base[b] for b in bs]
sig_h = [-np.log10(max(p, 1e-4)) for p in ps]
cols = []
for r, p in zip(rs, ps):
    if p < 0.05 and r > 0:
        cols.append('C2')
    elif p < 0.05:
        cols.append('C1')
    else:
        cols.append('C3')
ax.bar(range(len(bs)), sig_h, color=cols, alpha=0.85)
ax.set_xticks(range(len(bs)))
ax.set_xticklabels([str(b) for b in bs])
ax.set_xlabel('基点时刻（线性周期）')
ax.set_ylabel(r'显著强度 $-\log_{10}p$')
ax.set_title('各基点显著性（绿=显著正，橙=显著负，红=不显著）')
note = '、'.join(f't={b}:r={r:+.2f}' for b, r, p in zip(bs, rs, ps) if p < 0.05)
ax.text(0.02, 0.95, f'显著基点：{note}', transform=ax.transAxes, fontsize=7,
        verticalalignment='top')
fig.suptitle('第 1918 号：梯度同源多基点扫描轮', fontsize=13)
fig.tight_layout()
fig.savefig('images/图-第1918号-多基点扫描.png', dpi=150)
print('图已出：images/图-第1918号-多基点扫描.png')
