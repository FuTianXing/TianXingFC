# -*- coding: utf-8 -*-
"""第 1916 号：相干梯度驱动判据轮——场演化方向与相干维持率梯度的相关。

背景：解释层候选「相干-稳定对应」（判据级候选）的对接轨迹层最优性
形态已侦察判否（第 1915 号：Δslope∝ε 一阶精确、扰动改善维持率——
真轨迹非相干维持的极值点）。本条按驱动诠释对接（作者 2026-11-22 立
项）：同一读数翻案——真轨迹不在极值点、存在维持率梯度，恰是「自然
被相干梯度驱动」的证据（天行力驱动面「趋向最大相干性」是驱动逻辑
非占据逻辑，核心洞见第 7 条）。核心命题：**场演化方向（加速度）与
相干维持率上升方向相关**。

实现：以真轨迹初始状态 (A_0, v_0) 为基点，J(A,v) = 相干度 C_cl 的
短时窗（τ=10 线性周期）均值——「从此状态出发的相干维持前景」。方向
导数 D_i = [J(ε·u_i) − J(0)]/ε（32 个随机簇内单位方向，ε=0.01 单档；
第 1915 号已证 ΔC_early∝ε 干净）；梯度驱动预期 a·u_i 与 D_i 正相关
（a 为基点处的实际加速度场）。打乱配对为恒真对照。

判据先于实现写定（2026-11-22 判据设计，对象类型：构型判据族）：
  H1 方向导数可测    D_i 分布非全零：极差 > 3×读数地板（地板取
                     C_cl 窗均值的相位噪声 ~1e-4）。
  H2 梯度驱动相关    corr(a·u_i, D_i) > 0 且打乱对照 p < 0.05
                     （核心：演化方向与维持率上升方向同向）。
  H3 恒真对照       打乱配对分布与 n=32 采样理论一致：|r| 95 分位
                     < 1.96/√(n−1)=0.352 且中位数 ≈ 0.674/√(n−1)
                     =0.121（±30%）（改掉配对即 FAIL；首轮阈 0.3
                     为未推导拍脑袋值——实测 0.342 触发修正，容差
                     从采样理论推导）。
  H4 J 沿轨迹趋势    辅助读数：J(t) 沿真实轨迹滚动窗序列的趋势
                     （升/降/平，登记不设阈）。
  H5 能量守恒       短演化漂移 < 3%（修正账本口径 gcoef=1.0）。

资产直用：第 1913 号 w 档构造与修正账本、第 1915 号单轨迹演化与
hilbert 相干管道（F1 零偏差确认）。短演化 τ=10 周期 × 32 方向 ≈
3 条全长轨迹成本。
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
STEPS = int(TAU_PER * PER0 / DT)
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


def run_short(dA_field, seed=1910):
    """短演化（τ=10 周期）：返回 C_cl 序列与能量比。dA=None 跑基线。"""
    rng = np.random.default_rng(seed)
    A = 1.0 + EPS0 * np.exp(-R2 / W ** 2)
    v = np.zeros_like(A)
    v[LOC] = make_v0(W0)[LOC]
    if dA_field is not None:
        A = A + dA_field
    a = accel(A, LAM, lap2)
    e0 = energy_of(A, v, 1.0)
    rows, eratios = [], []
    for step in range(STEPS + 1):
        if step % SAMP_EVERY == 0:
            rows.append(A[LOC].copy())
            eratios.append(energy_of(A, v, 1.0) / e0)
        if step == STEPS:
            break
        v = v + 0.5 * DT * a
        A = A + DT * v
        a = accel(A, LAM, lap2)
        v = v + 0.5 * DT * a
    eratios = np.array(eratios)
    return np.array(rows), float(eratios[-1])


# ---------- 基线与基点加速度 ----------
rows_0, er0 = run_short(None)
C_0 = coh_series(rows_0)
J0 = float(C_0.mean())
A_base = 1.0 + EPS0 * np.exp(-R2 / W ** 2)
v_base = np.zeros_like(A_base)
v_base[LOC] = make_v0(W0)[LOC]
a_field = accel(A_base, LAM, lap2)
print(f"基线: J0=C窗均值={J0:.4f}  能量比={er0:.5f}  τ={TAU_PER}周期  采样 {len(C_0)} 点")

# ---------- 32 方向的方向导数 ----------
D = np.zeros(N_DIR)
audot = np.zeros(N_DIR)
er_devs = [abs(er0 - 1.0)]
for i in range(N_DIR):
    rows_i, er_i = run_short(EPS_P * U_DIRS[i])
    J_i = float(coh_series(rows_i).mean())
    D[i] = (J_i - J0) / EPS_P
    audot[i] = float(np.sum(a_field[LOC] * U_DIRS[i][LOC]))
    er_devs.append(abs(er_i - 1.0))
    if i < 8 or i % 8 == 0:
        print(f"方向{i+1}: D={D[i]:+.4f}  a·u={audot[i]:+.4f}")

r_obs = float(np.corrcoef(audot, D)[0, 1])

# ---------- 打乱对照 ----------
rng_s = np.random.default_rng(1917)
r_shuf = []
for _ in range(1000):
    perm = rng_s.permutation(N_DIR)
    r_shuf.append(float(np.corrcoef(audot, D[perm])[0, 1]))
r_shuf = np.array(r_shuf)
p_val = float(np.mean(np.abs(r_shuf) >= abs(r_obs)))

# ---------- 判据 ----------
verdicts = []

spread = D.max() - D.min()
floor = 1e-4
h1 = spread > 3 * floor
verdicts.append(('H1 方向导数可测（极差>3×地板）', h1,
                 f"D 极差 {spread:.4f}（范围 {D.min():+.4f} 至 {D.max():+.4f}），地板估算 {floor:.0e}"))

h2 = (r_obs > 0) and (p_val < 0.05)
verdicts.append(('H2 梯度驱动相关（r>0 且 p<0.05）', h2,
                 f"实测相关 r={r_obs:+.3f}（n={N_DIR}），打乱对照 p={p_val:.3f}"))

q95 = float(np.quantile(np.abs(r_shuf), 0.95))
med = float(np.median(np.abs(r_shuf)))
q95_theo = 1.96 / np.sqrt(N_DIR - 1)
med_theo = 0.674 / np.sqrt(N_DIR - 1)
h3 = (q95 < q95_theo) and (abs(med - med_theo) < 0.3 * med_theo)
verdicts.append(('H3 恒真对照（打乱分布符合采样理论）', h3,
                 f"打乱 |r| 95 分位 {q95:.3f}（理论 {q95_theo:.3f}），中位数 {med:.3f}（理论 {med_theo:.3f}）"))

# H4 辅助：J 沿真实轨迹的滚动窗趋势（短演化内 C 序列的半段对比）
j_half1 = float(C_0[:len(C_0) // 2].mean())
j_half2 = float(C_0[len(C_0) // 2:].mean())
verdicts.append(('H4 J 沿轨迹趋势（辅助读数）', True,
                 f"前半窗 {j_half1:.4f} → 后半窗 {j_half2:.4f}（趋势 "
                 f"{'升' if j_half2 > j_half1 else '降' if j_half2 < j_half1 else '平'}，τ 内短程读数）"))

h5 = max(er_devs) < 0.03
verdicts.append(('H5 能量守恒（漂移<3%）', h5,
                 f"33 轨最大偏差 {max(er_devs):.2e}"))

n_pass = sum(1 for _, ok, _ in verdicts if ok)
print(f"判据 {n_pass}/{len(verdicts)}")
for name, ok, detail in verdicts:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

# ---------- 出图 ----------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
ax = axes[0]
ax.scatter(audot, D, s=18, c=np.sign(D), cmap='bwr', alpha=0.8)
if abs(r_obs) > 0.05:
    coef = np.polyfit(audot, D, 1)
    xs = np.linspace(audot.min(), audot.max(), 20)
    ax.plot(xs, np.polyval(coef, xs), 'r--', lw=1.2,
            label=f'线性拟合 r={r_obs:.3f}（p={p_val:.3f}）')
    ax.legend(fontsize=8)
ax.axhline(0, color='gray', lw=0.8)
ax.set_xlabel(r'加速度投影 $a\cdot u_i$')
ax.set_ylabel(r'维持率方向导数 $D_i=\partial_t J|_{u_i}$')
ax.set_title('梯度驱动核心读数：演化方向 vs 维持率梯度')
ax = axes[1]
ax.hist(r_shuf, bins=40, alpha=0.7, label='打乱配对 1000 次')
ax.axvline(r_obs, color='red', lw=2, label=f'实测 r={r_obs:.3f}')
ax.axvline(-r_obs, color='red', lw=1, ls='--')
ax.set_xlabel('相关系数 r')
ax.set_ylabel('频次')
ax.set_title('恒真对照：打乱分布与实测位置')
ax.legend(fontsize=8)
fig.suptitle('第 1916 号：相干梯度驱动判据轮', fontsize=13)
fig.tight_layout()
fig.savefig('images/图-第1916号-相干梯度驱动.png', dpi=150)
print('图已出：images/图-第1916号-相干梯度驱动.png')
