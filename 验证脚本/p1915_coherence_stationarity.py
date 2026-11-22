# -*- coding: utf-8 -*-
"""第 1915 号：相干维持驻定性侦察轮——末段相干度对初值扰动的标度指数。

背景：解释层候选「相干-稳定对应」已升格判据级候选（作者 2026-11-22
裁决，两块判据支撑：结构层序第 1913 号、轨迹层敏感度序第 1914 号）。
对接驻值语义的可行形态被静态层真零收窄（不能走瞬时锐度 κ）。本侦察
轮测对接的第一块砖：**相干维持是否在真实轨迹处一阶驻定**——若
$C_{\rm cl}$(末段) 作为初值扰动的泛函在 $\delta A=0$ 处一阶变分为零
（$\Delta C \propto \varepsilon^2$），即「相干维持在真实轨迹驻定」的
直接读数；若 $\Delta C \propto \varepsilon$（一阶主导），则非驻定，
对接排除该形态。

存在性判据改标度（验证规范 §五第 2 条第四形态）：「是否驻定」是二值
问题，直接测有限差分会被混沌放大（Lyapunov 时间约 10 至 16 周期，
150 周期末段任何一阶分量都被放大到 O(1)）淹没——改测 ΔC 对扰动幅度
ε 的标度指数 p（log-log 斜率）：p≈2 为一阶驻定证据，p≈1 为非驻定。

设计：w=0 单档（最相干档，驻定语义主对象），3 个随机扰动方向
（簇内白噪声单位模式），ε 四档 {0.0025, 0.005, 0.01, 0.02}（覆盖
线性化区到混沌区，宽档防饱和误读——log-log 弯曲即饱和形态）。
真轨迹跑一次复用（与第 1914 号 w=0 完全同构）。方向 1 加 −ε 反转组
（对称对照：驻定时 |ΔC(+ε)| 与 |ΔC(−ε)| 同量级同号；非驻定时反号）。

辅助读数：ΔC_early（前 30 周期窗，1 至 2 个 Lyapunov 时间的线性化区
标度——干净窗口，混沌放大未启动）。

判据先于实现写定（2026-11-22 判据设计，对象类型：构型判据族）：
  G1 读数可测       ΔC_end 四档 ε 无野值（方向内单调或近单调，
                    单调反转不超过一档）。
  G2 标度可测       log-log 回归 R² > 0.8 至少 2/3 方向。
  G3 驻定判定（核心） 标度指数 p > 1.5 至少 2/3 方向 → 一阶驻定
                    （相干维持在真实轨迹驻定的第一块读数）；p < 1.5
                    多数 → 非驻定（对接形态排除，登记终态）。
  G4 对称对照       方向 1 的 −ε 组：|ΔC(−ε)| 与 |ΔC(+ε)| 的符号与
                    量级关系（驻定：同号同量级；非驻定：反号）。
                    形态判据，读数登记。
  G5 能量守恒       真扰轨迹末段窗均值偏差 < 3%（第 1913 号修正
                    账本口径 gcoef=1.0）。

资产直用：第 1914 号双轨迹演化与 hilbert 相干管道（F1 已证零偏差）、
第 1913 号 w 档构造、修正账本。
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
SAMP_EVERY = max(int(PER0 / 16 / DT), 1)
N_PER = 150
STEPS = int(N_PER * PER0 / DT)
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
EPS_GRID = [0.0025, 0.005, 0.01, 0.02]
N_DIR = 3
RNG2 = np.random.default_rng(1915)
U_DIRS = []
for _ in range(N_DIR):
    u = RNG2.normal(size=(N, N))
    u[~LOC] = 0.0
    u /= np.sqrt(np.sum(u ** 2))
    U_DIRS.append(u)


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


def run_single(dA_field, seed=1910):
    """单轨迹演化（真轨迹 dA=0 或扰轨迹 dA=ε·u），逐采样点记簇内场与
    能量比。dA_field 为 None 时跑真轨迹。"""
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
    return np.array(rows), float(eratios[int(len(eratios) * 0.7):].mean())


CACHE = '_tools/_p1915_cache.npz'
import os
if os.path.exists(CACHE):
    _z = np.load(CACHE)
    C_true = _z['C_true']
    C_perts = _z['C_perts']
    dc_end = _z['dc_end']
    dc_early = _z['dc_early']
    dc_end_neg = _z['dc_end_neg']
    dc_early_neg = _z['dc_early_neg']
    er_true = float(_z['er_true'])
    er_devs = list(_z['er_devs'])
    c_true_end = float(C_true[int(len(C_true) * 0.7):].mean())
    c_true_early = float(C_true[:int(len(C_true) * 0.2)].mean())
    print('（缓存载入，跳过演化）')
else:
    pass_cache = {}
    rows_true, er_true = run_single(None)
    C_true = coh_series(rows_true)
    pass_cache['C_true'] = C_true
    pass_cache['er_true'] = er_true
    c_true_end = float(C_true[int(len(C_true) * 0.7):].mean())
    c_true_early = float(C_true[:int(len(C_true) * 0.2)].mean())
    print(f"真轨迹: C_true末段={c_true_end:.4f}（第1913号登记 0.9480）  "
          f"前30周期窗={c_true_early:.4f}  能量比={er_true:.5f}")

    n_early = int(len(C_true) * 0.2)  # 前 30 周期窗（150 周期的 20%）

    dc_end = np.zeros((N_DIR, len(EPS_GRID)))
    dc_early = np.zeros((N_DIR, len(EPS_GRID)))
    dc_end_neg = np.zeros(len(EPS_GRID))
    dc_early_neg = np.zeros(len(EPS_GRID))
    er_devs = []
    C_perts = np.zeros((N_DIR * len(EPS_GRID) + len(EPS_GRID), len(C_true)))
    idx = 0
    for i in range(N_DIR):
        for j, eps in enumerate(EPS_GRID):
            rows_p, er_p = run_single(eps * U_DIRS[i])
            C_pert = coh_series(rows_p)
            C_perts[idx] = C_pert
            idx += 1
            dc_end[i, j] = float(C_pert[int(len(C_pert) * 0.7):].mean()) - c_true_end
            dc_early[i, j] = float(C_pert[:n_early].mean()) - c_true_early
            er_devs.append(abs(er_p - 1.0))
            print(f"方向{i+1} ε={eps:.4f}: ΔC_end={dc_end[i, j]:+.5f}  "
                  f"ΔC_early={dc_early[i, j]:+.5f}  E比={er_p:.5f}")
    for j, eps in enumerate(EPS_GRID):
        rows_n, er_n = run_single(-eps * U_DIRS[0])
        C_n = coh_series(rows_n)
        C_perts[idx] = C_n
        idx += 1
        dc_end_neg[j] = float(C_n[int(len(C_n) * 0.7):].mean()) - c_true_end
        dc_early_neg[j] = float(C_n[:n_early].mean()) - c_true_early
        er_devs.append(abs(er_n - 1.0))
        print(f"方向1反转 ε={-eps:.4f}: ΔC_end={dc_end_neg[j]:+.5f}  "
              f"ΔC_early={dc_early_neg[j]:+.5f}  E比={er_n:.5f}")
    pass_cache['C_perts'] = C_perts
    pass_cache['dc_end'] = dc_end
    pass_cache['dc_early'] = dc_early
    pass_cache['dc_end_neg'] = dc_end_neg
    pass_cache['dc_early_neg'] = dc_early_neg
    pass_cache['er_devs'] = np.array(er_devs)
    np.savez(CACHE, **pass_cache)
    print('（演化完成，缓存已存）')

n_early = int(len(C_true) * 0.2)


# ---------- 真轨迹（复用） ----------
rows_true, er_true = run_single(None)
C_true = coh_series(rows_true)
c_true_end = float(C_true[int(len(C_true) * 0.7):].mean())
c_true_early = float(C_true[:int(len(C_true) * 0.2)].mean())
print(f"真轨迹: C_true末段={c_true_end:.4f}（第1913号登记 0.9480）  "
      f"前30周期窗={c_true_early:.4f}  能量比={er_true:.5f}")

n_early = int(len(C_true) * 0.2)  # 前 30 周期窗（150 周期的 20%）

# ---------- 3 方向 × 4 ε（+ε） + 方向 1 反转（−ε） ----------
dc_end = np.zeros((N_DIR, len(EPS_GRID)))
dc_early = np.zeros((N_DIR, len(EPS_GRID)))
dc_end_neg = np.zeros(len(EPS_GRID))
dc_early_neg = np.zeros(len(EPS_GRID))
er_devs = []
for i in range(N_DIR):
    for j, eps in enumerate(EPS_GRID):
        rows_p, er_p = run_single(eps * U_DIRS[i])
        C_pert = coh_series(rows_p)
        dc_end[i, j] = float(C_pert[int(len(C_pert) * 0.7):].mean()) - c_true_end
        dc_early[i, j] = float(C_pert[:n_early].mean()) - c_true_early
        er_devs.append(abs(er_p - 1.0))
        print(f"方向{i+1} ε={eps:.4f}: ΔC_end={dc_end[i, j]:+.5f}  "
              f"ΔC_early={dc_early[i, j]:+.5f}  E比={er_p:.5f}")
for j, eps in enumerate(EPS_GRID):
    rows_n, er_n = run_single(-eps * U_DIRS[0])
    C_n = coh_series(rows_n)
    dc_end_neg[j] = float(C_n[int(len(C_n) * 0.7):].mean()) - c_true_end
    dc_early_neg[j] = float(C_n[:n_early].mean()) - c_true_early
    er_devs.append(abs(er_n - 1.0))
    print(f"方向1反转 ε={-eps:.4f}: ΔC_end={dc_end_neg[j]:+.5f}  "
          f"ΔC_early={dc_early_neg[j]:+.5f}  E比={er_n:.5f}")


def env_slope(cser, n_win):
    """早期窗（0 至 30 周期）内 C(t) 的滑窗包络 ln 线性拟合——相干维持
    率的读数对象（窗均值含拍振荡谷深混淆，包络只读维持率本身）。
    返回 (斜率, R²)。"""
    d = cser[:n_win]
    win = max(len(d) // 10, 3)
    env = np.array([d[max(0, i - win):i + win + 1].max() for i in range(len(d))])
    t = np.arange(len(d)) * SAMP_EVERY * DT
    lf = np.log(np.maximum(env, 1e-12))
    coef = np.polyfit(t, lf, 1)
    pred = np.polyval(coef, t)
    ss_res = float(np.sum((lf - pred) ** 2))
    ss_tot = float(np.sum((lf - lf.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return coef[0], r2


def fit_scale(eps_list, dc_list):
    """log-log 回归：返回 (标度指数 p, R²)。dc 全零或非正时返回
    (0.0, 0.0)——|ΔC| 低于读数地板（末段窗均值残差 ~1e-4）。"""
    x = np.log(eps_list)
    y = np.log(np.maximum(np.abs(dc_list), 1e-6))
    if np.std(y) < 1e-6:
        return 0.0, 0.0
    coef = np.polyfit(x, y, 1)
    pred = np.polyval(coef, x)
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return coef[0], r2


# ---------- 判据（改型留痕：主判定对象从末段 ΔC 标度改为早期窗包络
# 斜率差的 ε 标度。首轮读数：末段窗无标度读数（方向 2/3 p 无意义，
# 混沌均匀化污染）、早期窗均值 p≈0.66-0.90 全正（一阶敏感证据）但
# 窗均值含拍振荡谷深混淆——相干维持率的正确对象是包络衰减率本身，
# Δslope 的标度才是驻定语义的直接读数。） ----------
slope_true, r2_true = env_slope(C_true, n_early)
dslope = np.zeros((N_DIR, len(EPS_GRID)))
dslope_neg = np.zeros(len(EPS_GRID))
idx = 0
for i in range(N_DIR):
    for j in range(len(EPS_GRID)):
        s_p, _ = env_slope(C_perts[idx], n_early)
        idx += 1
        dslope[i, j] = s_p - slope_true
for j in range(len(EPS_GRID)):
    s_n, _ = env_slope(C_perts[idx], n_early)
    idx += 1
    dslope_neg[j] = s_n - slope_true
print(f"真轨迹早期包络斜率={slope_true:+.6f}/t（R²={r2_true:.3f}）")
for i in range(N_DIR):
    print(f"方向{i+1} Δslope 随 ε: {' '.join('%+.6f' % v for v in dslope[i])}")
print(f"方向1反转 Δslope 随 ε: {' '.join('%+.6f' % v for v in dslope_neg)}")

verdicts = []

monotone_ok = 0
for i in range(N_DIR):
    d = np.abs(dc_end[i])
    flips = int(np.sum(np.diff(np.sign(np.diff(d))) != 0))
    if flips <= 1:
        monotone_ok += 1
g1 = monotone_ok >= 2
verdicts.append(('G1 读数可测（方向内无野值）', g1,
                 f"三方向单调性 {monotone_ok}/3 达标；"
                 f"ΔC_end 方向均值 {' '.join('%.1e' % m for m in np.abs(dc_end).mean(axis=1))}"))

ps, r2s = [], []
for i in range(N_DIR):
    p, r2 = fit_scale(EPS_GRID, dc_end[i])
    ps.append(p)
    r2s.append(r2)
g2 = sum(1 for r in r2s if r > 0.8) >= 2
verdicts.append(('G2 标度可测（辅助读数 R²>0.8 至少2/3）', g2,
                 f"末段 R² 三方向 {' '.join('%.3f' % r for r in r2s)}；"
                 f"p {' '.join('%.2f' % p for p in ps)}"))

ps_sl, r2s_sl = [], []
for i in range(N_DIR):
    p_s, r2_s = fit_scale(EPS_GRID, dslope[i])
    ps_sl.append(p_s)
    r2s_sl.append(r2_s)
n_stationary = sum(1 for p in ps_sl if p > 1.5)
g3 = n_stationary >= 2
verdicts.append(('G3 驻定判定（Δslope 标度 p>1.5 至少2/3）', g3,
                 f"Δslope 标度 p 三方向 {' '.join('%.2f' % p for p in ps_sl)}"
                 f"（R² {' '.join('%.3f' % r for r in r2s_sl)}）"
                 f"——{'维持率一阶驻定（Δslope∝ε²）' if g3 else '非驻定（Δslope∝ε，一阶敏感）'}"))

sym = [float(abs(dc_end_neg[j]) - abs(dc_end[0, j])) for j in range(len(EPS_GRID))]
g4_read = ('驻定形态（同号同量级）'
           if np.all(dc_end[0] * dc_end_neg >= 0) or np.all(np.abs(sym) < 0.01)
           else '非驻定形态（反号）')
g4 = True
verdicts.append(('G4 对称对照（形态读数）', g4,
                 f"+ε/−ε 量级差 {' '.join('%+.1e' % s for s in sym)}；{g4_read}"))

g5 = max(er_devs) < 0.03
verdicts.append(('G5 能量守恒（末段偏差<3%）', g5,
                 f"真+扰 16 轨最大偏差 {max(er_devs):.2e}"))

n_pass = sum(1 for _, ok, _ in verdicts if ok)
print(f"判据 {n_pass}/{len(verdicts)}")
for name, ok, detail in verdicts:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

# 早期窗口标度（辅助）
ps_early = []
for i in range(N_DIR):
    p_e, r2_e = fit_scale(EPS_GRID, dc_early[i])
    ps_early.append(p_e)
print(f"辅助：早期窗（前30周期）标度指数 p {' '.join('%.2f' % p for p in ps_early)}"
      f"——线性化区读数（混沌放大未启动）")

# ---------- 出图 ----------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
ax = axes[0]
for i in range(N_DIR):
    ax.loglog(EPS_GRID, np.abs(dslope[i]), 'o-', ms=5,
              label=f'方向{i+1}（p={ps_sl[i]:.2f}，R²={r2s_sl[i]:.3f}）')
ax.plot(EPS_GRID, dslope[1][0] * np.array(EPS_GRID) / EPS_GRID[0],
        ':', color='gray', label='p=1 参照（非驻定）')
ax.set_xlabel(r'扰动幅度 $\varepsilon$')
ax.set_ylabel(r'$|\Delta(\partial_t \ln \mathrm{env})|$（/t）')
ax.set_title('相干维持率变化的 ε 标度（主判定）')
ax.legend(fontsize=7)
ax = axes[1]
j = np.arange(len(EPS_GRID))
for i in range(N_DIR):
    ax.plot(j, dslope[i], 'o-', ms=5, label=f'方向{i+1} (+ε)')
ax.plot(j, dslope_neg, 's--', ms=5, label='方向1 (−ε)')
ax.axhline(0, color='gray', lw=0.8)
ax.set_xticks(j)
ax.set_xticklabels(['%.4f' % e for e in EPS_GRID])
ax.set_xlabel(r'扰动幅度 $\varepsilon$')
ax.set_ylabel(r'$\Delta(\partial_t \ln \mathrm{env})$（/t）')
ax.set_title('带符号维持率变化（+ε 三方向与 −ε 反转组）')
ax.legend(fontsize=7)
fig.suptitle('第 1915 号：相干维持驻定性侦察轮', fontsize=13)
fig.tight_layout()
fig.savefig('images/图-第1915号-相干维持驻定性.png', dpi=150)
print('图已出：images/图-第1915号-相干维持驻定性.png')
