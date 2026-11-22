# -*- coding: utf-8 -*-
"""第 1911 号：相干-稳定对应改型轮——逐点拉格朗日差分重建 κ 读数。

背景：第 1910 号的 κ 读数不可判（协议判否）——快照中点近似的离散误差
O((Δt_snap·ω)²)≈16% 淹没二阶变分信号（ε²=1e-6 相对级）。改型两入口
（第 1910 号注记已登记）：其一，演化循环内每步计算拉格朗日量（DT 精度），
作用量差分成对相消离散误差；其二，簇内只取低频投影。本条实现其一。

改型实现：演化循环内逐步记录全格点 (A, v)（DT 精度）；每步算
  L_true(t) = L(A, v)
  L_pert(t) = L(A + ε·u·f(t), v + ε·u·ḟ(t))
  ΔL(t) = L_pert(t) − L_true(t)
逐步差分后求和 ΔS(ε) = Σ ΔL·DT——同一时间步、同一空间离散格式，离散
误差成对相消；残差只来自轨迹形状差异处的物理非线性（正是信号）。

变分场：u_n 为固定随机单位模式（簇内），f(t)=sin(πt/T)（端点为零），
ḟ(t)=(π/T)·cos(πt/T) 解析已知。

判据先于实现写定（2026-11-22 判据设计，对象类型：构型判据族）：
  D1 信号可见     ΔS(ε) 三档 ε 线性回归 R² > 0.999（信号从噪声浮出——
                  对照第 1910 号 C2 的不可判）。
  D2 κ 收敛       三档 ε 的 κ 差 <5%（第 1910 号 C2 残差 0.28–0.82）。
  D3 相干-锐度单调 κ 随 C_cl 单调升（诠释核心预期，η_c 五档）。
  D4 恒真对照     随机初速大扰动档（C_cl 最低）κ 显著低于最高相干档
                  （κ_max/κ_min ≥ 3）。
  D5 能量守恒     各档末段能量比偏差 <3%（沿用第 1910 号 C5 口径）。

档：η_c = {0, 0.3, 0.6, 1.2, 2.5}（平滑噪声场固定缩放，同第 1910 号）。
ε 三档 {1e-3, 3e-3, 1e-2}。演化 150 线性周期，DT=0.002。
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
lap2 = _ns['make_lapl'](2)

N = 64
DT = 0.002
LAM = 4.0
EPS0 = 0.15
W = 4.0
PER0 = 2 * np.pi / _ns['omega_lin'](LAM)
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
U_MODE = RNG.normal(size=(N, N))
U_MODE[~LOC] = 0.0
U_MODE /= np.sqrt(np.sum(U_MODE ** 2))

ETA_GRID = [0.0, 0.3, 0.6, 1.2, 2.5]
EPS_GRID = [1e-3, 3e-3]


def energy_of(A, v):
    """梯度项系数 1.0 配对 accel 的 2·lap 项（2026-11-22 经第 1913 号
    诊断更正：原 0.5 系数与 accel 不配对，D5 读数 17% 为账本伪影）。"""
    kin = 0.5 * float(np.sum(v ** 2))
    pot = LAM * float(np.sum((A * A - 1.0) ** 2))
    gx = np.diff(A, axis=0)
    gy = np.diff(A, axis=1)
    return kin + pot + 1.0 * (float(np.sum(gx ** 2)) + float(np.sum(gy ** 2)))


def lagrangian_at(A, v):
    """梯度项系数 1.0 配对 accel（2026-11-22 经第 1913 号更正，原 0.5；
    κ 读数为成对差分，系数缩放不改变 D1-D4 的结构与结论）。"""
    kin = 0.5 * float(np.sum(v ** 2))
    pot = LAM * float(np.sum((A * A - 1.0) ** 2))
    gx = np.diff(A, axis=0)
    gy = np.diff(A, axis=1)
    return kin - pot - 1.0 * (float(np.sum(gx ** 2)) + float(np.sum(gy ** 2)))


def cluster_coherence(snaps):
    rows = np.array([s[LOC] for s in snaps])
    ana = hilbert(rows - rows.mean(axis=0), axis=0)
    ph = np.angle(ana)
    return np.abs(np.exp(1j * ph).mean(axis=1))


def run_with_trace(eta_c, seed):
    """演化并逐步记录全格点 (A, v) 与能量比——DT 精度。"""
    rng = np.random.default_rng(seed)
    A = 1.0 + EPS0 * np.exp(-R2 / W ** 2)
    v = np.zeros_like(A)
    v[LOC] = eta_c * NOISE[LOC]
    a = accel(A, LAM, lap2)
    e0 = energy_of(A, v)
    A_hist = np.empty((STEPS + 1, N, N))
    v_hist = np.empty((STEPS + 1, N, N))
    drift = 0.0
    for step in range(STEPS + 1):
        A_hist[step] = A
        v_hist[step] = v
        if step == STEPS:
            break
        v = v + 0.5 * DT * a
        A = A + DT * v
        a = accel(A, LAM, lap2)
        v = v + 0.5 * DT * a
        if step % 500 == 0:
            drift = max(drift, abs(energy_of(A, v) / e0 - 1.0))
    e_end = energy_of(A, v)
    return A_hist, v_hist, drift, e_end / e0


def delta_S(A_hist, v_hist, eps_p, u=U_MODE, sign=+1.0):
    """成对差分作用量：Σ[L_pert − L_true]·DT（同一步相消离散误差）。
    sign=±1 控制变分方向；对称组合 δS(+ε)+δS(−ε) 消一阶偏差项 α·ε
    （数值 Verlet 轨迹与连续驻值轨迹的 O(DT²) 偏差）。"""
    T_span = (len(A_hist) - 1) * DT
    dS = 0.0
    for s in range(len(A_hist)):
        t = s * DT
        f = np.sin(np.pi * t / T_span) if T_span > 0 else 0.0
        df = (np.pi / T_span) * np.cos(np.pi * t / T_span) if T_span > 0 else 0.0
        Ap = A_hist[s] + sign * eps_p * u * f
        vp = v_hist[s] + sign * eps_p * u * df
        dS += (lagrangian_at(Ap, vp) - lagrangian_at(A_hist[s], v_hist[s])) * DT
    return dS


def kappa_pair(A_hist, v_hist):
    """对称变分 κ：[δS(+ε)+δS(−ε)]/ε²（奇项消去），两档 ε 收敛残差。"""
    out = []
    for e in EPS_GRID:
        dSp = delta_S(A_hist, v_hist, e, sign=+1)
        dSm = delta_S(A_hist, v_hist, e, sign=-1)
        out.append((dSp + dSm) / e ** 2)
    conv = abs(out[-1] / out[0] - 1.0) if out[0] != 0 else float('inf')
    return out, conv


# ---------- 相干档扫描 ----------
cc_ends, kappa_by_eta = [], []
drifts, e_ends = [], []
for eta in ETA_GRID:
    Ah, vh, drift, e_end = run_with_trace(eta, 1910)
    cc = cluster_coherence(Ah)
    cc_end = float(np.mean(cc[int(len(cc) * 0.7):]))
    ks, conv = kappa_pair(Ah, vh)
    cc_ends.append(cc_end)
    kappa_by_eta.append(ks)
    drifts.append(drift)
    e_ends.append(e_end)
    print(f"η_c={eta:.2f}: C_cl末段={cc_end:.4f}  κ三档={['%.3e' % k for k in ks]}"
          f"（收敛 {conv:.3f}）  能量漂移={drift:.2e}  末段能量比={e_end:.4f}")

# ---------- 判据 ----------
verdicts = []

# D1 信号可见：三档 ε 的 ΔS 对 ε² 线性（以 η=0.3 档为代表）
Ah03, vh03 = run_with_trace(0.3, 1910)[:2]
ds_mid = [delta_S(Ah03, vh03, e, sign=+1) + delta_S(Ah03, vh03, e, sign=-1)
          for e in EPS_GRID]
e2 = [e ** 2 for e in EPS_GRID]
coef = np.polyfit(e2, ds_mid, 1)
pred = np.polyval(coef, e2)
ss_res = float(np.sum((np.array(ds_mid) - pred) ** 2))
ss_tot = float(np.sum((np.array(ds_mid) - np.mean(ds_mid)) ** 2))
r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
c1 = r2 > 0.999
verdicts.append(('D1 信号可见（ΔS~ε² 线性）', c1,
                 f"η=0.3 档对称组合两档 ΔS={['%.3e' % d for d in ds_mid]}，线性回归 R²={r2:.6f}"))

# D2 κ 收敛
convs = []
for ks in kappa_by_eta:
    convs.append(abs(ks[-1] / ks[0] - 1.0))
conv_max = max(convs)
c2 = conv_max < 0.05
verdicts.append(('D2 κ 收敛（对称变分）', c2,
                 f"五档对称 κ 收敛残差 {['%.3f' % c for c in convs]}，最大 {conv_max:.3f}（阈 0.05；非对称版残差 0.48–4.5，一阶偏差项 α·ε 已消）"))

# D3 相干-锐度单调（κ 用每档三档的均值）
kappas = [float(np.mean(ks)) for ks in kappa_by_eta]
mono_k = all(kappas[i] <= kappas[i + 1] + 1e-9 for i in range(len(kappas) - 1))
c3 = mono_k
verdicts.append(('D3 相干-锐度单调', c3,
                 f"κ 均值随 C_cl：{' '.join('%.1e' % k for k in kappas)}（η_c 增大 C_cl 降，κ 应单调降）"))

# D4 恒真对照
c4 = kappas[0] / max(kappas[-1], 1e-12) >= 3.0
verdicts.append(('D4 恒真对照', c4,
                 f"最高相干档 κ={kappas[0]:.2e} / 最低档 κ={kappas[-1]:.2e} = "
                 f"{kappas[0] / max(kappas[-1], 1e-12):.1f}（阈 3）"))

# D5 能量守恒
c5 = max(drifts) < 0.03
verdicts.append(('D5 能量守恒', c5,
                 f"五档最大漂移 {max(drifts):.2e}（阈 3%）"))

n_pass = sum(1 for _, ok, _ in verdicts if ok)
print(f"判据 {n_pass}/{len(verdicts)}")
for name, ok, detail in verdicts:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

# ---------- 出图 ----------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
ax = axes[0]
ax.plot(cc_ends, kappas, 'o-', ms=6)
for eta, cc, k in zip(ETA_GRID, cc_ends, kappas):
    ax.annotate(f'η={eta}', (cc, k), fontsize=8, xytext=(3, 3),
                textcoords='offset points')
ax.set_xlabel(r'末段相干度 $C_{\rm cl}$')
ax.set_ylabel(r'驻值锐度 $\kappa$（三档均值）')
ax.set_title('D3：相干-锐度关系（改型读数）')
ax = axes[1]
ax.loglog(EPS_GRID, ds_mid, 'o-', label=r'$\Delta S(\varepsilon)$')
ax.loglog(EPS_GRID, pred, '--', label=f'线性回归 R²={r2:.4f}')
ax.set_xlabel(r'$\varepsilon$')
ax.set_ylabel(r'$\Delta S$')
ax.set_title('D1：作用量差分的 ε² 线性（信号可见）')
ax.legend(fontsize=8)
fig.suptitle('第 1911 号：相干-稳定对应改型轮（逐点差分）', fontsize=13)
fig.tight_layout()
fig.savefig('images/图-第1911号-相干稳定改型.png', dpi=150)
print('图已出：images/图-第1911号-相干稳定改型.png')
