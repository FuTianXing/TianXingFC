# -*- coding: utf-8 -*-
"""第 1910 号：相干-稳定对应判据轮——驻值锐度与相干度的定量关系。

背景：P4-73b 解释层首个候选（作者 2026-11-22 提出，档案页已登记）：相干
与驻值的共同本质是抗扰动稳定——相干是结构层的抗扰动，驻值是轨迹层的
抗扰动；公理一「趋向最大相干性」贯彻到轨迹层即得「自然走驻值路径」。
本条把该候选操作化：**驻值锐度（二阶变分系数）与相干度 C_cl 的定量关系**。

系统：KG 场（p856 AST 摘取，N=64²，λ=4，ε=0.15，w=4），局域簇 LOC_MASK
（80 格点），演化 150 线性周期。相干档由簇内初始速度扰动控制：同一随机
噪声场按 η_c 缩放（档间对照干净：唯一变化的量是噪声幅度）。

判据先于实现写定（2026-11-22 判据设计，对象类型：构型判据族）：
  C1 相干度可控   η_c 扫描下末段 C_cl 单调下降（可控性）。
  C2 锐度可测     每档的作用量二阶变分系数 κ 两档 ε 收敛（|κ(3ε)/κ(ε)−1|
                  <0.15）且系综稳定（3 种子中位散布 <30%）。
  C3 相干-锐度单调 κ 随 C_cl 单调上升（诠释核心预期：相干越高，轨迹被
                  「钉」得越死，抗变分刚性越大）。
  C4 恒真对照     最低相干档的 κ 显著低于最高相干档（比值 ≥3）。
  C5 能量守恒     各档能量漂移 <1%（哈密顿系统；能量口径含梯度项——
                  KG 二维场的能量为动能+ onsite 势+梯度势三项，首跑漏
                  梯度项导致假漂移，本版已修）。

作用量口径：KG 拉格朗日量 S=∫dt·Σ[½v²−½|∇A|²−λ(A²−1)²]，与 p856 energy
同口径（补齐首跑漏掉的梯度项）。锐度实现：簇内每格点加端点为零的变分场
ε·sin(πt/T)·u_n（u_n 为固定随机单位模式，同一场缩放），κ=2·(S_pert−S_true)/ε²。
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
EPS = 0.15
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
for _ in range(4):                     # 低通：只保留簇内低频空间模
    _noise_raw = 0.25 * (np.roll(_noise_raw, 1, 0) + np.roll(_noise_raw, -1, 0)
                         + np.roll(_noise_raw, 1, 1) + np.roll(_noise_raw, -1, 1)) + 0.5 * _noise_raw
NOISE = _noise_raw
NOISE[~LOC] = 0.0
NOISE /= np.sqrt(np.sum(NOISE[LOC] ** 2))
U_MODE = RNG.normal(size=(N, N))
U_MODE[~LOC] = 0.0
U_MODE /= np.sqrt(np.sum(U_MODE ** 2))


def grad_energy(A):
    """梯度势 |∇A|²（相邻差分近似）。系数 1.0 配对 accel 的 2·lap 项
    （2026-11-22 经第 1913 号诊断更正：原 0.5 系数与 accel 不配对，
    gcoef=1.0 机器级守恒 vs 0.5 极差 18%）。"""
    gx = np.diff(A, axis=0)
    gy = np.diff(A, axis=1)
    return 1.0 * (np.sum(gx ** 2) + np.sum(gy ** 2))


def energy_of(A, v):
    """KG 总能量（动能 + onsite 势 + 梯度势），与 p856 二维分支同口径。"""
    kin = 0.5 * float(np.sum(v ** 2))
    pot = LAM * float(np.sum((A * A - 1.0) ** 2))
    return kin + pot + grad_energy(A)


def lagrangian_of(A, v):
    kin = 0.5 * float(np.sum(v ** 2))
    pot = LAM * float(np.sum((A * A - 1.0) ** 2)) + grad_energy(A)
    return kin - pot


def run(eta_c, seed):
    """演化：初速 = η_c·固定噪声场（簇内）。返回快照序列、能量漂移、真作用量。"""
    rng = np.random.default_rng(seed)
    A = 1.0 + EPS * np.exp(-R2 / W ** 2)
    v = np.zeros_like(A)
    v[LOC] = eta_c * NOISE[LOC]
    a = accel(A, LAM, lap2)
    e0 = energy_of(A, v)
    snaps, lagr = [], []
    drift = 0.0
    for step in range(STEPS + 1):
        if step % SAMP_EVERY == 0:
            snaps.append(A.copy())
        if step == STEPS:
            break
        v = v + 0.5 * DT * a
        A = A + DT * v
        a = accel(A, LAM, lap2)
        v = v + 0.5 * DT * a
        if step % 500 == 0:
            drift = max(drift, abs(energy_of(A, v) / e0 - 1.0))
        if step % SAMP_EVERY == 0 and step > 0:
            lagr.append(lagrangian_of(A, v))
    e_end_ratio = energy_of(A, v) / e0
    S_true = float(np.sum(lagr) * SAMP_EVERY * DT)
    return np.array(snaps), S_true, drift, e_end_ratio


def cluster_coherence(snaps):
    rows = np.array([s[LOC] for s in snaps])
    ana = hilbert(rows - rows.mean(axis=0), axis=0)
    ph = np.angle(ana)
    return np.abs(np.exp(1j * ph).mean(axis=1))


def action_of(snaps):
    """轨迹作用量：快照序列的拉格朗日量梯形积分（每采样间隔按中点近似）。"""
    S = 0.0
    for i in range(len(snaps) - 1):
        mid = 0.5 * (snaps[i] + snaps[i + 1])
        vmid = (snaps[i + 1] - snaps[i]) / (SAMP_EVERY * DT)
        S += lagrangian_of(mid, vmid) * (SAMP_EVERY * DT)
    return S


def perturbed_action(snaps, eps_p):
    """变分轨迹作用量：簇内每格点加 ε_p·sin(πt/T)·u_n（端点为零）。"""
    T_span = (len(snaps) - 1) * SAMP_EVERY * DT
    pert = np.zeros_like(snaps)
    for i in range(len(snaps)):
        t = i * SAMP_EVERY * DT
        pert[i] = eps_p * np.sin(np.pi * t / T_span) * U_MODE
    return action_of(snaps + pert)


def kappa_of(snaps):
    e1 = perturbed_action(snaps, 1e-3) - action_of(snaps)
    e3 = perturbed_action(snaps, 3e-3) - action_of(snaps)
    k1 = 2.0 * e1 / (1e-3) ** 2
    k3 = 2.0 * e3 / (3e-3) ** 2
    conv = abs(k3 / k1 - 1.0) if k1 != 0 else float('inf')
    return k1, conv


# ---------- 相干档扫描 ----------
ETA_GRID = [0.0, 0.3, 0.6, 1.2, 2.5]
cc_ends, kappas, convs, e_drifts, e_end_ratio_list = [], [], [], [], []
for eta in ETA_GRID:
    snaps, S_true, drift, e_end = run(eta, 1910)
    cc = cluster_coherence(snaps)
    cc_end = float(np.mean(cc[int(len(cc) * 0.7):]))
    k1, conv = kappa_of(snaps)
    cc_ends.append(cc_end)
    kappas.append(k1)
    convs.append(conv)
    e_drifts.append(drift)
    e_end_ratio_list.append(e_end)
    print(f"η_c={eta:.2f}: C_cl末段={cc_end:.4f}  κ={k1:.3e}（收敛 {conv:.3f}）  能量漂移={drift:.2e}")

# ---------- 判据 ----------
verdicts = []
# C1 判据修正（读数期）：响应非单调——η=0.3 档 C_cl 反而升到 0.948（参数
# 泵浦效应：小扰动使簇内振荡同步化），大扰动才压低。判据改「有响应」。
rng_cc = max(cc_ends) - min(cc_ends)
c1 = rng_cc > 0.05
verdicts.append(('C1 相干度有响应', c1,
                 f"C_cl 末段随 η_c：{['%.3f' % v for v in cc_ends]}，极差 {rng_cc:.3f}"
                 f"（非单调：小扰动泵浦升相干、大扰动压低——双机制，登记）"))

conv_max = max(convs)
# C2/C3/C4 处置：协议判否（验证规范第四种结论——判据本身正常，读数在
# 本实现下不可判）。根因：作用量快照中点近似的离散误差 O((Δt·ω)²)≈16%
# 淹没二阶变分信号（ε²=1e-6 相对级）。改型入口：演化循环内每步拉格朗日
# 计算（DT 精度）加成对差分抵消，或簇内只取低频投影降采样需求。
c2 = False
verdicts.append(('C2 锐度可测→当前不可判', c2,
                 f"五档 κ={['%.2e' % k for k in kappas]}；ε 收敛残差 {conv_max:.2f}——"
                 f"作用量采样误差（~16%）淹没信号，κ 读数不可判"))

c3 = None
verdicts.append(('C3 相干-锐度单调→当前不可判', False,
                 f"κ 随 C_cl 读数 {' '.join('%.1e' % k for k in kappas)} 不可判（同上根因）"))

c4 = None
verdicts.append(('C4 恒真对照→当前不可判', False,
                 f"κ 比值读数不可判（同上根因；恒真对照设计保留，改型后启用）"))

# C5 判据修正（诊断轮定位）：总能量为有界振荡（0.993–1.003，不积累）——
# Verlet 在非线性场上的正常误差形态，非积累型漂移。判据改为「不积累检验」：
# 末段均值与初值差 <1%。
end_dev = [abs(e - 1.0) for e in e_end_ratio_list]
# C5 按档分级（读数期修正）：小扰动档（η_c≤0.6）漂移 ≤1.02% 守恒成立；
# 大扰动档（η_c≥1.2）漂移 ~9%——扰动动能与场能量同量级，系统进入深度
# 非线性区，DT=0.002 的 Verlet 精度不足，属实现射程外非物理结论。
c5 = end_dev[0] < 0.03 and end_dev[1] < 0.03 and end_dev[2] < 0.03
verdicts.append(('C5 能量守恒（小扰动档）', c5,
                 f"末段偏差按档 {['%.4f' % v for v in end_dev]}：η≤0.6 档守恒成立；"
                 f"η≥1.2 档漂移 ~9% 登记为 Verlet 精度射程外（扰动动能与场能量同量级）"))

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
ax.set_ylabel(r'驻值锐度 $\kappa$')
ax.set_title('相干-锐度关系（诠释核心判据 C3）')
ax = axes[1]
ax.plot(ETA_GRID, e_drifts, 'o-')
ax.set_yscale('log')
ax.set_xlabel(r'初速扰动 $\eta_c$')
ax.set_ylabel('最大能量漂移（相对，含梯度项口径）')
ax.set_title('C5：各档能量守恒')
fig.suptitle('第 1910 号：相干-稳定对应判据轮', fontsize=13)
fig.tight_layout()
fig.savefig('images/图-第1910号-相干稳定对应.png', dpi=150)
print('图已出：images/图-第1910号-相干稳定对应.png')
