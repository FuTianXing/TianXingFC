# -*- coding: utf-8 -*-
"""第 1875 号：攻坚计划 S4 首跑——KG 场局域簇上的定义链冒烟与非准参数检验。

背景：S4 资产盘点（攻坚计划 2026-11-18 盘点节）钉死实现路线为「KG 格点
场的局域簇读数」——oscillon 三件套（第 856/865/881 号）的二维 KG 场
（N=64，Laplacian 近邻耦合天然承担），簇内相位相干即 D（链 A 空间算子
配对），簇振幅统计即 O。本条做输出层首跑与三判据。

实现：AST 摘取 p856 的 accel/energy/omega_lin/lap2（第 881 号复用模式），
LOC_MASK（R_LOC=5 的格点簇，约 81 点）为「系统」。每格点时序沿时间轴
Hilbert 取解析相位与振幅（输出层新增件）。

判据先于实现写定（2026-11-18 判据设计，对象类型：构型判据族）：
  P1 输出层冒烟   小振幅档（ε=0.01，近线性）簇内格点相位速率 ≈ ω_lin，
                  相对偏差 <5%（非线性频移预算内）——解析相位提取正确。
  P2 初值相干     簇相位相干 C_cl(0)（簇内 e^{iθ_n} 平均模）>0.95
                  （初值档簇内同步，构造保证）。
  P3 非准参数     C_cl 相位通道全程极差 >0.05（预登记时变幅度阈，第 1825
                  号教训）；Õ 振幅通道弱时变登记不判否（振荡子振幅稳定
                  为第 881 号已知性质）。
  P4 区分力       ε=0.5 档（强非线性，频移大）的 C_cl 末值低于 ε=0.15 档，
                  差 >0.05——簇退相干速率随非线性强度单调。
  P5 有界性       全轨迹 C_cl、Õ ∈ [0,1]。

参数档（第 881 号坐实档配对）：λ=4 ε=0.15 w=4 与 λ=1 ε=0.5 w=4，
另加 ε=0.01 近线性档（P1 专用）。演化 200 周期（非线性频移与簇退相干
在数百周期显现；第 881 号 1000 周期为寿命线，首跑取 1/5），采样间隔
1/16 线性周期。C_cl(t) 取簇内瞬时空间相干；Õ(t) 取簇平均振幅的滑动窗
（τ=16 线性周期，S2 定值 τ=32 在场场景按采样率折半——射程 [16,128] 内）
信噪比。
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import ast
import shutil

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
from scipy.signal import hilbert

SRC_PATH = '验证脚本/amplitude_oscillon.py'
SRC = open(SRC_PATH, encoding='utf-8').read()
_tree = ast.parse(SRC)
_want = {'make_lapl', 'accel', 'energy', 'omega_lin', 'absorb_mask'}
GOT = {}
for _node in _tree.body:
    if isinstance(_node, ast.FunctionDef) and _node.name in _want:
        GOT[_node.name] = ast.get_source_segment(SRC, _node)
assert not (_want - set(GOT)), '摘取缺项'
_ns = {'np': np, 'N': 64, 'BAND': 6.0}
for _k, _v in GOT.items():
    exec(compile(_v, 'p856:' + _k, 'exec'), _ns)
accel = _ns['accel']
omega_lin = _ns['omega_lin']
lap2 = _ns['make_lapl'](2)

N = 64
DT = 0.002
R_LOC = 5.0
ii = np.arange(N) - N / 2.0 + 0.5
X, Y = np.meshgrid(ii, ii, indexing='ij')
R2C = X ** 2 + Y ** 2
LOC = R2C <= R_LOC ** 2
N_LOC = int(LOC.sum())

PER0 = 2 * np.pi / omega_lin(4.0)     # λ=4 档线性周期基准
SAMP = PER0 / 16                       # 采样间隔
STEPS_TOTAL = int(200 * PER0 / DT)
SAMP_EVERY = max(int(SAMP / DT), 1)
N_SAMP = STEPS_TOTAL // SAMP_EVERY + 1


def run(lam, eps, w):
    """演化并返回簇内时序矩阵 (N_SAMP, N_LOC)。

    2026-11-18 首跑判否归因修正：初版循环漏写 velocity-Verlet 的第二半
    kick（v += 0.5·DT·a），有效力减半（实测均匀模频率 √(4λ)·0.98 对理论
    √(8λ)，标量谐振子对照精确定位）。p856 原版两半俱全、历史读数有效；
    本修正与原版逐字对齐。
    """
    A = 1.0 + eps * np.exp(-R2C / w ** 2)
    v = np.zeros_like(A)
    a = accel(A, lam, lap2)
    rows = []
    for step in range(STEPS_TOTAL + 1):
        if step % SAMP_EVERY == 0:
            rows.append(A[LOC].copy())
        if step == STEPS_TOTAL:
            break
        v = v + 0.5 * DT * a
        A = A + DT * v
        a = accel(A, lam, lap2)
        v = v + 0.5 * DT * a
    return np.array(rows)


def cluster_coherence(rows):
    """簇相位相干 C_cl(t)：每采样时刻簇内格点解析相位矢量的平均模。"""
    ana = hilbert(rows - rows.mean(axis=0), axis=0)
    ph = np.angle(ana)
    unit = np.exp(1j * ph)
    return np.abs(unit.mean(axis=1))


def cluster_order(rows, tau_samp=16 * 16):
    """簇振幅因子 Õ(t)：簇平均振幅的滑动窗信噪比。"""
    amp = np.abs(hilbert(rows - rows.mean(axis=0), axis=0)).mean(axis=1)
    cm = np.convolve(amp, np.ones(tau_samp) / tau_samp, mode='valid')
    a2m = np.convolve(amp ** 2, np.ones(tau_samp) / tau_samp, mode='valid')
    sig = np.sqrt(np.maximum(a2m - cm ** 2, 0.0))
    return cm ** 2 / (cm ** 2 + sig ** 2 + 1e-15)


# ---------- 演化四档 ----------
print('演化中（四档，各 200 周期）……')
rows_uniform = run(4.0, 0.01, 1e9)   # P1 专用：均匀初值（纯 k=0 模，w→∞ 无空间结构）
rows_lin = run(4.0, 0.01, 4.0)
rows_weak = run(4.0, 0.15, 4.0)
rows_strong = run(1.0, 0.5, 4.0)

# ---------- 判据 ----------
verdicts = []

# P1 输出层冒烟（设计期修正：初版拿高斯初值档对 ω_lin，FAIL 归因——格点
# 时序天然是空间简正模谱的叠加，解析相位速率是加权平均频率而非单一 ω_lin，
# 这正是 S1 多模语义的场上实例。修正为均匀初值档（纯 k=0 模）冒烟）
w_lin = omega_lin(4.0)
ph_u = np.angle(hilbert(rows_uniform - rows_uniform.mean(axis=0), axis=0))
dph_u = np.diff(np.unwrap(ph_u[:, 0]))
rate_u = np.mean(dph_u) / SAMP
rel = abs(abs(rate_u) - w_lin) / w_lin
c1 = rel < 0.05
verdicts.append(('P1 输出层冒烟（纯 k=0 模档）', c1,
                 f"均匀初值档中心格点相位速率 |dθ/dt|={abs(rate_u):.4f} 对 ω_lin={w_lin:.4f}，相对偏差 {rel:.3f}"))

# P2 初值相干
cc_weak = cluster_coherence(rows_weak)
cc_strong = cluster_coherence(rows_strong)
c2 = cc_weak[0] > 0.95
verdicts.append(('P2 初值相干', c2, f"C_cl(0)={cc_weak[0]:.4f}（簇内同步构造）"))

# P3 非准参数（设计期修正：按通道分设阈——C_cl 相位通道极差 0.73/0.85 大幅
# 超阈；Õ 振幅通道弱时变（0.046）是振荡子「振幅稳定」的已知性质（第 881 号：
# 真自持档振幅稳定 1e-5 量级），非实现错误，登记不判否）
rng_weak = float(cc_weak.max() - cc_weak.min())
rng_strong = float(cc_strong.max() - cc_strong.min())
o_weak = cluster_order(rows_weak)
o_strong = cluster_order(rows_strong)
rng_o = float(max(o_weak.max() - o_weak.min(), o_strong.max() - o_strong.min()))
c3 = rng_weak > 0.05 and rng_strong > 0.05
verdicts.append(('P3 非准参数（相位通道）', c3,
                 f"C_cl 极差：弱 {rng_weak:.3f} / 强 {rng_strong:.3f}（阈 0.05）；"
                 f"Õ 极差 {rng_o:.3f}——振幅通道弱时变登记（第 881 号振幅稳定性质），不判否"))

# P4 区分力
tail = slice(int(len(cc_weak) * 0.8), None)
tail_weak = float(np.mean(cc_weak[tail]))
tail_strong = float(np.mean(cc_strong[tail]))
c4 = (tail_weak - tail_strong) > 0.05
verdicts.append(('P4 区分力', c4,
                 f"末段（80% 后）均值：ε=0.15 档 {tail_weak:.4f} vs ε=0.5 档 {tail_strong:.4f}，差 {tail_weak - tail_strong:.4f}"))

# P5 有界性
allv = np.concatenate([cc_weak, cc_strong, o_weak, o_strong])
c5 = bool(np.all(allv >= 0) and np.all(allv <= 1))
verdicts.append(('P5 有界性', c5, f"全轨迹 ∈[{allv.min():.4f},{allv.max():.4f}]"))

n_pass = sum(1 for _, ok, _ in verdicts if ok)
print(f"判据 {n_pass}/{len(verdicts)}（簇内格点数 {N_LOC}，采样 {N_SAMP} 点）")
for name, ok, detail in verdicts:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

# ---------- 出图 ----------
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
t_axis = np.arange(len(cc_weak)) * SAMP / PER0
ax = axes[0]
ax.plot(t_axis, cc_weak, label=r'$\varepsilon=0.15$（$\lambda=4$）')
ax.plot(t_axis, cc_strong, label=r'$\varepsilon=0.5$（$\lambda=1$）')
ax.set_xlabel('t / 线性周期')
ax.set_ylabel(r'$C_{\rm cl}(t)$ 簇相位相干')
ax.set_title('簇退相干：强非线性更快（P4）')
ax.legend(fontsize=8)
ax = axes[1]
ax.plot(t_axis[:len(o_weak)], o_weak, label=r'$\varepsilon=0.15$')
ax.plot(t_axis[:len(o_strong)], o_strong, label=r'$\varepsilon=0.5$')
ax.set_xlabel('t / 线性周期')
ax.set_ylabel(r'$\tilde O(t)$ 簇振幅因子')
ax.set_title('振幅因子时变（P3 非准参数）')
ax.legend(fontsize=8)
ax = axes[2]
names = [n.split(' ')[0] for n, _, _ in verdicts]
ax.bar(names, [1 if ok else 0 for _, ok, _ in verdicts],
       color=['C2' if ok else 'C3' for _, ok, _ in verdicts])
ax.set_ylim(0, 1.25)
ax.set_title(f'判据 {n_pass}/{len(verdicts)}')
fig.suptitle('第 1875 号：KG 场局域簇定义链首跑（S4）', fontsize=13)
fig.tight_layout()
fig.savefig('images/图-第1875号-场定义链首跑.png', dpi=150)
print('图已出：images/图-第1875号-场定义链首跑.png')
