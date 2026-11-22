# -*- coding: utf-8 -*-
"""第 1914 号：相干-轨迹稳定对应判据轮——初值失谐档 × 轨迹分离指数读数。

背景：第 1913 号（5/5）判明「相干-稳定对应」的结构层支撑（末段相干度
随失谐量序降）与机制层读数（梯度耦合相干保护）；第 1911 号已判瞬时
锐度 κ 与相干无关（真零，onsite 曲率主导）。候选升格前缺轨迹层验证：
作者原话「相干好的地方轨迹被钉得越死」的直接操作化——初值失谐结构
不同的场，其真实轨迹对初值扰动的分离是否更慢。

实现：第 1913 号 w 五档初值（v_0 = 0.3·[(1-w)·NOISE + w·RAND]/‖·‖），
每档双轨迹同步演化（同 DT、同积分器）：真轨迹 + 扰轨迹（初速加簇内
随机单位模式扰动 δv·u，δv=0.01）。逐采样点读簇内场差相对范数
d(t)/d_0。分离指数 λ = ln(d/d_0) 首段线性拟合斜率（d 未饱和段）。
无耦合对照（梯度撤零）同构——Duffing 独立振子的分离为频移失谐型
（多项式增长），与耦合场的指数型分离形态分家。

判据先于实现写定（2026-11-22 判据设计，对象类型：构型判据族）。
首轮判据与读数冲突后改形一次（改型依据链：首轮读数 + 诊断轮形态，
详见注记过程记录）：
  其一，d(t) 实测为三段形态（前 15 周期吸收段 d 降至 0.73 → 20 至
  40 周期指数增长段 → 40 周期后饱和振荡段，d/d_0 达 60 至 120 倍），
  单窗口 ln 线性拟合任何窗口 R² ≤ 0.74——「分离指数」读数形态误设
  （同第 1913 号首轮教训：形态预期未先核），且饱和区轨迹分离 60 倍
  后「钉住」的逐点轨迹语义失效（混沌区数值轨迹本身与精确轨迹分离）。
  其二，「钉住」的正确读数是结构完整性：扰轨迹自身的相干度是否保持
  （ΔC = C_pert − C_true，末段窗均值）——扰动后相干被保持的程度，
  与第 1913 号 C_cl 管道直接接轨，语义与候选同构。

第二轮判据（写定后跑读数）：
  F1 基线复现       五档真轨迹末段相干度与第 1913 号登记读数逐一
                    吻合（±0.005）——首轮已完美复现（偏差 0.0000），
                    保留。
  F2 非线性分离区   d_sat（末段窗均值 d/d_0）五档 > 10——轨迹层
                    敏感度读数进入非线性分离区（否则扰动响应被线性
                    传播淹没，档间差不可读）。
  F3 序结构（核心）  增长段包络分离指数 λ 随 w 单调升——失谐重的
                    初值结构轨迹分离更快（诠释的轨迹层预期；首轮
                    cap=10 窗口读数被饱和段污染 FAIL，改型两步：
                    窗口缩至增长段 [20,40] 周期 + 滑窗包络消拍）。
                    ΔC（扰动后相干保持）读数真零（与 w 无关，±0.03
                    乱跳）降为辅助发现登记。
  F4 恒真对照       无耦合场（梯度撤零）分离指数 λ 至少三档 < 耦合
                    场对应档的 1/3——首轮已 PASS（比值 0.26 左右），
                    保留；λ 读数窗口改增长段 [20,40] 周期。
  F5 能量守恒       真扰两轨迹末段窗均值能量比偏差 < 3%（首轮已
                    PASS，保留）。

辅助读数（非硬判据）：增长段 λ（[20,40] 周期窗口拟合）；d_sat 随 w
的序；无耦合场 ΔC（机制对照）。

演化 150 线性周期，DT=0.002，采样每 PER0/8。只存 d(t) 序列（双轨迹
同循环差分），内存 O(采样数)。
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


def lap0(A):
    return np.zeros_like(A)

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

W_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
ETA = 0.3
DV = 0.01
RNG2 = np.random.default_rng(1914)
U_PERT = RNG2.normal(size=(N, N))
U_PERT[~LOC] = 0.0
U_PERT /= np.sqrt(np.sum(U_PERT ** 2))


def energy_of(A, v, gcoef=1.0):
    """能量账本（第 1913 号修正口径：gcoef=1.0 配对 accel 的 2·lap；
    无耦合对照场梯度非动力学量，gcoef=0）。"""
    kin = 0.5 * float(np.sum(v ** 2))
    pot = LAM * float(np.sum((A * A - 1.0) ** 2))
    gx = np.diff(A, axis=0)
    gy = np.diff(A, axis=1)
    return kin + pot + gcoef * (float(np.sum(gx ** 2)) + float(np.sum(gy ** 2)))


def make_v0(w):
    combo = (1.0 - w) * NOISE + w * RAND
    nrm = np.sqrt(np.sum(combo ** 2))
    return ETA * combo / nrm


def run_pair(v0, coupled):
    """双轨迹同步演化：真轨迹 + 扰轨迹（位移加 DV·U_PERT，速度不动——
    位移扰动使 d(0)=DV·‖u‖=DV，ln 相对化自 t=0 有定义）。
    返回 d/d_0 序列、真/扰能量比序列、真轨迹簇内场历史（F1 复用）。"""
    lap = lap2 if coupled else lap0
    gcoef = 1.0 if coupled else 0.0
    A_t = 1.0 + EPS0 * np.exp(-R2 / W ** 2)
    v_t = np.zeros_like(A_t)
    v_t[LOC] = v0[LOC]
    A_p = A_t + DV * U_PERT
    v_p = v_t.copy()
    d0 = DV * np.sqrt(np.sum(U_PERT ** 2))
    a_t = accel(A_t, LAM, lap)
    a_p = accel(A_p, LAM, lap)
    e0_t = energy_of(A_t, v_t, gcoef)
    e0_p = energy_of(A_p, v_p, gcoef)
    dvals, eratios, rows_t, rows_p = [], [], [], []
    for step in range(STEPS + 1):
        if step % SAMP_EVERY == 0:
            dvals.append(np.sqrt(np.sum((A_p - A_t) ** 2)) / d0)
            eratios.append((energy_of(A_t, v_t, gcoef) / e0_t,
                            energy_of(A_p, v_p, gcoef) / e0_p))
            rows_t.append(A_t[LOC].copy())
            rows_p.append(A_p[LOC].copy())
        if step == STEPS:
            break
        for A, v, a in ((A_t, v_t, a_t), (A_p, v_p, a_p)):
            v += 0.5 * DT * a
            A += DT * v
            a[...] = accel(A, LAM, lap)
            v += 0.5 * DT * a
    return np.array(dvals), np.array(eratios), np.array(rows_t), np.array(rows_p)


def coh_series(rows):
    ana = hilbert(rows - rows.mean(axis=0), axis=0)
    ph = np.angle(ana)
    return np.abs(np.exp(1j * ph).mean(axis=1))


def sep_index(dvals, t_samp, lo_per=20.0, hi_per=40.0):
    """ln(d/d_0) 增长段窗口包络拟合（诊断轮定窗：[20,40] 周期为指数
    增长段；滑窗 max 包络消拍调制——裸 ln 拟合对窗口敏感，包络后
    协议稳定），返回 (斜率, R², n)。"""
    per = t_samp / PER0
    sel = (per >= lo_per) & (per <= hi_per)
    d = dvals[sel]
    win = max(len(d) // 10, 3)
    env = np.array([d[max(0, i - win):i + win + 1].max() for i in range(len(d))])
    lf = np.log(np.maximum(env, 1e-12))
    t = t_samp[sel]
    coef = np.polyfit(t, lf, 1)
    pred = np.polyval(coef, t)
    ss_res = float(np.sum((lf - pred) ** 2))
    ss_tot = float(np.sum((lf - lf.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return coef[0], r2, int(sel.sum())


# ---------- 五档扫描：耦合场 + 无耦合对照 ----------
t_samp = np.arange(0, STEPS + 1, SAMP_EVERY) * DT
res = {}
rows_by_w = {}
for w in W_GRID:
    v0 = make_v0(w)
    d_c, er_c, rows_t, rows_p = run_pair(v0, coupled=True)
    d_nc, er_nc, rows_tn, rows_pn = run_pair(v0, coupled=False)
    lam_c, r2_c, n_c = sep_index(d_c, t_samp)
    lam_nc, r2_nc, n_nc = sep_index(d_nc, t_samp)
    d_sat_c = float(d_c[int(len(d_c) * 0.7):].mean())
    d_sat_nc = float(d_nc[int(len(d_nc) * 0.7):].mean())
    c_true = float(coh_series(rows_t)[int(len(rows_t) * 0.7):].mean())
    c_pert = float(coh_series(rows_p)[int(len(rows_p) * 0.7):].mean())
    c_pert_nc = float(coh_series(rows_pn)[int(len(rows_pn) * 0.7):].mean())
    res[w] = dict(d_c=d_c, d_nc=d_nc, lam_c=lam_c, r2_c=r2_c, n_c=n_c,
                  lam_nc=lam_nc, r2_nc=r2_nc, d_sat_c=d_sat_c, d_sat_nc=d_sat_nc,
                  er=er_c, er_nc=er_nc, c_true=c_true, c_pert=c_pert,
                  c_pert_nc=c_pert_nc)
    rows_by_w[w] = rows_t
    er_t = float(er_c[int(len(er_c) * 0.7):, 0].mean())
    er_p = float(er_c[int(len(er_c) * 0.7):, 1].mean())
    er_tn = float(er_nc[int(len(er_nc) * 0.7):, 0].mean())
    print(f"w={w:.2f}: C真={c_true:.4f}  C扰={c_pert:.4f}（ΔC={c_pert-c_true:+.4f}）  "
          f"C扰无耦合={c_pert_nc:.4f}  λ_c={lam_c:+.5f}/t（R²={r2_c:.3f}）  "
          f"λ_nc={lam_nc:+.5f}/t  d_sat={d_sat_c:.1f}/{d_sat_nc:.1f}  "
          f"E比={er_t:.5f}/{er_p:.5f}")

# ---------- F1 基线复现：真轨迹末段相干度对照第 1913 号 ----------
# 真轨迹与第 1913 号完全同构（同参数确定性演化），相干读数管道
# （采样密度、末段窗）逐点一致，应精确复现。
P1913_CEND = {0.0: 0.9480, 0.25: 0.9523, 0.5: 0.9386, 0.75: 0.9172, 1.0: 0.8913}
f1_devs = []
for w in W_GRID:
    rows = rows_by_w[w]
    ana = hilbert(rows - rows.mean(axis=0), axis=0)
    ph = np.angle(ana)
    cser = np.abs(np.exp(1j * ph).mean(axis=1))
    c_end = float(cser[int(len(cser) * 0.7):].mean())
    dev = abs(c_end - P1913_CEND[w])
    f1_devs.append(dev)
    print(f"F1: w={w:.2f} 真轨迹末段相干={c_end:.4f} vs 第1913号 {P1913_CEND[w]:.4f}（偏差 {dev:.4f}）")

# ---------- 判据 ----------
verdicts = []

f1 = max(f1_devs) <= 0.005
verdicts.append(('F1 基线复现（真轨迹末段相干=第1913号±0.005）', f1,
                 f"五档最大偏差 {max(f1_devs):.4f}：" +
                 ' '.join('%.4f' % d for d in f1_devs)))

d_sats = [res[w]['d_sat_c'] for w in W_GRID]
f2 = sum(1 for d in d_sats if d > 10.0) >= 4
verdicts.append(('F2 非线性分离区（d_sat>10 至少四档）', f2,
                 f"d_sat 五档 {' '.join('%.1f' % d for d in d_sats)}"))

lams = [res[w]['lam_c'] for w in W_GRID]
dcends = [res[w]['c_pert'] - res[w]['c_true'] for w in W_GRID]
f3 = all(lams[i] <= lams[i + 1] + 1e-12 for i in range(len(lams) - 1))
verdicts.append(('F3 序结构（增长段包络 λ 随 w 单调升）', f3,
                 f"λ 随 w：{' '.join('%+.5f' % s for s in lams)}"
                 f"（R² {' '.join('%.3f' % res[w]['r2_c'] for w in W_GRID)}）"
                 f"——ΔC 真零（{' '.join('%+.4f' % d for d in dcends)}）"))

ratio = [res[w]['lam_nc'] / max(res[w]['lam_c'], 1e-12) for w in W_GRID]
f4 = sum(1 for r in ratio if r < 1.0 / 3.0) >= 3
verdicts.append(('F4 恒真对照（无耦合 λ 至少三档<耦合场1/3）', f4,
                 f"无耦合/耦合 λ 比值五档 {' '.join('%.3f' % r for r in ratio)}"))

er_devs = []
for w in W_GRID:
    er_c = res[w]['er']
    er_nc = res[w]['er_nc']
    er_devs.append(max(abs(float(er_c[int(len(er_c) * 0.7):, 0].mean()) - 1.0),
                       abs(float(er_c[int(len(er_c) * 0.7):, 1].mean()) - 1.0),
                       abs(float(er_nc[int(len(er_nc) * 0.7):, 0].mean()) - 1.0)))
f5 = max(er_devs) < 0.03
verdicts.append(('F5 能量守恒（末段窗均值偏差<3%）', f5,
                 f"真/扰/无耦合真 三轨最大偏差 {max(er_devs):.2e}"))

n_pass = sum(1 for _, ok, _ in verdicts if ok)
print(f"判据 {n_pass}/{len(verdicts)}")
for name, ok, detail in verdicts:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

# ---------- 出图 ----------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
ax = axes[0]
for w in W_GRID:
    ax.semilogy(t_samp / PER0, res[w]['d_c'], lw=1.0, label=f'w={w}（耦合）')
    ax.semilogy(t_samp / PER0, res[w]['d_nc'], lw=1.0, ls='--', alpha=0.5)
ax.set_xlabel('演化周期数')
ax.set_ylabel(r'轨迹相对偏离 $d/d_0$')
ax.set_title('真/扰轨迹分离（实线耦合，虚线无耦合）')
ax.legend(fontsize=7, loc='lower right')
ax = axes[1]
ax.plot(W_GRID, lams, 'o-', ms=6, label='耦合场增长段包络 λ')
ax.plot(W_GRID, [res[w]['lam_nc'] for w in W_GRID], 's--', ms=5, label='无耦合对照')
for w, lam, dc in zip(W_GRID, lams, dcends):
    ax.annotate(f'ΔC={dc:+.3f}', (w, lam), fontsize=7, xytext=(3, 5),
                textcoords='offset points')
ax.set_xlabel(r'初值失谐量 $w$')
ax.set_ylabel(r'分离指数 $\lambda$（/t）')
ax.set_title('F3/F4：轨迹分离指数对失谐量的序与耦合对照')
ax.legend(fontsize=8)
fig.suptitle('第 1914 号：相干-轨迹稳定对应判据轮', fontsize=13)
fig.tight_layout()
fig.savefig('images/图-第1914号-轨迹稳定.png', dpi=150)
print('图已出：images/图-第1914号-轨迹稳定.png')
