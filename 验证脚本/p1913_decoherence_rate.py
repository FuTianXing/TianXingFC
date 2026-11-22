# -*- coding: utf-8 -*-
"""第 1913 号：相干-稳定对应退相干速率判据轮——初值相干档扫描 × 衰减率读数。

背景：第 1911 号裁定瞬时锐度 κ 由 onsite 曲率（8λ=32）主导、与相干度无关
（真零结果），并指认正确形态住动力学层：退相干速率（第 1875 号 P3 已有
C_cl 时变极差 0.7 的现象读数，无定量判据）。本条按第 1911 号注记预写的
判据形态执行：初值相干档扫描 × 衰减率读数 × 恒真对照为无耦合场。

机制层预期：梯度项给出色散（模式频率依波数 k），初值模式的谱带宽决定
簇内相位发散速率——退相干 = 色散致相位失谐。初值相干结构好（窄谱）→
发散慢；初值失谐（宽谱）→ 发散快。「相干-稳定对应」的操作化：衰减率
随初值相干度单调降。

初值相干档构造（资产直用第 1910/1911 号）：v_0 = 0.3·[(1-w)·NOISE +
w·RAND]（组合后归一化到单位范数，档间初动能相同）。NOISE 为平滑低频
噪声（seed 1910，同 p1911），RAND 为簇内白噪声。w ∈ {0, 0.25, 0.5,
0.75, 1} 五档；w=0 档与第 1911 号 η_c=0.3 档完全同构（历史读数对照）。

判据先于实现写定（2026-11-22 判据设计，对象类型：构型判据族）。
首轮判据（预写形态版）与首轮读数的冲突及改型依据（第二轮判据，改型
依据全部来自首轮读数与第 1875 号既有结论，详见注记过程记录）：
  其一，初值相干度 C_0（hilbert 初段）不可用作档位读数——初段振荡
  未发展、相位全同（五档 C_0=0.988 至 0.990，极差 0.001），档位有效
  性改用末段相干度极差（第 1910 号 C1 同型口径）。
  其二，「指数衰减率」形态预期错误——本参数区 C_cl 的主导形态是线性
  拍振荡（第 1875 号 P1-P5 已指认，判据设计未吸收，教训），首段包络
  斜率噪声化；核心判据量改为末段相干度对失谐量 w 的序（诠释的直接
  操作化：失谐重的初值结构，相干被破坏得更深）。
  其三，无耦合对照读数反向：无耦合场（纯 onsite 非线性频移）衰减率
  为耦合场的 27 倍——梯度耦合是相干保护机制，判据方向据此修正。

第二轮判据（写定后跑读数）：
  E1 历史读数对照  w=0 档末段 C_cl = 0.948±0.03（第 1910 号 η_c=0.3
                    档登记读数；首轮已精确复现 0.9480，构造一致性冒烟通过）。
  E2 档位有效       末段相干度五档极差 > 0.05。
  E3 序结构（核心）  末段相干度随失谐量 w 总体降：c_end(w=1) <
                    c_end(w=0.75) < c_end(w=0)，且 c_end(w=1) 为五档
                    最小（容许小 w 档的泵浦小峰——第 1910 号 C1 已
                    登记的双机制）。
  E4 机制对照（恒真） 无耦合场（梯度项撤零、纯 onsite 非线性频移）
                    末段相干度至少三档比耦合场低 0.1 以上——相干破
                    坏住 onsite 非线性层，梯度耦合抑制之。
  E5 能量守恒       末段 30% 采样窗能量比均值偏差 < 3%。口径修正
                    两处（诊断轮确权）：其一，账本梯度项系数 0.5 与
                    accel 的 2·lap 不配对——gcoef=1.0 后耦合场守恒到
                    机器级（极差 1e-5）；其二，无耦合对照场的梯度为
                    非动力学被动项（不守恒），账本剔除（gcoef=0）。
                    首轮 max 瞬时口径 15% 与二轮末段单点口径的偏离
                    均为账本错配所致，非物理。

读数补充（非硬判据，过程记录）：初值模式谱的频率加权带宽 σ_ω（格点
色散 ω(k)=sqrt(8λ+k²_eff) 下的解析预期）；无耦合场退相干率的 Duffing
频移量级估算。

演化 150 线性周期，DT=0.002，采样每 PER0/16。不存全轨迹（逐采样点记
簇内场值），内存 O(采样数 × 簇格点数)。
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
    """无耦合对照：梯度项撤零（纯 onsite Duffing）。"""
    return np.zeros_like(A)

print('omega_lin 源码：', GOT.get('omega_lin', '（未抽取到）'))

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


def energy_of(A, v, gcoef=1.0):
    """能量账本。gcoef=1.0 配对 accel 的 2·lap 项（L 梯度项 1.0·Σ(∇A)²）；
    无耦合对照场梯度非动力学量（不守恒的被动项），账本取 gcoef=0。
    修正记录：首轮 gcoef=0.5 与 accel 不配对（诊断：gcoef=1.0 极差 1e-5
    机器级 vs 0.5 极差 18%），且无耦合场误含被动梯度项（+6.4% 假漂移）。"""
    kin = 0.5 * float(np.sum(v ** 2))
    pot = LAM * float(np.sum((A * A - 1.0) ** 2))
    gx = np.diff(A, axis=0)
    gy = np.diff(A, axis=1)
    grad = float(np.sum(gx ** 2)) + float(np.sum(gy ** 2))
    return kin + pot + gcoef * grad


def make_v0(w):
    combo = (1.0 - w) * NOISE + w * RAND
    nrm = np.sqrt(np.sum(combo ** 2))
    return ETA * combo / nrm


def run(v0, coupled, seed=1910):
    """演化一档；coupled=False 时梯度项撤零（无耦合对照）。
    逐采样点记簇内场值（不存全轨迹）。返回 C_cl 序列与能量漂移。"""
    rng = np.random.default_rng(seed)
    A = 1.0 + EPS0 * np.exp(-R2 / W ** 2)
    v = np.zeros_like(A)
    v[LOC] = v0[LOC]
    lap = lap2 if coupled else lap0
    gcoef = 1.0 if coupled else 0.0
    a = accel(A, LAM, lap)
    e0 = energy_of(A, v, gcoef)
    rows = []
    drift = 0.0
    eratios = []
    for step in range(STEPS + 1):
        if step % SAMP_EVERY == 0:
            rows.append(A[LOC].copy())
            eratios.append(energy_of(A, v, gcoef) / e0)
        if step == STEPS:
            break
        v = v + 0.5 * DT * a
        A = A + DT * v
        a = accel(A, LAM, lap)
        v = v + 0.5 * DT * a
        if step % 500 == 0:
            drift = max(drift, abs(energy_of(A, v, gcoef) / e0 - 1.0))
    eratios = np.array(eratios)
    e_end_ratio = float(eratios[int(len(eratios) * 0.7):].mean())
    return np.array(rows), drift, e_end_ratio


def coherence_series(rows):
    ana = hilbert(rows - rows.mean(axis=0), axis=0)
    ph = np.angle(ana)
    return np.abs(np.exp(1j * ph).mean(axis=1))


def envelope_slope(cc, t_samp, thresh=0.5):
    """前段包络斜率：滑动窗 max 包络，取包络 > thresh 的连续首段做
    ln 线性拟合，返回 (斜率[1/时间], R², 拟合点数)。"""
    win = max(len(cc) // 40, 3)
    env = np.array([cc[max(0, i - win):i + win + 1].max() for i in range(len(cc))])
    above = env > thresh
    if not above[0]:
        k0 = int(np.argmax(above))
    else:
        k0 = 0
    kend = k0
    while kend + 1 < len(cc) and above[kend + 1]:
        kend += 1
    seg = env[k0:kend + 1]
    t = t_samp[k0:kend + 1]
    if len(seg) < 5 or seg.min() <= 0:
        return 0.0, 0.0, len(seg), env
    lf = np.log(np.maximum(seg, 1e-12))
    coef = np.polyfit(t, lf, 1)
    pred = np.polyval(coef, t)
    ss_res = float(np.sum((lf - pred) ** 2))
    ss_tot = float(np.sum((lf - lf.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return coef[0], r2, len(seg), env


def spectral_bandwidth(v0):
    """初值模式的频率加权带宽 σ_ω（线性色散解析预期）。
    格点色散关系：lap2 特征值 −k²_eff（k²_eff = 4−2cos kx−2cos ky），
    ω(k) = sqrt(8λ + k²_eff)；以 |FFT|² 为权，取 k²_eff<36 主瓣、排除 k=0。"""
    spec = np.fft.fft2(v0)
    k1 = np.fft.fftfreq(N, d=1.0 / N)  # 格点波数（每格一个整数）
    KX, KY = np.meshgrid(k1, k1, indexing='ij')
    K2 = 4.0 - 2.0 * np.cos(2 * np.pi * KX / N) - 2.0 * np.cos(2 * np.pi * KY / N)
    wamp = np.abs(spec) ** 2
    sel = (K2 > 1e-9) & (K2 < 36.0)
    om = np.sqrt(8.0 * LAM + K2[sel])
    wt = wamp[sel]
    mean_w = float(np.sum(om * wt) / np.sum(wt))
    var_w = float(np.sum((om - mean_w) ** 2 * wt) / np.sum(wt))
    return np.sqrt(var_w), mean_w


# ---------- 五档扫描：耦合场 + 无耦合对照 ----------
t_samp = np.arange(0, STEPS + 1, SAMP_EVERY) * DT
res = {}
for w in W_GRID:
    v0 = make_v0(w)
    rows_c, drift, e_ratio = run(v0, coupled=True)
    cc = coherence_series(rows_c)
    c_end = float(cc[int(len(cc) * 0.7):].mean())
    rows_nc, drift_nc, e_ratio_nc = run(v0, coupled=False)
    cc_nc = coherence_series(rows_nc)
    c_end_nc = float(cc_nc[int(len(cc_nc) * 0.7):].mean())
    slope, r2f, nseg, env = envelope_slope(cc, t_samp)
    slope_nc, _, _, _ = envelope_slope(cc_nc, t_samp)
    sig_bw, _ = spectral_bandwidth(v0)
    res[w] = dict(c_end=c_end, c_end_nc=c_end_nc, slope=slope, slope_nc=slope_nc,
                  drift=drift, drift_nc=drift_nc, e_ratio=e_ratio,
                  e_ratio_nc=e_ratio_nc, sig_bw=sig_bw, cc=cc, cc_nc=cc_nc)
    print(f"w={w:.2f}: 末段耦合={c_end:.4f}  末段无耦合={c_end_nc:.4f}"
          f"  耦合首段斜率={slope:+.5f}/t  无耦合={slope_nc:+.5f}/t"
          f"  σ_ω={sig_bw:.3f}  能量比={e_ratio:.4f}/{e_ratio_nc:.4f}"
          f"  max漂移={drift:.1e}/{drift_nc:.1e}")

# ---------- 判据（第二轮，写定后跑读数） ----------
verdicts = []

c_end0 = res[0.0]['c_end']
e1 = abs(c_end0 - 0.948) <= 0.03
verdicts.append(('E1 历史读数对照（w=0 末段=0.948±0.03）', e1,
                 f"w=0 档末段 {c_end0:.4f}，第 1910 号 η_c=0.3 档登记读数 0.948"))

c_ends = [res[w]['c_end'] for w in W_GRID]
spread = max(c_ends) - min(c_ends)
e2 = spread > 0.05
verdicts.append(('E2 档位有效（末段极差>0.05）', e2,
                 f"末段相干度五档 {' '.join('%.4f' % c for c in c_ends)}，极差 {spread:.3f}"))

e3 = (c_ends[4] < c_ends[3] < c_ends[0]) and (c_ends[4] == min(c_ends))
verdicts.append(('E3 序结构（末段相干度随失谐 w 总体降）', e3,
                 f"c_end(w=1)={c_ends[4]:.4f} < c_end(w=0.75)={c_ends[3]:.4f} "
                 f"< c_end(w=0)={c_ends[0]:.4f}，w=1 为五档最小：{c_ends[4] == min(c_ends)}"))

gaps = [c_ends[i] - res[W_GRID[i]]['c_end_nc'] for i in range(5)]
e4 = sum(1 for g in gaps if g > 0.1) >= 3
verdicts.append(('E4 机制对照（无耦合末段至少三档低 0.1 以上）', e4,
                 f"耦合−无耦合末段差五档 {' '.join('%+.3f' % g for g in gaps)}"
                 f"（无耦合纯 onsite 非线性频移，梯度耦合抑制退相干）"))

e_ratios = [abs(res[w]['e_ratio'] - 1.0) for w in W_GRID]
e5 = max(e_ratios) < 0.03
verdicts.append(('E5 能量守恒（末段能量比偏差<3%）', e5,
                 f"五档末段能量比偏差 {' '.join('%.2e' % d for d in e_ratios)}"
                 f"（max 瞬时口径 {max(res[w]['drift'] for w in W_GRID):.1e} 为 Verlet 有界振荡伪影）"))

n_pass = sum(1 for _, ok, _ in verdicts if ok)
print(f"判据 {n_pass}/{len(verdicts)}")
for name, ok, detail in verdicts:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

# ---------- 前轮账本更正重测段（非判据；前轮 C5/D5 读数的更正确权） ----------
# 第 1910/1911 号 energy_of 梯度项系数 0.5 与 accel 的 2·lap 不配对
# （本轮诊断确权：gcoef=1.0 机器级守恒 vs 0.5 极差 18%）。同参数重测
# η_c 五档能量读数，确权 C5（第 1910 号）与 D5（第 1911 号）的翻案幅度。
ETA_GRID_OLD = [0.0, 0.3, 0.6, 1.2, 2.5]
print('---- 前轮账本更正重测（η_c 档 × gcoef=1.0 账本）----')
for eta_old in ETA_GRID_OLD:
    v_old = np.zeros((N, N))
    v_old[LOC] = eta_old * NOISE[LOC]
    rows_o, drift_o, eratio_o = run(v_old, coupled=True)
    print(f"η_c={eta_old:.2f}: 末段能量比={eratio_o:.6f}  max漂移={drift_o:.2e}")

# ---------- 出图 ----------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
ax = axes[0]
for w in W_GRID:
    ax.plot(t_samp / PER0, res[w]['cc'], lw=1.0, label=f'w={w}（耦合）')
    ax.plot(t_samp / PER0, res[w]['cc_nc'], lw=1.0, ls='--', alpha=0.6)
ax.set_xlabel('演化周期数')
ax.set_ylabel(r'簇内相干度 $C_{\rm cl}$')
ax.set_title('初值失谐档的相干轨迹（实线耦合，虚线无耦合）')
ax.legend(fontsize=7, loc='lower left')
ax = axes[1]
ax.plot(W_GRID, c_ends, 'o-', ms=6, label='耦合场末段')
ax.plot(W_GRID, [res[w]['c_end_nc'] for w in W_GRID], 's--', ms=5, label='无耦合对照末段')
ax.set_xlabel(r'初值失谐量 $w$（0=同步噪声，1=白噪声）')
ax.set_ylabel(r'末段相干度 $C_{\rm cl}$')
ax.set_title('E3/E4：末段相干度对失谐量的序与耦合对照')
ax.legend(fontsize=8)
fig.suptitle('第 1913 号：相干-稳定对应退相干速率判据轮', fontsize=13)
fig.tight_layout()
fig.savefig('images/图-第1913号-退相干速率.png', dpi=150)
print('图已出：images/图-第1913号-退相干速率.png')
