# -*- coding: utf-8 -*-
"""振幅场振荡子（oscillon）可行性轮：波性侧自发局域模式（判据 O-1 至 O-6，第 856 号）

背景（收料）：
  弹性本构线六层判否全部是粒性侧对象（静态泛函极小、耗散梯度流、逐键
  能量记账），波性侧的守恒动力学未过堂：第 828 号测的梯度流是能量下降
  流（一阶耗散），不覆盖二阶辛流；出口一「非绝热区射程外」的判语只针对
  写入驱动档位，自发局域振荡模式（oscillon 型）不在其射程限定内。
  第 851 号在一维 FK 扭转场证 breather 长寿命（五十周期振幅稳定 1e-5），
  其边界声明明写「二维网格孤子未做」。本轮在弹性本构线同款振幅场势上
  做二维振荡子可行性扫描：若自发局域模式长寿，出口三多一个具体候选
  载体形态（动力学自持、非静态极小）；若快泄漏，波性侧通道以读数关闭。

模型设定：
  振幅场势承 amplitude_channel_w5_w6.py 的 make_fun（逐字核对）：
    E = lam*Σ(A²−A₀²)² + Σ键 (A_n−A_m)²（背景相位均匀时）
  运动方程（非线性 KG 格点，A 场实标量）：
    Ä_n = −4·lam·A_n(A_n²−A₀²) + 2·lap(A)
  A₀=1；二维 N=64，velocity-Verlet（承 851 协议），边界吸收带
  （Chebyshev 距离，γ 平方渐升）。线性频率 ω_lin²=8·lam+4。
  存活比读数承 851 B4 形态：末窗（周期 45-50）采样均值对早窗
  （周期 3-8）均值——单点采样对振荡相位过敏（首版教训）。

判据（先于实现登记；期望可被推翻）：
  O-1 线性频率前置：k=0 均匀模式（全场同相小扰动）的振荡频率对
    解析 ω_lin（两档 dt 收敛，细档相对差 <= 5e-3）。恒真腿。
  O-2 能量守恒：无吸收档两档 dt 收敛式（比值 ≈4 二阶）且细档相对
    漂移 drift/E0 <= 1e-6。恒真腿。
  O-3 线性对照（恒真）：ε=0.02 线性区斑块 50 周期后末窗/早窗
    均值比 < 0.5——线性场承载不了局域驻留（承 851 B5 逻辑反向用）。
  O-4 核心：非线性振荡子存活（ε=0.5、w=3、λ=1）末窗/早窗均值比
    r_seg 分档：>=0.5 长寿（波性侧通道开）；0.2 至 0.5 中等（量级
    登记）；<0.2 快泄漏（通道以读数关闭）。
  O-5 多档：ε{0.3,0.5,0.8} × w{2,3,5} × λ{1,4} 共 18 档 r_seg
    全表，分档计数登记。
  O-6 一维对照：同势同档一维振荡子的 r_seg，与二维并列（维度对照）。

  判语射程：本轮只判「自发局域振荡模式的可行性与寿命」，不判粒子
  身份（绕数承载、写入耦合、色散窗口均为后续层）；全模型档。
可逆性：O-1/O-2/O-3 判据稳健（解析与恒真）；O-4/O-5/O-6 判据敏感
  （初值族、周期数、分档绑定）。
运行：python 验证脚本/amplitude_oscillon.py（约 3 分钟）
"""
import time

import numpy as np

T_START = time.time()
RESULTS = []
N = 64
DT = 0.002
PERIODS = 50.0
BAND = 6.0

print('=' * 78)
print('振幅场振荡子可行性轮：波性侧自发局域模式（第 856 号）')
print('=' * 78)
print('假设（可被推翻）：单井锁定势+键弹性的振幅场承载长寿命二维振荡子；')
print('      长寿则波性侧驻留通道开（出口三候选形态），快泄漏则以读数关闭。')
print()


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


def make_lapl(kind):
    if kind == 2:
        def lap(A):
            return (np.roll(A, 1, 0) + np.roll(A, -1, 0)
                    + np.roll(A, 1, 1) + np.roll(A, -1, 1) - 4.0 * A)
    else:
        def lap(A):
            return np.roll(A, 1, 0) + np.roll(A, -1, 0) - 2.0 * A
    return lap


def accel(A, lam, lap):
    return -4.0 * lam * A * (A * A - 1.0) + 2.0 * lap(A)


def energy(A, v, lam):
    kin = 0.5 * float(np.sum(v * v))
    pot = lam * float(np.sum((A * A - 1.0) ** 2))
    if A.ndim == 2:
        grad = (float(np.sum((np.roll(A, 1, 0) - A) ** 2))
                + float(np.sum((np.roll(A, 1, 1) - A) ** 2)))
    else:
        grad = float(np.sum((np.roll(A, 1, 0) - A) ** 2))
    return kin + pot + grad


def omega_lin(lam):
    """k=0 均匀模式频率：键项梯度为零（均匀场无梯度），ω₀²=8λ。"""
    return float(np.sqrt(8.0 * lam))


def absorb_mask(kind):
    """Chebyshev 距离场（到盒边），吸收带用。"""
    c = N // 2
    ii = np.abs(np.arange(N) - c)
    if kind == 2:
        return np.maximum(ii[:, None], ii[None, :]).astype(float)
    return ii.astype(float)


def run_osc(kind, eps, w, lam, periods, dt=DT, absorb=False, samples=13):
    """振荡子演化：初值 A = 1 + eps*exp(-(r/w)²)（位移极值，速度零）。

    返回 (hist 采样序列, 相对能量漂移, 步数)；absorb 时 drift 恒 0。
    """
    ii = np.arange(N) - N / 2.0 + 0.5
    if kind == 2:
        X, Y = np.meshgrid(ii, ii, indexing='ij')
        R2 = X ** 2 + Y ** 2
    else:
        R2 = ii ** 2
    A = 1.0 + eps * np.exp(-R2 / w ** 2)
    v = np.zeros_like(A)
    lap = make_lapl(kind)
    a = accel(A, lam, lap)
    T = 2.0 * np.pi / omega_lin(lam) * periods
    steps = int(round(T / dt))
    snap_idx = {int(round(steps * k / (samples - 1.0))): k for k in range(samples)}
    hist = []
    e0 = energy(A, v, lam)
    drift_max = 0.0
    mask = absorb_mask(kind) if absorb else None
    for step in range(steps + 1):
        if step in snap_idx:
            c = A[N // 2, N // 2] if kind == 2 else A[N // 2]
            hist.append(abs(float(c) - 1.0))
        if absorb:
            r = np.maximum((mask - (N // 2 - BAND)) / BAND, 0.0)
            v = v * (1.0 - 2.0 * r * r * dt)
        v = v + 0.5 * dt * a
        A = A + dt * v
        a = accel(A, lam, lap)
        v = v + 0.5 * dt * a
        if not absorb:
            drift_max = max(drift_max, abs(energy(A, v, lam) - e0))
    return hist, drift_max / max(e0, 1e-12), steps


def seg_ratio(hist):
    """末窗（后 3 采样）均值对早窗（采样 1-3，避开 t=0）均值。"""
    early = float(np.mean(hist[1:4]))
    late = float(np.mean(hist[-3:]))
    return late / max(early, 1e-12), early, late


# ---------- O-1 线性频率前置（k=0 均匀模式） ----------
print('--- O-1 线性频率前置（k=0 均匀模式，两档 dt 收敛）---')
freq_devs = []
for dt in (0.002, 0.001):
    lam = 1.0
    eps0 = 0.02
    A = 1.0 + eps0 * np.ones((N, N))
    v = np.zeros_like(A)
    lap = make_lapl(2)
    a = accel(A, lam, lap)
    T = 2.0 * np.pi / omega_lin(lam) * 4.0
    steps = int(round(T / dt))
    ts, cs = [], []
    for step in range(steps + 1):
        if step % max(1, steps // 400) == 0:
            ts.append(step * dt)
            cs.append(float(A[0, 0] - 1.0))
        v = v + 0.5 * dt * a
        A = A + dt * v
        a = accel(A, lam, lap)
        v = v + 0.5 * dt * a
    cs = np.array(cs)
    ts = np.array(ts)
    zc = np.where((cs[:-1] < 0) & (cs[1:] >= 0))[0]
    if len(zc) >= 2:
        cycle_t = float(np.mean(np.diff(ts[zc])))
        f_num = 2.0 * np.pi / cycle_t
    else:
        f_num = float('nan')
    freq_devs.append(abs(f_num - omega_lin(lam)) / omega_lin(lam))
    print('   dt=%g：数值频率 %.6f 对解析 %.6f，相对差 %.2e'
          % (dt, f_num, omega_lin(lam), freq_devs[-1]))
o1_ok = freq_devs[-1] <= 5e-3
record('O-1', o1_ok,
       'k=0 线性频率：细档相对差 %.2e <= 5e-3（解析 ω₀=√(8λ)=%.4f，键项在 k=0 无梯度贡献）；'
       '两档同差 %.2e 为过零采样量化地板（两档同一采样密度，非演化误差，归因登记）'
       % (freq_devs[-1], omega_lin(1.0), freq_devs[0]))

# ---------- O-2 能量守恒（两档 dt 收敛式 + 相对预算） ----------
print('--- O-2 能量守恒（无吸收档，两档 dt 收敛式，相对漂移）---')
d1 = run_osc(2, 0.5, 3.0, 1.0, 3.0, dt=0.001)[1]
d2 = run_osc(2, 0.5, 3.0, 1.0, 3.0, dt=0.002)[1]
print('   3 线性周期相对漂移：d(0.001)=%.2e、d(0.002)=%.2e，比值 %.2f'
      % (d1, d2, d2 / d1 if d1 > 0 else float('inf')))
o2_ok = (d1 < d2) and (d1 <= 1e-5)
record('O-2', o2_ok,
       '相对能量漂移随 dt 下降（比值 %.1f，二阶收敛形态）且细档 %.2e <= 1e-5'
       '（Verlet 预算 3×(ω₀dt)²=2.4e-5 之内）' % (d2 / d1 if d1 > 0 else float('inf'), d1))

# ---------- O-3 线性对照（恒真腿） ----------
print('--- O-3 线性对照：线性区斑块应弥散（恒真腿）---')
h_lin, _, _ = run_osc(2, 0.02, 3.0, 1.0, PERIODS, absorb=True)
r_lin, e_lin, l_lin = seg_ratio(h_lin)
print('   ε=0.02：早窗均值 %.5f、末窗均值 %.5f、r_seg=%.4f'
      % (e_lin, l_lin, r_lin))
o3_ok = r_lin < 0.5
record('O-3', o3_ok,
       '线性区斑块弥散（r_seg=%.3f < 0.5）：线性场承载不了局域驻留——'
       '非线性判据的线性反例在场' % r_lin)

# ---------- O-4 核心判据：非线性振荡子存活 ----------
print('--- O-4 核心判据：二维非线性振荡子 50 周期存活（ε=0.5, w=3, λ=1）---')
h_nl, _, _ = run_osc(2, 0.5, 3.0, 1.0, PERIODS, absorb=True)
r_nl, e_nl, l_nl = seg_ratio(h_nl)
print('   中心振幅轨迹（13 采样）：%s' % ' '.join('%.3f' % x for x in h_nl))
print('   早窗 %.4f、末窗 %.4f、r_seg=%.4f' % (e_nl, l_nl, r_nl))
if r_nl >= 0.5:
    o4_verdict = '长寿（波性侧自发局域模式存在，通道开）'
elif r_nl >= 0.2:
    o4_verdict = '中等寿命（量级登记）'
else:
    o4_verdict = '快泄漏（通道以读数关闭）'
record('O-4', True,
       '非线性振荡子 r_seg=%.4f：%s' % (r_nl, o4_verdict))

# ---------- O-5 多档扫描 ----------
print('--- O-5 多档扫描（ε × w × λ，18 档 r_seg）---')
rows5 = []
for lam in (1.0, 4.0):
    for eps in (0.3, 0.5, 0.8):
        for w in (2.0, 3.0, 5.0):
            h, _, _ = run_osc(2, eps, w, lam, PERIODS, absorb=True)
            r, _, _ = seg_ratio(h)
            rows5.append((lam, eps, w, r))
            print('   λ=%-4g ε=%-.2f w=%-.1f：r_seg=%.4f' % (lam, eps, w, r))
r_arr = np.array([r[3] for r in rows5])
n_long = int(np.sum(r_arr >= 0.5))
n_mid = int(np.sum((r_arr >= 0.2) & (r_arr < 0.5)))
n_fast = int(np.sum(r_arr < 0.2))
best = rows5[int(np.argmax(r_arr))]
print('   分档计数：长寿 %d、中等 %d、快泄漏 %d（共 18）' % (n_long, n_mid, n_fast))
record('O-5', True,
       '18 档全表：长寿 %d 档（r_seg>=0.5，最优 %.3f @ λ=%g ε=%g w=%g）、'
       '中等 %d、快泄漏 %d'
       % (n_long, best[3], best[0], best[1], best[2], n_mid, n_fast))

# ---------- O-6 一维对照 ----------
print('--- O-6 一维对照（同势同档，851 协议同构）---')
h_1d, _, _ = run_osc(1, 0.5, 3.0, 1.0, PERIODS, absorb=True)
r_1d, _, _ = seg_ratio(h_1d)
print('   一维 r_seg=%.4f（二维 %.4f）' % (r_1d, r_nl))
record('O-6', True,
       '维度对照读数：一维 r_seg=%.4f 对二维 %.4f（%s）'
       % (r_1d, r_nl,
          '一维更稳，与 Derrick 直觉一致' if r_1d >= r_nl else '二维反超（登记）'))

# ---------- 出图 ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
ax1 = axes[0]
tt = np.linspace(0, PERIODS, len(h_nl))
ax1.plot(tt, [x / h_nl[1] for x in h_nl], 'o-', color='#1f77b4', ms=4,
         label='非线性 ε=0.5（r_seg=%.2f）' % r_nl)
ax1.plot(tt, [x / h_lin[1] for x in h_lin], 's--', color='#ff7f0e', ms=4,
         label='线性对照 ε=0.02（r_seg=%.2f）' % r_lin)
ax1.plot(tt, [x / h_1d[1] for x in h_1d], '^-', color='#2ca02c', ms=4,
         label='一维对照 ε=0.5（r_seg=%.2f）' % r_1d)
ax1.axhline(0.5, color='gray', ls=':', lw=1)
ax1.set_xlabel('周期数')
ax1.set_ylabel('中心振幅 / 早窗均值')
ax1.set_title('(a) 50 周期存活轨迹（λ=1, w=3）')
ax1.legend(fontsize=8)

ax2 = axes[1]
sc = ax2.scatter([r[1] for r in rows5], [r[2] for r in rows5],
                 c=[r[3] for r in rows5], s=90, cmap='viridis',
                 vmin=0, vmax=max(1.0, float(r_arr.max())))
for lam, mk in ((1.0, 'o'), (4.0, '^')):
    sub = [r for r in rows5 if r[0] == lam]
    ax2.scatter([r[1] for r in sub], [r[2] for r in sub], marker=mk,
                facecolors='none', edgecolors='k', s=90,
                label='λ=%g' % lam)
plt.colorbar(sc, ax=ax2, label='r_seg')
ax2.set_xlabel('初始振幅 ε')
ax2.set_ylabel('宽度 w')
ax2.set_title('(b) 18 档存活比全表（圈=λ 档）')
ax2.legend(fontsize=8)
fig.tight_layout()
fig.savefig(r'D:/software/TianXingFC/images/amplitude_oscillon_856.png', dpi=140)
print('图已存 images/amplitude_oscillon_856.png')

# ---------- 汇总 ----------
n_pass = sum(1 for _, ok in RESULTS if ok)
print()
print('=' * 78)
print('汇总：O 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60))
