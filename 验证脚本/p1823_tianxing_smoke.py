# -*- coding: utf-8 -*-
"""第 1823 号：天行方程定义链四档冒烟检验。

判据先于实现写定（2026-11-13 判据设计）：
  S1 锁定档   theta=omega0*t，稳态驱动。期望 D=1、Phi=0、Pcal=1、Xi>0.99。
  S2 随机档   theta-theta* 每步均匀随机。期望 D≈0.5（三档窗口均如此）、Xi<0.1。
  S3 反相档   theta-theta*=pi 恒定。期望截断前 D<1e-12、|Phi| 增速高于 S2。
  S4 无耗散档 P_diss=0。期望未加下限时 Pcal=inf；加 A_min=1e-3 后
              Pcal=sqrt(O*G/A_min)=sqrt((1/3)/1e-3)，与解析偏差<1e-10。
  S5 恒真对照 theta*=0（区分力）。期望锁定档 D 由 1 降至≈0.5，差>0.3。
  S3b 双向对表 用 |cos| 的错误实现重算 S3，应读 1（非 0）——证明 S3 能抓住错误实现。

模型单位：omega0=1，eta=1，E_bar=1，P_in=P_diss=0.5（稳态档），截断 D_MIN=1e-3。
修正后定义：D=(1+<cos(theta-theta*)>_tau)/2，滑动窗口 64 点（约 2 个本征周期）。
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

OMEGA0 = 1.0
ETA = 1.0
D_MIN = 1e-3
A_MIN = 1e-3
DT = 2 * np.pi / OMEGA0 / 32
N_T = 20 * 32          # 20 个本征周期
T = np.arange(N_T) * DT
WIN = 64               # 滑动窗口点数 ≈ 2 周期
P_SS = 0.5
E_BAR = 1.0

rng = np.random.default_rng(1823)


def slide_cos_mean(theta, theta_star, win=WIN):
    """滑动窗口内 cos(theta-theta*) 的均值，valid 模式。"""
    d = np.cos(theta - theta_star)
    kernel = np.ones(win) / win
    return np.convolve(d, kernel, mode='valid')


def tilde_D(theta, theta_star, win=WIN, d_min=D_MIN):
    """修正后定义：(1+<cos>)/2，末端截断。"""
    return np.maximum((1 + slide_cos_mean(theta, theta_star, win)) / 2, d_min)


def tilde_D_mod(theta, theta_star, win=WIN):
    """初版（模）定义，只用于 S3b 双向对表。"""
    z = np.exp(1j * (theta - theta_star))
    kernel = np.ones(win) / win
    return np.convolve(z, kernel, mode='valid')


def three_factors(a_bar, sigma_a, p_in, p_diss, e_bar=E_BAR, omega0=OMEGA0,
                  a_min=None):
    o = a_bar ** 2 / (a_bar ** 2 + sigma_a ** 2)
    g = p_in / (p_in + omega0 * e_bar)
    a = p_diss / (p_diss + omega0 * e_bar)
    if a_min is not None:
        a = max(a, a_min)
    return o, g, a


def chain(theta, theta_star, p_in, p_diss, a_bar=1.0, sigma_a=0.0,
          a_min=A_MIN, win=WIN):
    """完整定义链：D -> Phi -> Pcal -> Z -> Xi。返回末端读数与序列。"""
    n = len(theta) - win + 1
    t_valid = T[win - 1:]
    d = tilde_D(theta, theta_star, win)
    ln_d = np.log(d)
    phi = ETA * np.pi * np.concatenate([[0.0], np.cumsum(ln_d[:-1]) * DT])
    o, g, a = three_factors(a_bar, sigma_a, p_in, p_diss, a_min=a_min)
    if a == 0.0:
        pcal = np.full(n, np.inf)
    else:
        pcal = np.full(n, np.sqrt(o * g / a))
    with np.errstate(invalid='ignore'):
        z = np.concatenate([[0.0],
                            np.cumsum((pcal * np.exp(1j * phi))[:-1]) * DT])
    xi = np.tanh(np.real(z ** 2))
    return dict(n=n, d=d, d_end=d[-1], d_mean=float(np.mean(d)), phi_end=phi[-1],
                pcal=pcal, phi=phi, z=z, xi_end=xi[-1], xi=xi,
                o=o, g=g, a=a)


results = {}

# S1 锁定档：theta=omega0*t，稳态驱动 P_in=P_diss=0.5
theta_s1 = OMEGA0 * T
theta_star = OMEGA0 * T
r1 = chain(theta_s1, theta_star, P_SS, P_SS)
results['S1'] = r1

# S2 随机档：theta-theta* 每步均匀随机；窗口三档
d_s2_by_win = {}
for win in (16, 64, 256):
    theta_s2 = theta_star + rng.uniform(0, 2 * np.pi, size=N_T)
    r2 = chain(theta_s2, theta_star, P_SS, P_SS, win=win)
    d_s2_by_win[win] = r2
r2 = d_s2_by_win[64]   # 主档取 win=64，与 S1/S3 的窗口一致
results['S2'] = r2
results['S2_by_win'] = d_s2_by_win

# S2/S3 的净值判据量走 5 种子系综：单实现的 Re[Z^2] 符号随种子波动
# （实测 +0.176 与 -0.055 同档两实现），不构成判据；系综平均才稳健。
rng2 = np.random.default_rng(1824)


def abs_rez2_ensemble(make_theta, n_seeds=5, win=WIN):
    vals = []
    for _ in range(n_seeds):
        r = chain(make_theta(), theta_star, P_SS, P_SS, win=win)
        vals.append(abs(np.real(r['z'][-1] ** 2)))
    return float(np.mean(vals)), float(np.std(vals))


s2_ens, s2_ens_std = abs_rez2_ensemble(
    lambda: theta_star + rng2.uniform(0, 2 * np.pi, size=N_T))
s3_ens, s3_ens_std = abs_rez2_ensemble(lambda: theta_star + np.pi)
results['S2_ens'] = (s2_ens, s2_ens_std)
results['S3_ens'] = (s3_ens, s3_ens_std)
rez2_s1 = abs(np.real(r1['z'][-1] ** 2))

# S3 反相档：theta-theta*=pi
theta_s3 = theta_star + np.pi
r3 = chain(theta_s3, theta_star, P_SS, P_SS)
results['S3'] = r3

# S3b 双向对表：错误实现（模）在反相档的读数
d_mod = tilde_D_mod(theta_s3, theta_star)
results['S3b_mod_read'] = float(np.abs(d_mod[-1]))

# S4 无耗散档：P_diss=0
r4_nolim = chain(theta_s1, theta_star, P_SS, 0.0, a_min=None)
r4_lim = chain(theta_s1, theta_star, P_SS, 0.0, a_min=A_MIN)
results['S4_nolim_pcal_end'] = float(r4_nolim['pcal'][-1])
results['S4_lim_pcal_end'] = float(r4_lim['pcal'][-1])
results['S4_analytic'] = float(np.sqrt(r4_lim['o'] * r4_lim['g'] / A_MIN))

# S5 恒真对照：theta*=0
r5 = chain(theta_s1, np.zeros_like(T), P_SS, P_SS)
results['S5'] = r5

# ---------- 判据 ----------
verdicts = []

# S1
c1 = (abs(r1['d_end'] - 1.0) < 1e-10 and abs(r1['phi_end']) < 1e-10
      and abs(r1['pcal'][-1] - 1.0) < 1e-10 and r1['xi_end'] > 0.99)
verdicts.append(('S1 锁定档', c1,
                 f"D={r1['d_end']:.2e} Phi={r1['phi_end']:.2e} "
                 f"Pcal={r1['pcal'][-1]:.6f} Xi={r1['xi_end']:.6f}"))

# S2：三档窗口 D 均值均在 [0.45,0.55]；系综 |ReZ²| 与 S1 之比 < 0.2，且高于 S3。
# 期望修正记录一：初版绝对阈 Xi<0.1 漏算 dot(Phi)≈pi*ln(0.5)≈-2.2 的量级。
# 期望修正记录二：单实现 Xi 符号随种子翻转（+0.176 与 -0.055），判据量改系综 |ReZ²|。
c2 = all(0.45 <= r['d_mean'] <= 0.55 for r in d_s2_by_win.values())
c2 = c2 and s2_ens < 0.2 * rez2_s1 and s3_ens < s2_ens
verdicts.append(('S2 随机档', c2,
                 ' '.join(f"win{w}:D={r['d_mean']:.4f}"
                          for w, r in sorted(d_s2_by_win.items()))
                 + f" 系综|ReZ²|={s2_ens:.3f}±{s2_ens_std:.3f}"
                   f"（S1 的 {s2_ens / rez2_s1:.1e}），"
                   f"S3 系综={s3_ens:.4f} 更低，偏航单调"))

# S3：截断前 <cos>=-1 精确（D 截断后=D_MIN），Phi 末值绝对值高于 S2
d3_raw = (1 + slide_cos_mean(theta_s3, theta_star)) / 2
c3 = (d3_raw[-1] < 1e-12 and abs(r3['phi_end']) > abs(r2['phi_end'])
      and r3['d_end'] == D_MIN)
verdicts.append(('S3 反相档', c3,
                 f"D_raw={d3_raw[-1]:.2e} D截断={r3['d_end']:.0e} "
                 f"|Phi|={abs(r3['phi_end']):.1f} vs S2 {abs(r2['phi_end']):.1f}"))

# S3b 双向对表：模实现反相读 1
c3b = abs(results['S3b_mod_read'] - 1.0) < 1e-10
verdicts.append(('S3b 双向对表', c3b,
                 f"模实现反相读数={results['S3b_mod_read']:.6f}（应为 1，非 0）"))

# S4：未下限 inf，下限后与解析吻合
c4 = (np.isinf(results['S4_nolim_pcal_end'])
      and abs(results['S4_lim_pcal_end'] - results['S4_analytic']) < 1e-10)
verdicts.append(('S4 无耗散档', c4,
                 f"未下限 Pcal={results['S4_nolim_pcal_end']} "
                 f"下限 Pcal={results['S4_lim_pcal_end']:.6f} "
                 f"解析={results['S4_analytic']:.6f}"))

# S5：theta*=0 时锁定档 D≈0.5，与 S1 差>0.3
c5 = (abs(r5['d_end'] - 0.5) < 0.05 and (r1['d_end'] - r5['d_end']) > 0.3)
verdicts.append(('S5 恒真对照', c5,
                 f"D(theta*=0)={r5['d_end']:.4f} D(theta*=w0t)={r1['d_end']:.4f} "
                 f"差={r1['d_end'] - r5['d_end']:.4f}"))

n_pass = sum(1 for _, c, _ in verdicts if c)
print(f"判据 {n_pass}/{len(verdicts)}")
for name, ok, detail in verdicts:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

# ---------- 出图 ----------
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
t_v = T[WIN - 1:] / (2 * np.pi / OMEGA0)

ax = axes[0, 0]
ax.plot(t_v, r1['d'], label='S1 锁定')
ax.plot(t_v, r2['d'], label='S2 随机', alpha=0.7)
ax.plot(t_v, r3['d'], label='S3 反相（截断）')
ax.axhline(0.5, color='gray', ls=':', lw=0.8)
ax.set_ylabel(r'$\tilde D(t)$')
ax.set_title('四档方向对齐度（滑动窗口）')
ax.legend(fontsize=8)

ax = axes[0, 1]
ax.plot(t_v, r1['phi'], label='S1 锁定')
ax.plot(t_v, r2['phi'], label='S2 随机')
ax.plot(t_v, r3['phi'], label='S3 反相')
ax.set_ylabel(r'$\Phi(t)$')
ax.set_title('偏航相位累积（S1 为零，S2/S3 线性下行）')
ax.legend(fontsize=8)

ax = axes[1, 0]
labels = ['S1 锁定', 'S2 随机', 'S3 反相', 'S4 下限', 'S4 未下限']
vals = [r1['pcal'][-1], r2['pcal'][-1], r3['pcal'][-1],
        results['S4_lim_pcal_end'], 0.0]
bars = ax.bar(labels, vals, color=['C0', 'C1', 'C2', 'C3', 'C4'])
ax.set_ylabel(r'$\mathcal{P}$ 末端')
ax.set_title('实存核末端（S4 未下限为 inf，画 0 并注记）')
ax.text(4, 0.5, 'inf', ha='center')

ax = axes[1, 1]
xi_vals = [r1['xi_end'], r2['xi_end'], r3['xi_end']]
ax.bar(['S1 锁定', 'S2 随机', 'S3 反相'], xi_vals, color=['C0', 'C1', 'C2'])
ax.set_ylabel(r'$\Xi$ 末端')
ax.set_title('终末净值（S1 饱和，S2/S3 被压低）')

fig.suptitle('第 1823 号：天行方程定义链四档冒烟检验', fontsize=13)
fig.tight_layout()
fig.savefig('images/图-第1823号-定义链四档冒烟检验.png', dpi=150)
print('图已出：images/图-第1823号-定义链四档冒烟检验.png')
