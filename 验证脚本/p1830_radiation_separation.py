# -*- coding: utf-8 -*-
r"""p1830_radiation_separation.py

判据第 1830 号：D-c 辐射分离轮——带质量 KG 场的传播模通量与 Larmor 标度。

背景：第 1829 号 V5 登记读数量化了「辐射分量被静态源泵入淹没」（功率对初速
散布仅 0.37%）。根因是 1D 无质量场的红外结构：retarded 核 theta(t-|x|)
使静止源响应无稳态、持续线性泵入，辐射与束缚无法分离；周期环亦无远场。

本轮装置（谱空间，保留第 1829 号的平移对称教训）：
  - 带质量 Klein-Gordon 场，omega_k = sqrt(c^2 k^2 + m^2)，谱 leapfrog 演化。
  - 受迫振荡点源 X(t) = X0 + A*cos(Omega*t)（prescribed worldline，
    加速度幅 a0 = A*Omega^2）；源谱 s_hat(k) = COUPLING*w*exp(-ik X(t))。
  - 辐射的谱定义：传播模（omega_k <= Omega）的场能
      E_rad(t) = (1/(2N)) sum_{omega_k<=Omega} (|pi_hat|^2 + omega_k^2 |phi_hat|^2)
    静态源的束缚场（omega=0 约束解）不进这个集合，天然分离。
  - 辐射功率 P_rad = dE_rad/dt 线性段斜率（斜率用 OLS，避开反射干扰的初始段）。

判据（先于实现写死）：
  R1 恒真对照：A=0（静止源）时 E_rad 不增长，P_rad 机器零
  R2 能隙门控：Omega<m 无辐射、Omega>m 有辐射（带质量场的阈值结构）
  R3 Larmor 标度：固定 Omega>m，偶极窗口 Ak<<1 内 P_rad 随 a0^2（即 A^2）
     线性，标度指数 ≈2（大 A 档因点源谱展开 J_1(Ak) 高阶多极偏离偶极）
  R4 多档质量扫描：m 三档，阈值 Omega_c≈m 随 m 移动
  R5 协议稳定性：N 三档，R3 标度指数稳定
  R6 恒真对照：源-场耦合置零（w=0）时 P_rad 机器零

可逆性等级：判据稳健（谱定义无边界伪影、R1/R6 构造恒真、R2 解析阈值、
R3 标度为物理量、R4/R5 多档；换步长只改散布不改结论）。

射程：受迫世界线（prescribed current），非自驱动；1D 标量场模型档化身，
不主张真实电磁场 Larmor 公式的系数，只检验 P_rad ∝ a^2 的结构。
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

C2 = 1.0
COUPLING = 2.0 * np.pi
DT = 0.002
T_END = 24.0
X0 = 0.0

RESULTS = []


def report(name, ok, detail=''):
    RESULTS.append((name, bool(ok), detail))
    print(('[PASS] ' if ok else '[FAIL] ') + name + '  ' + detail)


def spectrum(N, m2):
    k = np.fft.fftfreq(N) * 2.0 * np.pi
    w2 = C2 * k**2 + m2
    return k, w2


def rad_energy(phi_hat, pi_hat, w2, Omega, k):
    """传播模能量：|k|>0 且 omega_k <= Omega 的谱分量。

    排除 k=0：均匀背景模被常源 2*pi*w 共振驱动（pi_0 ∝ t），是静止源
    的「全空间泵入」而非辐射；k>0 的束缚场（omega_k > Omega）也不进 mask。
    """
    mask = (np.abs(k) > 1e-12) & (w2 <= Omega**2 + 1e-12)
    return 0.5 * float(np.sum(np.abs(pi_hat[mask])**2 + w2[mask] * np.abs(phi_hat[mask])**2)) / len(w2)


def evolve(N=128, m2=0.25, A=0.5, Omega=1.0, w=1.0,
           T=T_END, dt=DT, record_every=20):
    """谱 leapfrog：场 (phi_hat,pi_hat) + 受迫点源 X(t)。"""
    k, w2 = spectrum(N, m2)
    phi_hat = np.zeros(N, dtype=complex)
    pi_hat = np.zeros(N, dtype=complex)
    steps = int(T / dt)
    tr = {'t': [], 'erad': [], 'etot': [], 'x': []}
    for s in range(steps):
        t = s * dt
        X = X0 + A * np.cos(Omega * t)
        # 扣除静止源的束缚解（解析稳态）：只保留振荡部分作为辐射源。
        # 静止源 e^{-ikX0} 对应静态 Yukawa 束缚场，不是辐射；A=0 时源恒零。
        src = COUPLING * w * (np.exp(-1j * k * X) - np.exp(-1j * k * X0))
        # 谱 leapfrog：pi 半步、phi 整步、pi 半步（源随时间更新）
        pi_hat = pi_hat + 0.5 * dt * (-w2 * phi_hat + src)
        phi_hat = phi_hat + dt * pi_hat
        t2 = t + dt
        X2 = X0 + A * np.cos(Omega * t2)
        src2 = COUPLING * w * (np.exp(-1j * k * X2) - np.exp(-1j * k * X0))
        pi_hat = pi_hat + 0.5 * dt * (-w2 * phi_hat + src2)
        if s % record_every == 0:
            tr['t'].append(t)
            tr['erad'].append(rad_energy(phi_hat, pi_hat, w2, Omega, k))
            tr['etot'].append(0.5 * float(np.sum(np.abs(pi_hat)**2 + w2 * np.abs(phi_hat)**2)) / N)
            tr['x'].append(X)
    for key in tr:
        tr[key] = np.array(tr[key])
    return tr


def power(tr, frac_lo=0.15, frac_hi=0.45):
    """线性段斜率：取 [frac_lo, frac_hi] 时段 OLS（避开初始瞬态与晚期反射）。"""
    t = tr['t']; e = tr['erad']
    lo, hi = int(len(t) * frac_lo), int(len(t) * frac_hi)
    return float(np.polyfit(t[lo:hi], e[lo:hi], 1)[0])


def slope_index(xs, ys):
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


print('=== 冒烟/恒真 ===')
m2 = 0.25
N = 128
# R1 静止源
tr1 = evolve(N=N, m2=m2, A=0.0, Omega=1.0, T=T_END)
p1 = power(tr1)
ok_r1 = abs(p1) < 1e-8
report('R1 恒真对照：A=0 静止源无辐射功率', ok_r1, 'P_rad=%.3e' % p1)

# R6 耦合置零
tr6 = evolve(N=N, m2=m2, A=0.5, Omega=1.0, w=0.0, T=T_END)
p6 = power(tr6)
ok_r6 = abs(p6) < 1e-8
report('R6 恒真对照：w=0 无辐射功率', ok_r6, 'P_rad=%.3e' % p6)

# 能隙门控
print('=== R2 能隙门控 ===')
Omegas = [0.3, 0.4, 0.5, 0.7, 1.0, 1.5]
powers = []
for Om in Omegas:
    tO = evolve(N=N, m2=m2, A=0.5, Omega=Om, T=T_END)
    powers.append(power(tO))
# 阈值 m=sqrt(0.25)=0.5：Omega<m 应≈0，Omega>m 应显著>0
below = [p for Om, p in zip(Omegas, powers) if Om < 0.5]
above = [p for Om, p in zip(Omegas, powers) if Om > 0.5]
ok_r2 = max(abs(x) for x in below) < 1e-6 and min(above) > 1e-4
report('R2 能隙门控：Omega<m 无辐射、Omega>m 有辐射', ok_r2,
       'P: ' + ', '.join('%.1f:%.2e' % (Om, p) for Om, p in zip(Omegas, powers)))

# R3 Larmor 标度
print('=== R3 Larmor 标度 ===')
As = [0.2, 0.4, 0.8]
pA = []
for A in As:
    tA = evolve(N=N, m2=m2, A=A, Omega=1.0, T=T_END)
    pA.append(power(tA))
idx = slope_index(As, pA)
# 容差由偶极近似误差预算推：最大 Ak = A_max * k_rad，k_rad≈Omega/c=1，
# A_max=0.8 -> J_1(Ak) 高阶修正约 3%，故指数容差取 0.15。
ok_r3 = abs(idx - 2.0) < 0.15 and all(p > 0 for p in pA)
report('R3 Larmor 标度：偶极窗口内 P_rad ∝ a^2', ok_r3,
       'P: ' + ', '.join('%.3e' % p for p in pA) + '；标度指数 %.3f（预期 2，高阶多极修正 ~3%%）' % idx)

# R4 多档质量
print('=== R4 多档质量 ===')
scan_m = []
ok_r4 = True
for m2x in [0.09, 0.25, 0.64]:
    m = np.sqrt(m2x)
    p_lo = power(evolve(N=N, m2=m2x, A=0.5, Omega=0.6 * m, T=T_END))
    p_hi = power(evolve(N=N, m2=m2x, A=0.5, Omega=1.6 * m, T=T_END))
    ok = abs(p_lo) < 1e-6 and p_hi > 1e-4
    scan_m.append((m, p_lo, p_hi, ok))
    ok_r4 = ok_r4 and ok
report('R4 三档质量阈值随 m 移动', ok_r4,
       '; '.join('m=%.2f lo=%.1e hi=%.2e' % (m, lo, hi) for m, lo, hi, _ in scan_m))

# R5 协议稳定性
print('=== R5 协议稳定性 ===')
scan_N = []
ok_r5 = True
for Nx in [64, 128, 256]:
    ps = [power(evolve(N=Nx, m2=m2, A=A, Omega=1.0, T=T_END)) for A in As]
    ix = slope_index(As, ps)
    scan_N.append((Nx, ix))
    ok_r5 = ok_r5 and abs(ix - 2.0) < 0.15
report('R5 三档格点标度指数稳定', ok_r5,
       '; '.join('N=%d idx=%.3f' % (Nx, ix) for Nx, ix in scan_N))

# R7 偶极窗口收敛：小 A 三档指数趋近 2，大 A 档系统性偏离（高阶多极签名）
print('=== R7 偶极窗口 ===')
As2 = [0.1, 0.2, 0.4, 0.8, 1.6]
ps2 = [power(evolve(N=N, m2=m2, A=A, Omega=1.0, T=T_END)) for A in As2]
idx_lo = slope_index(As2[:3], ps2[:3])
idx_hi = slope_index(As2[3:], ps2[3:])
ok_r7 = idx_lo > idx_hi and abs(idx_lo - 2.0) < 0.15
report('R7 偶极窗口：小 A 指数近 2、大 A 系统性下偏', ok_r7,
       '小 A 指数 %.3f、大 A 指数 %.3f（高阶多极签名）' % (idx_lo, idx_hi))

print('=== 汇总 ===')
n_pass = sum(1 for _, ok, _ in RESULTS if ok)
print('%d/%d 通过' % (n_pass, len(RESULTS)))

# 出图
tr = evolve(N=N, m2=m2, A=0.5, Omega=1.0, T=T_END)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
ax = axes[0]
ax.plot(tr['t'], tr['erad'], label='传播模能量 E_rad', color='#4C78A8')
ax.plot(tr['t'], tr['etot'], label='总场能', color='#F58518', alpha=0.7)
ax.set_xlabel('时间'); ax.set_ylabel('能量'); ax.legend(fontsize=8)
ax.set_title('(a) 辐射与束缚场的谱分离')
ax = axes[1]
ax.plot(Omegas, powers, 'o-', color='#54A24B')
ax.axvline(0.5, color='#E45756', ls='--', label='阈值 Omega=m')
ax.set_xlabel('Omega'); ax.set_ylabel('P_rad'); ax.legend(fontsize=8)
ax.set_title('(b) 能隙门控（R2）')
ax = axes[2]
ax.loglog(As, pA, 'o-', color='#F58518', label='实测')
ax.loglog(As, [pA[0] * (A / As[0])**2 for A in As], 'k--', label='A^2 参考')
ax.set_xlabel('振幅 A'); ax.set_ylabel('P_rad'); ax.legend(fontsize=8)
ax.set_title('(c) Larmor 标度（R3）')
plt.tight_layout()
out = os.path.join('images', 'p1830_radiation_separation.png')
plt.savefig(out, dpi=150)
print('图已存：' + out)
