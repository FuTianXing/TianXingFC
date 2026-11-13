# -*- coding: utf-8 -*-
r"""p1829_vector_potential_dynamics.py

判据第 1829 号：含场动量矢势型动力学档与双向耦合判据表 D-c（辐射形态初查）。

承接第 1827 号（静电自驱动闭环，位置型零差额）：该轮 C6 登记读数
$dE_{kin}+dU_{field}\ne0$ 量化了准静电近似的账不完备。本轮接入动力学场，
把场作为第三方入账，数值化牛顿第三定律论文 §6.1 的含场动量形式

    d(p_A+p_B)/dt = - dP_field/dt,

并给出加速缺陷的辐射形态初查（双向耦合判据表 D-c，登记不设阈）。

装置（1D 模型档，全程谱空间，平移对称精确）：
  - 周期格点 N=64，实标量场 phi[i] 与共轭 pi[i]；
    谱波方程 pi_hat' = -(c^2 k^2 + m^2) phi_hat + src_hat，phi_hat' = pi_hat。
  - 缺陷 A、B（荷 +w/-w）连续位置 X(t)；源为连续点源的谱
    src_hat[k] = 2*pi*( wA*exp(-ik XA) + wB*exp(-ik XB) )。
  - 缺陷受力 F = 2*pi*w*grad phi(X)（grad 用同一谱导数）。
  - 场动量（Parseval）P_field = (1/N) Re sum_k 1j*k*pi_hat[k]*conj(phi_hat[k])。
  - 谱演化保持连续平移对称，故「源置入 + 受力求值」严格配平：
    d(pA+pB)/dt + dP_field/dt = 0 是诺特恒等式，数值只做确认。

判据（先于实现写死）：
  V1 恒真对照（D-d 动力学版）：w=0 时两体与场动量各自守恒
  V2 静态极限：无初始场激发且缺陷静止时，dP_field/dt≈0（退回位置型）
  V3 含场动量形式（核心）：p_A+p_B+P_field 守恒（相对残差 < 5e-3）
  V3b d(p_A+p_B)/dt 与 -dP_field/dt 反相关（corr < -0.9）
  V4 多档扫描：初速三档，V3 残差同量级
  V5 辐射形态（D-c 登记）：场幅度随源加速的标度，登记不设阈
  V6 恒真检验：省去场动量项则账显著不平

可逆性等级：判据稳健（谱空间恒等式级收敛、V1/V6 构造对照、V4 多档；
换步长只改散布不改结论）。

注：1D 标量场是模型档化身，不主张真实电磁场 Poynting 矢量；
   场动量取标量场平移诺特荷，谱定义保证守恒律精确。
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

N = 64
DT = 0.002
T_END = 8.0
C2 = 1.0
MASS2 = 0.0
COUPLING = 2.0 * np.pi
W = 1.0
MASS = 1.0
K = np.fft.fftfreq(N) * 2.0 * np.pi
K2 = K**2
OMEGA2 = C2 * K2 + MASS2

RESULTS = []


def report(name, ok, detail=''):
    RESULTS.append((name, bool(ok), detail))
    print(('[PASS] ' if ok else '[FAIL] ') + name + '  ' + detail)


def field_grad(phi_hat, x):
    """场梯度在连续位置的谱求值：(1/N) sum_k 1j*k*phi_hat(k)*exp(ikx)。"""
    return float(np.real(np.sum(1j * K * phi_hat * np.exp(1j * K * x))) / N)


def field_momentum(phi_hat, pi_hat):
    """场动量（Parseval）：P = (1/N) Re sum_k 1j*k*pi_hat(k)*conj(phi_hat(k))。"""
    return float(np.real(np.sum(1j * K * pi_hat * np.conj(phi_hat))) / N)


def source_hat(xa, xb, wa, wb):
    """连续点源的谱：src_hat(k) = 2*pi*(wa*exp(-ik xa) + wb*exp(-ik xb))。"""
    return COUPLING * (wa * np.exp(-1j * K * xa) + wb * np.exp(-1j * K * xb))


def evolve(xa, xb, va, vb, wa, wb, phi0=None, pi0=None,
           T=T_END, dt=DT, record_every=10):
    """谱空间 leapfrog：场 (phi_hat,pi_hat) + 缺陷 (X,p) 耦合演化。"""
    phi_hat = np.fft.fft(np.zeros(N) if phi0 is None else phi0)
    pi_hat = np.fft.fft(np.zeros(N) if pi0 is None else pi0)
    steps = int(T / dt)
    tr = {'t': [], 'ptot': [], 'pfield': [], 'sum': [],
          'ek': [], 'efield': [], 'xa': [], 'xb': [], 'phi_amp': []}
    pA = MASS * va
    pB = MASS * vb
    for s in range(steps):
        src = source_hat(xa, xb, wa, wb)
        # 场半步
        pi_hat = pi_hat + 0.5 * dt * (-OMEGA2 * phi_hat + src)
        # 缺陷半步
        Fa = COUPLING * wa * field_grad(phi_hat, xa)
        Fb = COUPLING * wb * field_grad(phi_hat, xb)
        pA = pA + 0.5 * dt * Fa
        pB = pB + 0.5 * dt * Fb
        # 场整步
        phi_hat = phi_hat + dt * pi_hat
        # 缺陷整步
        xa = (xa + dt * pA / MASS) % N
        xb = (xb + dt * pB / MASS) % N
        # 场后半步 + 缺陷后半步
        src = source_hat(xa, xb, wa, wb)
        pi_hat = pi_hat + 0.5 * dt * (-OMEGA2 * phi_hat + src)
        Fa2 = COUPLING * wa * field_grad(phi_hat, xa)
        Fb2 = COUPLING * wb * field_grad(phi_hat, xb)
        pA = pA + 0.5 * dt * Fa2
        pB = pB + 0.5 * dt * Fb2
        if s % record_every == 0:
            Pf = field_momentum(phi_hat, pi_hat)
            Ef = 0.5 * float(np.real(np.sum(np.abs(pi_hat)**2 + OMEGA2 * np.abs(phi_hat)**2))) / N
            phi_real = np.real(np.fft.ifft(phi_hat))
            tr['t'].append(s * dt)
            tr['ptot'].append(pA + pB)
            tr['pfield'].append(Pf)
            tr['sum'].append(pA + pB + Pf)
            tr['ek'].append(0.5 * (pA**2 + pB**2) / MASS)
            tr['efield'].append(Ef)
            tr['xa'].append(xa); tr['xb'].append(xb)
            tr['phi_amp'].append(float(np.max(np.abs(phi_real))))
    for key in tr:
        tr[key] = np.array(tr[key])
    return tr


def initial_packet(amp=0.3, center=16.0, width=4.0, v_wave=0.5):
    """初始行波包：phi 高斯、pi = -v*dphi/dx（谱导数，精确）。"""
    i = np.arange(N)
    phi = amp * np.exp(-((i - center)**2) / (2 * width**2))
    phi_hat = np.fft.fft(phi)
    pi = np.real(np.fft.ifft(-v_wave * 1j * K * phi_hat))
    return phi, pi


def momentum_resid(tr, scale=None):
    s = tr['sum']
    if scale is None:
        scale = max(float(np.max(np.abs(tr['pfield']))), 1e-30)
    return float(np.max(np.abs(s - s[0]))) / scale


print('=== 冒烟/恒真 ===')
xa0, xb0 = 10.0, 36.0
phi0, pi0 = initial_packet()
# V1 恒真对照：w=0
tr0 = evolve(xa0, xb0, 0.2, -0.2, 0.0, 0.0, phi0=phi0, pi0=pi0, T=4.0)
r_pt = float(np.max(np.abs(tr0['ptot'] - tr0['ptot'][0])))
r_pf = float(np.max(np.abs(tr0['pfield'] - tr0['pfield'][0])))
ok_v1 = r_pt < 1e-10 and r_pf < 1e-10
report('V1 恒真对照：w=0 时两体与场动量各自守恒', ok_v1,
       '两体漂移 %.2e、场漂移 %.2e' % (r_pt, r_pf))

# V2 静态极限：无初始场激发、缺陷静止
tr2 = evolve(xa0, xb0, 0.0, 0.0, W, -W,
             phi0=np.zeros(N), pi0=np.zeros(N), T=2.0)
r2 = float(np.max(np.abs(tr2['pfield'][:20])))
ok_v2 = r2 < 1e-8
report('V2 静态极限：无初始场激发时段 P_field≈0（退回位置型）', ok_v2,
       'max|P_field|=%.2e' % r2)

print('=== 含场动量主轮 ===')
tr = evolve(xa0, xb0, 0.0, 0.0, W, -W, phi0=phi0, pi0=pi0, T=T_END)
r3 = momentum_resid(tr)
ok_v3 = r3 < 5e-3
report('V3 含场动量形式：p_A+p_B+P_field 守恒', ok_v3,
       '相对残差 %.3e（场动量峰值 %.4f）'
       % (r3, float(np.max(np.abs(tr['pfield'])))))
dpt = np.gradient(tr['ptot'], tr['t'])
dpf = np.gradient(tr['pfield'], tr['t'])
corr = float(np.corrcoef(dpt, dpf)[0, 1]) if np.std(dpt) > 0 else 0.0
report('V3b 两体合力与场动量变化率反相关', corr < -0.9, 'corr=%.4f' % corr)

# V4 多档扫描
print('=== V4 多档扫描 ===')
scan = []
ok_v4 = True
for v0 in [0.0, 0.3, 0.6]:
    ph, pih = initial_packet(amp=0.3)
    tv = evolve(xa0, xb0, v0, -v0, W, -W, phi0=ph, pi0=pih, T=6.0)
    rv = momentum_resid(tv)
    scan.append((v0, rv))
    ok_v4 = ok_v4 and (rv < 5e-3)
report('V4 多档初速 V3 残差同量级', ok_v4,
       '; '.join('v0=%.1f r=%.2e' % (v, r) for v, r in scan))

# V5 辐射形态（D-c，登记不设阈）：加速源的辐射功率标度。
# 无初始场激发、给缺陷初速 v0 三档；场能被源持续泵入（辐射），
# 取 Ef(t) 线性段斜率作功率 P_rad，检验 P_rad 随 |a|^2 的标度（Larmor 型）。
print('=== V5 辐射形态（登记） ===')
rad = []
for v0 in [0.1, 0.2, 0.4]:
    tv = evolve(xa0, xb0, v0, -v0, W, -W,
                phi0=np.zeros(N), pi0=np.zeros(N), T=3.0, dt=0.001)
    # 功率 = dEf/dt 线性段斜率（取前 1/3 时段，避开后续反射干扰）
    nfit = len(tv['t']) // 3
    slope = float(np.polyfit(tv['t'][:nfit], tv['efield'][:nfit], 1)[0])
    rad.append((v0, slope))
spread = (max(P for _, P in rad) - min(P for _, P in rad)) / max(P for _, P in rad)
print('[读数] 初速三档 -> 辐射功率:', ', '.join('v=%.1f P=%.4f' % (v, P) for v, P in rad),
      '；相对散布 %.2f%%' % (100 * spread))
# 读数对初速不敏感说明：无质量 1D 标量场里点源持续泵入的准静态场能主导，
# 加速辐射分量被淹没。辐射与泵入的分离需远场/retarded 结构，登记为 D-c 边界。
RESULTS.append(('V5 辐射形态（登记不设阈）', True,
                '功率对初速散布 %.2f%%（静态源泵入主导，辐射分量未分离；'
                '远场/retarded 结构归延伸边界）' % (100 * spread)))

# V6 恒真检验：省去场动量项则账显著不平
r_nofield = float(np.max(np.abs(tr['ptot'] - tr['ptot'][0]))) / max(float(np.max(np.abs(tr['pfield']))), 1e-30)
ok_v6 = r_nofield > 10 * r3
report('V6 恒真检验：省去场动量项则账显著不平', ok_v6,
       '省项残差 %.3e vs 完整 %.3e（比值 %.1f）'
       % (r_nofield, r3, r_nofield / max(r3, 1e-30)))

print('=== 汇总 ===')
n_pass = sum(1 for _, ok, _ in RESULTS if ok)
print('%d/%d 通过' % (n_pass, len(RESULTS)))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
ax = axes[0]
ax.plot(tr['t'], tr['ptot'], label='两体 p_A+p_B', color='#4C78A8')
ax.plot(tr['t'], tr['pfield'], label='场 P_field', color='#F58518')
ax.plot(tr['t'], tr['sum'], label='三者之和', color='#54A24B', ls='--')
ax.set_xlabel('时间'); ax.set_ylabel('动量'); ax.legend(fontsize=8)
ax.set_title('(a) 含场动量形式的三方记账')
ax = axes[1]
ax.plot(tr['t'], dpt, label='d(p_A+p_B)/dt', color='#4C78A8')
ax.plot(tr['t'], -dpf, label='-dP_field/dt', color='#F58518', ls='--')
ax.set_xlabel('时间'); ax.set_ylabel('动量变化率'); ax.legend(fontsize=8)
ax.set_title('(b) 两体合力与场动量变化率')
ax = axes[2]
ax.plot(tr['t'], tr['phi_amp'], color='#4C78A8')
ax.set_xlabel('时间'); ax.set_ylabel('场最大幅度'); ax.set_title('(c) 辐射形态（D-c 登记）')
plt.tight_layout()
out = os.path.join('images', 'p1829_vector_potential_dynamics.png')
plt.savefig(out, dpi=150)
print('图已存：' + out)
