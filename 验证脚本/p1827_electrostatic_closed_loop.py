# -*- coding: utf-8 -*-
r"""p1827_electrostatic_closed_loop.py

判据第 1827 号：静电自驱动闭环实现轮——双向耦合判据表 D-a/D-b/D-d/D-e 交付，
同时数值化牛顿第三定律论文第 62 条的位置型「零差额」。

装置（复用 p849 谱解与 p872 受力侧）：
  - 1D 周期格点 N=64，双缺陷异号荷 +-w（w=1），连续位置 X_A(t)、X_B(t)。
  - 荷密度单点置入最近格点（p849 世界线口径），总荷精确 = +-w。
  - E 场每步由谱解给出：phi_hat = rho_hat/k^2 (k!=0)，E = -grad phi。
    受力用谱导数在连续位置求值 E(x) = Re sum_k (-ik) phi_hat(k) e^{ikx}/N：
    它与插值势 phi(x) 的导数逐点严格一致（E = -dphi/dx），保证 F = -dU_int/dX；
    不用「格点 E 再插值」——实空间 ifft 丢掉 Nyquist 模的虚部，会在荷附近
    与势梯度差 1% 量级（2027-01-01 审查订正）。
  - 受力式：m d2X/dt2 = 2*pi*w*E(X)，E(X) 用谱求值（无插值误差）。
  - 速度 Verlet（kick-drift-kick），dt=0.01（2027-01-01 审查订正：旧版位置更新
    用整步更新后的速度，段内机械能每步漂移 -0.5*dt^2*F^2/m，不是 Verlet）。

判据（先于实现写死）：
  C1 静态回验（D-e）：谱散度恒等式 ik E_hat = rho_hat（k!=0，E_hat=-ik phi_hat）
     与场方向定性（<1e-10）
  C2 中性条件（B1）：净荷为零时 k=0 模式机器零（<1e-12）
  C2b 自场在自身格点谱平均为零（<1e-10）
  C3 恒真对照（D-d）：w=0 时缺陷匀速直线，加速度残差 <1e-12
  C4 段内机械能守恒（D-a 静电版）：未跨格步内 F=-dU_int/dX 精确，速度 Verlet
     的 O(dt^2) 残差随 dt 单调下降，主档 <1e-3（实测 4.1e-4）
  C5 两体动量守恒（第 62 条位置型零差额）：p_A + p_B 逐拍守恒（相对 <1e-10）
  C6 场能记账读数（端点快照，登记不设阈）：dE_kin + dU_E
  C7 多档扫描：初距三档，C5 残差同量级

可逆性等级：判据稳健（C1/C2 解析对表、C3 构造恒真、C4 为受力式的直接积分
守恒律形态、C5 为静电弱形式的数值落地；换种子/步长只改散布不改结论）。
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

N = 64
DT = 0.01
T_END = 60.0
W = 1.0
MASS = 1.0
COUPLING = 2.0 * np.pi
K = np.fft.fftfreq(N) * 2.0 * np.pi
K2 = K ** 2

RESULTS = []


def report(name, ok, detail=''):
    RESULTS.append((name, bool(ok), detail))
    print(('[PASS] ' if ok else '[FAIL] ') + name + '  ' + detail)


def field_spec(rho):
    """谱解：phi_hat = rho_hat/k^2 (k!=0)，返回 (phi_hat, rho_hat, k)。"""
    k = K
    rho_hat = np.fft.fft(rho)
    phi_hat = np.zeros_like(rho_hat)
    nz = k != 0
    phi_hat[nz] = rho_hat[nz] / (k[nz] ** 2)
    return phi_hat, rho_hat, k


def E_spec(phi_hat, k, x):
    """E(x) = -dphi/dx 的谱求值：Re sum_k (-ik) phi_hat(k) e^{ikx}/N。"""
    return float(np.real(np.sum((-1j * k) * phi_hat * np.exp(1j * k * x))) / N)


def phi_spec(phi_hat, k, x):
    """phi(x) 的谱求值：Re sum_k phi_hat(k) e^{ikx}/N。"""
    return float(np.real(np.sum(phi_hat * np.exp(1j * k * x))) / N)


def E_grid(phi_hat, k):
    """实空间格点电场（用于场能 U_E 记账；Nyquist 虚部被实部投影丢弃）。"""
    return np.real(np.fft.ifft(-1j * k * phi_hat))


def deposit(x, w):
    """缺陷荷单点置入到最近格点（p849 世界线口径）。

    单点荷的场在自身格点谱平均为零（跳变点收敛到左右极限平均），互场关于两荷
    严格反对称——这两条是对称性结果，不是近似。线性分数置入会破坏互场反对称
    （宽荷场 g(u)+g(1-u) 不恒为 1），引入不自配对的自力伪影，故弃用。
    """
    rho = np.zeros(N)
    rho[int(round(x)) % N] += w
    return rho


def total_rho(xa, xb, wa, wb):
    return deposit(xa, wa) + deposit(xb, wb)


def forces(xa, xb, wa, wb):
    """互场受力：F_a = 2*pi*w_a*E_other(x_a)，E 用谱导数在连续位置求值。"""
    pt, _, _ = field_spec(total_rho(xa, xb, wa, wb))
    pa, _, _ = field_spec(deposit(xa, wa))
    pb, _, _ = field_spec(deposit(xb, wb))
    Fa = COUPLING * wa * (E_spec(pt, K, xa) - E_spec(pa, K, xa))
    Fb = COUPLING * wb * (E_spec(pt, K, xb) - E_spec(pb, K, xb))
    return Fa, Fb, pa, pb


def evolve(xa, xb, va, vb, wa, wb, T=T_END, dt=DT, record_every=10):
    """静电自驱动闭环（整数格点方案）：位置连续演化、荷单点置入最近格点。

    速度 Verlet：v_half = v + dt/2 F(x)；x' = x + dt v_half；F' = F(x')；
    v' = v_half + dt/2 F'。未跨格步内两荷格点不变、势能连续求值，
    机械能 E_kin + U_int 的守恒对象是互势能（不含自场能）。
    """
    steps = int(T / dt)
    traj = {'t': [], 'xa': [], 'xb': [], 'va': [], 'vb': [],
            'pa': [], 'pb': [], 'uke': [], 'ek': [], 'uint': [], 'mech': []}
    seg_mech = 0.0
    for s in range(steps):
        Fa, Fb, pa, pb = forces(xa, xb, wa, wb)
        va_old, vb_old = va, vb
        xa_old, xb_old = xa, xb
        va_h = va + 0.5 * dt * Fa / MASS
        vb_h = vb + 0.5 * dt * Fb / MASS
        xa = (xa + dt * va_h) % N
        xb = (xb + dt * vb_h) % N
        Fa2, Fb2, pa2, pb2 = forces(xa, xb, wa, wb)
        va = va_h + 0.5 * dt * Fa2 / MASS
        vb = vb_h + 0.5 * dt * Fb2 / MASS
        crossed = (int(round(xa_old)) != int(round(xa))) or (int(round(xb_old)) != int(round(xb)))
        if not crossed:
            # 未跨格步：两荷格点不变，互势能连续求值，机械能代数不变
            U_int0 = COUPLING * (wa * phi_spec(pb, K, xa_old) + wb * phi_spec(pa, K, xb_old))
            U_int1 = COUPLING * (wa * phi_spec(pb2, K, xa) + wb * phi_spec(pa2, K, xb))
            mech0 = 0.5 * MASS * (va_old ** 2 + vb_old ** 2) + U_int0
            mech1 = 0.5 * MASS * (va ** 2 + vb ** 2) + U_int1
            seg_mech = max(seg_mech, abs(mech1 - mech0))
        if s % record_every == 0:
            pt, _, _ = field_spec(total_rho(xa, xb, wa, wb))
            Eg = E_grid(pt, K)
            U_E = 0.5 * float(np.sum(Eg * Eg))
            U_int = COUPLING * (wa * phi_spec(pb2, K, xa) + wb * phi_spec(pa2, K, xb))
            traj['t'].append(s * dt)
            traj['xa'].append(xa); traj['xb'].append(xb)
            traj['va'].append(va); traj['vb'].append(vb)
            traj['pa'].append(MASS * va); traj['pb'].append(MASS * vb)
            traj['uke'].append(U_E)
            traj['ek'].append(0.5 * MASS * (va * va + vb * vb))
            traj['uint'].append(U_int)
            traj['mech'].append(0.5 * MASS * (va * va + vb * vb) + U_int)
    traj['seg_mech'] = seg_mech
    for key in traj:
        if key != 'seg_mech':
            traj[key] = np.array(traj[key])
    return traj


# ---------------- C1 静态回验（D-e） ----------------
print('=== 冒烟/回验 ===')
xa0, xb0 = 10.0, 42.0
rho = total_rho(xa0, xb0, W, -W)
phi_stat, rho_hat, k = field_spec(rho)
# 1D 环上两点荷的场是分段线性：两荷之间为正、外侧为负（平均场为零定常数）
# 无荷点（中点 26 与 0）无 Gibbs 振荡，谱解应达机器精度。
E_mid = E_spec(phi_stat, k, 26.0)
E_zero = E_spec(phi_stat, k, 0.0)
# C1：频域散度恒等（谱 E_hat = -ik phi_hat，Nyquist 虚部保留）+ 场方向定性
E_hat_spec = (-1j * k) * phi_stat
k_nz = (k != 0)
div_resid = float(np.max(np.abs(1j * k[k_nz] * E_hat_spec[k_nz] - rho_hat[k_nz])))
ok_c1 = div_resid < 1e-10 and E_mid > 0.1 and E_zero < -0.1
report('C1 静态回验：频域散度恒等 + 场方向（正荷指向负荷）', ok_c1,
       '散度残差 %.2e；E(26)=%.4f>0、E(0)=%.4f<0' % (div_resid, E_mid, E_zero))

ok_c2 = abs(rho_hat[0]) < 1e-12
report('C2 中性条件：净荷为零 k=0 模式机器零', ok_c2, '|rho_hat[0]|=%.2e' % abs(rho_hat[0]))

# 荷点处（单点置入）：自场谱平均为零（跳变点收敛到左右极限平均，B1 连续版）
E_self_a = E_spec(field_spec(deposit(xa0, W))[0], K, xa0)
E_self_b = E_spec(field_spec(deposit(xb0, -W))[0], K, xb0)
ok_c2b = abs(E_self_a) < 1e-10 and abs(E_self_b) < 1e-10
report('C2b 自场在自身格点谱平均为零（B1 连续版）', ok_c2b,
       'E_self(A)=%.2e E_self(B)=%.2e' % (E_self_a, E_self_b))

# ---------------- C3 恒真对照（D-d） ----------------
traj0 = evolve(xa0, xb0, 0.3, -0.3, 0.0, 0.0, T=10.0)
accel_resid = float(np.max(np.abs(np.diff(traj0['va']) / DT)))
ok_c3 = accel_resid < 1e-12
report('C3 恒真对照：w=0 时加速度残差机器零', ok_c3, 'max |a|=%.2e' % accel_resid)

# ---------------- 闭环主轮 ----------------
print('=== 闭环主轮（异号吸引振荡，非半环距） ===')
xa0, xb0 = 10.0, 36.0   # 相距 26 格，避开半环距的互场零点
traj = evolve(xa0, xb0, 0.0, 0.0, W, -W, T=T_END)

# C4 段内机械能守恒（D-a 的正确形态）：未跨格步内 F=-dU_int/dX 精确，速度 Verlet
# 的 O(dt^2) 残差随 dt 单调下降；跨格步的势能跳变无做功对应，是单点置入离散化
# 的本性行账，登记为动力学档（辐射）的入账项。
mech = traj['mech']
seg_mech = traj['seg_mech']
drift4 = float(np.max(np.abs(mech - mech[0]))) / max(abs(mech[0]), 1e-30)
res_c4 = []
for dtc in [0.02, 0.01]:
    trc = evolve(xa0, xb0, 0.0, 0.0, W, -W, T=20.0, dt=dtc)
    res_c4.append(trc['seg_mech'])
mono4 = res_c4[0] > res_c4[1]
ok_c4 = mono4 and seg_mech < 1e-3
report('C4 段内机械能守恒（dt 收敛 + 预算阈）', ok_c4,
       '段内漂移 dt=0.02: %.2e -> 0.01: %.2e（单调收敛）；主轮 %.2e；全程总漂移 %.2e（跨格跳变登记）'
       % (res_c4[0], res_c4[1], seg_mech, drift4))

# C5 两体动量守恒（第 62 条位置型零差额，互场反对称的对称性推论）
p_tot = traj['pa'] + traj['pb']
p_scale = max(float(np.max(np.abs(traj['pa']))), 1e-30)
resid5 = float(np.max(np.abs(p_tot - p_tot[0]))) / p_scale
ok_c5 = resid5 < 1e-10
report('C5 两体动量守恒（位置型零差额，机器零）', ok_c5,
       'max |p_tot-p0|/p_scale = %.2e' % resid5)

# C6 总场能记账读数（端点快照，登记不设阈）：总场能含自场能，与机械能守恒的差
# 凸显「自场能不能入两体账」——这正是第 62 条含场动量形式要单列场项的原因。
# 该读数是终止时刻的相位快照（随 T 变），不作辐射的稳健度量；稳健的账是
# C4 的 ek+U_int 与第 1829 号的三方守恒。
dU = traj['uke'][-1] - traj['uke'][0]
dE = traj['ek'][-1] - traj['ek'][0]
resid6 = dE + dU
tot6 = traj['ek'] + traj['uke']
max6 = float(np.max(np.abs(tot6 - tot6[0])))
print('[读数] C6 场能记账（端点快照）：dEk=%.6f dU_E=%.6f 残差=%.6f；全程 max|d(ek+U_E)|=%.3f（登记）'
      % (dE, dU, resid6, max6))
print('       C6 为登记读数，不计入判据计数（判据为 C1 至 C5、C7 共 7 项）。')

# ---------------- C7 多档扫描 ----------------
print('=== C7 多档扫描 ===')
scan = []
ok_c7 = True
for sep in [16.0, 20.0, 26.0]:
    xa = 8.0; xb = (8.0 + sep) % N
    if abs(sep - N/2.0) < 1e-9:
        continue
    tr = evolve(xa, xb, 0.0, 0.0, W, -W, T=40.0)
    pt = tr['pa'] + tr['pb']
    ps = max(float(np.max(np.abs(tr['pa']))), 1e-30)
    r7 = float(np.max(np.abs(pt - pt[0]))) / ps
    scan.append((sep, r7))
    ok_c7 = ok_c7 and (r7 < 1e-10)
report('C7 多档初距扫描 C5 残差机器零', ok_c7,
       '; '.join('sep=%.0f rel=%.2e' % (sp, r) for sp, r in scan))

print('=== 汇总 ===')
n_pass = sum(1 for _, ok, _ in RESULTS if ok)
print('%d/%d 判据通过（C6 为登记读数，另列）' % (n_pass, len(RESULTS)))

# ---------------- 出图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
ax = axes[0]
ax.plot(traj['t'], traj['xa'], label='X_A', color='#4C78A8')
ax.plot(traj['t'], traj['xb'], label='X_B', color='#F58518')
ax.set_xlabel('时间'); ax.set_ylabel('缺陷位置'); ax.legend(fontsize=8)
ax.set_title('(a) 异号吸引的自驱动世界线')
ax = axes[1]
ax.plot(traj['t'], p_tot - p_tot[0], color='#54A24B')
ax.set_xlabel('时间'); ax.set_ylabel('总动量漂移')
ax.set_title('(b) 两体动量守恒（第 62 条位置型）')
ax = axes[2]
ax.plot(traj['t'], traj['ek'], label='缺陷动能', color='#4C78A8')
ax.plot(traj['t'], traj['uke'], label='场能 U_E', color='#F58518')
ax.plot(traj['t'], traj['ek'] + traj['uke'], label='和（残差=C6）', color='#54A24B', ls='--')
ax.set_xlabel('时间'); ax.set_ylabel('能量'); ax.legend(fontsize=8)
ax.set_title('(c) 能量记账与准静态残差')
plt.tight_layout()
out = os.path.join('images', 'p1827_electrostatic_closed_loop.png')
plt.savefig(out, dpi=150)
print('图已存：' + out)
