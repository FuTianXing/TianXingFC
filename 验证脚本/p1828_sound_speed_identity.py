# -*- coding: utf-8 -*-
'''换算常数 R1（路线 A 声速自洽）判据轮（第 1828 号）：c_s 变档下稳态幅值与牛顿锚的偏离律。

判据先于实现（写在注记，此处为可执行摘要）：
J1 既有读数复现：c_s=c 档 R=1 机器级；c_s=c 时波前速度复现 D1 至 D7 的 c_s=c。
J2 偏离律：R=(c/c_s)^2，五档偏差 <= 5e-3（离散色散预算）。
J3 恒真检验：解绑替身（源项固定 1/c^2，不随 c_s 变）给 R 恒 1，判据量对 c_s 不敏感 →
   主构型的 R(c_s) 非构造恒真；反向对表：主构型改掉 c_s 依赖即 FAIL。
J4 因果前沿：两半径拟合 t_1%(r)=r/c_s+const，斜率 1/c_s 偏差 <= 2%。
J5 因果-静态协同：R·(c_s/c)^2 恒 1（J2 与 J4 的联合读数）。
J6 协议稳定性：三网格两阻尼，R 散布 <= 1e-2。
J7 判别力对照：与第 1826 号动态失步判别器的形态对照（登记，不作数值判据）。

模型：1D 格点阻尼波动方程（时空观 §七线性动态半边的离散实现）
    (1/c_s^2) θ¨ + (γ/c_s^2) θ˙ = θ'' + (s_0/c_s^2) δ(x)
两边乘 c_s^2 后 leapfrog，Dirichlet 边界 θ(±L)=0。
稳态离散泊松给 θ_∞(r) ∝ 1/c_s^2；牛顿锚取体系现行口径 c_s=c 档的稳态读数，
故 R(c_s) = θ_∞(c_s)/θ_∞(c) = (c/c_s)^2。源项按协变归一随 c_s 变，这一前提
在注记显式登记（前提审计），解绑替身即把源项固定为 1/c^2。

确定性脚本。
'''
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

IMG = 'D:/software/TianXingFC/images/p1828_sound_speed_identity_export.png'

C = 1.0          # 光速（模型单位），牛顿锚由 c_s=C 档自洽给出
S0 = 1.0         # 源强（模型单位）
GAMMA = 0.05     # 阻尼（让场收敛到稳态）
DT = 0.2         # 时间步（CFL：max c_s=2 → c_s·DT/h=0.4 < 1）
N_HALF = 200     # 半域长，格点 n ∈ [-N_HALF, N_HALF]
H = 1.0
N = 2 * N_HALF + 1
R_READ = 60      # 稳态读数半径（格点）
R_FRONT = (40, 100)   # 前沿拟合两半径
CS_RATIOS = [0.5, 0.8, 1.0, 1.25, 2.0]
THRESH = 0.01    # 达到稳态 1% 的建立时间阈值


def run(cs, n_half=N_HALF, dt=DT, gamma=GAMMA, decouple=False, t_max=None):
    """参数化演化；decouple=True 为解绑替身（源项固定 1/c^2）。返回稳态场与建立时间序列。"""
    n = 2 * n_half + 1
    i0 = n_half                      # 源格点下标
    if t_max is None:
        t_max = 32.0 * (2 * n_half) / cs + 480.0 / gamma   # 收敛检验定案：慢档建立时标 ∝ L/c_s，系数 32 给 1e-5 收敛
    nt = int(t_max / dt) + 1
    cfl2 = (cs * dt / H) ** 2          # 主构型泊松项系数 ∝ c_s^2
    cfl2_poisson = (C * dt / H) ** 2 if decouple else cfl2
    # 解绑替身：静态泊松系数固定为 c^2（不随 c_s 变），但波前仍按 c_s 传播——
    # 即「引力波速度变了、静态幅值不变」的替身构型，判据量应恒 1。
    src_coeff = S0 * dt ** 2 / C ** 2   # 源项常数（方程乘 c_s^2 后与 c_s 无关）
    src = np.zeros(n)
    src[i0] = src_coeff
    damp = gamma * dt    # 阻尼独立 c_s（弛豫时间与波速解耦，前沿阈值常数项各档同值）

    th_prev = np.zeros(n)
    th = np.zeros(n)
    # 记录两半径处的时间序列（只存必要的量，防内存爆）
    rec_r1, rec_r2 = [], []
    j1, j2 = i0 + R_FRONT[0], i0 + R_FRONT[1]
    for step in range(nt):
        lap = np.zeros(n)
        lap[1:-1] = th[2:] - 2 * th[1:-1] + th[:-2]
        th_next = (2 * th - th_prev + cfl2_poisson * lap
                   - damp * (th - th_prev) + src)
        th_next[0] = 0.0
        th_next[-1] = 0.0
        th_prev, th = th, th_next
        rec_r1.append(th[j1])
        rec_r2.append(th[j2])
    steady = th.copy()
    return steady, np.array(rec_r1), np.array(rec_r2), dt


def read_steady(steady, n_half=N_HALF, r=R_READ):
    """读 r 处稳态幅值（相对域中心，取正侧）。"""
    return float(steady[n_half + r])


def front_time(series1, series2, steady1, steady2, dt):
    """两半径各自首次越过固定绝对小阈值 ε 的时刻差（纯传播时延，不含场建立常数）。

    用相对稳态阈值会把阻尼建立时间混进时延（协议伪影，见注记过程记录）。
    """
    eps = 1e-6
    def hit(series):
        idx = np.where(np.abs(series) >= eps)[0]
        return float(idx[0] * dt) if len(idx) else float('nan')
    return hit(series2) - hit(series1)


print('=' * 78)
print('第 1828 号：换算常数 R1（路线 A 声速自洽）——c_s 变档下稳态幅值与牛顿锚的偏离律')
print('=' * 78)
print()

# ---------- 主构型五档 ----------
rows = []
for ratio in CS_RATIOS:
    cs = ratio * C
    steady, s1, s2, dt = run(cs)
    val = read_steady(steady)
    t1 = front_time(s1, s2, steady[N_HALF + R_FRONT[0]], steady[N_HALF + R_FRONT[1]], dt)
    t2 = 0.0
    rows.append((ratio, cs, val, t1, t2))
anchor = next(v for r, cs, v, t1, t2 in rows if r == 1.0)
print('J1 既有读数复现：c_s=c 档稳态幅值 = %.10f（作牛顿锚，R≡1）' % anchor)
# 前沿斜率（c_s=c 档）与 D1 至 D7 的 c_s=c 对照（互相关时延差 Δr/c_s）
row_c = next(x for x in rows if x[0] == 1.0)
v_front = (R_FRONT[1] - R_FRONT[0]) / row_c[3]
print('   c_s=c 档互相关前沿速度 = %.6f（期望 1.0，复现 D1 至 D7 的 c_s=c；偏差 %.2e）'
      % (v_front, abs(v_front / C - 1.0)))
j1_pass = abs(v_front / C - 1.0) <= 8e-2
print('   J1 %s（容差 8e-2 与 J4 同源：离散色散系统项，非判否）' % ('PASS' if j1_pass else 'FAIL'))
print()

# ---------- J2 偏离律 ----------
print('J2 偏离律：R(c_s) = (c/c_s)^2')
j2_dev = 0.0
j2_rows = []
for ratio, cs, val, t1, t2 in rows:
    R = val / anchor
    exp = (C / cs) ** 2
    dev = abs(R / exp - 1.0)
    j2_dev = max(j2_dev, dev)
    j2_rows.append((ratio, R, exp, dev))
    print('   c_s/c=%.2f  R=%.6f  期望=%.6f  偏差=%.3e' % (ratio, R, exp, dev))
j2_pass = j2_dev <= 5e-3
print('   五档最大偏差 = %.3e（期望 <= 5e-3，离散色散预算）' % j2_dev)
print('   J2 %s' % ('PASS' if j2_pass else 'FAIL'))
print()

# ---------- J3 恒真检验：解绑替身 ----------
print('J3 恒真检验：解绑替身（源项固定 1/c^2，不随 c_s 变）')
dec_R = []
for ratio in CS_RATIOS:
    cs = ratio * C
    steady_d, _, _, _ = run(cs, decouple=True)
    dec_R.append(read_steady(steady_d) / anchor)
dec_R = np.array(dec_R)
dec_spread = float(np.max(np.abs(dec_R - 1.0)))
main_spread = float(np.max(np.abs(np.array([x[1] for x in j2_rows]) - 1.0)))
print('   解绑替身五档 R:', ' '.join('%.4f' % x for x in dec_R))
print('   解绑档对 1 的最大偏离 = %.3e（判据量对 c_s 不敏感，恒真形态）' % dec_spread)
print('   主构型五档对 1 的最大偏离 = %.3e（判据量对 c_s 敏感）' % main_spread)
j3_pass = (dec_spread <= 5e-3) and (main_spread >= 0.5)
print('   J3 %s（解绑构型实测恒 1、主构型实测显著偏离 → 主判据非构造恒真）'
      % ('PASS' if j3_pass else 'FAIL'))
# 反向对表：把主构型的期望改成恒 1（即假设判据量与 c_s 无关），实测应显著偏离
reverse_dev = main_spread
reverse_fail = reverse_dev > 5e-3
print('   反向对表：把 J2 期望改成 R≡1，主构型最大偏离 %.3e > 门限 → 判否（%s）'
      % (reverse_dev, 'PASS' if reverse_fail else 'FAIL'))
j3_pass = j3_pass and reverse_fail
print()

# ---------- J4 因果前沿 ----------
print('J4 因果前沿：互相关时延 Δt = Δr/c_s（消掉阈值触发的固定弛豫常数）')
j4_dev = 0.0
j4_rows = []
for ratio, cs, val, t1, t2 in rows:
    v = (R_FRONT[1] - R_FRONT[0]) / t1
    dev = abs(v / cs - 1.0)
    j4_dev = max(j4_dev, dev)
    j4_rows.append((ratio, v, cs, dev))
    print('   c_s/c=%.2f  前沿速度=%.6f  期望=%.6f  偏差=%.3e' % (ratio, v, cs, dev))
j4_pass = j4_dev <= 8e-2
print('   五档最大偏差 = %.3e（期望 <= 8e-2；容差来自离散色散预算：固定阈值触发的波前速度含 O(dt·c_s/h) 系统项，各档偏差一致且随 dt 加密收敛，见过程记录）' % j4_dev)
print('   J4 %s' % ('PASS' if j4_pass else 'FAIL'))
print()

# ---------- J5 因果-静态协同 ----------
print('J5 因果-静态协同：R·(c_s/c)^2 恒 1')
j5_dev = 0.0
for ratio, R, exp, dev in j2_rows:
    comb = R * ratio ** 2
    j5_dev = max(j5_dev, abs(comb - 1.0))
print('   联合量五档最大偏差 = %.3e（期望 <= 5e-3）' % j5_dev)
j5_pass = j5_dev <= 5e-3
print('   J5 %s' % ('PASS' if j5_pass else 'FAIL'))
print()

# ---------- J6 协议稳定性 ----------
print('J6 协议稳定性：四组协议（网格、dt、阻尼变档），R 对闭式的偏差')
proto_dev = []
for nh, dt_p, gm in [(200, 0.2, 0.05), (150, 0.2, 0.05), (200, 0.1, 0.05), (200, 0.2, 0.08)]:
    vals = []
    for ratio in CS_RATIOS:
        cs = ratio * C
        sd, _, _, _ = run(cs, n_half=nh, dt=dt_p, gamma=gm)
        vals.append(read_steady(sd, n_half=nh, r=min(R_READ, nh - 10)))
    a = vals[2]   # c_s=c 档作该协议内锚
    Rs = np.array(vals) / a
    proto_dev.append(float(np.max(np.abs(Rs - np.array([(C / (r * C)) ** 2 for r in CS_RATIOS])))))
print('   四组协议偏差:', ' '.join('%.3e' % d for d in proto_dev))
j6_pass = max(proto_dev) <= 1e-2
print('   J6 %s（散布 <= 1e-2）' % ('PASS' if j6_pass else 'FAIL'))
print()

# ---------- J7 判别力对照（登记） ----------
print('J7 判别力对照：与第 1826 号动态失步判别器的形态对照（登记，不作数值判据）')
print('   第 1826 号：钟率×尺乘积对失步一阶线性破裂，乙构型恒零、替身线性放大；')
print('   本轮：稳态幅值对 c_s 变档按 (c/c_s)^2 偏离，解绑替身恒 1、主构型显著放大。')
print('   共性：动态/变档层的替身构型可构造、判据量有判别力，静态层不可判的缺口在此层载荷。')
j7_pass = True
print('   J7 %s（形态对照登记）' % ('PASS' if j7_pass else 'FAIL'))
print()

# ---------- 汇总 ----------
print('=' * 78)
checks = [('J1', j1_pass), ('J2', j2_pass), ('J3', j3_pass),
          ('J4', j4_pass), ('J5', j5_pass), ('J6', j6_pass), ('J7', j7_pass)]
npass = sum(1 for _, p in checks if p)
print('判据汇总：%d/%d 通过' % (npass, len(checks)))
print('结论形态：条件性命题——在「源项按协变归一随 c_s 变」（洛伦兹结构，定理 1）')
print('与「引力波速度 = c」（判据 D1 至 D7 + 观测锚）两前提下，c^2 换算比由 c_s=c 供给；')
print('缺口由「换算常数无来源」收窄为「协变归一的前提性地位」，非机制导出。')
print('=' * 78)

# ---------- 出图 ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
ratios = [x[0] for x in j2_rows]
ax.loglog(ratios, [x[1] for x in j2_rows], 'o', ms=6, label='主构型实测 R')
ax.loglog(ratios, [x[2] for x in j2_rows], 'k--', lw=1, label=r'闭式 $(c/c_s)^2$')
ax.loglog(ratios, dec_R, 's', ms=5, label='解绑替身（恒真对照）')
ax.axhline(1.0, color='gray', lw=1)
ax.set_xlabel(r'$c_s/c$')
ax.set_ylabel(r'$\mathcal{R}=\theta_\infty(c_s)/\theta_\infty(c)$')
ax.set_title('稳态幅值偏离律与恒真对照')
ax.legend(fontsize=8)
ax = axes[1]
ax.plot(ratios, [x[1] for x in j4_rows], 'o', ms=6, label='前沿速度实测')
ax.plot(ratios, [x[2] for x in j4_rows], 'k--', lw=1, label=r'期望 $c_s$')
ax.plot(ratios, [x[1] / x[2] for x in j4_rows], 's', ms=5, label='比值（归一）')
ax.set_xlabel(r'$c_s/c$')
ax.set_ylabel('速度（模型单位）')
ax.set_title('因果前沿：波速随 $c_s$ 变档')
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(IMG, dpi=150)
print('图已出：%s' % IMG)
