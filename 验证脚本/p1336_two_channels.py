"""力的两通道判据（第 1336 号）。

问题：第 1328 号 §9 把外源分成两个正交通道（能隙型走层数通道、矢势型走相位通道），
但这只是口径陈述。本脚本在同一个格点模型里同时放入标量势与矢势，判三件事：
通道分工（做不做功）、规范层统一（同一物理力的两种写法）、读数层不重复计数。

模型：紧束缚带 omega(k) = 2J(1-cos k)，J = 1/(2m)，低速曲率 1/m。
Peierls 替换：键 (n,n+1) 上的相位 A_n，H = -J sum[e^{-iA} psi_{n+1} + h.c.] + (2J+U) psi。
开边界，波包居中，不触边。单位 l_P = t_P = hbar = 1。

能量一律同时记两个：总能量 E（含 U）与动能 Ek（令 U=0 重算同一态）。
静磁判据读 Ek：总能量对任何静态势都守恒，只有动能能分出「做不做功」。

C1 均匀矢势的相位身份   把 A 与波包动量同步平移（正则 k -> k+A），轨迹与能量逐点不变。
                        恒真对照：只改 A 不改 k，能量按 O(A^2) 变。
C2 静磁不做功           二维均匀 B 下动能守恒；d(m v_y)/dt = -B v_x。
                        恒真对照：把矢势换成标量势 U = B x，动能改变且 v_y 不增长。
C3 标量势做功           动能增量 dEk = F dx，误差 1e-2 内。
                        恒真对照：换成静态均匀矢势，dEk = 0。
C4 可加与不重复计数     两通道同时开启时初始力等于分通道之和（2e-2 内）。
                        恒真对照：标量力记两遍，x 分量翻倍，残差 O(1)。
C5 惯性读数不被矢势改变 同一正则动量下，a/F 跟随动能动量 k-A，即 omega''(k-A)。
                        恒真对照：若 A 另加一份惯性，读数对不上 omega''(k-A)。
C6 同一力的两种写法     静态标量势 U=-Fx 与含时均匀矢势 A=-Ft 给出同一条轨迹。
                        恒真对照：两种写法同时加（重复计数），位移约翻倍。
"""

import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PASS, FAIL = "PASS", "FAIL"
results = []


def record(tag, ok, text):
    results.append((tag, ok, text))
    print(f"[{tag}] {PASS if ok else FAIL}  {text}")


# ---------------------------------------------------------------- 一维模型
def H1(psi, U, A, J):
    out = (2.0 * J + U) * psi
    ph = np.exp(-1j * A)
    out[:-1] += -J * ph * psi[1:]
    out[1:] += -J * np.conj(ph) * psi[:-1]
    return out


def energy1(psi, U, A, J):
    return float(np.real(np.vdot(psi, H1(psi, U, A, J))))


def vel1(psi, A, J):
    ph = np.exp(-1j * A)
    j = 2.0 * J * np.imag(np.conj(psi[:-1]) * ph * psi[1:])
    return float(j.sum() / np.vdot(psi, psi).real)


def pos1(psi, centre):
    n = np.arange(psi.size) - centre
    p = np.abs(psi) ** 2
    return float((n * p).sum() / p.sum())


def packet1(N, k0, sigma, centre):
    n = np.arange(N) - centre
    psi = np.exp(-n ** 2 / (4.0 * sigma ** 2)) * np.exp(1j * k0 * n)
    return psi / np.linalg.norm(psi)


def evolve1(psi0, U, Afun, J, dt, nsteps, sample=10):
    """返回 t, x, v, E（含 U）, Ek（U=0 重算）。"""
    psi = psi0.astype(complex).copy()
    ts, xs, vs, Es, Eks = [], [], [], [], []
    N = psi.size
    cen = N // 2
    zero = np.zeros_like(U)
    for s in range(nsteps + 1):
        if s % sample == 0:
            A = Afun(s * dt)
            ts.append(s * dt)
            xs.append(pos1(psi, cen))
            vs.append(vel1(psi, A, J))
            Es.append(energy1(psi, U, A, J))
            Eks.append(energy1(psi, zero, A, J))
        if s == nsteps:
            break
        t = s * dt
        k1 = -1j * H1(psi, U, Afun(t), J)
        k2 = -1j * H1(psi + 0.5 * dt * k1, U, Afun(t + 0.5 * dt), J)
        k3 = -1j * H1(psi + 0.5 * dt * k2, U, Afun(t + 0.5 * dt), J)
        k4 = -1j * H1(psi + dt * k3, U, Afun(t + dt), J)
        psi = psi + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.array(ts), np.array(xs), np.array(vs), np.array(Es), np.array(Eks)


def quad_slope(t, y):
    return float(np.polyfit(t, y, 2)[1])


def cubic_linear(t, y):
    """三次拟合的一次项：加速度随时间线性变化时给 t=0 的瞬时斜率。"""
    return float(np.polyfit(t, y, 3)[2])


# ---------------------------------------------------------------- 二维模型
def H2(psi, U, Ay, J):
    out = (4.0 * J + U) * psi
    ph = np.exp(-1j * Ay)
    out[:, :-1] += -J * ph * psi[:, 1:]
    out[:, 1:] += -J * np.conj(ph) * psi[:, :-1]
    out[:-1, :] += -J * psi[1:, :]
    out[1:, :] += -J * psi[:-1, :]
    return out


def energy2(psi, U, Ay, J):
    return float(np.real(np.vdot(psi, H2(psi, U, Ay, J))))


def vel2(psi, Ay, J):
    ph = np.exp(-1j * Ay)
    jy = 2.0 * J * np.imag(np.conj(psi[:, :-1]) * ph * psi[:, 1:])
    jx = 2.0 * J * np.imag(np.conj(psi[:-1, :]) * psi[1:, :])
    nrm = np.vdot(psi, psi).real
    return float(jx.sum() / nrm), float(jy.sum() / nrm)


def packet2(Nx, Ny, kx, ky, sigma):
    X, Y = np.meshgrid(np.arange(Nx) - Nx // 2, np.arange(Ny) - Ny // 2, indexing='ij')
    psi = np.exp(-(X ** 2 + Y ** 2) / (4.0 * sigma ** 2)) * np.exp(1j * (kx * X + ky * Y))
    return psi / np.linalg.norm(psi)


def evolve2(psi0, U, Ayfun, J, dt, nsteps, sample=20):
    psi = psi0.astype(complex).copy()
    ts, vx, vy, Es, Eks = [], [], [], [], []
    zero = np.zeros_like(U)
    for s in range(nsteps + 1):
        if s % sample == 0:
            Ay = Ayfun(s * dt)
            a, b = vel2(psi, Ay, J)
            ts.append(s * dt)
            vx.append(a)
            vy.append(b)
            Es.append(energy2(psi, U, Ay, J))
            Eks.append(energy2(psi, zero, Ay, J))
        if s == nsteps:
            break
        t = s * dt
        k1 = -1j * H2(psi, U, Ayfun(t), J)
        k2 = -1j * H2(psi + 0.5 * dt * k1, U, Ayfun(t + 0.5 * dt), J)
        k3 = -1j * H2(psi + 0.5 * dt * k2, U, Ayfun(t + 0.5 * dt), J)
        k4 = -1j * H2(psi + dt * k3, U, Ayfun(t + dt), J)
        psi = psi + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.array(ts), np.array(vx), np.array(vy), np.array(Es), np.array(Eks)


# ---------------------------------------------------------------- 参数
print("=" * 78)
print("第 1336 号：力的两通道判据")
print("=" * 78)

m = 1.0
J = 1.0 / (2.0 * m)
N = 2048
C = N // 2
sig = 60.0
k0 = 0.2
A0 = 0.15
dt = 0.005
T = 80.0


def band(k):
    return 2.0 * J * (1.0 - np.cos(k))


def d2band(k):
    return 2.0 * J * np.cos(k)


# ---------------------------------------------------------------- C1
ts, xa, va, ea, eka = evolve1(packet1(N, k0, sig, C), np.zeros(N), lambda t: 0.0, J, dt,
                              int(T / dt), sample=int(0.5 / dt))
_, xb, vb, eb, ekb = evolve1(packet1(N, k0 + A0, sig, C), np.zeros(N), lambda t: A0, J, dt,
                             int(T / dt), sample=int(0.5 / dt))
_, xc, vc, ec, ekc = evolve1(packet1(N, k0, sig, C), np.zeros(N), lambda t: A0, J, dt,
                             int(T / dt), sample=int(0.5 / dt))
d1 = abs(xb[-1] - xa[-1])
dE1 = abs(eb[-1] - ea[-1])
dE1c = abs(ec[-1] - ea[-1])
ok1 = d1 < 1e-6 and dE1 < 1e-9 and dE1c > 1e-4
record("C1", ok1,
       "同步平移后位移差 %.1e、能量差 %.1e；只改 A 不改 k 的能量差 %.2e（对照，应大）"
       % (d1, dE1, dE1c))

# ---------------------------------------------------------------- C2
Nx, Ny = 160, 96
Ay_mag = 0.002
U0 = np.zeros((Nx, Ny))
ay = Ay_mag * (np.arange(Nx) - Nx // 2)
Ay_arr = ay[:, None] * np.ones((1, Ny - 1))
U_scalar = Ay_mag * (np.arange(Nx) - Nx // 2)[:, None] * np.ones((1, Ny))
psi20 = packet2(Nx, Ny, 0.3, 0.0, 12.0)
J2 = 0.5
t2, vx2, vy2, e2, ek2 = evolve2(psi20, U0, lambda t: Ay_arr, J2, 0.02, int(60 / 0.02))
t3, vx3, vy3, e3, ek3 = evolve2(psi20, U_scalar, lambda t: np.zeros((Nx, Ny - 1)), J2,
                                0.02, int(60 / 0.02))
dE2 = abs(ek2[-1] - ek2[0])
force_y = quad_slope(t2, vy2 * m)
pred_fy = -Ay_mag * vx2[0]
rel2 = abs(force_y - pred_fy) / abs(pred_fy)
dE2c = abs(ek3[-1] - ek3[0])
vfyc = quad_slope(t3, vy3 * m)
ok2 = dE2 < 1e-8 and rel2 < 3e-2 and dE2c > 1e-3 and abs(vfyc) < 1e-6
record("C2", ok2,
       "静磁：动能漂移 %.1e、d(m v_y)/dt=%.2e 对 -B v_x=%.2e（差 %.1f%%）；"
       "标量对照动能变 %.2e、v_y 不增长（斜率 %.1e）"
       % (dE2, force_y, pred_fy, 100 * rel2, dE2c, vfyc))

# ---------------------------------------------------------------- C3
F = 0.01
U_lin = -F * (np.arange(N) - C)
ts, x3, v3, e3d, ek3d = evolve1(packet1(N, k0, sig, C), U_lin, lambda t: 0.0, J, 0.005,
                                int(40 / 0.005), sample=int(0.5 / 0.005))
dE3 = ek3d[-1] - ek3d[0]
dx3 = x3[-1] - x3[0]
rel3 = abs(dE3 - F * dx3) / abs(F * dx3)
_, x3c, v3c, e3c, ek3c = evolve1(packet1(N, k0, sig, C), np.zeros(N), lambda t: A0, J,
                                 0.005, int(40 / 0.005), sample=int(0.5 / 0.005))
ok3 = rel3 < 1e-2 and abs(ek3c[-1] - ek3c[0]) < 1e-9
record("C3", ok3,
       "标量势：dEk=%.4e 对 F dx=%.4e（差 %.1e）；均匀矢势对照 dEk=%.1e"
       % (dE3, F * dx3, rel3, abs(ek3c[-1] - ek3c[0])))

# ---------------------------------------------------------------- C4
U_both = -F * (np.arange(Nx) - Nx // 2)[:, None] * np.ones((1, Ny))
psi4 = packet2(Nx, Ny, 0.3, 0.0, 12.0)
t4, vx4, vy4, e4, ek4 = evolve2(psi4, U_both, lambda t: Ay_arr, J2, 0.02, int(8 / 0.02))
f_joint = quad_slope(t4, vx4 * m)
fy_joint = cubic_linear(t4, vy4 * m)
f_sum = F * np.cos(0.3)
fy_sum = -Ay_mag * vx4[0]
res4 = abs(f_joint - f_sum) / abs(f_sum)
res4y = abs(fy_joint - fy_sum) / abs(fy_sum)
U_dbl = -2.0 * F * (np.arange(Nx) - Nx // 2)[:, None] * np.ones((1, Ny))
t5, vx5, vy5, e5, ek5 = evolve2(psi4, U_dbl, lambda t: np.zeros((Nx, Ny - 1)), J2, 0.02,
                                int(8 / 0.02))
f_dbl = quad_slope(t5, vx5 * m)
ok4 = res4 < 2e-2 and res4y < 2e-2 and abs(f_dbl - 2 * f_sum) / f_sum < 0.2
record("C4", ok4,
       "联合初力：x 分量 %.5f 对 %.5f（差 %.1e）、y 分量 %.2e 对 %.2e（差 %.1e）；"
       "双记对照 %.5f 对 2F=%.5f"
       % (f_joint, f_sum, res4, fy_joint, fy_sum, res4y, f_dbl, 2 * f_sum))

# ---------------------------------------------------------------- C5
F5 = 0.002
U5 = -F5 * (np.arange(N) - C)
ts, x5, v5, e5d, ek5d = evolve1(packet1(N, k0, sig, C), U5, lambda t: A0, J, 0.005,
                                int(40 / 0.005), sample=int(0.5 / 0.005))
a5 = quad_slope(ts, v5) / F5
pred5 = d2band(k0 - A0)
rel5 = abs(a5 - pred5) / abs(pred5)
ts, x5b, v5b, e5b, ek5b = evolve1(packet1(N, k0, sig, C), U5, lambda t: 0.0, J, 0.005,
                                  int(40 / 0.005), sample=int(0.5 / 0.005))
a5b = quad_slope(ts, v5b) / F5
rel5b = abs(a5b - d2band(k0)) / d2band(k0)
ok5 = rel5 < 1e-2 and rel5b < 1e-2 and abs(pred5 - d2band(k0)) / d2band(k0) > 1e-3
record("C5", ok5,
       "a/F=%.6f 对 omega''(k-A)=%.6f（差 %.1e）；同物理状态对照 %.6f 对 omega''(k)=%.6f"
       % (a5, pred5, rel5, a5b, d2band(k0)))

# ---------------------------------------------------------------- C6
F6 = 0.004
U6 = -F6 * (np.arange(N) - C)
ts, x6, v6, e6, ek6 = evolve1(packet1(N, 0.0, sig, C), U6, lambda t: 0.0, J, 0.005,
                              int(60 / 0.005), sample=int(0.5 / 0.005))
_, x6v, v6v, e6v, ek6v = evolve1(packet1(N, 0.0, sig, C), np.zeros(N), lambda t: -F6 * t,
                                 J, 0.005, int(60 / 0.005), sample=int(0.5 / 0.005))
_, x6d, v6d, e6d, ek6d = evolve1(packet1(N, 0.0, sig, C), U6, lambda t: -F6 * t, J, 0.005,
                                 int(60 / 0.005), sample=int(0.5 / 0.005))
maxdx = float(np.max(np.abs(x6 - x6v)))
maxdv = float(np.max(np.abs(v6 - v6v)))
ratio6 = x6d[-1] / x6[-1]
ok6 = maxdx < 1e-5 and maxdv < 1e-7 and ratio6 > 1.8
record("C6", ok6,
       "两写法轨迹最大差 %.1e（位移）、%.1e（速度）；双记对照位移比 %.3f（应约 2）"
       % (maxdx, maxdv, ratio6))

# ---------------------------------------------------------------- 汇总
npass = sum(1 for _, ok, _ in results if ok)
print("\n" + "-" * 78)
print("判据汇总：%d/%d" % (npass, len(results)))
print("-" * 78)

# ---------------------------------------------------------------- 图
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    tt, xx, vv, ee, eek = evolve1(packet1(N, 0.0, sig, C), U6, lambda t: 0.0, J, 0.01,
                                  int(60 / 0.01), sample=int(1 / 0.01))
    tt, xxv, vv2, ee2, eek2 = evolve1(packet1(N, 0.0, sig, C), np.zeros(N),
                                      lambda t: -F6 * t, J, 0.01, int(60 / 0.01),
                                      sample=int(1 / 0.01))
    ax.plot(tt, xx - xx[0], 'b-', lw=1.8, label='标量势 $U=-Fx$')
    ax.plot(tt, xxv - xxv[0], 'r--', lw=1.8, label='含时矢势 $A=-Ft$')
    ax.set_xlabel('时间 $t$')
    ax.set_ylabel('位移 $\\langle x\\rangle-\\langle x\\rangle_0$')
    ax.set_title('同一个力的两种写法（C6）')
    ax.legend(fontsize=9)
    ax = axes[1]
    ax.plot(t2, vy2 * m, 'r-', lw=1.6, label='静磁：动能动量 $m v_y$')
    ax.plot(t2, -Ay_mag * vx2[0] * t2, 'k:', lw=1.2, label='$-B v_x t$')
    ax.plot(t3, vy3 * m, 'b--', lw=1.4, label='标量对照（无横向力）')
    ax.set_xlabel('时间 $t$')
    ax.set_ylabel('$m v_y$')
    ax.set_title('静磁不做功、横向力 $-Bv_x$（C2）')
    ax.legend(fontsize=9)
    fig.tight_layout()
    out = os.path.join(ROOT, 'images', 'p1336_two_channels.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print('figure:', out)
except Exception as exc:
    print('绘图跳过：', exc)
