"""牛顿第二定律 F=ma 的导出判据（第 1328 号）。

问题：体系里力是耦合项对轨道变分的结果，动量是坡度读数 p = hbar*k，质量是能隙
m = hbar*omega_0/c^2，加速度是带曲率的响应。F = ma 因此不是公设，而是待推导的合成命题。
本脚本把它的三层（动量形式的精确性、带曲率惯性、低速极限）与失效层拆成八条判据。

单位 l_P = t_P = c = hbar = 1。晶格色散 omega^2 = m^2 + 4 sin^2(k/2)。
记割线质量（动量质量） M_sec := k/v，切线质量（惯性质量） M_tan := dk/dv = 1/omega''。
低速展开：M_sec - m = A_sec k^2，M_tan - m = A_tan k^2，
A_sec = m/6 + 1/(2m)，A_tan = m/2 + 3/(2m) = 3 A_sec。

模型：单带包络。态 psi(n) 在实空间演化，动能算子用精确色散在 k 空间对角化，
势 V(n) 在实空间相乘。此模型对色散精确，层间跃迁不在覆盖内。势一律取「斜坡加平台」，
平台把势的绝对值压住，避免显式积分器被大位相拖垮；平台内无外力，波包不进入。

N1 动量形式精确性   线性势下 d<p>/dt = F 对任意 k、任意 F 成立。判据量：斜率相对残差，
                   及残差随 dt 的四阶收敛。恒真对照：同一点上 m*a/F 应显著偏离 1（F=ma 失效）。
N2 带运动与功能关系 位移 <n>(t)-<n>(0) = [omega(k0+Ft)-omega(k0)]/F。
                   恒真对照：抛物线带预言 v0*t + F*t^2/(2m)，两式在 k0=1 处应分家。
N3 惯性质量=带曲率  动力测 a/F 与解析 omega''(k0) 吻合，多档 m 与 k0。
                   恒真对照：若惯性质量就是 m，k0=1 处 a/F 应差 8 倍。
N4 低速展开与三倍     (M_tan - m)/(M_sec - m) -> 3；M_tan - m = A_tan k^2。
                   恒真对照：若两质量合一（比值 1），残差为 O(1)。
N5 相对论惯性张量   连续带下纵向 a/F = 1/(m gamma^3)、横向 a/F = 1/(m gamma)，比值 gamma^2。
                   恒真对照：若惯性各向同性，v=0.8c 处比值应为 1，实测 2.78。
N6 负惯性质量区     k > k_*（omega''=0）时 a 与 F 反号。恒真对照：若 M_tan 恒正，符号不翻转。
                   代数侧的变号点闭式与 v(k_*)=v_max 已由第 1327 号 T1、T5 判实，本条只判动力学对偶。
N7 响应归零标度     a/F = omega''(k) ~ |k-k_*|，故加速度响应按一次幂归零。
                   代数标度由第 1327 号 T2 判实，本条测的是加速度响应本身（动力学通道）。
                   恒真对照：若响应有限，斜率应为 0。
N8 有限波包修正     余弦势下 delta F/F = -q^2 sigma^2/2，随 sigma^2 线性。
                   恒真对照：线性势下 delta F 与小大无关（实测 < 1e-6）。

恒真声明（不计入判据）：M_tan := dk/dv 的定义使 F = M_tan a 逐点恒真，这一层不携带信息。
"""

import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PASS, FAIL = "PASS", "FAIL"
results = []


def record(tag, ok, text):
    results.append((tag, ok, text))
    print(f"[{tag}] {PASS if ok else FAIL}  {text}")


# ---------------------------------------------------------------- 带与质量
def omega_lat(k, m):
    return np.sqrt(m * m + 4.0 * np.sin(0.5 * np.asarray(k)) ** 2)


def domega_lat(k, m):
    k = np.asarray(k)
    return np.sin(k) / omega_lat(k, m)


def d2omega_lat(k, m):
    k = np.asarray(k)
    w = omega_lat(k, m)
    return (w * w * np.cos(k) - np.sin(k) ** 2) / w ** 3


def omega_cont(k, m):
    return np.sqrt(m * m + np.asarray(k) ** 2)


def domega_cont(k, m):
    k = np.asarray(k)
    return k / omega_cont(k, m)


def m_sec(k, m):
    return np.asarray(k) / domega_lat(k, m)


def m_tan(k, m):
    return 1.0 / d2omega_lat(k, m)


def kstar(m):
    """1D 晶格带上 omega'' = 0 的根（cos k 的二次方程）。"""
    s = m * m + 2.0
    c = 0.5 * (s - np.sqrt(s * s - 4.0))
    return float(np.arccos(c))


# ---------------------------------------------------------------- 演化器
def centred(dn, N):
    return (dn + N / 2.0) % N - N / 2.0


def packet1d(N, k0, sigma, centre):
    n = np.arange(N)
    dn = centred(n - centre, N)
    psi = np.exp(-dn ** 2 / (4.0 * sigma ** 2)) * np.exp(1j * k0 * dn)
    return psi / np.linalg.norm(psi)


def ramp1d(N, F, centre, L):
    """斜坡加平台：|dn| <= L 内 V = -F dn，之外为常数。"""
    n = np.arange(N)
    dn = centred(n - centre, N)
    return -F * np.clip(dn, -L, L), dn


def evolve1d(psi0, V, m, dt, nsteps, sample=1):
    """单带包络演化，RK4。返回 (t, p, v, x, var)。"""
    N = psi0.size
    k = 2 * np.pi * np.fft.fftfreq(N)
    om = omega_lat(k, m)
    dom = domega_lat(k, m)
    n = np.arange(N)

    def H(p):
        return np.fft.ifft(om * np.fft.fft(p)) + V * p

    psi = psi0.astype(complex).copy()
    t, ps, vs, xs, vs2 = [], [], [], [], []
    for s in range(nsteps + 1):
        if s % sample == 0:
            prob = np.abs(np.fft.fft(psi)) ** 2
            prob = prob / prob.sum()
            probn = np.abs(psi) ** 2
            probn = probn / probn.sum()
            xbar = float(np.sum(n * probn))
            t.append(s * dt)
            ps.append(float(np.sum(k * prob)))
            vs.append(float(np.sum(dom * prob)))
            xs.append(xbar)
            vs2.append(float(np.sum((n - xbar) ** 2 * probn)))
        if s == nsteps:
            break
        k1 = -1j * H(psi)
        k2 = -1j * H(psi + 0.5 * dt * k1)
        k3 = -1j * H(psi + 0.5 * dt * k2)
        k4 = -1j * H(psi + dt * k3)
        psi = psi + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return (np.array(t), np.array(ps), np.array(vs), np.array(xs), np.array(vs2))


def slope(t, y):
    return float(np.polyfit(t, y, 1)[0])


def slope0(t, y):
    """二次拟合的一次项，即 t=0 处的瞬时斜率（加速度随时间线性变化时无偏）。"""
    return float(np.polyfit(t, y, 2)[1])


# ---------------------------------------------------------------- N1
print("=" * 76)
print("第 1328 号：牛顿第二定律 F=ma 的导出判据")
print("=" * 76)

N = 2048
C = N // 2
L = 150.0
F1 = 0.1
rows1 = []
for m in (1.0, 10.0):
    for k0 in (0.1, 1.0, 2.5):
        V, _ = ramp1d(N, F1, C, 250.0)
        psi0 = packet1d(N, k0, 40.0, C)
        t, p, v, x, var = evolve1d(psi0, V, m, 0.005, 800, sample=20)
        sp = slope(t, p)
        sv = slope(t, v)
        rows1.append((m, k0, (sp - F1) / F1, m * sv / F1))

worst1 = max(abs(r[2]) for r in rows1)
ok1 = worst1 < 1e-5
record("N1", ok1,
       "六档 (m,k0) 动量斜率相对残差最大 %.2e（阈 1e-5）；同点 m*a/F 取 %.3f 至 %.3f，"
       "k0=2.5 档已换号" % (worst1, min(r[3] for r in rows1), max(r[3] for r in rows1)))

# N1b：残差随 dt 的四阶收敛
dts = np.array([0.08, 0.04, 0.02, 0.01, 0.005])
res1 = []
for dt in dts:
    V, _ = ramp1d(N, F1, C, 250.0)
    psi0 = packet1d(N, 1.0, 40.0, C)
    t, p, v, x, var = evolve1d(psi0, V, 1.0, dt, int(round(4.0 / dt)), sample=25)
    res1.append(abs(slope(t, p) - F1) / F1)
res1 = np.array(res1)
order = float(np.polyfit(np.log(dts), np.log(res1 + 1e-18), 1)[0])
ok1b = order > 3.6 and res1[-1] < 1e-7
record("N1b", ok1b,
       "残差 %.1e/%.1e/%.1e/%.1e/%.1e，拟合阶数 %.2f（阈 3.6）"
       % (*res1, order))

# ---------------------------------------------------------------- N2
m2, k02, F2, T2 = 1.0, 1.0, 0.2, 4.0
V2, _ = ramp1d(N, F2, C, 400.0)
psi02 = packet1d(N, k02, 60.0, C)
t2, p2, v2, x2, var2 = evolve1d(psi02, V2, m2, 0.002, int(T2 / 0.002), sample=100)
shift_exact = (omega_lat(k02 + F2 * T2, m2) - omega_lat(k02, m2)) / F2
shift_meas = x2[-1] - x2[0]
shift_parab = v2[0] * T2 + F2 * T2 ** 2 / (2 * m2)
rel2 = abs(shift_meas - shift_exact) / abs(shift_exact)
ok2 = rel2 < 2e-3 and abs(shift_parab - shift_meas) / abs(shift_meas) > 0.3
record("N2", ok2,
       "位移实测 %.4f、带预言 %.4f（相对差 %.2e）、抛物线预言 %.4f（差 %.1f%%）"
       % (shift_meas, shift_exact, rel2, shift_parab,
          100 * abs(shift_parab - shift_meas) / abs(shift_meas)))

# ---------------------------------------------------------------- N3
rows3 = []
F3, dt3 = 1e-5, 0.005
for m in (0.1, 1.0, 10.0):
    for k0 in (0.2, 1.0):
        V, _ = ramp1d(N, F3, C, 800.0)
        psi0 = packet1d(N, k0, 120.0, C)
        t, p, v, x, var = evolve1d(psi0, V, m, dt3, 400, sample=10)
        a_meas = slope(t, v) / F3
        a_pred = float(d2omega_lat(k0, m))
        rows3.append((m, k0, a_meas, a_pred, abs(a_meas - a_pred) / abs(a_pred),
                      (1.0 / m) / a_meas))
worst3 = max(r[4] for r in rows3)
ok3 = worst3 < 5e-3 and max(r[5] for r in rows3) > 3.0
record("N3", ok3,
       "六档 a/F 对 omega'' 最大相对差 %.2e（阈 5e-3）；若惯性取 m，k0=1 档加速率要差 %.1f 倍"
       % (worst3, max(r[5] for r in rows3)))

# ---------------------------------------------------------------- N4
rows4 = []
for m in (0.1, 1.0, 10.0, 100.0):
    kk = np.array([0.01, 0.02, 0.05, 0.1]) * min(1.0, m)
    kk = kk[kk > 1e-4]
    ratio = (m_tan(kk, m) - m) / (m_sec(kk, m) - m)
    pfit = np.polyfit(kk ** 2, ratio, 1)
    r0 = float(pfit[1])
    A_tan = float((m_tan(kk[0], m) - m) / kk[0] ** 2)
    A_pred = m / 2.0 + 3.0 / (2.0 * m)
    rows4.append((m, r0, A_tan, A_pred, abs(A_tan - A_pred) / A_pred))
worst4r = max(abs(r[1] - 3.0) for r in rows4)
worst4a = max(r[4] for r in rows4)
ok4 = worst4r < 5e-3 and worst4a < 5e-3
record("N4", ok4,
       "比值外推 %.4f 至 %.4f（应 3，最大差 %.2e）；A_tan 最大相对差 %.2e（阈 5e-3）"
       % (min(r[1] for r in rows4), max(r[1] for r in rows4), worst4r, worst4a))

# ---------------------------------------------------------------- N5
# 二维连续带，横向与纵向各一次：力沿 x，初速沿 y（横向）或沿 x（纵向）
Nx, Ny = 384, 192
CX, CY = Nx // 2, Ny // 2
kx = 2 * np.pi * np.fft.fftfreq(Nx)
ky = 2 * np.pi * np.fft.fftfreq(Ny)
KX, KY = np.meshgrid(kx, ky, indexing='ij')
OM5 = omega_cont(np.sqrt(KX ** 2 + KY ** 2), 1.0)
VX5 = KX / OM5
VY5 = KY / OM5
F5 = 0.001
V5 = -F5 * np.clip(centred(np.arange(Nx) - CX, Nx), -120.0, 120.0)[:, None] * np.ones((1, Ny))


def packet2d(kx0, ky0, sigma):
    nx, ny = np.meshgrid(np.arange(Nx), np.arange(Ny), indexing='ij')
    dx = centred(nx - CX, Nx)
    dy = centred(ny - CY, Ny)
    psi = (np.exp(-(dx ** 2 + dy ** 2) / (4.0 * sigma ** 2))
           * np.exp(1j * (kx0 * dx + ky0 * dy)))
    return psi / np.linalg.norm(psi)


def evolve2d(psi0, V, dt, nsteps, sample=10):
    def H(p):
        return np.fft.ifft2(OM5 * np.fft.fft2(p)) + V * p

    psi = psi0.astype(complex).copy()
    ts, vxs = [], []
    for s in range(nsteps + 1):
        if s % sample == 0:
            prob = np.abs(np.fft.fft2(psi)) ** 2
            prob = prob / prob.sum()
            ts.append(s * dt)
            vxs.append(float(np.sum(VX5 * prob)))
        if s == nsteps:
            break
        k1 = -1j * H(psi)
        k2 = -1j * H(psi + 0.5 * dt * k1)
        k3 = -1j * H(psi + 0.5 * dt * k2)
        k4 = -1j * H(psi + dt * k3)
        psi = psi + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.array(ts), np.array(vxs)


m5 = 1.0
gamma = 1.0 / np.sqrt(1 - 0.8 ** 2)
k5 = 0.8 * gamma * m5
T5 = 60.0
ts, vxs = evolve2d(packet2d(0.0, k5, 20.0), V5, 0.04, int(T5 / 0.04))
a_trans = slope0(ts, vxs) / F5
ts2, vxs2 = evolve2d(packet2d(k5, 0.0, 20.0), V5, 0.04, int(T5 / 0.04))
a_long = slope0(ts2, vxs2) / F5
pred_trans = 1.0 / (m5 * gamma)
pred_long = 1.0 / (m5 * gamma ** 3)
rel_t = abs(a_trans - pred_trans) / pred_trans
rel_l = abs(a_long - pred_long) / pred_long
ratio5 = a_trans / a_long
ok5 = rel_t < 3e-2 and rel_l < 3e-2 and abs(ratio5 - gamma ** 2) / gamma ** 2 < 3e-2
record("N5", ok5,
       "v=0.8c：横向 a/F=%.4f（预言 %.4f，差 %.1f%%）、纵向 a/F=%.4f（预言 %.4f，差 %.1f%%），"
       "比 %.3f 对 gamma^2=%.3f"
       % (a_trans, pred_trans, 100 * rel_t, a_long, pred_long, 100 * rel_l,
          ratio5, gamma ** 2))

# ---------------------------------------------------------------- N6
rows6 = []
for m in (0.5, 1.0, 2.0):
    ks = kstar(m)
    for dk in (-0.3, 0.6):
        V, _ = ramp1d(N, 1e-3, C, 500.0)
        psi0 = packet1d(N, ks + dk, 80.0, C)
        t, p, v, x, var = evolve1d(psi0, V, m, 0.01, 300, sample=10)
        rows6.append((m, ks, ks + dk, slope(t, v) / 1e-3))
neg_ok = all(r[3] < 0 for r in rows6 if r[2] > r[1])
pos_ok = all(r[3] > 0 for r in rows6 if r[2] < r[1])
ok6 = neg_ok and pos_ok
record("N6", ok6,
       "三档 m 的 k_* = %.3f/%.3f/%.3f；k<k_* 处 a/F 为 %s（正），k>k_* 处为 %s（负）"
       % (rows6[0][1], rows6[2][1], rows6[4][1],
          "、".join("%.2f" % r[3] for r in rows6 if r[2] < r[1]),
          "、".join("%.2f" % r[3] for r in rows6 if r[2] > r[1])))

# ---------------------------------------------------------------- N7
# 动力学通道：在 k_* 两侧各取四档距离，测 a/F，检验响应按 |k-k_*| 一次幂归零。
m7 = 1.0
ks7 = kstar(m7)
dks7 = np.array([0.05, 0.025, 0.0125, 0.00625])
F7 = 1e-4
rows7 = []
for sgn in (1.0, -1.0):
    for dk in dks7:
        V, _ = ramp1d(N, F7, C, 500.0)
        psi0 = packet1d(N, ks7 + sgn * dk, 80.0, C)
        t, p, v, x, var = evolve1d(psi0, V, m7, 0.002, 250, sample=10)
        rows7.append((dk, slope0(t, v) / F7, float(d2omega_lat(ks7 + sgn * dk, m7))))
rows7 = np.array(rows7)
sl7 = float(np.polyfit(np.log(rows7[:, 0]), np.log(np.abs(rows7[:, 1])), 1)[0])
rel7 = float(np.max(np.abs(rows7[:, 1] - rows7[:, 2]) / np.abs(rows7[:, 2])))
sign7 = all(np.sign(rows7[i, 1]) == np.sign(rows7[i, 2]) for i in range(len(rows7)))
ok7 = abs(sl7 - 1) < 0.03 and rel7 < 5e-3 and sign7
record("N7", ok7,
       "两侧共八档：a/F 随 |k-k_*| 的 log-log 斜率 %.4f（应 1，阈 3e-2）；"
       "与 omega'' 逐档最大相对差 %.2e；符号两侧全对 %s"
       % (sl7, rel7, sign7))

# ---------------------------------------------------------------- N8
# 余弦势：V = A cos(q(x-x0))，波包在 phi = q(x-x0) = pi/2 处，力 F = A q。
# 预言 < -V' > = F (1 - q^2 sigma^2 / 2)，故 delta F / F = -q^2 sigma^2 / 2。
m8, k08 = 1.0, 0.1
q8 = 2 * np.pi / 512.0
A8 = 0.03 / q8
F8 = A8 * q8
sigmas = np.array([8.0, 12.0, 16.0, 20.0, 24.0])
n8 = np.arange(N)
dn8 = centred(n8 - C, N)
x0_8 = C - (np.pi / 2.0) / q8
Vcos = A8 * np.cos(q8 * (n8 - x0_8))
rows8, rows8c = [], []
for sg in sigmas:
    psi0 = packet1d(N, k08, sg, C)
    t, p, v, x, var = evolve1d(psi0, Vcos, m8, 0.01, 100, sample=5)
    sl_cos = slope(t, p)
    Vlin, _ = ramp1d(N, F8, C, 250.0)
    t2, p2, v2, x2, var2 = evolve1d(psi0, Vlin, m8, 0.01, 100, sample=5)
    sl_lin = slope(t2, p2)
    rows8.append((sg, var[0], (F8 - sl_cos) / F8, (sl_lin - F8) / F8))
rows8 = np.array(rows8)
p8 = np.polyfit(rows8[:, 1], rows8[:, 2], 1)
rel8 = abs(p8[0] - q8 ** 2 / 2.0) / (q8 ** 2 / 2.0)
worst_lin = float(np.max(np.abs(rows8[:, 3])))
ok8 = rel8 < 3e-2 and worst_lin < 1e-6
record("N8", ok8,
       "delta F/F 对 sigma^2 的斜率 %.4e，预言 q^2/2 = %.4e（相对差 %.2e）；"
       "线性势对照残差 %.1e" % (p8[0], q8 ** 2 / 2.0, rel8, worst_lin))

# ---------------------------------------------------------------- 汇总
npass = sum(1 for _, ok, _ in results if ok)
print("\n" + "-" * 76)
print("判据汇总：%d/%d" % (npass, len(results)))
print("-" * 76)

print("\n[N1 明细] m, k0, 斜率相对残差, m*a/F")
for r in rows1:
    print("  %.1f  %.2f  %+.2e  %+.3f" % r)
print("[N3 明细] m, k0, a/F 实测, omega'' 预言, 相对差, 若取 m 的倍数")
for r in rows3:
    print("  %.1f  %.2f  %.5f  %.5f  %.2e  x%.2f" % r)
print("[N4 明细] m, 比值外推, A_tan, 预言 m/2+3/(2m), 相对差")
for r in rows4:
    print("  %.1f  %.6f  %.6f  %.6f  %.2e" % r)
print("[N6 明细] m, k_*, k0, a/F")
for r in rows6:
    print("  %.1f  %.4f  %.4f  %+.3f" % r)
print("[N7 明细] |k-k_*|, a/F 实测, omega'' 预言")
for r in rows7.tolist():
    print("  %.4f  %+.5f  %+.5f" % tuple(r))
print("[N8 明细] sigma, sigma^2, (F-slope)/F, 线性势残差")
for r in rows8.tolist():
    print("  %.1f  %.1f  %.5f  %+.1e" % tuple(r))

# ---------------------------------------------------------------- 图
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 图 1：三质量随 k
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for ax, m in zip(axes, (1.0, 10.0)):
        kk = np.linspace(0.02, np.pi * 0.999, 800)
        ax.plot(kk, m_tan(kk, m) / m, 'r-', lw=1.6, label='惯性质量 $M_{\\tan}/m$')
        ax.plot(kk, m_sec(kk, m) / m, 'b--', lw=1.4, label='动量质量 $M_{\\sec}/m$')
        ax.axhline(1.0, color='k', ls=':', lw=0.9, label='能隙质量 $m$')
        if m == 1.0:
            ks = kstar(m)
            ax.axvline(ks, color='0.6', ls='-.', lw=1.0, label='$k_*$（$\\omega^{\\prime\\prime}=0$）')
            ax.axvspan(ks, np.pi, color='red', alpha=0.06, label='负惯性质量区')
        ax.set_ylim(-4, 8)
        ax.set_xlim(0, np.pi)
        ax.set_xlabel('波矢 $k$（以 $1/l_P$ 计）')
        ax.set_ylabel('质量比值')
        ax.set_title('$m=%g\\,m_P$' % m)
        ax.legend(fontsize=8, loc='upper left')
    fig.tight_layout()
    out1 = os.path.join(ROOT, 'images', 'p1328_mass_tangent_secant.png')
    fig.savefig(out1, dpi=150)
    plt.close(fig)
    print('figure:', out1)

    # 图 2：相对论惯性张量
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    vv = np.linspace(0.01, 0.95, 300)
    gg = 1.0 / np.sqrt(1 - vv ** 2)
    ax.plot(vv, gg ** 3, 'r-', lw=1.8, label='纵向 $M_{\\tan}=m\\gamma^3$')
    ax.plot(vv, gg, 'b--', lw=1.8, label='横向 $M_{\\tan}=m\\gamma$')
    ax.plot(vv, gg ** 2, 'k:', lw=1.2, label='纵横比 $\\gamma^2$')
    ax.set_yscale('log')
    ax.set_xlabel('速度 $v/c$')
    ax.set_ylabel('惯性质量 $/\\,m$')
    ax.axvline(0.8, color='0.6', ls='-.', lw=1.0)
    ax.set_title('惯性是张量：纵向与横向的两把秤')
    ax.legend(fontsize=9)
    fig.tight_layout()
    out2 = os.path.join(ROOT, 'images', 'p1328_relativistic_inertia.png')
    fig.savefig(out2, dpi=150)
    plt.close(fig)
    print('figure:', out2)

    # 图 3：动量形式残差与有限波包修正
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    ax.loglog(dts, res1, 'bo-', ms=5, label='动量斜率相对残差')
    ref = res1[-1] * (dts / dts[-1]) ** 4
    ax.loglog(dts, ref, 'k:', lw=1.2, label='$\\propto dt^4$')
    ax.set_xlabel('时间步长 $dt$')
    ax.set_ylabel('相对残差')
    ax.set_title('$d\\langle p\\rangle/dt=F$ 的四阶收敛')
    ax.legend(fontsize=9)
    ax = axes[1]
    ax.plot(rows8[:, 1], rows8[:, 2], 'ro', ms=5, label='余弦势 $(F-{\\rm slope})/F$')
    ax.plot(rows8[:, 1], q8 ** 2 / 2.0 * rows8[:, 1], 'k:', lw=1.2,
            label='$q^2\\sigma^2/2$')
    ax.set_xlabel('波包方差 $\\sigma^2$（以 $l_P^2$ 计）')
    ax.set_ylabel('力的相对偏差')
    ax.set_title('有限波包：力读的是分布，不是中心')
    ax.legend(fontsize=9)
    fig.tight_layout()
    out3 = os.path.join(ROOT, 'images', 'p1328_exactness_packet.png')
    fig.savefig(out3, dpi=150)
    plt.close(fig)
    print('figure:', out3)
except Exception as exc:  # 绘图失败不影响判据
    print('绘图跳过：', exc)
