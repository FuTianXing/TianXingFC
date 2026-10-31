#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1118_selfconsistent_check.py：自洽装置侧的同款确认（判据 E1 至 E5，第 1118 号）

背景：
第 1101 号（三维量级对接 6.45% 对回 1077 的 5.85%）与第 1112 号（阻尼判据化，物理上界
下阻尼致残差 2.25e-17）用的都是解析高斯尘云装置（sigma=2、kappa=1）。跨帧一关的
"装置无关性"目前只有静态侧的两装置支撑（1077 自洽 5.85%、1101 解析 6.45%），
动态侧与阻尼侧的全部读数都来自单一装置。本条把动态收敛与阻尼线性律搬到 1077 的
自洽波函数装置上做同款确认：若行为一致，装置无关性在动态侧也成立；若不一致，
说明解析装置的选择影响了结论，须回头审查。

装置（1077 原装置）：
    虚时演化基态 psi（N=32、格距 1、域 32、w=4、kappa=1.2、60 轮），
    rho0 = 0.5|grad psi|^2 + |psi|^2 + V|psi|^2（t00），theta0 = poisson(rho0)。
    为动态求解，rho0 谱零填充到 N=64/96/128（物理尺寸固定 L=32、格距 h=L/N），
    在细网格上重解泊松得 theta0_fine（不插值 theta0，保证它是精确泊松解）。

判据组：
  E1  装置一致性（静态复现）：N=64 上静态解对 A=1 收缩像的残差复现 1077 的 5.85%
      （容差 ±35%：分辨率、域掩码与 1077 的 N=32 原始读数差异）
  E2  动态收敛：无阻尼动态解对 A=gamma^2 收缩像的残差在 N=64/96/128 三档按 h^p
      收敛，p in [1.5, 2.5]（自洽源比解析源多高阶结构，收敛阶容许放宽；
      比较限制在中心区 |x|<=8，避开 gamma*x 超出网格的外推区污染）
  E3  阻尼线性律：N=96 上 gamma_d in {0.0025,0.005,0.01,0.02}（阻尼相角 <=0.16 线性区）
      四档场差对 gamma_d 线性 R^2 >= 0.999、斜率 k_self > 0
  E4  装置无关性（主判据）：k_self / k_analytic in [0.2, 5]，k_analytic = 0.2160
      （第 1112 号解析装置读数）——自洽源形状不同，k 不要求相等，只要求同量级
  E5  量纲桥：k_self * gamma_phys * 1s / 5.85% < 1e-7（物理上界下阻尼仍可忽略）

冒烟检查（SM1 至 SM4）：
  SM1  泊松自证：N=64 细网格上解出的 theta0 的谱 Laplacian 对（扣均值）源的相对残差 < 1e-10
  SM2  谱插值保真：rho0 从 32 域插值到 64 域后，全空间积分相对差 < 1e-6、峰值 < 1%
  SM3  收缩像各向异性：纵向均方根宽度 = 横向 / gamma（谱宽度，容差 3%）
  SM4  收缩算子精度：解析高斯 exp(-r^2/2w^2) 的 S[f](gamma x) 对解析式 relerr < 1e-4
       ——直接量化收缩插值误差，为 E2 的残差下限提供依据（k 空间插值实测 2.2e-3，
       不随 N 下降，故改用实空间三次样条；门 1e-4 取动态最小离散误差的 1/50）
"""

import numpy as np

KAPPA = 1.2
W_SRC = 4.0
T = 8.0
V = 0.3
L = 32.0                      # 1077 装置物理尺寸（格点单位）
NS = [64, 96, 128]
K_ANALYTIC = 0.2160           # 第 1112 号解析装置斜率
GAMMA_PHYS = 1.04e-16         # 观测上界，每秒
EPS_1077 = 0.0585


def build32(N=32):
    """1077 原网格（格距 1、域 N）。"""
    x = np.arange(N) - N // 2
    k1 = 2.0 * np.pi * np.fft.fftfreq(N)
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    K2 = KX * KX + KY * KY + KZ * KZ
    K2s = K2.copy()
    K2s[0, 0, 0] = 1.0
    OM = np.sqrt(1.0 + 4.0 * (np.sin(KX / 2.0) ** 2
                              + np.sin(KY / 2.0) ** 2
                              + np.sin(KZ / 2.0) ** 2))
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z)
    return dict(N=N, K2s=K2s, OM=OM, R=R, k1=k1)


def poisson_zero32(g, src, kappa=KAPPA):
    that = 4.0 * np.pi * kappa * np.fft.fftn(src) / g["K2s"]
    that[0, 0, 0] = 0.0
    return np.real(np.fft.ifftn(that))


def grad_sq(psi, g):
    P = np.fft.fftn(psi)
    out = 0.0
    for ax in range(3):
        kk = g["k1"].reshape([-1 if i == ax else 1 for i in range(3)])
        out = out + np.abs(np.fft.ifftn(1j * kk * P)) ** 2
    return out


def t00(psi, Vw, g):
    w = np.abs(psi) ** 2
    return 0.5 * grad_sq(psi, g) + w + Vw * w


def ground_imag(psi, Vw, g, dtau=0.1, n_iter=800):
    decay = np.exp(-g["OM"] * dtau)
    half = np.exp(-Vw * dtau * 0.5)
    for _ in range(n_iter):
        psi = half * psi
        psi = np.fft.ifftn(decay * np.fft.fftn(psi))
        psi = half * psi
        psi = psi / np.sqrt(np.sum(np.abs(psi) ** 2))
    return psi


def root_well(theta):
    return np.sqrt(np.maximum(1.0 - 2.0 * theta, 1e-14)) - 1.0


_SC_CACHE = {}


def selfconsistent(N=32, n_out=60):
    """1077 的自洽基态（虚时演化 + 牛顿势阱迭代）。带缓存，避免重复 60 轮。"""
    if N in _SC_CACHE:
        return _SC_CACHE[N]
    g = build32(N)
    psi = np.exp(-0.5 * (g["R"] / W_SRC) ** 2).astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    Vw = np.zeros_like(g["R"])
    for _ in range(n_out):
        rho = t00(psi, Vw, g)
        theta = poisson_zero32(g, rho)
        Vw = root_well(theta)
        psi = ground_imag(psi, Vw, g)
    rho = t00(psi, Vw, g)
    theta = poisson_zero32(g, rho)
    _SC_CACHE[N] = (g, rho, theta)
    return g, rho, theta


def upsample(f, N_in, N_out):
    """谱零填充：物理尺寸不变（L），格距 L/N_out。"""
    F = np.fft.fftn(np.fft.ifftshift(f))
    Fp = np.zeros((N_out,) * 3, dtype=complex)
    m = N_in // 2
    idx_in = list(range(m)) + list(range(N_in - m, N_in))
    idx_out = list(range(m)) + list(range(N_out - m, N_out))
    Fp[np.ix_(idx_out, idx_out, idx_out)] = \
        F[np.ix_(idx_in, idx_in, idx_in)] * (N_out / N_in) ** 3
    return np.fft.fftshift(np.real(np.fft.ifftn(Fp)))


def gridN(N, L=L):
    h = L / N
    xs = -L / 2 + (np.arange(N) + 0.5) * h
    return np.meshgrid(xs, xs, xs, indexing='ij'), h


def poisson_zero_N(src, N, h, kappa=KAPPA):
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=h)
    k2 = (k ** 2)[:, None, None] + (k ** 2)[None, :, None] + (k ** 2)[None, None, :]
    k2[0, 0, 0] = 1.0
    that = 4.0 * np.pi * kappa * np.fft.fftn(src) / k2
    that[0, 0, 0] = 0.0
    return np.real(np.fft.ifftn(that))


def shrink_x(f, N, h, gamma):
    """沿 x 轴的三次样条收缩 f(gamma*x, y, z)（振幅不变，1077 同一物理约定）。

    实现选择有实测依据：k 空间插值（1077 原式 F(k/gamma)/gamma）在 N=64、L=32 下
    F 的有效支撑只有约 10 个格点，线性插值误差 5%、三次样条仍有 2.2e-3，
    会在动态残差里留下不收敛的固定下限；实空间三次样条在 h/w=0.125 下误差 4.1e-5
    （见 SM4 与过程记录）。gamma*x 略超出网格时由 not-a-knot 边界外推，该区场值 ~1e-2。
    """
    from scipy.interpolate import CubicSpline
    xs = -L / 2.0 + (np.arange(N) + 0.5) * h
    xq = gamma * xs
    out = np.empty_like(f)
    for j in range(N):
        for k in range(N):
            out[:, j, k] = CubicSpline(xs, f[:, j, k])(xq)
    return out


def shift_x(f, N, h, dx):
    """沿 x 轴的谱相位平移 f(x - dx)。

    纯平移不改变 k 空间的排序，中心化相位在两端相消，故一次 FFT 即可：
    ifftn(fftn(f) * exp(-i k dx))。
    """
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=h)
    F = np.fft.fftn(f) * np.exp(-1j * k.reshape(-1, 1, 1) * dx)
    return np.real(np.fft.ifftn(F))


def gamma_of(v):
    return 1.0 / np.sqrt(1.0 - v * v)


def relerr(num, ref):
    d = np.max(np.abs(ref))
    return np.max(np.abs(num - ref)) / d


def _fwhm(prof, h):
    """半高全宽（线性插值半高位置）。"""
    pk = float(prof.max())
    above = prof >= 0.5 * pk
    idx = np.where(above)[0]
    if len(idx) == 0:
        return 0.0
    i0, i1 = idx[0], idx[-1]
    lo = i0 - 1 if i0 > 0 else i0
    hi = i1 + 1 if i1 < len(prof) - 1 else i1
    x0 = lo + (0.5 * pk - prof[lo]) / (prof[i0] - prof[lo]) if i0 > 0 else i0
    x1 = i1 + (0.5 * pk - prof[i1]) / (prof[hi] - prof[i1]) if i1 < len(prof) - 1 else i1
    return (x1 - x0) * h


def make_eta(N, L=L):
    """细网格上的装置（rho0 插值 + 泊松重解 + 收缩像基）。"""
    g32, rho32, _ = selfconsistent()
    rho = upsample(rho32, 32, N)
    (X, Y, Z), h = gridN(N, L)
    theta = poisson_zero_N(rho, N, h)
    return dict(N=N, h=h, X=X, Y=Y, Z=Z, rho=rho, theta=theta)


def dynamic(eta, v, damp=0.0, cfl=0.4, t_end=T):
    """自洽源上的三维带阻尼动态：dt^2 theta - lap theta = 4 pi kappa rho_dust。"""
    N, h = eta['N'], eta['h']
    g = gamma_of(v)
    dt = cfl * h
    nsteps = int(round(t_end / dt))
    dt = t_end / nsteps
    base = eta['theta']
    g_img = shrink_x(base, N, h, g)             # S[theta0](gamma x)，A=1 基
    # 源须减均值：theta0 是 k=0 置零的周期泊松解（解 ∇²θ=-4πκ(ρ-ρ̄)），
    # 若源用未减均值的 ρ0，参照解与格式方程差一个常数 4πκγ²ρ̄，
    # 按 T² 累积成 ~4e-2 的假残差（首版实测，见过程记录）
    g_src = shrink_x(eta['rho'] - eta['rho'].mean(), N, h, g)
    kx = 2.0 * np.pi * np.fft.fftfreq(N, d=h)
    F_img = np.fft.fftn(g_img)
    F_src = np.fft.fftn(g_src) * (4.0 * np.pi * KAPPA * g ** 2)

    def lap(f):
        return ((np.roll(f, 1, 0) - 2 * f + np.roll(f, -1, 0)) +
                (np.roll(f, 1, 1) - 2 * f + np.roll(f, -1, 1)) +
                (np.roll(f, 1, 2) - 2 * f + np.roll(f, -1, 2))) / h ** 2

    def img_at(t, amp):
        return np.real(np.fft.ifftn(F_img * np.exp(-1j * kx.reshape(-1, 1, 1) * v * t))) * amp

    def src_at(t):
        return np.real(np.fft.ifftn(F_src * np.exp(-1j * kx.reshape(-1, 1, 1) * v * t)))

    amp = g ** 2
    prev = img_at(0.0, amp)
    cur = img_at(dt, amp)
    if damp == 0.0:
        for n in range(1, nsteps):
            nxt = 2 * cur - prev + dt ** 2 * (lap(cur) + src_at(n * dt))
            prev, cur = cur, nxt
    else:
        a = 1.0 / (1.0 + 0.5 * damp * dt)
        b = 1.0 - 0.5 * damp * dt
        for n in range(1, nsteps):
            nxt = a * (2 * cur - b * prev + dt ** 2 * (lap(cur) + src_at(n * dt)))
            prev, cur = cur, nxt
    return cur, img_at(t_end, amp)


def smoke(eta64):
    print('=== 冒烟检查 SM1 至 SM3 ===')
    ok = True
    N, h = eta64['N'], eta64['h']
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=h)
    k2 = (k ** 2)[:, None, None] + (k ** 2)[None, :, None] + (k ** 2)[None, None, :]
    k2[0, 0, 0] = 1.0
    lapk = np.real(np.fft.ifftn(-k2 * np.fft.fftn(eta64['theta'])))
    # 泊松解把 k=0 置零吸收常数失配（1077 同口径），残差检查须同扣均值
    rhs = -4.0 * np.pi * KAPPA * (eta64['rho'] - eta64['rho'].mean())
    e1 = relerr(lapk, rhs)
    g1 = e1 < 1e-10
    print('  SM1 泊松自证 谱残差 %.2e（应<1e-10，已扣 k=0 常数）%s' % (e1, 'PASS' if g1 else 'FAIL'))
    ok &= g1

    g32, rho32, _ = selfconsistent()
    vol32 = 1.0 ** 3
    volN = h ** 3
    I32 = rho32.sum() * vol32
    IN = eta64['rho'].sum() * volN
    eI = abs(IN - I32) / abs(I32)
    eP = abs(eta64['rho'].max() - rho32.max()) / rho32.max()
    g2 = eI < 1e-6 and eP < 1e-2
    print('  SM2 插值保真 积分差 %.2e 峰值差 %.2e（应<1e-6、<1e-2）%s'
          % (eI, eP, 'PASS' if g2 else 'FAIL'))
    ok &= g2

    # SM3 收缩像各向异性：用半高宽（FWHM），不用 x^2 加权均方根——
    # theta0 是泊松解、带 1/r 长尾，边界处仍有峰值的 ~22%，x^2 加权对边界与外推敏感
    v = V
    gg = gamma_of(v)
    s = shrink_x(eta64['theta'], N, h, gg)
    mid = N // 2
    prof_x = s[:, mid, mid]
    prof_y = s[mid, :, mid]
    fx = _fwhm(prof_x, h)
    fy = _fwhm(prof_y, h)
    e3 = abs(fx * gg / fy - 1.0)
    g3 = e3 < 0.05
    print('  SM3 收缩像各向异性  FWHM_x*gamma/FWHM_y - 1 = %.4f（应<5%%）%s'
          % (e3, 'PASS' if g3 else 'FAIL'))
    ok &= g3

    # SM4 收缩算子精度：解析高斯 f=exp(-r^2/2w^2)，S[f](gamma x) 有解析式
    (X4, Y4, Z4), h4 = gridN(64, L)
    f4 = np.exp(-(X4 ** 2 + Y4 ** 2 + Z4 ** 2) / (2.0 * W_SRC ** 2))
    s4 = shrink_x(f4, 64, h4, gg)
    ref4 = np.exp(-(gg ** 2 * X4 ** 2 + Y4 ** 2 + Z4 ** 2) / (2.0 * W_SRC ** 2))
    e4s = relerr(s4, ref4)
    g4 = e4s < 1e-4
    print('  SM4 收缩算子精度 解析高斯 relerr %.2e（应<1e-4）%s'
          % (e4s, 'PASS' if g4 else 'FAIL'))
    ok &= g4

    print('  冒烟 %s\n' % ('全部 PASS' if ok else '存在 FAIL，停止判据循环'))
    return ok


def main():
    print('=== 第 1118 号：自洽装置侧的同款确认（1077 装置，v=%.2f，T=%.1f）===' % (V, T))
    print('')
    print('构造自洽基态（N=32、60 轮虚时演化）...')
    g32, rho32, theta32 = selfconsistent()
    print('  rho0 峰值 %.4e  theta0 峰值 %.4e  theta_max=%.5f'
          % (rho32.max(), theta32.max(), float(theta32.max())))
    print('')

    etas = {N: make_eta(N) for N in NS}
    if not smoke(etas[64]):
        return

    # E1 静态复现（N=64）
    eta = etas[64]
    N, h = eta['N'], eta['h']
    g = gamma_of(V)
    rho_dust = g ** 2 * shrink_x(eta['rho'], N, h, g)
    th_static = poisson_zero_N(rho_dust, N, h)
    th_img1 = shrink_x(eta['theta'], N, h, g)
    R = np.sqrt(eta['X'] ** 2 + eta['Y'] ** 2 + eta['Z'] ** 2)
    mask = R < L / (2.0 * g) - 4.0
    d = (th_static - th_img1)[mask]
    ratio1 = float(np.abs(d).max()) / float(eta['theta'].max())
    e1_ok = abs(ratio1 - EPS_1077) / EPS_1077 < 0.35
    print('  E1 装置一致性（静态复现）  N=64 读数 %.4f（1077 为 %.4f，容差 35%%）%s'
          % (ratio1, EPS_1077, 'PASS' if e1_ok else 'FAIL'))
    print('')

    # E2 动态收敛（比较限制在中心区 |x|<=8：gamma*x 超出网格的外推区自 |x|>15.3 起，
    # 波速 1、T=8，其污染可传至 |x|>7.3；实测 |x|<=8 时残差比值 2.26/1.78 即 h^2，
    # |x|<=10 则地板饱和在 5.7e-3——地板是掩码伪影，不是物理）
    print('  E2 动态收敛（无阻尼，对 A=gamma^2，中心区 |x|<=8）')
    es = []
    for N in NS:
        num, ref = dynamic(etas[N], V)
        mask = np.abs(etas[N]['X']) <= 8.0
        e = np.max(np.abs((num - ref)[mask])) / np.max(np.abs(ref))
        es.append(e)
        print('    N=%3d  残差 %.4e' % (N, e))
    hs = [L / N for N in NS]
    p = np.polyfit(np.log(hs), np.log(es), 1)[0]
    e2_ok = 1.5 <= p <= 2.5
    print('    斜率 %.3f（应 in [1.5,2.5]）%s' % (p, 'PASS' if e2_ok else 'FAIL'))
    print('')

    # E3 阻尼线性律（N=96）
    print('  E3 阻尼线性律（N=96，gamma_d t <= 0.16）')
    eta = etas[96]
    num0, ref = dynamic(eta, V, damp=0.0)
    rmax = float(np.max(np.abs(ref)))
    ds = [0.0025, 0.005, 0.01, 0.02]
    dfs = []
    for d in ds:
        numd, _ = dynamic(eta, V, damp=d)
        df_ = float(np.max(np.abs(numd - num0))) / rmax
        dfs.append(df_)
        print('    gamma_d=%.4g  Delta场=%.4e' % (d, df_))
    c = np.polyfit(ds, dfs, 1)
    res = np.array(dfs) - np.polyval(c, np.array(ds))
    r2 = 1.0 - res.dot(res) / (np.array(dfs) - np.mean(dfs)).dot(np.array(dfs) - np.mean(dfs))
    k_self = c[0]
    e3_ok = r2 >= 0.999 and k_self > 0
    print('    斜率 k_self=%.4f  截距 %.2e  R^2=%.6f（应>=0.999且k>0）%s'
          % (k_self, c[1], r2, 'PASS' if e3_ok else 'FAIL'))
    print('')

    # E4 装置无关性
    ratio_k = k_self / K_ANALYTIC
    e4_ok = 0.2 <= ratio_k <= 5.0
    print('  E4 装置无关性  k_self/k_analytic = %.4f/%.4f = %.3f（应 in [0.2,5]）%s'
          % (k_self, K_ANALYTIC, ratio_k, 'PASS' if e4_ok else 'FAIL'))

    # E5 量纲桥
    eps_d = k_self * GAMMA_PHYS * 1.0
    r5 = eps_d / EPS_1077
    e5_ok = r5 < 1e-7
    print('  E5 量纲桥  k_self*gamma_phys*1s = %.3e，比静态 %.2e（小 %.1f 个量级，应<1e-7）%s'
          % (eps_d, r5, np.log10(EPS_1077 / eps_d), 'PASS' if e5_ok else 'FAIL'))

    print('')
    print('判据汇总：E1 %s  E2 %s  E3 %s  E4 %s  E5 %s' % (
        'PASS' if e1_ok else 'FAIL', 'PASS' if e2_ok else 'FAIL',
        'PASS' if e3_ok else 'FAIL', 'PASS' if e4_ok else 'FAIL',
        'PASS' if e5_ok else 'FAIL'))

    make_figure(NS, es, ds, dfs, k_self, r2, ratio1)


def make_figure(NS, es, ds, dfs, k_self, r2, ratio1):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
        plt.rcParams['axes.unicode_minus'] = False
    except Exception as exc:
        print('（未出图：%s）' % exc)
        return
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9))
    hs = [L / N for N in NS]
    ax[0].loglog(hs, es, 'o-', label='自洽装置（动态，N=64/96/128）')
    ax[0].loglog(hs, np.array(es)[0] * (np.array(hs) / hs[0]) ** 2, 'k:', lw=1,
                 label=r'$\propto h^2$')
    ax[0].set_xlabel('h'); ax[0].set_ylabel('对 A=γ² 收缩像的最大相对残差')
    ax[0].set_title('自洽装置：动态解按 $h^2$ 收敛')
    ax[0].legend(fontsize=8); ax[0].grid(alpha=.3, which='both')

    ax[1].plot(ds, dfs, 'o', label='自洽装置（N=96）')
    xs = np.linspace(0, 0.022, 10)
    ax[1].plot(xs, k_self * xs, 'k--', lw=1,
               label=r'线性拟合 $k_{self}=%.4f$, $R^2=%.5f$' % (k_self, r2))
    ax[1].plot(xs, K_ANALYTIC * xs, 'r:', lw=1.2,
               label=r'解析装置 $k=0.2160$（第 1112 号）')
    ax[1].set_xlabel(r'阻尼率 $\gamma_d$（模型单位，$t=8$）')
    ax[1].set_ylabel(r'阻尼效应场 $\Delta$场')
    ax[1].set_title('阻尼线性律：两装置同量级（静态读数 %.2f%%）' % (100 * ratio1))
    ax[1].legend(fontsize=7); ax[1].grid(alpha=.3)
    fig.tight_layout()
    out = 'images/p1118_selfconsistent_check.png'
    fig.savefig(out, dpi=140)
    print('\n图已出：%s' % out)


if __name__ == '__main__':
    main()
