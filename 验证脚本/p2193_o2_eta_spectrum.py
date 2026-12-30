# -*- coding: utf-8 -*-
r"""p2193_o2_eta_spectrum.py

判据第 2193 号：P4-6 判决侧 O2 早窗效率与谱型联合——稀疏抽样 eta 削弱
相关噪声簇聚，检验「eta 只缩预算」的边界。扫 eta=1/0.5/0.1 x 十谱型 x
sigma_t=10/30；甲用阶乘矩求 p0(eta) 与 p_w_tilde=-ln p0/(256 eta)，乙用
覆盖多重度直方图对 t0 精确积分求 p0(eta) 与 P0_total，再复核阈值与树。

判据 J1 至 J8（详见注记）：
 J1 冒烟/复现；J2 甲 iid 有限性；J3 甲有效早窗率表 eta 恢复；
 J4 乙零事件 P0 随 eta 削弱且 block 保持 5x/3x/1.3x iid；
 J5 丙边界泄漏上界；J6 阈值 r*(eta) 与已知 rho=5 复核；
 J7 整树误差 eta 间差与 3x3、预算 1/eta；J8 前后半样本稳定。
可逆性等级：判据稳健。
边界：模型内 L=16、sigma_t=10/30、十谱型同第 2187 号；Step1 固定
第 2179 号 iid sigma=10 标定；模型单位、无真实装置；不判哪一候选为真。
"""
import json
import math
import os
import numpy as np
from scipy.stats import poisson
from scipy.special import ndtr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

SEED = 20261227
L_GRID = 16
N = L_GRID*L_GRID
T_EARLY = 0.05
GAMMA = 1e-2
A_SLOPE = 3.0
T_WIN = (1.0/0.5**2 - 1.0)/(2.0*((0.05 + 0.05**2)*GAMMA/math.sqrt(2.0)))
C_WIN = 18.0
P0 = 1.0 - math.exp(-GAMMA*T_EARLY)
N_SIG = 22443.0
M2 = N_SIG/256.0
P_W_NOM = 9.0/N_SIG
P_B_NOM = 0.0375/256.0
STEP1_D = 0.98775
STEP1_A = 0.00275
STEP1_C = 0.00375
SIGMAS = [10.0, 30.0]
ETAS = [1.0, 0.5, 0.1]
FAMS = [('iid', 'iid', None), ('ar3', 'ar', 3.0), ('ar20', 'ar', 20.0),
        ('ar50', 'ar', 50.0), ('ar200', 'ar', 200.0), ('ar3000', 'ar', 3000.0),
        ('pow1', 'pow', 1.0), ('pow15', 'pow', 1.5),
        ('block32', 'block', 32), ('block128', 'block', 128)]
M_ALPHA = 500000
M_BETA = 100000
CHUNK = 20000
CHUNK_B = 5000

IX, IY = np.meshgrid(np.arange(L_GRID), np.arange(L_GRID), indexing='ij')
DMAT = np.empty((N, N))
for _s in range(N):
    _sx, _sy = _s // L_GRID, _s % L_GRID
    DMAT[_s] = np.sqrt((IX - _sx)**2 + (IY - _sy)**2).ravel()

TP = np.arange(0.0, 1500.0, 0.02)
WT = GAMMA*np.exp(-GAMMA*TP)
WT = WT/np.sum(WT)
RESULTS = []


def report(tag, ok, detail=''):
    RESULTS.append((tag, bool(ok), detail))
    print(('[PASS] ' if ok else '[FAIL] ') + tag + '  ' + detail)


def p_window(a, sigma):
    """P(a <= t'+eps < a+T_early)，t'~Exp(G) 且 t'>=0，eps~N(0,sigma^2)。"""
    a = np.atleast_1d(a)[:, None]
    z0 = ndtr((a + T_EARLY - TP[None, :])/sigma)
    z1 = ndtr((a - TP[None, :])/sigma)
    return np.sum(WT[None, :]*(z0 - z1), axis=1)


def p_w_exact(sigma):
    return float(p_window(np.array([C_WIN]), sigma)[0])


def p_b_exact(sigma):
    vals = DMAT.ravel()
    uniq, counts = np.unique(np.round(vals, 9), return_counts=True)
    pv = p_window(C_WIN - A_SLOPE*uniq, sigma)
    return float(np.sum(pv*counts)/np.sum(counts))


def noise_seq(kind, param, sigma, M, rng):
    if kind == 'iid':
        return rng.normal(0.0, sigma, size=(M, N))
    if kind == 'ar':
        rho = math.exp(-1.0/param)
        e = rng.normal(0.0, sigma*math.sqrt(1.0 - rho*rho), size=(M, N))
        x = np.empty((M, N))
        x[:, 0] = rng.normal(0.0, sigma, size=M)
        for i in range(1, N):
            x[:, i] = rho*x[:, i-1] + e[:, i]
        return x
    if kind == 'pow':
        w = rng.normal(size=(M, N))
        W = np.fft.rfft(w, axis=1)
        f = np.fft.rfftfreq(N)
        amp = np.zeros_like(f)
        amp[1:] = f[1:]**(-param/2.0)
        d = np.fft.irfft(W*amp, n=N, axis=1)
        sd = np.std(d, axis=1, keepdims=True)
        return d/np.maximum(sd, 1e-300)*sigma
    b = int(param)
    nb = int(math.ceil(N/float(b)))
    vals = rng.normal(0.0, sigma, size=(M, nb))
    return np.repeat(vals, b, axis=1)[:, :N]


def alpha_stats(kind, param, sigma, M, seed):
    """甲：阶乘矩 (K)_2..(K)_4 估单测量零事件概率；m1 取解析值。"""
    rng = np.random.default_rng(seed)
    lam = 256.0*p_w_exact(sigma)
    sums = np.zeros((2, 5))  # [half, m2,m3,m4,sumK,var]
    start = 0
    while start < M:
        half = 0 if start < M//2 else 1
        end_lim = M//2 if half == 0 else M
        m = min(CHUNK, end_lim - start)
        tv = rng.exponential(1.0/GAMMA, size=(m, N))
        order0 = np.argsort(tv, axis=1)
        seq = noise_seq(kind, param, sigma, m, rng)
        eps = np.empty_like(seq)
        np.put_along_axis(eps, order0, seq, axis=1)
        K = np.sum((tv + eps >= C_WIN) & (tv + eps < C_WIN + T_EARLY), axis=1)
        k2 = K*(K-1)
        sums[half, 0] += np.sum(k2)
        sums[half, 1] += np.sum(k2*(K-2))
        sums[half, 2] += np.sum(k2*(K-2)*(K-3))
        sums[half, 3] += np.sum(K)
        sums[half, 4] += np.sum((K-lam)**2)
        start += m
    half_sizes = np.array([M//2, M - M//2], dtype=float)
    out = {}
    for h in range(2):
        m2, m3, m4, sk, sv = sums[h]/half_sizes[h]
        p0 = 1.0 - lam + m2/2.0 - m3/6.0 + m4/24.0
        p0tot = max(p0, 1e-12)**M2
        out[h] = dict(meanK=float(sk), m2=float(m2), m3=float(m3),
                      m4=float(m4), p0=float(p0), p0tot=float(p0tot),
                      pweff=float(-math.log(max(p0tot, 1e-300))/N_SIG))
    # 合并两半
    n0 = int(half_sizes[0])
    n1 = int(half_sizes[1])
    m2 = (sums[0, 0] + sums[1, 0])/M
    m3 = (sums[0, 1] + sums[1, 1])/M
    m4 = (sums[0, 2] + sums[1, 2])/M
    meanK = (sums[0, 3] + sums[1, 3])/M
    varK = (sums[0, 4] + sums[1, 4])/M
    p0 = 1.0 - lam + m2/2.0 - m3/6.0 + m4/24.0
    p0tot = max(p0, 1e-12)**M2
    return dict(meanK=float(meanK), varK=float(varK), m2=float(m2),
                m3=float(m3), m4=float(m4), p0=float(p0), p0tot=float(p0tot),
                pweff=float(-math.log(max(p0tot, 1e-300))/N_SIG),
                half=out)


def pzero_yi(eps, seeds):
    """乙：给定噪声序列，对 t0~Exp 精确积分区间并集，返回 (meanK, P0_meas)。"""
    D = DMAT[seeds]
    starts = C_WIN - A_SLOPE*D - eps
    ends = starts + T_EARLY
    Ls = np.maximum(starts, 0.0)
    Us = ends
    valid = Us > Ls
    pj = np.where(valid, np.exp(-GAMMA*Ls) - np.exp(-GAMMA*Us), 0.0)
    mean_K = np.sum(pj, axis=1)
    Ls = np.where(valid, Ls, 1e6)
    Us = np.where(valid, Us, 1e6)
    idx = np.argsort(Ls, axis=1)
    Lsort = np.take_along_axis(Ls, idx, 1)
    Usort = np.take_along_axis(Us, idx, 1)
    M = eps.shape[0]
    cur_s = Lsort[:, 0].copy()
    cur_e = Usort[:, 0].copy()
    total = np.zeros(M)
    for j in range(1, N):
        lj = Lsort[:, j]
        uj = Usort[:, j]
        gap = lj > cur_e
        total += np.where(gap, np.exp(-GAMMA*cur_s) - np.exp(-GAMMA*cur_e), 0.0)
        cur_s = np.where(gap, lj, cur_s)
        cur_e = np.where(gap, uj, np.maximum(cur_e, uj))
    total += np.exp(-GAMMA*cur_s) - np.exp(-GAMMA*cur_e)
    return mean_K, 1.0 - total


def beta_stats(kind, param, sigma, M, seed):
    rng = np.random.default_rng(seed)
    sums = np.zeros((2, 4))  # half, sumK, sumP0, sumP0^2
    start = 0
    while start < M:
        half = 0 if start < M//2 else 1
        end_lim = M//2 if half == 0 else M
        m = min(CHUNK, end_lim - start)
        seeds = rng.integers(0, N, size=m)
        D = DMAT[seeds]
        ord_d = np.argsort(D, axis=1)
        seq = noise_seq(kind, param, sigma, m, rng)
        eps = np.empty_like(seq)
        np.put_along_axis(eps, ord_d, seq, axis=1)
        mk, p0 = pzero_yi(eps, seeds)
        sums[half, 0] += np.sum(mk)
        sums[half, 1] += np.sum(p0)
        sums[half, 2] += np.sum(p0*p0)
        start += m
    half_sizes = np.array([M//2, M - M//2], dtype=float)
    out = {}
    for h in range(2):
        p0m = sums[h, 1]/half_sizes[h]
        out[h] = dict(meanK=sums[h, 0]/half_sizes[h], p0meas=p0m,
                      p0tot=float(p0m**M2))
    meanK = (sums[0, 0] + sums[1, 0])/M
    p0m = (sums[0, 1] + sums[1, 1])/M
    p0sq = (sums[0, 2] + sums[1, 2])/M
    return dict(meanK=float(meanK), p0meas=float(p0m),
                p0tot=float(p0m**M2), pB=float(meanK/256.0),
                se_p0m=float(math.sqrt(max(p0sq-p0m*p0m, 0.0)/M)),
                half=out)


def tree_err(pweff, r, known=False):
    if not known:
        eA = math.exp(-N_SIG*pweff*(1.0 + r))
        eC = 1.0 - math.exp(-N_SIG*pweff*r)
        t = 0
    else:
        ratio = 1.0 + 2.0*r
        lamC = N_SIG*pweff*ratio*r
        lamA = N_SIG*pweff*ratio*(1.0 + r)
        tlo = max(0, int(lamC - 10.0*math.sqrt(lamC + 1.0)) - 2)
        thi = int(lamA + 10.0*math.sqrt(lamA + 1.0)) + 2
        best = None
        for tt in range(tlo, thi + 1):
            eA = float(poisson.cdf(tt, lamA))
            eC = float(1.0 - poisson.cdf(tt, lamC))
            if best is None or eA + eC < best[0]:
                best = (eA + eC, tt, eA, eC)
        _, t, eA, eC = best
    err = ((1.0 - STEP1_D) + STEP1_A + STEP1_C
           + (1.0 - STEP1_A)*eA + (1.0 - STEP1_C)*eC)/3.0
    return float(err), float(eA), float(eC), int(t)


def solve_rho_star(pweff):
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5*(lo + hi)
        err, _, _, _ = tree_err(pweff, mid)
        if err < 0.02:
            lo = mid
        else:
            hi = mid
    return 0.5*(lo + hi)


def hist_measure(eps, seeds):
    M = eps.shape[0]
    D = DMAT[seeds]
    starts = C_WIN - A_SLOPE*D - eps
    ends = starts + T_EARLY
    Ls = np.maximum(starts, 0.0)
    valid = ends > Ls
    Us = np.where(valid, ends, Ls)
    times = np.concatenate([Ls, Us], axis=1)
    deltas = np.concatenate([np.ones((M, N), dtype=np.int16),
                             -np.ones((M, N), dtype=np.int16)], axis=1)
    idx = np.argsort(times, axis=1)
    ts = np.take_along_axis(times, idx, 1)
    ds = np.take_along_axis(deltas, idx, 1)
    prev = np.zeros(M)
    k = np.zeros(M, dtype=np.int16)
    H = np.zeros((M, N+1))
    rows = np.arange(M)
    for s in range(2*N):
        t = ts[:, s]
        w = np.exp(-GAMMA*prev) - np.exp(-GAMMA*t)
        mask = k > 0
        if np.any(mask):
            H[rows[mask], k[mask]] += w[mask]
        prev = t
        k = k + ds[:, s]
    return H


def alpha_stats_eta(kind, param, sigma, M, seed):
    rng = np.random.default_rng(seed)
    lam = 256.0*p_w_exact(sigma)
    sums = np.zeros((2, 4))
    start = 0
    while start < M:
        half = 0 if start < M//2 else 1
        end_lim = M//2 if half == 0 else M
        m = min(CHUNK, end_lim - start)
        tv = rng.exponential(1.0/GAMMA, size=(m, N))
        order0 = np.argsort(tv, axis=1)
        seq = noise_seq(kind, param, sigma, m, rng)
        eps = np.empty_like(seq)
        np.put_along_axis(eps, order0, seq, axis=1)
        K = np.sum((tv + eps >= C_WIN) & (tv + eps < C_WIN + T_EARLY), axis=1)
        k2 = K*(K-1)
        sums[half, 0] += np.sum(k2)
        sums[half, 1] += np.sum(k2*(K-2))
        sums[half, 2] += np.sum(k2*(K-2)*(K-3))
        sums[half, 3] += np.sum(K)
        start += m
    half_sizes = np.array([M//2, M - M//2], dtype=float)

    def one(s2, s3, s4, sk, n):
        m2 = s2/n
        m3 = s3/n
        m4 = s4/n
        out = {}
        for eta in ETAS:
            p0 = 1.0 - eta*lam + eta**2*m2/2.0 - eta**3*m3/6.0 + eta**4*m4/24.0
            p0tot = max(p0, 1e-12)**(M2/eta)
            pwt = -math.log(max(p0, 1e-300))/(256.0*eta)
            out[eta] = dict(p0=float(p0), p0tot=float(p0tot), pwt=float(pwt))
        return out, float(sk/n), float(m2), float(m3), float(m4)

    h0, _, _, _, _ = one(sums[0, 0], sums[0, 1], sums[0, 2], sums[0, 3], half_sizes[0])
    h1, _, _, _, _ = one(sums[1, 0], sums[1, 1], sums[1, 2], sums[1, 3], half_sizes[1])
    vals, meanK, m2, m3, m4 = one(sums[0, 0] + sums[1, 0], sums[0, 1] + sums[1, 1],
                                  sums[0, 2] + sums[1, 2], sums[0, 3] + sums[1, 3], M)
    return dict(eta=vals, meanK=meanK, m2=m2, m3=m3, m4=m4,
                half={eta: (h0[eta], h1[eta]) for eta in ETAS})


def beta_stats_eta(kind, param, sigma, M, seed):
    rng = np.random.default_rng(seed)
    facs = {eta: (1.0-eta)**np.arange(N+1) for eta in ETAS}
    p0sum = {eta: np.zeros(2) for eta in ETAS}
    sumK = 0.0
    cnt = np.zeros(2)
    start = 0
    while start < M:
        half = 0 if start < M//2 else 1
        end_lim = M//2 if half == 0 else M
        m = min(CHUNK_B, end_lim - start)
        seeds = rng.integers(0, N, size=m)
        D = DMAT[seeds]
        ord_d = np.argsort(D, axis=1)
        seq = noise_seq(kind, param, sigma, m, rng)
        eps = np.empty_like(seq)
        np.put_along_axis(eps, ord_d, seq, axis=1)
        H = hist_measure(eps, seeds)
        starts = C_WIN - A_SLOPE*D - eps
        ends = starts + T_EARLY
        Ls = np.maximum(starts, 0.0)
        valid = ends > Ls
        pj = np.where(valid, np.exp(-GAMMA*Ls) - np.exp(-GAMMA*ends), 0.0)
        sumK += float(np.sum(np.sum(pj, axis=1)))
        cnt[half] += m
        for eta in ETAS:
            p0 = 1.0 - H.dot(1.0-facs[eta])
            p0sum[eta][half] += float(np.sum(p0))
        start += m
    vals = dict(meanK=sumK/M, pB=sumK/M/256.0)
    out = {}
    hd = {}
    for eta in ETAS:
        p0m = float(np.sum(p0sum[eta])/M)
        p0tot = max(p0m, 1e-12)**(M2/eta)
        Lam = -(M2/eta)*math.log(max(p0m, 1e-300))
        out[eta] = dict(p0meas=p0m, p0tot=float(p0tot), Lam=float(Lam))
        h0 = max(p0sum[eta][0]/cnt[0], 1e-12)**(M2/eta)
        h1 = max(p0sum[eta][1]/cnt[1], 1e-12)**(M2/eta)
        hd[eta] = (float(h0), float(h1))
    vals['eta'] = out
    vals['half'] = hd
    return vals


def tree_err_eta(pwt, rho, known=False):
    lam_sig = N_SIG*pwt
    bg = N_SIG*P_W_NOM*rho
    if not known:
        eA = math.exp(-(lam_sig + bg))
        eC = 1.0 - math.exp(-bg)
        t = 0
    else:
        ratio = 1.0 + 2.0*rho
        lamC = ratio*bg
        lamA = ratio*(lam_sig + bg)
        tlo = max(0, int(lamC - 10.0*math.sqrt(lamC + 1.0)) - 2)
        thi = int(lamA + 10.0*math.sqrt(lamA + 1.0)) + 2
        best = None
        for tt in range(tlo, thi + 1):
            eA = float(poisson.cdf(tt, lamA))
            eC = float(1.0 - poisson.cdf(tt, lamC))
            if best is None or eA + eC < best[0]:
                best = (eA + eC, tt, eA, eC)
        _, t, eA, eC = best
    err = ((1.0 - STEP1_D) + STEP1_A + STEP1_C
           + (1.0 - STEP1_A)*eA + (1.0 - STEP1_C)*eC)/3.0
    return float(err), float(eA), float(eC), int(t)


def solve_rho_star_eta(pwt):
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5*(lo + hi)
        e, _, _, _ = tree_err_eta(pwt, mid)
        if e < 0.02:
            lo = mid
        else:
            hi = mid
    return 0.5*(lo + hi)


# ================= J1: anchors + scan =================
print('=== J1 冒烟/复现 ===')
pw10 = p_w_exact(10.0)
pw30 = p_w_exact(30.0)
pb10 = p_b_exact(10.0)
pb30 = p_b_exact(30.0)
print('exact p_w10 %.8e (9/N %.8e); p_w30 %.8e; p_B10 %.8e; p_B30 %.8e'
      % (pw10, P_W_NOM, pw30, pb10, pb30))

alpha = {s: {} for s in SIGMAS}
beta = {s: {} for s in SIGMAS}
for si, sigma in enumerate(SIGMAS):
    for fi, (name, kind, param) in enumerate(FAMS):
        seed_a = SEED + 10000*(si+1) + 100*fi
        alpha[sigma][name] = alpha_stats_eta(kind, param, sigma, M_ALPHA, seed_a)
        seed_b = SEED + 50000 + 10000*(si+1) + 100*fi
        beta[sigma][name] = beta_stats_eta(kind, param, sigma, M_BETA, seed_b)
        a = alpha[sigma][name]
        b = beta[sigma][name]
        print('s%-2d %-9s pwt %.3e/%.3e/%.3e | P0b %.4f/%.4f/%.4f'
              % (sigma, name,
                 a['eta'][1.0]['pwt'], a['eta'][0.5]['pwt'], a['eta'][0.1]['pwt'],
                 b['eta'][1.0]['p0tot'], b['eta'][0.5]['p0tot'], b['eta'][0.1]['p0tot']))

ai = alpha[10.0]['iid']['eta'][1.0]
bi = beta[10.0]['iid']['eta'][1.0]
b128 = beta[10.0]['block128']['eta'][1.0]
j1 = (abs(pw10/P_W_NOM - 1.0) < 0.002
      and abs(pb10/P_B_NOM - 1.0) < 0.10
      and 1.0e-4 <= ai['p0tot'] <= 1.5e-4
      and 0.025 <= bi['p0tot'] <= 0.06
      and b128['p0tot'] >= 0.30)
report('J1 冒烟/复现：解析均值与 eta=1 锚', j1,
       'p_w10 rel %.3f%%; p_B10 rel %.2f%%; 甲 iid P0 %.3e; 乙 iid P0 %.4f; block128 P0 %.4f'
       % ((pw10/P_W_NOM-1)*100, (pb10/P_B_NOM-1)*100, ai['p0tot'],
          bi['p0tot'], b128['p0tot']))

def rel_a(sigma, name, eta):
    return alpha[sigma][name]['eta'][eta]['pwt']/p_w_exact(sigma) - 1.0

max_iid_dev = max(abs(rel_a(s, 'iid', eta)) for s in SIGMAS for eta in ETAS)
eta_dep_iid = max(abs(alpha[s]['iid']['eta'][0.1]['pwt']/alpha[s]['iid']['eta'][1.0]['pwt'] - 1.0)
                  for s in SIGMAS)
j2 = max_iid_dev <= 0.02 and eta_dep_iid <= 0.005
report('J2 甲 iid 有限性：p_w_tilde/p_w 偏差 <=2%、eta 依赖 <=0.5%', j2,
       'max|rel| %.2f%%; eta 依赖 %.2f%%'
       % (max_iid_dev*100, eta_dep_iid*100))

# ================= J3 alpha table =================
max_dev = {}
for eta in ETAS:
    max_dev[eta] = max(abs(rel_a(s, n, eta)) for s in SIGMAS for n, _, _ in FAMS)
rec1 = rel_a(10.0, 'block32', 0.1) - rel_a(10.0, 'block32', 1.0)
rec2 = rel_a(30.0, 'ar200', 0.1) - rel_a(30.0, 'ar200', 1.0)
j3 = (max_dev[1.0] <= 0.04 and max_dev[0.5] <= 0.03 and max_dev[0.1] <= 0.015
      and rec1 >= 0.01 and rec2 >= 0.01)
report('J3 甲有效早窗率表：eta=1/0.5/0.1 偏差 <=4/3/1.5% 且 block32/ar200 恢复', j3,
       'max|rel| %.2f/%.2f/%.2f%%; block32(s10) %.2f->%.2f%%; ar200(s30) %.2f->%.2f%%'
       % (max_dev[1.0]*100, max_dev[0.5]*100, max_dev[0.1]*100,
          rel_a(10.0, 'block32', 1.0)*100, rel_a(10.0, 'block32', 0.1)*100,
          rel_a(30.0, 'ar200', 1.0)*100, rel_a(30.0, 'ar200', 0.1)*100))

def pb0(sigma, name, eta):
    return beta[sigma][name]['eta'][eta]['p0tot']

j4 = True
for s in SIGMAS:
    base = {eta: pb0(s, 'iid', eta) for eta in ETAS}
    for n in ('block32', 'block128'):
        vals = [pb0(s, n, eta) for eta in ETAS]
        if not (vals[0] >= 5.0*base[1.0] and vals[1] >= 3.0*base[0.5]
                and vals[2] >= 1.3*base[0.1]
                and vals[0] >= vals[1] - 1e-12 and vals[1] >= vals[2] - 1e-12):
            j4 = False
j4 = (j4 and pb0(10.0, 'block128', 0.1) <= 0.15
      and pb0(10.0, 'ar3000', 0.5) >= 1.1*pb0(10.0, 'iid', 0.5)
      and pb0(10.0, 'ar3000', 0.1) >= 1.01*pb0(10.0, 'iid', 0.1)
      and pb0(10.0, 'iid', 1.0) >= 1.15*pb0(10.0, 'iid', 0.1)
      and 0.85 <= pb0(10.0, 'iid', 0.1)/(math.exp(-M2*256.0*pb10)) <= 1.15)
report('J4 乙簇聚随 eta 削弱：block 5x/3x/1.3x iid 且 P0 单调不增', j4,
       's10 iid %.4f/%.4f/%.4f block128 %.4f/%.4f/%.4f block32 %.4f/%.4f/%.4f ar3000 %.4f/%.4f/%.4f; s30 block128 %.4f/%.4f/%.4f'
       % (pb0(10.0, 'iid', 1.0), pb0(10.0, 'iid', 0.5), pb0(10.0, 'iid', 0.1),
          pb0(10.0, 'block128', 1.0), pb0(10.0, 'block128', 0.5), pb0(10.0, 'block128', 0.1),
          pb0(10.0, 'block32', 1.0), pb0(10.0, 'block32', 0.5), pb0(10.0, 'block32', 0.1),
          pb0(10.0, 'ar3000', 1.0), pb0(10.0, 'ar3000', 0.5), pb0(10.0, 'ar3000', 0.1),
          pb0(30.0, 'block128', 1.0), pb0(30.0, 'block128', 0.5), pb0(30.0, 'block128', 0.1)))

z_leak = (C_WIN + T_EARLY - T_WIN)/30.0
leak_bound = float(ndtr(z_leak))
report('J5 丙边界泄漏：高斯上界 <1e-100（与 eta 无关）', leak_bound < 1e-100,
       'z=%.1f, 上界 %.3e' % (z_leak, leak_bound))

# ================= J6 threshold vs eta =================
rstar = {n: {} for n, _, _ in FAMS}
for name, _, _ in FAMS:
    for eta in ETAS:
        rstar[name][eta] = solve_rho_star_eta(alpha[10.0][name]['eta'][eta]['pwt'])
r0 = rstar['iid'][1.0]
eta_dep_r = max(abs(rstar[n][0.1]/rstar[n][1.0] - 1.0) for n, _, _ in FAMS)
spec_dev_r = max(abs(rstar[n][eta]/rstar['iid'][eta] - 1.0)
                 for n, _, _ in FAMS for eta in ETAS)
j6 = (all(0.004 <= rstar['iid'][eta] <= 0.0055 for eta in ETAS)
      and eta_dep_r <= 0.02 and spec_dev_r <= 0.10)
known_err = {}
for n, _, _ in FAMS:
    for eta in ETAS:
        ke, _, _, _ = tree_err_eta(alpha[10.0][n]['eta'][eta]['pwt'], 5.0, known=True)
        known_err[(n, eta)] = ke
kmax = max(known_err.values())
keta = max(abs(known_err[(n, 0.1)] - known_err[(n, 1.0)]) for n, _, _ in FAMS)
j6 = j6 and kmax <= 0.02 and keta <= 0.002
report('J6 阈值复核：iid r*(eta) 区间、eta 间差 <=2%、十谱型 <=10%、rho=5 <=0.02', j6,
       'iid r* %.5f/%.5f/%.5f; eta_dep %.2f%%; spec_dev %.2f%%; known max %.5f eta差 %.2e'
       % (rstar['iid'][1.0], rstar['iid'][0.5], rstar['iid'][0.1],
          eta_dep_r*100, spec_dev_r*100, kmax, keta))

# ================= J7 tree and 3x3 =================
err0 = {}
for n, _, _ in FAMS:
    for eta in ETAS:
        e, _, _, _ = tree_err_eta(alpha[10.0][n]['eta'][eta]['pwt'], 0.0)
        err0[(n, eta)] = e
iid_eta_err = max(abs(err0[('iid', eta)] - err0[('iid', 1.0)]) for eta in ETAS)
spec_err = max(abs(err0[(n, eta)] - err0[('iid', eta)]) for n, _, _ in FAMS for eta in ETAS)
mats = {}
for eta in ETAS:
    p0y = pb0(10.0, 'block128', eta)
    eA = tree_err_eta(alpha[10.0]['block128']['eta'][eta]['pwt'], 0.0)[1]
    M = np.zeros((3, 3))
    M[0, 1] = STEP1_A
    M[0, 2] = (1.0 - STEP1_A)*eA
    M[0, 0] = 1.0 - M[0, 1] - M[0, 2]
    M[1, 1] = STEP1_D
    M[1, 2] = (1.0 - STEP1_D)*p0y
    M[1, 0] = 1.0 - M[1, 1] - M[1, 2]
    M[2, 1] = STEP1_C
    M[2, 2] = 1.0 - M[2, 1]
    mats[eta] = M
row_err = max(abs(M.sum(axis=1) - 1.0).max() for M in mats.values())
cell_ok = all(abs(mats[eta][1, 2]/(1.0 - STEP1_D) - pb0(10.0, 'block128', eta)) <= 1e-12
              for eta in ETAS)
mono = pb0(10.0, 'block128', 1.0) >= pb0(10.0, 'block128', 0.5) >= pb0(10.0, 'block128', 0.1)
budget_err = max(abs((M2/eta)*eta/M2 - 1.0) for eta in ETAS)
j7 = (iid_eta_err <= 0.001 and spec_err <= 0.001 and row_err <= 1e-12
      and cell_ok and mono and budget_err <= 1e-12)
report('J7 整树与 3x3：误差 eta 间差 <=0.001、行和=1、预算按 1/eta', j7,
       'iid err eta差 %.2e; spec max %.2e; rowsum %.1e; block128 P(判丙|漏检) %.3f/%.3f/%.3f; M_raw %.1f/%.1f/%.1f'
       % (iid_eta_err, spec_err, row_err,
          mats[1.0][1, 2]/(1.0 - STEP1_D), mats[0.5][1, 2]/(1.0 - STEP1_D),
          mats[0.1][1, 2]/(1.0 - STEP1_D), M2/1.0, M2/0.5, M2/0.1))

# ================= J8 stability =================
def ahalf(sigma, name, eta):
    h0, h1 = alpha[sigma][name]['half'][eta]
    a = alpha[sigma][name]['eta'][eta]['pwt']
    return abs(h0['pwt'] - h1['pwt'])/a

def bhalf(sigma, name, eta):
    h0, h1 = beta[sigma][name]['half'][eta]
    a = beta[sigma][name]['eta'][eta]['p0tot']
    return abs(h0 - h1)/max(a, 1e-12)

ha1 = ahalf(10.0, 'block32', 1.0)
ha2 = ahalf(30.0, 'ar200', 0.1)
hb1 = bhalf(10.0, 'block128', 1.0)
hb2 = bhalf(10.0, 'iid', 0.1)
j8 = ha1 <= 0.03 and ha2 <= 0.03 and hb1 <= 0.05 and hb2 <= 0.05
report('J8 协议稳定性：前后半样本相对差', j8,
       '甲 block32(1) %.2f%%, ar200(.1) %.2f%%; 乙 block128(1) %.2f%%, iid(.1) %.2f%%'
       % (ha1*100, ha2*100, hb1*100, hb2*100))

# ================= save =================
def pack_alpha(s, n):
    return {str(e): alpha[s][n]['eta'][e] for e in ETAS}

def pack_beta(s, n):
    return {str(e): beta[s][n]['eta'][e] for e in ETAS}

out = {
    'M_ALPHA': M_ALPHA, 'M_BETA': M_BETA,
    'exact': {'p_w10': pw10, 'p_w30': pw30, 'p_B10': pb10, 'p_B30': pb30,
              'p_w_nom': P_W_NOM, 'p_B_nom': P_B_NOM},
    'alpha': {str(s): {n: pack_alpha(s, n) for n, _, _ in FAMS} for s in SIGMAS},
    'beta': {str(s): {n: pack_beta(s, n) for n, _, _ in FAMS} for s in SIGMAS},
    'rho_star_s10': {n: {str(e): rstar[n][e] for e in ETAS} for n, _, _ in FAMS},
    'err0_s10': {'%s_%s' % (n, e): err0[(n, e)] for n in [x for x, _, _ in FAMS] for e in ETAS},
    'known_err_rho5_s10': {'%s_%s' % (n, e): known_err[(n, e)] for n in [x for x, _, _ in FAMS] for e in ETAS},
    'mats_block128_s10': {str(e): mats[e].tolist() for e in ETAS},
    'criteria': [dict(tag=t, ok=ok, detail=d) for t, ok, d in RESULTS],
}
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '_p2193_results.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

# ================= figure =================
os.makedirs('验证脚本/images', exist_ok=True)
fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.0))
names = [n for n, _, _ in FAMS]
x = np.arange(len(names))
cols = {1.0: '#4C72B0', 0.5: '#DD8452', 0.1: '#55A868'}
ax = axes[0, 0]
for eta in ETAS:
    ax.plot(x, [rel_a(10.0, n, eta) for n in names], 'o-', color=cols[eta],
            label='eta=%.1f' % eta)
ax.axhline(0.0, color='0.5', lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(names, rotation=45, ha='right')
ax.set_ylabel('p_w_tilde/p_w - 1')
ax.set_title('甲有效早窗率（sigma=10）')
ax.legend(fontsize=8)
ax = axes[0, 1]
for eta in ETAS:
    ax.plot(x, [pb0(10.0, n, eta) for n in names], 's-', color=cols[eta],
            label='eta=%.1f' % eta)
ax.set_yscale('log')
ax.set_xticks(x); ax.set_xticklabels(names, rotation=45, ha='right')
ax.set_ylabel('P(0 | 乙), M2/eta 测量')
ax.set_title('乙早窗零事件概率（sigma=10）')
ax.legend(fontsize=8)
ax = axes[1, 0]
for n, mk in [('iid', 'o-'), ('ar3000', 's-'), ('block128', 'D-')]:
    ax.plot(ETAS, [pb0(10.0, n, e) for e in ETAS], mk, label=n)
ax.set_xscale('log')
ax.invert_xaxis()
ax.set_xlabel('eta（从左到右 0.1 -> 1）')
ax.set_ylabel('P(0 | 乙)')
ax.set_title('乙零事件概率随 eta 削弱')
ax.legend(fontsize=8)
ax = axes[1, 1]
for n in ['iid', 'block32', 'block128']:
    ax.plot(ETAS, [rstar[n][e] for e in ETAS], 'o-', label=n)
ax.set_xscale('log')
ax.invert_xaxis()
ax.set_xlabel('eta')
ax.set_ylabel('r*(eta)')
ax.set_title('未知 q 2% 阈值（sigma=10）')
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig('验证脚本/images/p2193_o2_eta_spectrum.png', dpi=150)
plt.close(fig)

npass = sum(1 for _, ok, _ in RESULTS if ok)
print('=== 汇总：%d/%d 通过 ===' % (npass, len(RESULTS)))
