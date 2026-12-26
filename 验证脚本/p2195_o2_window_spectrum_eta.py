# -*- coding: utf-8 -*-
r"""p2195_o2_window_spectrum_eta.py

判据第 2195 号：P4-6 判决侧 O2 早窗窗位与谱型、效率联合——扫 c=0/18/50
× eta=1/0.5/0.1 × 十谱型 × sigma_t=10/30，按 c 与 sigma 重标预算
N_sig=9/p_w(c,sigma)、M_raw=9/(256 eta p_w)；另在代表谱型上扫细
c 网格 0..50 查最优窗漂移。甲用阶乘矩 p_w_tilde(eta,c)，乙用覆盖
多重度直方图对 t0 精确积分 P0(eta,c)。

判据 J1 至 J8（详见注记）：
 J1 冒烟/复现：c=18 锚与边界 c=0/50 零事件量级；
 J2 解析窗位：c*(10)=18、c*(30)=38、p_B 随 c 升、预算按 p_w 反比；
 J3 甲有效早窗率：c=0 边界放大、c=50 衰减、eta=0.1 恢复；
 J4 乙零事件：随 c 降、随 eta 降，c=50 压制块状簇聚；
 J5 丙边界泄漏上界；
 J6 阈值与已知背景：iid r* 稳、谱型偏移、rho=5 分窗位；
 J7 预算、整树与 3x3：按 c/eta 重标、误差稳、行和=1；
 J8 细 c 网格漂移与半样本稳定。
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




# ================= multi-c helpers (2195) =================
C_FULL = [0.0, 18.0, 50.0]
C_OPT = [0.0, 6.0, 12.0, 18.0, 24.0, 30.0, 40.0, 50.0]
OPT_FAMS = [('iid', 'iid', None), ('ar3000', 'ar', 3000.0),
            ('block32', 'block', 32), ('block128', 'block', 128)]
_PW_CACHE = {}
_PB_CACHE = {}


def pw_at(c, sigma):
    key = (float(c), float(sigma))
    if key not in _PW_CACHE:
        _PW_CACHE[key] = float(p_window(np.array([float(c)]), float(sigma))[0])
    return _PW_CACHE[key]


def pb_at(c, sigma):
    key = (float(c), float(sigma))
    if key not in _PB_CACHE:
        vals = DMAT.ravel()
        uniq, counts = np.unique(np.round(vals, 9), return_counts=True)
        pv = p_window(float(c) - A_SLOPE*uniq, float(sigma))
        _PB_CACHE[key] = float(np.sum(pv*counts)/np.sum(counts))
    return _PB_CACHE[key]


def m_raw_c(c, sigma, eta):
    return 9.0/(256.0*eta*pw_at(c, sigma))


def hist_measure_c(eps, seeds, c):
    M = eps.shape[0]
    D = DMAT[seeds]
    starts = c - A_SLOPE*D - eps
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


def alpha_multi(kind, param, sigma, M, seed, clist):
    rng = np.random.default_rng(seed)
    nc = len(clist)
    lam = np.array([256.0*pw_at(c, sigma) for c in clist])
    sums = np.zeros((2, nc, 5))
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
        X = tv + eps
        for ci, c in enumerate(clist):
            K = np.sum((X >= c) & (X < c + T_EARLY), axis=1)
            k2 = K*(K-1)
            sums[half, ci, 0] += np.sum(k2)
            sums[half, ci, 1] += np.sum(k2*(K-2))
            sums[half, ci, 2] += np.sum(k2*(K-2)*(K-3))
            sums[half, ci, 3] += np.sum(K)
        start += m
    half_sizes = np.array([M//2, M - M//2], dtype=float)
    out = {}
    for ci, c in enumerate(clist):
        lp = float(lam[ci])

        def one(s2, s3, s4, sk, n):
            m2 = s2/n
            m3 = s3/n
            m4 = s4/n
            vals = {}
            for eta in ETAS:
                p0 = 1.0 - eta*lp + eta**2*m2/2.0 - eta**3*m3/6.0 + eta**4*m4/24.0
                p0 = max(p0, 1e-12)
                mr = m_raw_c(c, sigma, eta)
                vals[eta] = dict(p0=float(p0), p0tot=float(p0**mr),
                                 pwt=float(-math.log(p0)/(256.0*eta)),
                                 rel=float(-math.log(p0)/(256.0*eta*pw_at(c, sigma)) - 1.0),
                                 mraw=float(mr))
            return vals, float(sk/n), float(m2)

        h0, _, _ = one(sums[0, ci, 0], sums[0, ci, 1], sums[0, ci, 2],
                       sums[0, ci, 3], half_sizes[0])
        h1, _, _ = one(sums[1, ci, 0], sums[1, ci, 1], sums[1, ci, 2],
                       sums[1, ci, 3], half_sizes[1])
        vals, meanK, m2 = one(sums[0, ci, 0] + sums[1, ci, 0],
                              sums[0, ci, 1] + sums[1, ci, 1],
                              sums[0, ci, 2] + sums[1, ci, 2],
                              sums[0, ci, 3] + sums[1, ci, 3], M)
        out[c] = dict(eta=vals, meanK=meanK, m2=m2,
                      half={eta: (h0[eta], h1[eta]) for eta in ETAS})
    return out


def beta_multi(kind, param, sigma, M, seed, clist):
    rng = np.random.default_rng(seed)
    nc = len(clist)
    facs = {eta: (1.0-eta)**np.arange(N+1) for eta in ETAS}
    p0sum = {c: {eta: np.zeros(2) for eta in ETAS} for c in clist}
    sumK = {c: 0.0 for c in clist}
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
        for c in clist:
            H = hist_measure_c(eps, seeds, c)
            starts = c - A_SLOPE*D - eps
            ends = starts + T_EARLY
            Ls = np.maximum(starts, 0.0)
            valid = ends > Ls
            pj = np.where(valid, np.exp(-GAMMA*Ls) - np.exp(-GAMMA*ends), 0.0)
            sumK[c] += float(np.sum(np.sum(pj, axis=1)))
            for eta in ETAS:
                p0 = 1.0 - H.dot(1.0-facs[eta])
                p0sum[c][eta][half] += float(np.sum(p0))
        cnt[half] += m
        start += m
    out = {}
    for c in clist:
        vals = {'meanK': sumK[c]/M, 'pB': sumK[c]/M/256.0}
        etad = {}
        hd = {}
        for eta in ETAS:
            mr = m_raw_c(c, sigma, eta)
            p0m = float(np.sum(p0sum[c][eta])/M)
            p0tot = max(p0m, 1e-12)**mr
            Lam = -mr*math.log(max(p0m, 1e-300))
            etad[eta] = dict(p0meas=p0m, p0tot=float(p0tot), Lam=float(Lam),
                             mraw=float(mr))
            h0 = max(p0sum[c][eta][0]/cnt[0], 1e-12)**mr
            h1 = max(p0sum[c][eta][1]/cnt[1], 1e-12)**mr
            hd[eta] = (float(h0), float(h1))
        vals['eta'] = etad
        vals['half'] = hd
        out[c] = vals
    return out


def tree_err_c(pwt, pw_nom, rho, known=False):
    lam_sig = 9.0*pwt/pw_nom
    bg = 9.0*rho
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


def solve_rho_star_c(pwt, pw_nom):
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5*(lo + hi)
        e, _, _, _ = tree_err_c(pwt, pw_nom, mid)
        if e < 0.02:
            lo = mid
        else:
            hi = mid
    return 0.5*(lo + hi)




# ================= 2195 main scan =================
M_ALPHA = 300000
M_BETA = 40000
M_ALPHA_OPT = 80000
M_BETA_OPT = 12000

print('=== scan full c=0/18/50 x eta x spectra ===')
alpha = {s: {} for s in SIGMAS}
beta = {s: {} for s in SIGMAS}
for si, sigma in enumerate(SIGMAS):
    for fi, (name, kind, param) in enumerate(FAMS):
        seed_a = SEED + 20000*(si+1) + 100*fi
        seed_b = SEED + 60000 + 20000*(si+1) + 100*fi
        alpha[sigma][name] = alpha_multi(kind, param, sigma, M_ALPHA,
                                         seed_a, C_FULL)
        beta[sigma][name] = beta_multi(kind, param, sigma, M_BETA,
                                       seed_b, C_FULL)
        print('full s%-2d %-9s done alpha c0 rel %.2f%% P0b(c18) %.4f'
              % (sigma, name, 100*alpha[sigma][name][18.0]['eta'][1.0]['rel'],
                 beta[sigma][name][18.0]['eta'][1.0]['p0tot']))

print('=== scan drift c grid x selected spectra ===')
opt_alpha = {s: {} for s in SIGMAS}
opt_beta = {s: {} for s in SIGMAS}
for si, sigma in enumerate(SIGMAS):
    for fi, (name, kind, param) in enumerate(OPT_FAMS):
        seed_a = SEED + 90000 + 20000*(si+1) + 100*fi
        seed_b = SEED + 140000 + 20000*(si+1) + 100*fi
        opt_alpha[sigma][name] = alpha_multi(kind, param, sigma,
                                             M_ALPHA_OPT, seed_a, C_OPT)
        opt_beta[sigma][name] = beta_multi(kind, param, sigma,
                                           M_BETA_OPT, seed_b, C_OPT)
        print('opt  s%-2d %-9s done' % (sigma, name))

# ================= analysis and criteria =================
C0, C18, C50 = 0.0, 18.0, 50.0


def al(sigma, name, c, eta):
    return alpha[sigma][name][c]['eta'][eta]['rel']


def pwt_at(sigma, name, c, eta):
    return alpha[sigma][name][c]['eta'][eta]['pwt']


def p0b(sigma, name, c, eta):
    return beta[sigma][name][c]['eta'][eta]['p0tot']


print('=== J1 anchors ===')
pw10 = pw_at(C18, 10.0)
pw30 = pw_at(C18, 30.0)
pb10 = pb_at(C18, 10.0)
pb30 = pb_at(C18, 30.0)
ai = alpha[10.0]['iid'][C18]['eta'][1.0]
bi = beta[10.0]['iid'][C18]['eta'][1.0]
b128 = beta[10.0]['block128'][C18]['eta'][1.0]
b0i = beta[10.0]['iid'][C0]['eta'][1.0]
b50i = beta[10.0]['iid'][C50]['eta'][1.0]
print('pw10 %.8e pw30 %.8e pb10 %.8e pb30 %.8e' % (pw10, pw30, pb10, pb30))
j1 = (abs(pw10/P_W_NOM - 1.0) < 0.002
      and abs(pw30/2.700394e-4 - 1.0) < 0.01
      and abs(pb10/1.536355e-4 - 1.0) < 0.01
      and abs(pb30/1.670695e-4 - 1.0) < 0.01
      and 1.0e-4 <= ai['p0tot'] <= 1.8e-4
      and 0.025 <= bi['p0tot'] <= 0.060
      and b128['p0tot'] >= 0.30
      and 0.30 <= b0i['p0tot'] <= 0.50
      and b50i['p0tot'] <= 0.001)
report('J1 冒烟/复现：c=18 锚、边界 c=0/50 零事件量级', j1,
       'pw10 rel %.3f%%; pb10 rel %.2f%%; 甲 iid P0 %.3e; 乙 iid c18 %.4f c0 %.4f c50 %.5f; block128 c18 %.3f'
       % (100*(pw10/P_W_NOM-1), 100*(pb10/1.536355e-4-1), ai['p0tot'],
          bi['p0tot'], b0i['p0tot'], b50i['p0tot'], b128['p0tot']))

print('=== J2 analytic window geometry ===')
cgrid = np.arange(0.0, 60.0001, 0.5)
vg10 = p_window(cgrid, 10.0)
vg30 = p_window(cgrid, 30.0)
cs10 = float(cgrid[int(np.argmax(vg10))])
cs30 = float(cgrid[int(np.argmax(vg30))])
pv10 = float(np.max(vg10))
pv30 = float(np.max(vg30))
pb10s = [pb_at(c, 10.0) for c in C_FULL]
pb30s = [pb_at(c, 30.0) for c in C_FULL]
mr10 = [m_raw_c(c, 10.0, 1.0) for c in C_FULL]
mr30 = [m_raw_c(c, 30.0, 1.0) for c in C_FULL]
j2 = (16.0 <= cs10 <= 20.0 and 35.0 <= cs30 <= 42.0
      and cs30 - cs10 >= 15.0 and cs30 <= 45.0
      and pb10s[0] < pb10s[1] < pb10s[2]
      and pb30s[0] < pb30s[1] < pb30s[2]
      and 2.0 <= pb10s[2]/pb10s[1] <= 2.8
      and 0.12 <= pb10s[0]/pb10s[1] <= 0.18
      and 1.65 <= mr10[0]/mr10[1] <= 1.80
      and 1.25 <= mr10[2]/mr10[1] <= 1.38)
report('J2 解析窗位：c*(10)=18、c*(30)≈38（非 2*sigma=60）；pB 随 c 升，预算随 p_w 反比', j2,
       'c* %.1f/%.1f; p_w max %.4e/%.4e; pB10 c0/18/50 %.2e/%.2e/%.2e; Mraw10 %.1f/%.1f/%.1f'
       % (cs10, cs30, pv10, pv30, pb10s[0], pb10s[1], pb10s[2],
          mr10[0], mr10[1], mr10[2]))

print('=== J3 alpha table ===')
max_al_eta = {}
for eta in ETAS:
    max_al_eta[eta] = max(abs(al(s, n, c, eta)) for s in SIGMAS
                          for n, _, _ in FAMS for c in C_FULL)
max_al_iid = max(abs(al(s, 'iid', c, eta)) for s in SIGMAS
                 for c in C_FULL for eta in ETAS)
r_b0 = al(10.0, 'block128', C0, 1.0)
r_b18 = al(10.0, 'block128', C18, 1.0)
r_b50 = al(10.0, 'block128', C50, 1.0)
r_b28 = al(10.0, 'block128', C0, 0.1)
max_c0 = max(abs(al(s, n, C0, 1.0)) for s in SIGMAS for n, _, _ in FAMS)
max_c50 = max(abs(al(s, n, C50, 1.0)) for s in SIGMAS for n, _, _ in FAMS)
j3 = (max_al_eta[1.0] <= 0.055 and max_al_eta[0.5] <= 0.03
      and max_al_eta[0.1] <= 0.012 and max_al_iid <= 0.02
      and max_c0 >= 0.03 and max_c0 >= max_c50 and max_c50 <= 0.045
      and abs(r_b0) >= 0.02 and abs(r_b0) >= 3.0*abs(r_b18)
      and abs(r_b50) <= 0.015 and abs(r_b28) <= 0.012
      and abs(r_b0) - abs(r_b28) >= 0.02)
report('J3 甲有效早窗率：c=0 边界偏、c=50 略低、eta=0.1 恢复', j3,
       'max|rel| eta1/0.5/0.1 %.2f/%.2f/%.2f%%; iid max %.2f%%; c0/c50 max %.2f/%.2f%%; block128(s10) c0/18/50 %.2f/%.2f/%.2f%%, c0 eta.1 %.2f%%'
       % (100*max_al_eta[1.0], 100*max_al_eta[0.5], 100*max_al_eta[0.1],
          100*max_al_iid, 100*max_c0, 100*max_c50,
          100*r_b0, 100*r_b18, 100*r_b50, 100*r_b28))

print('=== J4 beta table ===')
mono_c = True
mono_eta = True
for s in SIGMAS:
    for n, _, _ in FAMS:
        for eta in ETAS:
            a0 = p0b(s, n, C0, eta)
            a1 = p0b(s, n, C18, eta)
            a2 = p0b(s, n, C50, eta)
            if not (a0 >= a1 - 1e-12 and a1 >= a2 - 1e-12):
                mono_c = False
        for c in C_FULL:
            e1 = p0b(s, n, c, 1.0)
            e2 = p0b(s, n, c, 0.5)
            e3 = p0b(s, n, c, 0.1)
            if not (e1 >= e2 - 1e-8 and e2 >= e3 - 1e-8):
                mono_eta = False
j4 = (mono_c and mono_eta
      and 0.30 <= p0b(10.0, 'iid', C0, 1.0) <= 0.50
      and 0.035 <= p0b(10.0, 'iid', C18, 1.0) <= 0.050
      and p0b(10.0, 'iid', C50, 1.0) <= 0.001
      and p0b(10.0, 'block128', C0, 1.0) >= 0.70
      and p0b(10.0, 'block128', C18, 1.0) >= 0.35
      and p0b(10.0, 'block128', C50, 1.0) <= 0.06
      and p0b(10.0, 'block128', C50, 1.0)/p0b(10.0, 'block128', C18, 1.0) <= 0.10
      and 0.010 <= p0b(30.0, 'iid', C0, 1.0) <= 0.030
      and 0.003 <= p0b(30.0, 'iid', C18, 1.0) <= 0.014
      and p0b(30.0, 'iid', C50, 1.0) <= 0.001
      and p0b(30.0, 'block128', C0, 1.0) >= 0.20
      and p0b(30.0, 'block128', C18, 1.0) >= 0.12
      and p0b(30.0, 'block128', C50, 1.0) <= 0.10
      and p0b(30.0, 'block128', C50, 1.0)/p0b(30.0, 'block128', C18, 1.0) <= 0.50
      and p0b(10.0, 'block128', C18, 1.0) >= 5.0*p0b(10.0, 'iid', C18, 1.0)
      and p0b(30.0, 'block128', C18, 1.0) >= 5.0*p0b(30.0, 'iid', C18, 1.0)
      and p0b(10.0, 'block128', C18, 1.0)/p0b(10.0, 'block128', C18, 0.1) >= 4.0
      and p0b(30.0, 'block128', C18, 1.0)/p0b(30.0, 'block128', C18, 0.1) >= 4.0)
report('J4 乙零事件：随 c 降、随 eta 降；c=50 压制块状簇聚', j4,
       's10 iid c0/18/50 %.3f/%.4f/%.5f; block128 %.3f/%.3f/%.4f; s30 iid %.3f/%.4f/%.5f; block128 %.3f/%.3f/%.4f'
       % (p0b(10.0, 'iid', C0, 1.0), p0b(10.0, 'iid', C18, 1.0),
          p0b(10.0, 'iid', C50, 1.0), p0b(10.0, 'block128', C0, 1.0),
          p0b(10.0, 'block128', C18, 1.0), p0b(10.0, 'block128', C50, 1.0),
          p0b(30.0, 'iid', C0, 1.0), p0b(30.0, 'iid', C18, 1.0),
          p0b(30.0, 'iid', C50, 1.0), p0b(30.0, 'block128', C0, 1.0),
          p0b(30.0, 'block128', C18, 1.0), p0b(30.0, 'block128', C50, 1.0)))

print('=== J5 leakage ===')
z_leak = (C50 + T_EARLY - T_WIN)/30.0
leak_bound = float(ndtr(z_leak))
report('J5 丙边界泄漏：最坏 c=50, sigma=30 高斯上界 <1e-100', leak_bound < 1e-100,
       'z=%.1f, 上界 %.3e' % (z_leak, leak_bound))

print('=== J6 thresholds and tree ===')
rstar = {}
known = {}
err0 = {}
for s in SIGMAS:
    for n, _, _ in FAMS:
        for c in C_FULL:
            pwn = pw_at(c, s)
            for eta in ETAS:
                pwt = pwt_at(s, n, c, eta)
                rstar[(s, n, c, eta)] = solve_rho_star_c(pwt, pwn)
                known[(s, n, c, eta)] = tree_err_c(pwt, pwn, 5.0, known=True)[0]
                err0[(s, n, c, eta)] = tree_err_c(pwt, pwn, 0.0)[0]
r_iid_min = min(rstar[(s, 'iid', c, e)] for s in SIGMAS for c in C_FULL for e in ETAS)
r_iid_max = max(rstar[(s, 'iid', c, e)] for s in SIGMAS for c in C_FULL for e in ETAS)
r_iid_dep = max(abs(rstar[(s, 'iid', c, e)]/rstar[(10.0, 'iid', C18, 1.0)] - 1.0)
                for s in SIGMAS for c in C_FULL for e in ETAS)
r_spec = max(abs(rstar[(s, n, c, e)]/rstar[(s, 'iid', c, e)] - 1.0)
             for s in SIGMAS for n, _, _ in FAMS for c in C_FULL for e in ETAS)
k_max = max(known.values())
k_min = min(known.values())
k_c0 = max(v for (s, n, c, e), v in known.items() if c == C0)
k_c18_50 = max(v for (s, n, c, e), v in known.items() if c != C0)
k_eta = max(abs(known[(10.0, 'block32', C18, 0.1)] - known[(10.0, 'block32', C18, 1.0)]),
            abs(known[(30.0, 'block32', C18, 0.1)] - known[(30.0, 'block32', C18, 1.0)]))
j6 = (0.004 <= r_iid_min and r_iid_max <= 0.0055 and r_iid_dep <= 0.005
      and r_spec <= 0.05 and k_c18_50 <= 0.020 and k_c0 <= 0.021
      and (k_max - k_min) <= 0.0035 and k_eta <= 0.0025)
report('J6 阈值与已知背景：iid r* 稳、谱型偏移 <=5%、rho=5 c18/50 <=0.02 c0 <=0.021', j6,
       'iid r* [%.5f, %.5f] dep %.2f%%; spec dev %.2f%%; known c18/50 max %.5f, c0 max %.5f, range %.5f, eta diff %.2e'
       % (r_iid_min, r_iid_max, 100*r_iid_dep, 100*r_spec,
          k_c18_50, k_c0, k_max - k_min, k_eta))

print('=== J7 budgets, tree and 3x3 ===')
bud_rel = max(abs(m_raw_c(c, s, e)*256.0*e*pw_at(c, s)/9.0 - 1.0)
              for s in SIGMAS for c in C_FULL for e in ETAS)
eta_scale = max(abs(m_raw_c(C18, 10.0, e)*e/m_raw_c(C18, 10.0, 1.0) - 1.0)
                for e in ETAS)
e_base = err0[(10.0, 'iid', C18, 1.0)]
e_iid_dep = max(abs(err0[(s, 'iid', c, e)] - e_base)
                for s in SIGMAS for c in C_FULL for e in ETAS)
e_spec = max(abs(err0[(s, n, c, e)] - err0[(s, 'iid', c, e)])
             for s in SIGMAS for n, _, _ in FAMS for c in C_FULL for e in ETAS)
mats = {}
for eta in ETAS:
    p0y = p0b(10.0, 'block128', C18, eta)
    eAm = tree_err_c(pwt_at(10.0, 'block128', C18, eta), pw_at(C18, 10.0), 0.0)[1]
    M = np.zeros((3, 3))
    M[0, 1] = STEP1_A
    M[0, 2] = (1.0 - STEP1_A)*eAm
    M[0, 0] = 1.0 - M[0, 1] - M[0, 2]
    M[1, 1] = STEP1_D
    M[1, 2] = (1.0 - STEP1_D)*p0y
    M[1, 0] = 1.0 - M[1, 1] - M[1, 2]
    M[2, 1] = STEP1_C
    M[2, 2] = 1.0 - M[2, 1]
    mats[eta] = M
row_err = max(abs(M.sum(axis=1) - 1.0).max() for M in mats.values())
cell_ok = all(abs(mats[e][1, 2]/(1.0 - STEP1_D) - p0b(10.0, 'block128', C18, e)) <= 1e-12
              for e in ETAS)
cell_ratio_c = p0b(10.0, 'block128', C0, 1.0)/max(p0b(10.0, 'block128', C50, 1.0), 1e-300)
j7 = (bud_rel <= 1e-10 and eta_scale <= 1e-12 and e_iid_dep <= 0.0005
      and e_spec <= 0.0003 and row_err <= 1e-12 and cell_ok
      and 0.006 <= e_base <= 0.007 and cell_ratio_c >= 5.0)
report('J7 预算、整树与 3x3：按 c/eta 重标、误差稳、行和=1、c0 格子远大于 c50', j7,
       'budget rel %.1e; eta scale %.1e; iid err %.6f dep %.1e spec %.1e; rowsum %.1e; block128 c0/c50 cell 比 %.1f'
       % (bud_rel, eta_scale, e_base, e_iid_dep, e_spec, row_err, cell_ratio_c))

print('=== J8 drift and stability ===')
cstar = {}
for s in SIGMAS:
    for name, _, _ in OPT_FAMS:
        for eta in (1.0, 0.1):
            vals = [opt_alpha[s][name][c]['eta'][eta]['pwt'] for c in C_OPT]
            cstar[(s, name, eta)] = float(C_OPT[int(np.argmax(vals))])
cstar_an = {}
for s in SIGMAS:
    vals = [pw_at(c, s) for c in C_OPT]
    cstar_an[s] = float(C_OPT[int(np.argmax(vals))])
drift_ok = True
ratio_ok = True
eta_shift_ok = True
for s in SIGMAS:
    allowed = {12.0, 18.0, 24.0} if s == 10.0 else {30.0, 40.0, 50.0}
    for name, _, _ in OPT_FAMS:
        for eta in (1.0, 0.1):
            cs = cstar[(s, name, eta)]
            if cs not in allowed:
                drift_ok = False
            pv = max(opt_alpha[s][name][c]['eta'][eta]['pwt'] for c in C_OPT)
            ratio = pv/pw_at(cstar_an[s], s)
            if eta == 1.0:
                if ratio < 0.94:
                    ratio_ok = False
            else:
                if ratio < 0.97:
                    ratio_ok = False
        idx1 = C_OPT.index(cstar[(s, name, 1.0)])
        idx2 = C_OPT.index(cstar[(s, name, 0.1)])
        if abs(idx1 - idx2) > 1:
            eta_shift_ok = False
iid_exact = all(cstar[(s, 'iid', e)] == cstar_an[s] for s in SIGMAS for e in (1.0, 0.1))
p0ratio_opt = max(opt_beta[s][name][C50]['eta'][e]['p0tot'] /
                  max(opt_beta[s][name][C18]['eta'][e]['p0tot'], 1e-300)
                  for s in SIGMAS for name, _, _ in OPT_FAMS for e in ETAS)
p0_dec_opt = all(opt_beta[s][name][C0]['eta'][e]['p0tot'] >=
                 opt_beta[s][name][C18]['eta'][e]['p0tot'] >=
                 opt_beta[s][name][C50]['eta'][e]['p0tot'] - 1e-12
                 for s in SIGMAS for name, _, _ in OPT_FAMS for e in ETAS)
ha1 = abs(alpha[10.0]['block128'][C0]['half'][1.0][0]['pwt'] /
          alpha[10.0]['block128'][C0]['half'][1.0][1]['pwt'] - 1.0)
hb1 = abs(beta[10.0]['block128'][C18]['half'][1.0][0] /
          beta[10.0]['block128'][C18]['half'][1.0][1] - 1.0)
hb2 = abs(beta[30.0]['block128'][C18]['half'][0.1][0] /
          beta[30.0]['block128'][C18]['half'][0.1][1] - 1.0)
j8 = (drift_ok and ratio_ok and eta_shift_ok and iid_exact
      and p0ratio_opt <= 0.40 and p0_dec_opt
      and ha1 <= 0.10 and hb1 <= 0.10 and hb2 <= 0.10)
report('J8 细 c 网格漂移：最优窗至多挪一格、iid 不漂、乙零事件随 c 压制、半样本稳', j8,
       'c* an %.0f/%.0f; iid exact %s; s30 block32 %.0f/%.0f (eta1/.1); P0(c50)/P0(c18) max %.3f; half %.2f/%.2f/%.2f%%'
       % (cstar_an[10.0], cstar_an[30.0], str(iid_exact),
          cstar[(30.0, 'block32', 1.0)], cstar[(30.0, 'block32', 0.1)],
          p0ratio_opt, 100*ha1, 100*hb1, 100*hb2))


# ================= save json =================
def pack_alpha_res(res, clist):
    out = {}
    for c in clist:
        out[str(c)] = {
            'eta': {str(e): res[c]['eta'][e] for e in ETAS},
            'meanK': res[c]['meanK'], 'm2': res[c]['m2'],
            'half': {str(e): [res[c]['half'][e][0], res[c]['half'][e][1]]
                     for e in ETAS},
        }
    return out


def pack_beta_res(res, clist):
    out = {}
    for c in clist:
        out[str(c)] = {
            'meanK': res[c]['meanK'], 'pB': res[c]['pB'],
            'eta': {str(e): res[c]['eta'][e] for e in ETAS},
            'half': {str(e): list(res[c]['half'][e]) for e in ETAS},
        }
    return out


analytic_tab = {}
for s in SIGMAS:
    for c in C_FULL + C_OPT:
        analytic_tab['%s_%s' % (s, c)] = {
            'p_w': pw_at(c, s), 'p_B': pb_at(c, s),
            'Mraw_eta1': m_raw_c(c, s, 1.0),
            'ratio_pB_pw': pb_at(c, s)/pw_at(c, s),
        }
out = {
    'M_ALPHA': M_ALPHA, 'M_BETA': M_BETA,
    'M_ALPHA_OPT': M_ALPHA_OPT, 'M_BETA_OPT': M_BETA_OPT,
    'C_FULL': C_FULL, 'C_OPT': C_OPT,
    'exact': {'p_w10': pw10, 'p_w30': pw30, 'p_B10': pb10, 'p_B30': pb30,
              'cstar10': cs10, 'cstar30': cs30,
              'pwmax10': pv10, 'pwmax30': pv30},
    'analytic': analytic_tab,
    'alpha_full': {str(s): {n: pack_alpha_res(alpha[s][n], C_FULL) for n, _, _ in FAMS} for s in SIGMAS},
    'beta_full': {str(s): {n: pack_beta_res(beta[s][n], C_FULL) for n, _, _ in FAMS} for s in SIGMAS},
    'alpha_opt': {str(s): {n: pack_alpha_res(opt_alpha[s][n], C_OPT) for n, _, _ in OPT_FAMS} for s in SIGMAS},
    'beta_opt': {str(s): {n: pack_beta_res(opt_beta[s][n], C_OPT) for n, _, _ in OPT_FAMS} for s in SIGMAS},
    'cstar': {'%s_%s_%s' % (s, n, e): cstar[(s, n, e)]
              for s in SIGMAS for n, _, _ in OPT_FAMS for e in (1.0, 0.1)},
    'cstar_analytic_grid': {str(s): cstar_an[s] for s in SIGMAS},
    'criteria': [dict(tag=t, ok=ok, detail=d) for t, ok, d in RESULTS],
}
with open('_p2195_results.json', 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

# ================= figure =================
os.makedirs('验证脚本/images', exist_ok=True)
fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2))
cg = np.arange(0.0, 60.01, 1.0)
ax = axes[0, 0]
ax2 = ax.twinx()
for s, col in ((10.0, '#4C72B0'), (30.0, '#DD8452')):
    pv = p_window(cg, s)
    ax.plot(cg, pv*1e4, color=col, lw=2.0, label='p_w sigma=%d' % int(s))
    pbv = np.array([pb_at(c, s) for c in cg])
    ax2.plot(cg, pbv*1e4, color=col, lw=1.3, ls='--',
             label='p_B sigma=%d' % int(s))
    cst = cs10 if s == 10.0 else cs30
    ax.axvline(cst, color=col, ls=':', lw=1.0)
ax.set_xlabel('c (step)')
ax.set_ylabel('p_w (1e-4)')
ax2.set_ylabel('p_B (1e-4)')
ax.set_title('analytic p_w / p_B vs c; dotted=c*')
ax.legend(fontsize=8, loc='upper right')
ax.grid(alpha=0.25)

ax = axes[0, 1]
sel = ['iid', 'ar3000', 'block32', 'block128']
cols = {'iid': '#4C72B0', 'ar3000': '#55A868',
        'block32': '#DD8452', 'block128': '#C44E52'}
for n in sel:
    y1 = [100*al(10.0, n, c, 1.0) for c in C_FULL]
    y2 = [100*al(10.0, n, c, 0.1) for c in C_FULL]
    ax.plot(C_FULL, y1, 'o-', color=cols[n], lw=1.6, label=n + ' eta=1')
    ax.plot(C_FULL, y2, 's--', color=cols[n], lw=1.0, label=n + ' eta=0.1')
ax.axhline(0.0, color='k', lw=0.8)
ax.set_xlabel('c (step)')
ax.set_ylabel('p_w_eff / p_w - 1 (%)')
ax.set_title('alpha effective rate deviation, sigma=10')
ax.legend(fontsize=7, ncol=2, loc='lower right')
ax.grid(alpha=0.25)

ax = axes[1, 0]
for n in ['iid', 'block32', 'block128']:
    for eta, ls in ((1.0, '-'), (0.1, '--')):
        y = [max(p0b(10.0, n, c, eta), 1e-8) for c in C_FULL]
        ax.semilogy(C_FULL, y, 'o' + ls, color=cols[n], lw=1.5,
                    label='%s eta=%.1f' % (n, eta))
ax.set_xlabel('c (step)')
ax.set_ylabel('P(0 | beta)')
ax.set_title('beta zero-event probability, sigma=10')
ax.legend(fontsize=7)
ax.grid(alpha=0.25, which='both')

ax = axes[1, 1]
for s, col in ((10.0, '#4C72B0'), (30.0, '#DD8452')):
    y = [m_raw_c(c, s, 1.0) for c in cg]
    ax.plot(cg, y, color=col, lw=2.0, label='M_raw eta=1 sigma=%d' % int(s))
    ax.plot(C_FULL, [m_raw_c(c, s, 1.0) for c in C_FULL], 'o', color=col)
ax.set_xlabel('c (step)')
ax.set_ylabel('M_raw (measurements)')
ax.set_title('budget vs c (eta=1); larger c costs measurements')
ax.legend(fontsize=8)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig('验证脚本/images/p2195_o2_window_spectrum_eta.png', dpi=160)
print('saved figure p2195_o2_window_spectrum_eta.png')
print('criteria %d/%d' % (sum(1 for _, ok, _ in RESULTS if ok), len(RESULTS)))
