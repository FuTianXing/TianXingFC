# -*- coding: utf-8 -*-
r"""p2201_o2_highrho_error_deadtime.py

判据第 2201 号：P4-6 判决侧 O2 已知背景高 rho 边界收口——把已知背景
计数比较的 rho 推过 100，求渐近失效临界 R，并纳入背景估计相对误差
eps 与探测死时间 tau（非瘫痪型 live factor）的边界。

判据 J1 至 J8（11 项，详见注记）：
 J1 冒烟/复现：解析锚、240 组 R 范围与第 2198 号已知误差复现；
 J2 高 rho 延伸：最大误差随 rho 单调趋近渐近线 0.02075；
 J3 临界 R：Rcrit(rho) 随 rho 降至 0.96150，失败集扩到 3 个 c=0 长关联谱；
 J4/J4b 背景估计相对误差 eps：iid 参考容差随 rho 降且 eps*rho 近常数；
  全表失败数随 |eps| 不降，rho100 的 0.1% 误差已全灭；
 J5/J5b 死时间 tau：iid 参考容差随 rho 降，log-log 斜率约 -2；
  全表失败数随 tau 不降，高 rho 极小死时间即大面积失败；
 J6/J6b 组合边界：eps 与 tau 各取单通道 0.5 倍时总误差约 0.02，
  最坏为低估背景+死时间；全表组合进一步扩大失败；
 J7 标度常数：rho>=100 时 tau_max*rho^2 约 8.5 守恒、eps_max*rho 约 0.0689；
 J8 数值一致性与 MC 稳定：cdf+sf=1、半样本 R 稳、rho=0 锚。
可逆性等级：判据稳健。
边界：模型内 L=16、sigma_t=10/30、十谱型同第 2187 号；Step1 固定
第 2179 号 iid sigma=10 标定；死时间为模型内非瘫痪型 live factor；
模型单位、无真实装置；不判哪一候选为真。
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








# ================= 2201 alpha scan and high-rho/deadtime helpers =================
C_Q = [0.0, 18.0, 38.0, 50.0]
M_ALPHA = 300000
S1_BASE = (1.0 - STEP1_D) + STEP1_A + STEP1_C

print('=== alpha scan: same seeds as 2198, c=0/18/38/50 ===')
alpha = {s: {} for s in SIGMAS}
for si, sigma in enumerate(SIGMAS):
    for fi, (name, kind, param) in enumerate(FAMS):
        seed_a = SEED + 30000*(si+1) + 100*fi
        alpha[sigma][name] = alpha_multi(kind, param, sigma, M_ALPHA,
                                         seed_a, C_Q)
        print('s%-2d %-9s done' % (sigma, name))


def ptail(k, lam):
    if lam <= 0.0:
        return 1.0, 0.0
    if k < 0:
        return 0.0, 1.0
    return float(poisson.cdf(k, lam)), float(poisson.sf(k, lam))


def opt_threshold(lamC, lamA):
    if lamC <= 1e-12:
        return 0
    if abs(lamA - lamC) <= 1e-12*max(lamA, 1.0):
        return int(round(lamC))
    kc = (lamA - lamC)/math.log(lamA/lamC)
    t0 = int(math.floor(kc))
    best = None
    for t in range(max(-1, t0-2), t0+4):
        eA = ptail(t, lamA)[0]
        eC = ptail(t, lamC)[1]
        val = (1.0 - STEP1_A)*eA + (1.0 - STEP1_C)*eC
        if best is None or val < best[0]:
            best = (val, t)
    return best[1]


def live_factor(R, pw, eta, rho_true, tau):
    if tau <= 0.0:
        return 1.0
    rate = eta*pw*(R + rho_true)/T_EARLY
    return 1.0/(1.0 + rate*tau)


def err_from_t(R, pw, eta, rho_est, t, eps, tau):
    rho_true = rho_est*(1.0 + eps)
    L = live_factor(R, pw, eta, rho_true, tau)
    lamC = L*9.0*rho_true*(1.0 + 2.0*rho_est)
    lamA = L*9.0*(1.0 + 2.0*rho_est)*(R + rho_true)
    eA = ptail(t, lamA)[0]
    eC = ptail(t, lamC)[1]
    return ((S1_BASE + (1.0 - STEP1_A)*eA + (1.0 - STEP1_C)*eC)/3.0,
            eA, eC, L)


def err_known(R, pw, eta, rho, eps=0.0, tau=0.0):
    t = opt_threshold(9.0*rho*(1.0 + 2.0*rho),
                      9.0*(1.0 + 2.0*rho)*(R + rho))
    return err_from_t(R, pw, eta, rho, t, eps, tau)


CASES = []
for s in SIGMAS:
    for n, _, _ in FAMS:
        for c in C_Q:
            pwv = pw_at(c, s)
            for e in ETAS:
                R = alpha[s][n][c]['eta'][e]['pwt']/pwv
                CASES.append(dict(R=R, s=s, n=n, c=c, e=e, pw=pwv))
print('cases', len(CASES), 'R range %.5f..%.5f'
      % (min(x['R'] for x in CASES), max(x['R'] for x in CASES)))


# ================= helper caches =================
def case_ref():
    for i, x in enumerate(CASES):
        if x['s'] == 10.0 and x['n'] == 'iid' and x['c'] == 18.0 and x['e'] == 1.0:
            return i, x
    raise RuntimeError('ref missing')

REF_I, REF = case_ref()
_T_CACHE = {}


def get_t(i, rho):
    key = (i, rho)
    if key not in _T_CACHE:
        x = CASES[i]
        _T_CACHE[key] = opt_threshold(9.0*rho*(1.0 + 2.0*rho),
                                      9.0*(1.0 + 2.0*rho)*(x['R'] + rho))
    return _T_CACHE[key]


def err_case_i(i, rho, eps=0.0, tau=0.0):
    x = CASES[i]
    return err_from_t(x['R'], x['pw'], x['e'], rho, get_t(i, rho), eps, tau)


def max_err_cases(rho, eps=0.0, tau=0.0):
    best = (-1.0, None)
    for i in range(len(CASES)):
        val = err_case_i(i, rho, eps, tau)[0]
        if val > best[0]:
            best = (val, i)
    return best


print('=== J1 anchors ===')
pw10, pw30 = pw_at(18.0, 10.0), pw_at(18.0, 30.0)
pw30_38 = pw_at(38.0, 30.0)
e_iid100 = err_case_i(REF_I, 100.0)[0]
i_ar200 = next(i for i, x in enumerate(CASES)
               if x['s'] == 10.0 and x['n'] == 'ar200' and x['c'] == 0.0 and x['e'] == 1.0)
i_b32 = next(i for i, x in enumerate(CASES)
             if x['s'] == 30.0 and x['n'] == 'block32' and x['c'] == 38.0 and x['e'] == 1.0)
e_ar200_5 = err_case_i(i_ar200, 5.0)[0]
e_b32_100 = err_case_i(i_b32, 100.0)[0]
Rmin = min(x['R'] for x in CASES)
Rmax = max(x['R'] for x in CASES)
j1 = (abs(pw10/P_W_NOM - 1.0) < 0.002
      and abs(pw30/2.700394e-4 - 1.0) < 0.01
      and abs(pw30_38/2.9799e-4 - 1.0) < 0.02
      and abs(e_iid100 - 0.01743) < 0.0002
      and abs(e_ar200_5 - 0.02052) < 0.0002
      and abs(e_b32_100 - 0.01992) < 0.0002
      and 0.945 <= Rmin <= 0.955 and 0.995 <= Rmax <= 1.005)
report('J1 冒烟/复现：解析锚、R 范围与 2198 已知误差复现', j1,
       'p_w %.5e/%.5e/%.5e; R [%.5f, %.5f]; err iid100 %.5f ar200(rho5) %.5f block32(c38,rho100) %.5f'
       % (pw10, pw30, pw30_38, Rmin, Rmax, e_iid100, e_ar200_5, e_b32_100))

print('=== J2 high-rho grid ===')
RH = [0.5, 1.0, 5.0, 20.0, 100.0, 300.0, 1000.0, 10000.0]
max_base = {}
worst_base = {}
for rho in RH:
    val, idx = max_err_cases(rho)
    max_base[rho] = val
    worst_base[rho] = CASES[idx]
print('max_base', {str(k): round(v, 5) for k, v in max_base.items()})
print('worst', {str(k): (int(v['s']), v['n'], v['c'], v['e']) for k, v in worst_base.items()})


def err_asym(R):
    z = 9.0*R/math.sqrt(18.0)
    e = float(ndtr(-z))
    return (S1_BASE + ((1.0 - STEP1_A) + (1.0 - STEP1_C))*e)/3.0


max_asym = max(err_asym(x['R']) for x in CASES)
mono_high = all(max_base[RH[i+1]] >= max_base[RH[i]] - 1e-12
                for i in range(2, len(RH)-1))
j2 = (mono_high and abs(max_base[10000.0] - max_asym) <= 1e-4
      and max_base[10000.0] >= 0.0205 and max_base[100.0] >= 0.0205)
report('J2 高 rho 延伸：最大误差单调趋近渐近线 0.02075', j2,
       'max 0.5/5/100/1e4 = %.5f/%.5f/%.5f/%.5f; asym %.5f; worst=%s'
       % (max_base[0.5], max_base[5.0], max_base[100.0],
          max_base[10000.0], max_asym,
          str((int(worst_base[10000.0]['s']), worst_base[10000.0]['n'],
               worst_base[10000.0]['c'], worst_base[10000.0]['e']))))

print('=== J3 critical R and failing set ===')


def Rcrit(rho):
    lo, hi = 0.5, 1.1
    for _ in range(60):
        mid = 0.5*(lo + hi)
        if err_known(mid, 4.0e-4, 1.0, rho)[0] < 0.02:
            hi = mid
        else:
            lo = mid
    return 0.5*(lo + hi)


def Rcrit_asym():
    lo, hi = 0.5, 1.1
    for _ in range(60):
        mid = 0.5*(lo + hi)
        if err_asym(mid) < 0.02:
            hi = mid
        else:
            lo = mid
    return 0.5*(lo + hi)


RC = {rho: Rcrit(rho) for rho in [5.0, 20.0, 100.0, 300.0, 1000.0, 10000.0]}
RC_INF = Rcrit_asym()
fail_sets = {}
for rho in [5.0, 20.0, 100.0, 10000.0]:
    fail_sets[rho] = [(int(x['s']), x['n'], x['c'], x['e'], round(x['R'], 5))
                      for x in CASES if x['R'] < RC[rho]]
print('Rcrit', {str(k): round(v, 6) for k, v in RC.items()}, 'inf', round(RC_INF, 6))
print('fail5', fail_sets[5.0])
print('fail1e4', fail_sets[10000.0])
mono_rc = all(RC[[5.0, 20.0, 100.0, 300.0, 1000.0, 10000.0][i+1]] >=
              RC[[5.0, 20.0, 100.0, 300.0, 1000.0, 10000.0][i]] - 1e-7
              for i in range(5))
fail_inf = [x for x in CASES if x['R'] < RC_INF]
j3 = (0.95 <= RC_INF <= 0.97 and mono_rc
      and abs(RC[10000.0]/RC_INF - 1.0) <= 1e-3
      and len(fail_sets[10000.0]) <= len(fail_inf)
      and len(fail_sets[5.0]) >= 2 and len(fail_sets[10000.0]) >= 3
      and all(x[2] == 0.0 for x in fail_sets[10000.0]))
report('J3 临界 R：n(R) 随 rho 降、失败集扩展到 3 个 c=0 长关联谱', j3,
       'Rcrit5/100/1e4/inf %.5f/%.5f/%.5f/%.5f; nfail 5/20/100/1e4 %d/%d/%d/%d; fail1e4=%s'
       % (RC[5.0], RC[100.0], RC[10000.0], RC_INF,
          len(fail_sets[5.0]), len(fail_sets[20.0]),
          len(fail_sets[100.0]), len(fail_sets[10000.0]),
          str(fail_sets[10000.0])))

print('=== J4 background-estimation error ===')


def eps_max_ref(rho):
    lo, hi = 0.0, 1.0
    for _ in range(55):
        mid = 0.5*(lo + hi)
        e1 = err_case_i(REF_I, rho, mid, 0.0)[0]
        e2 = err_case_i(REF_I, rho, -mid, 0.0)[0]
        if max(e1, e2) <= 0.02:
            lo = mid
        else:
            hi = mid
    return 0.5*(lo + hi)


EPS_RHO = [0.5, 1.0, 5.0, 20.0, 100.0, 300.0, 1000.0]
eps_max = {rho: eps_max_ref(rho) for rho in EPS_RHO}
print('eps_max', {str(k): float('%.3e' % v) for k, v in eps_max.items()})
prod_eps = [eps_max[r]*r for r in [5.0, 20.0, 100.0, 300.0, 1000.0]]
spread_eps = max(prod_eps)/min(prod_eps) - 1.0
mono_eps = all(eps_max[EPS_RHO[i+1]] < eps_max[EPS_RHO[i]]
               for i in range(len(EPS_RHO)-1))
j4 = (mono_eps and 0.01 <= eps_max[5.0] <= 0.02
      and 0.0005 <= eps_max[100.0] <= 0.001
      and eps_max[1000.0] <= 1.0e-4 and spread_eps <= 0.02)
report('J4 背景估计误差：iid 参考容差随 rho 降，rho>=5 时 δ_max*rho 近常数', j4,
       'eps_max(.5/5/100/1000) %.4f/%.4f/%.5f/%.3e; eps_max*rho spread %.2f%%'
       % (eps_max[0.5], eps_max[5.0], eps_max[100.0], eps_max[1000.0],
          100*spread_eps))

EPS_GRID = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
eps_fail = {}
for rho in [5.0, 100.0, 1000.0]:
    row = []
    for eps in EPS_GRID:
        vals = [max(err_case_i(i, rho, eps, 0.0)[0],
                    err_case_i(i, rho, -eps, 0.0)[0])
                for i in range(len(CASES))]
        row.append((sum(v > 0.02 for v in vals), max(vals)))
    eps_fail[rho] = row
print('eps_fail counts/max', {str(k): [(EG, cnt, round(mx, 4)) for EG, (cnt, mx) in zip(EPS_GRID, row)]
                               for k, row in eps_fail.items()})
mono_eps_fail = all(all(eps_fail[rho][i+1][0] >= eps_fail[rho][i][0]
                        for i in range(len(EPS_GRID)-1)) for rho in eps_fail)
j4b = (mono_eps_fail
       and eps_fail[100.0][1][0] == len(CASES)
       and eps_fail[5.0][-1][0] == len(CASES)
       and eps_fail[1000.0][1][0] == len(CASES))
report('J4b 估计误差全表：失败数随 |eps| 不降，rho100 的 0.1% 误差已全灭', j4b,
       'rho5 eps.02 fail %d; rho100 eps.001 fail %d; rho1000 eps.001 fail %d'
       % (eps_fail[5.0][-1][0], eps_fail[100.0][1][0], eps_fail[1000.0][1][0]))


print('=== J5 dead time ===')


def tau_max_ref(rho):
    if err_case_i(REF_I, rho, 0.0, 0.0)[0] > 0.02:
        return 0.0
    lo, hi = 0.0, 1.0
    while err_case_i(REF_I, rho, 0.0, hi)[0] <= 0.02 and hi < 1e6:
        lo = hi
        hi *= 2.0
    for _ in range(60):
        mid = 0.5*(lo + hi)
        if err_case_i(REF_I, rho, 0.0, mid)[0] <= 0.02:
            lo = mid
        else:
            hi = mid
    return 0.5*(lo + hi)


tau_max = {rho: tau_max_ref(rho) for rho in EPS_RHO}
print('tau_max', {str(k): float('%.3e' % v) for k, v in tau_max.items()})
mono_tau = all(tau_max[EPS_RHO[i+1]] < tau_max[EPS_RHO[i]]
               for i in range(len(EPS_RHO)-1))
exp_tau = math.log(tau_max[5.0]/tau_max[1000.0])/math.log(1000.0/5.0)
j5 = (mono_tau and 1.7 <= exp_tau <= 2.2
      and tau_max[100.0] < 0.001 and tau_max[1000.0] < 1e-5)
report('J5 死时间：iid 参考容差随 rho 降，rho>=5 指数约 -2', j5,
       'tau_max(5/20/100/1000) %.3e/%.3e/%.3e/%.3e; log-log slope %.2f'
       % (tau_max[5.0], tau_max[20.0], tau_max[100.0], tau_max[1000.0], exp_tau))

TAU_G = [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 5e-2]
tau_fail = {}
for rho in [5.0, 100.0, 1000.0]:
    row = []
    for tau in TAU_G:
        vals = [err_case_i(i, rho, 0.0, tau)[0] for i in range(len(CASES))]
        row.append((sum(v > 0.02 for v in vals), max(vals)))
    tau_fail[rho] = row
print('tau_fail', {str(k): [(t, cnt, round(mx, 4)) for t, (cnt, mx) in zip(TAU_G, row)]
                   for k, row in tau_fail.items()})
mono_tau_fail = all(all(tau_fail[rho][i+1][0] >= tau_fail[rho][i][0]
                        for i in range(len(TAU_G)-1)) for rho in tau_fail)
j5b = (mono_tau_fail and tau_fail[5.0][-1][0] >= 3
       and tau_fail[100.0][4][0] >= 100
       and tau_fail[1000.0][3][0] == len(CASES))
report('J5b 死时间全表：失败数随 tau 不降，高 rho 极小死时间即全灭', j5b,
       'rho5 tau.05 fail %d; rho100 tau.01 fail %d; rho1000 tau1e-3 fail %d'
       % (tau_fail[5.0][-1][0], tau_fail[100.0][4][0], tau_fail[1000.0][3][0]))

print('=== J6 combined estimation error + dead time ===')
FRACS = [0.25, 0.5, 0.75, 1.0]
comb_ref = {}
for rho in [5.0, 20.0, 100.0]:
    em = eps_max[rho]
    tm = tau_max[rho]
    row = {}
    for f in FRACS:
        ep = f*em
        tp = f*tm
        epos = err_case_i(REF_I, rho, ep, tp)[0]
        eneg = err_case_i(REF_I, rho, -ep, tp)[0]
        row[f] = (epos, eneg)
    comb_ref[rho] = row
print('comb_ref worst', {str(k): {str(f): round(max(v), 5) for f, v in row.items()}
                         for k, row in comb_ref.items()})
j6 = True
for rho in [5.0, 20.0, 100.0]:
    w25 = max(comb_ref[rho][0.25])
    w50 = max(comb_ref[rho][0.5])
    w75 = max(comb_ref[rho][0.75])
    w100 = max(comb_ref[rho][1.0])
    if not (w25 <= 0.0205 and 0.019 <= w50 <= 0.021 and w75 >= 0.022 and w100 >= 0.026):
        j6 = False
    if not (comb_ref[rho][0.5][1] > comb_ref[rho][0.5][0]):
        j6 = False
report('J6 组合边界：f(eps)=f(tau)=0.5 处约 0.02，最坏为低估背景+死时间', j6,
       'worst f=.25/.5/.75/1 (rho5) %.4f/%.4f/%.4f/%.4f; rho100 %.4f/%.4f/%.4f/%.4f; worst sign eps<0 %s'
       % (max(comb_ref[5.0][0.25]), max(comb_ref[5.0][0.5]),
          max(comb_ref[5.0][0.75]), max(comb_ref[5.0][1.0]),
          max(comb_ref[100.0][0.25]), max(comb_ref[100.0][0.5]),
          max(comb_ref[100.0][0.75]), max(comb_ref[100.0][1.0]),
          str(comb_ref[100.0][0.5][1] > comb_ref[100.0][0.5][0])))

COMBOS = [(5.0, -0.005, 0.01), (5.0, 0.005, 0.01),
          (100.0, -0.001, 0.001), (100.0, 0.001, 0.001),
          (1000.0, -1e-5, 1e-5), (1000.0, 0.0, 1e-4)]
comb_fail = {}
for rho, eps, tau in COMBOS:
    vals = [err_case_i(i, rho, eps, tau)[0] for i in range(len(CASES))]
    comb_fail[(rho, eps, tau)] = (sum(v > 0.02 for v in vals), max(vals))
print('comb_fail', {str(k): (cnt, round(mx, 4)) for k, (cnt, mx) in comb_fail.items()})
j6b = (comb_fail[(100.0, -0.001, 0.001)][0] == len(CASES)
       and comb_fail[(1000.0, 0.0, 1e-4)][0] >= 170
       and comb_fail[(1000.0, 0.0, 1e-4)][1] >= 0.30
       and comb_fail[(100.0, -0.001, 0.001)][1] >=
           max(err_case_i(i, 100.0, -0.001, 0.0)[0] for i in range(len(CASES))))
report('J6b 全表组合：rho100 低估0.1%+死1e-3 全灭；rho1000 死1e-4 180/240 大错', j6b,
       'rho100(-.001,.001) fail %d max %.4f; rho100(+.001,.001) fail %d max %.4f; rho1000(0,1e-4) fail %d max %.4f'
       % (comb_fail[(100.0, -0.001, 0.001)][0], comb_fail[(100.0, -0.001, 0.001)][1],
          comb_fail[(100.0, 0.001, 0.001)][0], comb_fail[(100.0, 0.001, 0.001)][1],
          comb_fail[(1000.0, 0.0, 1e-4)][0], comb_fail[(1000.0, 0.0, 1e-4)][1]))

print('=== J7 scaling constants ===')
prod_tau = [tau_max[r]*r*r for r in [100.0, 300.0, 1000.0]]
spread_tau = max(prod_tau)/min(prod_tau) - 1.0
j7 = (spread_tau <= 0.03 and 8.0 <= min(prod_tau) and max(prod_tau) <= 9.0)
report('J7 标度常数：rho>=100 时 tau_max*rho^2 约 8.5 守恒', j7,
       'tau*rho^2 at 100/300/1000 = %.2f/%.2f/%.2f spread %.2f%%; eps*rho ~ %.4f'
       % (prod_tau[0], prod_tau[1], prod_tau[2], 100*spread_tau,
          sum(prod_eps)/len(prod_eps)))

print('=== J8 numerical accuracy and MC stability ===')
cons = 0.0
for lam in [0.5, 5.0, 100.0, 1e4, 1e8]:
    ks = [0, max(0, int(lam - 2*math.sqrt(lam))), int(lam), int(lam + 2*math.sqrt(lam))]
    for k in ks:
        c, sf = ptail(k, lam)
        cons = max(cons, abs(c + sf - 1.0))


def rhalf(s, n, c, e):
    h0, h1 = alpha[s][n][c]['half'][e]
    return abs(h0['pwt']/h1['pwt'] - 1.0)


halves = [rhalf(10.0, 'ar200', 0.0, 1.0), rhalf(30.0, 'ar3000', 0.0, 1.0),
          rhalf(30.0, 'block32', 38.0, 1.0), rhalf(10.0, 'iid', 18.0, 1.0)]
e0 = err_case_i(REF_I, 0.0)[0]
j8 = (cons <= 1e-9 and max(halves) <= 0.03 and 0.006 <= e0 <= 0.0065)
report('J8 数值一致性与 MC 稳定：cdf+sf=1、半样本 R 稳、rho=0 锚', j8,
       'cdf+sf err %.1e; half rel %.2f/%.2f/%.2f/%.2f%%; err(rho=0) %.5f'
       % (cons, *[100*x for x in halves], e0))

# ================= save json =================
case_tab = [{'s': x['s'], 'n': x['n'], 'c': x['c'], 'e': x['e'],
             'R': x['R'], 'pw': x['pw']} for x in CASES]
out = {
    'M_ALPHA': M_ALPHA,
    'anchors': {'pw10': pw10, 'pw30': pw30, 'pw30c38': pw30_38,
                'e_iid100': e_iid100, 'e_ar200_5': e_ar200_5,
                'e_b32_100': e_b32_100, 'e_rho0_iid': e0},
    'R_min': Rmin, 'R_max': Rmax,
    'cases': case_tab,
    'RH': RH,
    'max_base': {str(k): v for k, v in max_base.items()},
    'worst_base': {str(k): {'s': int(v['s']), 'n': v['n'], 'c': v['c'], 'e': v['e'],
                            'R': v['R']} for k, v in worst_base.items()},
    'max_asym': max_asym,
    'Rcrit': {str(k): v for k, v in RC.items()},
    'Rcrit_inf': RC_INF,
    'fail_sets': {str(k): v for k, v in fail_sets.items()},
    'eps_max': {str(k): v for k, v in eps_max.items()},
    'eps_prod_spread': spread_eps,
    'eps_fail': {str(k): [{'eps': ep, 'nfail': cnt, 'max': mx}
                          for ep, (cnt, mx) in zip(EPS_GRID, row)]
                 for k, row in eps_fail.items()},
    'tau_max': {str(k): v for k, v in tau_max.items()},
    'tau_exponent': exp_tau,
    'tau_fail': {str(k): [{'tau': t, 'nfail': cnt, 'max': mx}
                          for t, (cnt, mx) in zip(TAU_G, row)]
                 for k, row in tau_fail.items()},
    'comb_ref': {str(k): {str(f): list(v) for f, v in row.items()}
                 for k, row in comb_ref.items()},
    'comb_fail': {str(k): {'nfail': v[0], 'max': v[1]}
                  for k, v in comb_fail.items()},
    'prod_tau': prod_tau,
    'criteria': [dict(tag=t, ok=ok, detail=d) for t, ok, d in RESULTS],
}
for key in ['eps_max', 'tau_max', 'Rcrit', 'max_base', 'tau_fail', 'eps_fail', 'comb_fail']:
    pass
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '_p2201_results.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

# ================= figure =================
os.makedirs('验证脚本/images', exist_ok=True)
fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2))
ax = axes[0, 0]
ax.semilogx(RH, [100*x for x in [max_base[r] for r in RH]], 'o-',
            color='#C44E52', lw=1.8)
ax.axhline(2.0, color='k', ls=':', lw=1.0)
for r in RH:
    if max_base[r] > 0.02:
        ax.annotate('%d fail' % sum(1 for x in CASES if x['R'] < RC.get(r, RC[10000.0])),
                    (r, 100*max_base[r]), textcoords='offset points',
                    xytext=(0, -14), ha='center', fontsize=7)
ax.set_xlabel('rho_est (log)')
ax.set_ylabel('max total error across 240 cases (%)')
ax.set_title('high-rho known channel: floor 2.075% (3 c=0 long-correlation cases)')
ax.grid(alpha=0.25, which='both')

ax = axes[0, 1]
rr = EPS_RHO
ax.loglog(rr, eps_max.values(), 'o-', color='#4C72B0', lw=1.8, label='eps_max (iid ref)')
ax.loglog(rr, [0.0687/r for r in rr], '--', color='#4C72B0', lw=1.0,
          label='0.0687 / rho')
ax.set_xlabel('rho_est')
ax.set_ylabel('background relative error tolerance')
ax.set_title('estimation-error tolerance ~ 1/rho')
ax.legend(fontsize=8)
ax.grid(alpha=0.25, which='both')

ax = axes[1, 0]
ax.loglog(rr, tau_max.values(), 'o-', color='#55A868', lw=1.8,
          label='tau_max (iid ref)')
ax.loglog(rr, [8.55/(r*r) for r in rr], '--', color='#55A868', lw=1.0,
          label='8.55 / rho^2')
ax.set_xlabel('rho_est')
ax.set_ylabel('dead-time tolerance (steps)')
ax.set_title('dead-time tolerance ~ 1/rho^2')
ax.legend(fontsize=8)
ax.grid(alpha=0.25, which='both')

ax = axes[1, 1]
for rho, col in ((5.0, '#4C72B0'), (20.0, '#DD8452'), (100.0, '#C44E52')):
    ys = [100*max(comb_ref[rho][f]) for f in FRACS]
    ax.plot(FRACS, ys, 'o-', color=col, lw=1.6, label='rho=%d' % int(rho))
ax.axhline(2.0, color='k', ls=':', lw=1.0)
ax.set_xlabel('fraction f of single-channel tolerance')
ax.set_ylabel('worst error (%)')
ax.set_title('combined eps+deadtime: worst sign eps<0, boundary near f_eps+f_tau=1')
ax.legend(fontsize=8)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig('验证脚本/images/p2201_o2_highrho_error_deadtime.png', dpi=160)
print('saved figure p2201_o2_highrho_error_deadtime.png')
print('criteria %d/%d' % (sum(1 for _, ok, _ in RESULTS if ok), len(RESULTS)))
