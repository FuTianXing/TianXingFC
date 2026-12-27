# -*- coding: utf-8 -*-
r"""p2198_o2_window_background_quad.py

判据第 2198 号：P4-6 判决侧 O2 早窗窗位—背景—谱型—效率四维账。
扫 c=0/18/38/50 × eta=1/0.5/0.1 × 十谱型 × sigma_t=10/30，统一
N_sig=9/(eta p_w(c,sigma))、M_raw=9/(256 eta p_w)；比较未知 q
零事件零界 rho*=q/(eta p_w) 与绝对阈 q*=rho* eta p_w、已知 q
计数比较误差与预算，给出装置可查的四维表。

判据 J1 至 J8（详见注记）：
 J1 冒烟/复现：解析锚、乙锚与均值核对；
 J2 四维未知阈值：rho* 稳、q* 峰在 c*、eta 线性缩放；
 J3 未知背景：rho* 处误差 0.02、q=0 误差稳、rho=0.077 大误差；
 J4 已知背景：rho=5/100 分窗位守线、同 q* 误差低、固定 q 预算最小在 c*；
 J5 c=50 与最优窗交换：10 拍贵/q* 低，30 拍近免费压乙零；
 J6 谱型与单调：乙 P0 随 c/eta 不增、未知/已知阈值谱差；
 J7 四维恒等式：q* 峰与预算谷同在 c*、恒等式、3x3 行和；
 J8 协议稳定性：前后半样本稳定。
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






# ================= 2198 main scan (4D window x background) =================
C_Q = [0.0, 18.0, 38.0, 50.0]
CSTAR = {10.0: 18.0, 30.0: 38.0}
M_ALPHA = 300000
M_BETA = 25000

print('=== scan alpha/beta over c=0/18/38/50 x eta x sigma x spectra ===')
alpha = {s: {} for s in SIGMAS}
beta = {s: {} for s in SIGMAS}
for si, sigma in enumerate(SIGMAS):
    for fi, (name, kind, param) in enumerate(FAMS):
        seed_a = SEED + 30000*(si+1) + 100*fi
        seed_b = SEED + 90000 + 30000*(si+1) + 100*fi
        alpha[sigma][name] = alpha_multi(kind, param, sigma, M_ALPHA,
                                         seed_a, C_Q)
        beta[sigma][name] = beta_multi(kind, param, sigma, M_BETA,
                                       seed_b, C_Q)
        print('s%-2d %-9s done: rel(c*) s10 %.2f%%; P0b c18 %.4f c38 %.4f c50 %.4f'
              % (sigma, name,
                 100*alpha[sigma][name][CSTAR[sigma]]['eta'][1.0]['rel'],
                 beta[sigma][name][18.0]['eta'][1.0]['p0tot'],
                 beta[sigma][name][38.0]['eta'][1.0]['p0tot'],
                 beta[sigma][name][50.0]['eta'][1.0]['p0tot']))

print('=== precompute thresholds and budgets ===')
def pwt_at(sigma, name, c, eta):
    return alpha[sigma][name][c]['eta'][eta]['pwt']

def p0b(sigma, name, c, eta):
    return beta[sigma][name][c]['eta'][eta]['p0tot']

def m_base(c, sigma, eta):
    return 9.0/(256.0*eta*pw_at(c, sigma))

rho_u = {}
q_u = {}
err0 = {}
err_known5 = {}
err_known100 = {}
err_known_at_u = {}
for s in SIGMAS:
    for n, _, _ in FAMS:
        for c in C_Q:
            pwn = pw_at(c, s)
            for e in ETAS:
                pwt = pwt_at(s, n, c, e)
                r = solve_rho_star_c(pwt, pwn)
                rho_u[(s, n, c, e)] = r
                q_u[(s, n, c, e)] = r*e*pwn
                err0[(s, n, c, e)] = tree_err_c(pwt, pwn, 0.0)[0]
                err_known5[(s, n, c, e)] = tree_err_c(pwt, pwn, 5.0, known=True)[0]
                err_known100[(s, n, c, e)] = tree_err_c(pwt, pwn, 100.0, known=True)[0]
                err_known_at_u[(s, n, c, e)] = tree_err_c(pwt, pwn, r, known=True)[0]
q_ref = {s: q_u[(s, 'iid', CSTAR[s], 1.0)] for s in SIGMAS}

print('q_ref', q_ref)


# ================= J1 anchors and mean checks =================
pw10 = pw_at(18.0, 10.0)
pw30 = pw_at(18.0, 30.0)
pw30c38 = pw_at(38.0, 30.0)
pb10 = pb_at(18.0, 10.0)
pb30 = pb_at(18.0, 30.0)
ai = alpha[10.0]['iid'][18.0]['eta'][1.0]
bi = beta[10.0]['iid'][18.0]['eta'][1.0]
b128 = beta[10.0]['block128'][18.0]['eta'][1.0]
b128c50 = beta[10.0]['block128'][50.0]['eta'][1.0]
mean_rel_a = max(abs(alpha[s][n][c]['meanK']/(256.0*pw_at(c, s)) - 1.0)
                 for s in SIGMAS for n, _, _ in FAMS for c in C_Q)
mean_rel_b = max(abs(beta[s][n][c]['meanK']/(256.0*pb_at(c, s)) - 1.0)
                 for s in SIGMAS for n, _, _ in FAMS for c in C_Q)
j1 = (abs(pw10/P_W_NOM - 1.0) < 0.002
      and abs(pw30/2.700394e-4 - 1.0) < 0.01
      and abs(pw30c38/2.9799e-4 - 1.0) < 0.02
      and abs(pb10/1.536355e-4 - 1.0) < 0.01
      and abs(pb30/1.670695e-4 - 1.0) < 0.01
      and 1.0e-4 <= ai['p0tot'] <= 1.8e-4
      and 0.025 <= bi['p0tot'] <= 0.060
      and b128['p0tot'] >= 0.30
      and b128c50['p0tot'] <= 0.06
      and mean_rel_a <= 0.04 and mean_rel_b <= 0.12)
report('J1 冒烟/复现：解析锚、乙锚与均值核对', j1,
       'pw10 %.5e pw30 %.5e pw30c38 %.5e; 甲 iid P0 %.3e; 乙 iid %.4f block128 %.3f c50 %.4f; mean max 甲 %.2f%% 乙 %.2f%%'
       % (pw10, pw30, pw30c38, ai['p0tot'], bi['p0tot'],
          b128['p0tot'], b128c50['p0tot'], 100*mean_rel_a, 100*mean_rel_b))

# ================= J2 4D unknown threshold and q* =================
rho_list = list(rho_u.values())
rho_min = min(rho_list)
rho_max = max(rho_list)
rho_spread = rho_max/rho_min - 1.0
q_spread_eta = max(abs(q_u[(s, n, c, e)]/(e*q_u[(s, n, c, 1.0)]) - 1.0)
                   for s in SIGMAS for n, _, _ in FAMS
                   for c in C_Q for e in (0.5, 0.1))
q_iid = {(s, c, e): q_u[(s, 'iid', c, e)]
         for s in SIGMAS for c in C_Q for e in ETAS}
argmax_c_q = {}
for s in SIGMAS:
    vals = [q_iid[(s, c, 1.0)] for c in C_Q]
    argmax_c_q[s] = C_Q[int(np.argmax(vals))]
q50_18_s10 = q_iid[(10.0, 50.0, 1.0)]/q_iid[(10.0, 18.0, 1.0)]
q50_38_s30 = q_iid[(30.0, 50.0, 1.0)]/q_iid[(30.0, 38.0, 1.0)]
q0_s10 = q_iid[(10.0, 0.0, 1.0)]/q_iid[(10.0, 18.0, 1.0)]
q0_s30 = q_iid[(30.0, 0.0, 1.0)]/q_iid[(30.0, 38.0, 1.0)]
j2 = (0.004 <= rho_min and rho_max <= 0.0055 and rho_spread <= 0.01
      and q_spread_eta <= 0.02
      and argmax_c_q[10.0] == 18.0 and argmax_c_q[30.0] == 38.0
      and 0.70 <= q50_18_s10 <= 0.80
      and 0.95 <= q50_38_s30 <= 0.99
      and 0.52 <= q0_s10 <= 0.65 and 0.60 <= q0_s30 <= 0.72)
report('J2 四维未知阈值：rho* 谱窗效率稳定、q* 峰在 c*、eta 线性缩放', j2,
       'rho* [%.6f, %.6f] spread %.3f%%; q*/eta dev %.2f%%; q*(c*): s10 %.3e s30 %.3e; q50/q* %.3f/%.3f; q0/q* %.3f/%.3f'
       % (rho_min, rho_max, 100*rho_spread, 100*q_spread_eta,
          q_ref[10.0], q_ref[30.0], q50_18_s10, q50_38_s30,
          q0_s10, q0_s30))

# ================= J3 unknown policy error checks =================
err_u_at_star = max(abs(tree_err_c(pwt_at(s, n, c, e), pw_at(c, s),
                                   rho_u[(s, n, c, e)])[0] - 0.02)
                    for s in SIGMAS for n, _, _ in FAMS
                    for c in C_Q for e in ETAS)
err0_vals = list(err0.values())
err0_min = min(err0_vals)
err0_max = max(err0_vals)
err_u_077 = min(tree_err_c(pwt_at(s, n, c, e), pw_at(c, s), 0.077)[0]
                for s in SIGMAS for n, _, _ in FAMS
                for c in C_Q for e in ETAS)
mono_known = all(tree_err_c(pwt_at(s, n, c, e), pw_at(c, s), 0.005)[0] >=
                 tree_err_c(pwt_at(s, n, c, e), pw_at(c, s), 0.002)[0] - 1e-12
                 for s in SIGMAS for n, _, _ in FAMS
                 for c in C_Q for e in ETAS)
j3 = (err_u_at_star <= 1e-8 and 0.006 <= err0_min and err0_max <= 0.0065
      and (err0_max - err0_min) <= 0.0002 and err_u_077 >= 0.15
      and err_u_077 <= 0.20 and mono_known)
report('J3 未知背景零事件：rho* 处误差=0.02、q=0 误差稳、rho=0.077 大误差', j3,
       'err(rho*)-0.02 max %.1e; err0 [%.6f, %.6f] range %.1e; err(.077) min %.4f; monotone %s'
       % (err_u_at_star, err0_min, err0_max, err0_max-err0_min,
          err_u_077, str(mono_known)))

print('=== J4 known policy ===')
# fixed absolute q_ref budgets and errors;
m_known_ref = {}
err_known_ref = {}
for s in SIGMAS:
    for n, _, _ in FAMS:
        for c in C_Q:
            pwn = pw_at(c, s)
            for e in ETAS:
                rho_ref = q_ref[s]/(e*pwn)
                m_known_ref[(s, n, c, e)] = m_base(c, s, e)*(1.0 + 2.0*rho_ref)
                err_known_ref[(s, n, c, e)] = tree_err_c(pwt_at(s, n, c, e),
                                                         pwn, rho_ref, known=True)[0]
known5_max = max(err_known5.values())
known100_max = max(err_known100.values())
known100_iid = max(err_known100[(s, 'iid', c, e)]
                   for s in SIGMAS for c in C_Q for e in ETAS)
known100_c0 = max(err_known100[(s, n, 0.0, e)]
                  for s in SIGMAS for n, _, _ in FAMS for e in ETAS)
known100_non0 = max(err_known100[(s, n, c, e)]
                    for s in SIGMAS for n, _, _ in FAMS
                    for c in C_Q if c != 0.0 for e in ETAS)
known_at_u_max = max(err_known_at_u.values())
known_at_u_dev = max(err_known_at_u.values())
min_c_known = {}
for s in SIGMAS:
    for e in ETAS:
        vals = [m_known_ref[(s, 'iid', c, e)] for c in C_Q]
        min_c_known[(s, e)] = C_Q[int(np.argmin(vals))]
known_ref_max = max(err_known_ref.values())
j4 = (known5_max <= 0.021 and known100_iid <= 0.018
      and known100_non0 <= 0.020 and known100_c0 <= 0.021
      and known_at_u_max <= 0.010 and known_at_u_dev <= 0.5*0.02
      and all(min_c_known[(s, e)] == CSTAR[s] for s in SIGMAS for e in ETAS)
      and known_ref_max <= 0.015)
report('J4 已知背景：rho=5 与 rho=100 分窗位守线、同 q* 误差低、固定 q 预算最小在 c*', j4,
       'known5 max %.5f; known100 iid %.5f, c0 %.5f, c>0 %.5f; known@rho* max %.4f; fixed q_ref budget argmin %s; known ref err max %.4f'
       % (known5_max, known100_iid, known100_c0, known100_non0,
          known_at_u_max,
          str({(int(k[0]), k[1]): v for k, v in min_c_known.items()}),
          known_ref_max))


print('=== J5 c=50 tradeoff vs optimum ===')
r50_18_s10 = p0b(10.0, 'block128', 50.0, 1.0)/p0b(10.0, 'block128', 18.0, 1.0)
r50_38_s30 = p0b(30.0, 'block128', 50.0, 1.0)/p0b(30.0, 'block128', 38.0, 1.0)
r50_18_s10_e1 = p0b(10.0, 'block128', 50.0, 0.1)/p0b(10.0, 'block128', 18.0, 0.1)
r50_38_s30_e1 = p0b(30.0, 'block128', 50.0, 0.1)/p0b(30.0, 'block128', 38.0, 0.1)
mb50_18_s10 = m_base(50.0, 10.0, 1.0)/m_base(18.0, 10.0, 1.0)
mb50_38_s30 = m_base(50.0, 30.0, 1.0)/m_base(38.0, 30.0, 1.0)
mk50_18_s10 = m_known_ref[(10.0, 'iid', 50.0, 1.0)]/m_known_ref[(10.0, 'iid', 18.0, 1.0)]
mk50_38_s30 = m_known_ref[(30.0, 'iid', 50.0, 1.0)]/m_known_ref[(30.0, 'iid', 38.0, 1.0)]
p0b_eta1_max = max(p0b(s, n, 50.0, 0.1) for s in SIGMAS for n, _, _ in FAMS)
j5 = (0.04 <= r50_18_s10 <= 0.10 and 0.45 <= r50_38_s30 <= 0.80
      and r50_18_s10_e1 <= 0.05 and 0.25 <= r50_38_s30_e1 <= 0.45
      and p0b_eta1_max <= 0.001
      and 1.25 <= mb50_18_s10 <= 1.40 and 1.015 <= mb50_38_s30 <= 1.05
      and 0.70 <= q50_18_s10 <= 0.80 and 0.95 <= q50_38_s30 <= 0.99
      and 1.28 <= mk50_18_s10 <= 1.42 and 1.02 <= mk50_38_s30 <= 1.06)
report('J5 c=50 与最优窗交换：10 拍贵 32%/q* 低 24%；30 拍仅贵 3% 却压乙零', j5,
       'block128 P0(50)/P0(c*): s10 %.3f s30 %.3f; eta.1: %.4f/%.4f (max all %.5f); Mbase 比 %.3f/%.3f; q* 比 %.3f/%.3f; known budget 比 %.3f/%.3f'
       % (r50_18_s10, r50_38_s30, r50_18_s10_e1, r50_38_s30_e1,
          p0b_eta1_max, mb50_18_s10, mb50_38_s30, q50_18_s10, q50_38_s30,
          mk50_18_s10, mk50_38_s30))

print('=== J6 spectral/monotonic checks ===')
mono_beta_c = all(p0b(s, n, C_Q[i], e) >= p0b(s, n, C_Q[i+1], e) - 1e-12
                  for s in SIGMAS for n, _, _ in FAMS
                  for e in ETAS for i in range(len(C_Q)-1))
mono_beta_eta = all(p0b(s, n, c, 1.0) >= p0b(s, n, c, 0.5) - 1e-8
                    and p0b(s, n, c, 0.5) >= p0b(s, n, c, 0.1) - 1e-8
                    for s in SIGMAS for n, _, _ in FAMS for c in C_Q)
spec_rho_spread = 0.0
spec_known5_spread = 0.0
for s in SIGMAS:
    for c in C_Q:
        for e in ETAS:
            rr = [rho_u[(s, n, c, e)] for n, _, _ in FAMS]
            spec_rho_spread = max(spec_rho_spread, max(rr)/min(rr) - 1.0)
            kk = [err_known5[(s, n, c, e)] for n, _, _ in FAMS]
            spec_known5_spread = max(spec_known5_spread, max(kk) - min(kk))
j6 = (mono_beta_c and mono_beta_eta and spec_rho_spread <= 0.01
      and spec_known5_spread <= 0.0045)
report('J6 谱型与单调：乙 P0 随 c/eta 不增；未知阈值谱差 <=1%、已知谱差 <=0.0045', j6,
       'mono c/eta %s/%s; rho* 谱相对差 max %.3f%%; known rho=5 谱极差 max %.5f'
       % (str(mono_beta_c), str(mono_beta_eta), 100*spec_rho_spread,
          spec_known5_spread))

print('=== J7 4D identities and argmins ===')
q_arg_ok = True
mb_arg_ok = True
mk_arg_ok = True
for s in SIGMAS:
    for n, _, _ in FAMS:
        for e in ETAS:
            vq = [q_u[(s, n, c, e)] for c in C_Q]
            vb = [m_base(c, s, e) for c in C_Q]
            vk = [m_known_ref[(s, n, c, e)] for c in C_Q]
            if C_Q[int(np.argmax(vq))] != CSTAR[s]:
                q_arg_ok = False
            if C_Q[int(np.argmin(vb))] != CSTAR[s]:
                mb_arg_ok = False
            if C_Q[int(np.argmin(vk))] != CSTAR[s]:
                mk_arg_ok = False
id_q = max(abs(q_u[(s, n, c, e)]/(rho_u[(s, n, c, e)]*e*pw_at(c, s)) - 1.0)
           for s in SIGMAS for n, _, _ in FAMS
           for c in C_Q for e in ETAS)
id_kb = max(abs(m_known_ref[(s, n, c, e)]/m_base(c, s, e)
                - (1.0 + 2.0*q_ref[s]/(e*pw_at(c, s))))
            for s in SIGMAS for n, _, _ in FAMS
            for c in C_Q for e in ETAS)
mats = {}
for c in (38.0, 50.0):
    p0y = p0b(30.0, 'block128', c, 1.0)
    eAm = tree_err_c(pwt_at(30.0, 'block128', c, 1.0), pw_at(c, 30.0), 0.0)[1]
    Mmat = np.zeros((3, 3))
    Mmat[0, 1] = STEP1_A
    Mmat[0, 2] = (1.0 - STEP1_A)*eAm
    Mmat[0, 0] = 1.0 - Mmat[0, 1] - Mmat[0, 2]
    Mmat[1, 1] = STEP1_D
    Mmat[1, 2] = (1.0 - STEP1_D)*p0y
    Mmat[1, 0] = 1.0 - Mmat[1, 1] - Mmat[1, 2]
    Mmat[2, 1] = STEP1_C
    Mmat[2, 2] = 1.0 - Mmat[2, 1]
    mats[c] = Mmat
row_err = max(abs(M.sum(axis=1) - 1.0).max() for M in mats.values())
cell_ok = all(abs(mats[c][1, 2]/(1.0 - STEP1_D) - p0b(30.0, 'block128', c, 1.0)) <= 1e-12
              for c in (38.0, 50.0))
eta_scale_ok = max(abs(m_base(c, s, e)*e/m_base(c, s, 1.0) - 1.0)
                   for s in SIGMAS for c in C_Q for e in ETAS) <= 1e-12
j7 = (q_arg_ok and mb_arg_ok and mk_arg_ok and id_q <= 1e-12 and id_kb <= 1e-12
      and row_err <= 1e-12 and cell_ok and eta_scale_ok
      and all(m_known_ref[(s, n, c, e)] >= m_base(c, s, e)
              for s in SIGMAS for n, _, _ in FAMS
              for c in C_Q for e in ETAS))
report('J7 四维恒等式：q* 峰与预算谷同在 c*、恒等式精确、3x3 行和=1', j7,
       'argmax q/argmin Mbase/argmin Mknown %s/%s/%s; id %.1e/%.1e; rowsum %.1e; eta scale %s'
       % (str(q_arg_ok), str(mb_arg_ok), str(mk_arg_ok), id_q, id_kb,
          row_err, str(eta_scale_ok)))

print('=== J8 half-sample stability ===')
def ahalf(s, n, c, e):
    h0, h1 = alpha[s][n][c]['half'][e]
    a = alpha[s][n][c]['eta'][e]['pwt']
    return abs(h0['pwt']/h1['pwt'] - 1.0)

def bhalf(s, n, c, e):
    h0, h1 = beta[s][n][c]['half'][e]
    return abs(h0/h1 - 1.0)

ha = [ahalf(10.0, 'block128', 0.0, 1.0), ahalf(30.0, 'block32', 38.0, 1.0),
      ahalf(30.0, 'ar200', 50.0, 1.0)]
hb = [bhalf(30.0, 'block128', 38.0, 1.0), bhalf(10.0, 'block128', 50.0, 1.0),
      bhalf(10.0, 'block128', 18.0, 1.0)]
j8 = max(ha) <= 0.10 and max(hb) <= 0.15
report('J8 协议稳定性：前后半样本相对差 甲 <=10%、乙 <=15%', j8,
       '甲 %.2f/%.2f/%.2f%%; 乙 %.2f/%.2f/%.2f%%'
       % tuple([100*x for x in ha] + [100*x for x in hb]))

# ================= save json =================
def pack_alpha_res(res):
    out = {}
    for c in C_Q:
        out[str(c)] = {
            'eta': {str(e): res[c]['eta'][e] for e in ETAS},
            'meanK': res[c]['meanK'], 'm2': res[c]['m2'],
            'half': {str(e): [res[c]['half'][e][0], res[c]['half'][e][1]]
                     for e in ETAS},
        }
    return out

def pack_beta_res(res):
    out = {}
    for c in C_Q:
        out[str(c)] = {
            'meanK': res[c]['meanK'], 'pB': res[c]['pB'],
            'eta': {str(e): res[c]['eta'][e] for e in ETAS},
            'half': {str(e): list(res[c]['half'][e]) for e in ETAS},
        }
    return out

tab4d = {}
for s in SIGMAS:
    for n, _, _ in FAMS:
        for c in C_Q:
            for e in ETAS:
                key = '%s|%s|%s|%s' % (int(s), n, c, e)
                tab4d[key] = {
                    'p_w': pw_at(c, s), 'p_B': pb_at(c, s),
                    'rho_u': rho_u[(s, n, c, e)],
                    'q_u': q_u[(s, n, c, e)],
                    'M_base': m_base(c, s, e),
                    'err0': err0[(s, n, c, e)],
                    'known5': err_known5[(s, n, c, e)],
                    'known100': err_known100[(s, n, c, e)],
                    'known_at_u': err_known_at_u[(s, n, c, e)],
                    'M_known_fixed_qref': m_known_ref[(s, n, c, e)],
                    'err_known_fixed_qref': err_known_ref[(s, n, c, e)],
                    'P0_beta': p0b(s, n, c, e),
                }
out = {
    'M_ALPHA': M_ALPHA, 'M_BETA': M_BETA, 'C_Q': C_Q, 'CSTAR': CSTAR,
    'pw_anchors': {'p_w10': pw10, 'p_w30': pw30, 'p_w30c38': pw30c38,
                   'p_B10': pb10, 'p_B30': pb30},
    'q_ref': {str(k): v for k, v in q_ref.items()},
    'table4d': tab4d,
    'alpha': {str(s): {n: pack_alpha_res(alpha[s][n]) for n, _, _ in FAMS} for s in SIGMAS},
    'beta': {str(s): {n: pack_beta_res(beta[s][n]) for n, _, _ in FAMS} for s in SIGMAS},
    'criteria': [dict(tag=t, ok=ok, detail=d) for t, ok, d in RESULTS],
}
with open('_p2198_results.json', 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

# ================= figure =================
os.makedirs('验证脚本/images', exist_ok=True)
fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2))
cols = {10.0: '#4C72B0', 30.0: '#DD8452'}
ax = axes[0, 0]
for s in SIGMAS:
    y = [q_iid[(s, c, 1.0)]*1e6 for c in C_Q]
    ax.plot(C_Q, y, 'o-', color=cols[s], lw=1.8, label='q* iid eta=1 sigma=%d' % int(s))
    cs = CSTAR[s]
    ax.axvline(cs, color=cols[s], ls=':', lw=1.0)
ax.set_xlabel('c (step)')
ax.set_ylabel('q* (1e-6 per candidate)')
ax.set_title('unknown-q zero-event threshold v.s. window')
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

ax = axes[0, 1]
for s in SIGMAS:
    yb = [m_base(c, s, 1.0) for c in C_Q]
    yk = [m_known_ref[(s, 'iid', c, 1.0)] for c in C_Q]
    ax.plot(C_Q, yb, 'o-', color=cols[s], lw=1.8, label='M_base eta=1 sigma=%d' % int(s))
    ax.plot(C_Q, yk, 's--', color=cols[s], lw=1.2, label='M_known fixed qref sigma=%d' % int(s))
ax.set_xlabel('c (step)')
ax.set_ylabel('measurements')
ax.set_title('budget v.s. window; valley at c*=18/38')
ax.legend(fontsize=7)
ax.grid(alpha=0.25)

ax = axes[1, 0]
for s in SIGMAS:
    for e, ls in ((1.0, '-'), (0.1, '--')):
        y = [max(p0b(s, 'block128', c, e), 1e-8) for c in C_Q]
        ax.semilogy(C_Q, y, 'o' + ls, color=cols[s], lw=1.6,
                    label='block128 sigma=%d eta=%.1f' % (int(s), e))
ax.set_xlabel('c (step)')
ax.set_ylabel('P(0 | beta)')
ax.set_title('beta zero-event probability: c=50 suppresses block clustering')
ax.legend(fontsize=7)
ax.grid(alpha=0.25, which='both')

ax = axes[1, 1]
rho_grid = np.array([1e-4, 1e-3, 0.0046846, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0])
pwn = pw_at(18.0, 10.0)
pwt = pwt_at(10.0, 'iid', 18.0, 1.0)
eu = [tree_err_c(pwt, pwn, r, False)[0]*100 for r in rho_grid]
ek = [tree_err_c(pwt, pwn, r, True)[0]*100 for r in rho_grid]
ax.semilogx(rho_grid, eu, 'o-', color='#C44E52', lw=1.6, label='unknown zero-event')
ax.semilogx(rho_grid, ek, 's-', color='#55A868', lw=1.6, label='known count compare')
ax.axhline(2.0, color='k', ls=':', lw=1.0)
ax.set_xlabel('rho = q / (eta p_w)')
ax.set_ylabel('total misclassification (%)')
ax.set_title('q policy at sigma=10 c=18 iid: known stays below 2%')
ax.legend(fontsize=8)
ax.grid(alpha=0.25, which='both')
fig.tight_layout()
fig.savefig('验证脚本/images/p2198_o2_window_background_quad.png', dpi=160)
print('saved figure p2198_o2_window_background_quad.png')
print('criteria %d/%d' % (sum(1 for _, ok, _ in RESULTS if ok), len(RESULTS)))
