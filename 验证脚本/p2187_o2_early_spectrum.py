# -*- coding: utf-8 -*-
r"""p2187_o2_early_spectrum.py

判据第 2187 号：P4-6 判决侧 O2 早窗相关噪声谱——
p_w(谱型)/p_B(谱型) 重标、零事件簇聚、背景阈值与整树误差复核。

背景：第 2168 号给 O2 早窗 [c,c+T_early]（名义 sigma_t=10、c=18 拍、
T_early=0.05 拍）与单站早事件率 p_w=9/22443（实为 2168 号
p_window(18,10)=4.010e-4）及乙早事件率 p_B=0.0375/256（第 2170 号
MC）；第 2179 号把 p_w、p_B 当固定名义值并入两步树；第 2184 号只把
谱型扫进 Step1，O2 早窗仍取 iid 名义值。本轮把与第 2165/2170/2184 号
同口径的十类相关噪声谱（iid、AR xi=3/20/50/200/3000、幂律 beta=1/1.5、
块状 b=32/128；噪声按真序事件序号生成再赋给各站）加进 O2 单测 256 站
的早窗扫描，sigma_t=10 与 30 两档：

  1) 解析卷积复算单事件均值 Archive p_w(sigma) 与乙 p_B(sigma)；
  2) MC 验证均值谱不变性（期望线性，只依边际 sigma前来 sigma_t）；
  3) 用条件阶乘矩/条件区间并集精确算甲、乙的零事件概率 P0 与有效早窗率
     p_w_eff=-ln P0|甲(over N_sig)/N_sig；
  4) 复核未知 q 2% 背景阈值 r*=q/p_w_eff 与整树误差/3x3 混淆矩阵
     （Step1 固定第 2179 号 iid sigma=10 标定 d=0.98775/a=0.00275/
     c=0.00375，只隔离 O2 步的谱型修正；Step1 谱型账见第 2184 号）。

判据先立（J1 至 J8）：
  J1 冒烟/复现：p_w(10) 与 9/22443 相对差 <0.2%；p_B(10) 与
     0.0375/256 相对差 <10%；iid 甲 P0_total 与 (1-p_w)^N_sig 相对差
     <8%；iid 乙 P0_total in[0.02,0.07]（sigma=10）。
  J2 均值谱不变性：每档 sigma，十谱型 MC 平均早事件数 meanK 相对解析
     256*p_w(或 256*p_B) 偏差 <=3%（甲）/<=2%（乙）；p_B(30)/p_B(10)
     in[1.03,1.12]（sigma=30 边际增益）。
  J3 甲零事件有效早窗率表（十谱型 x 两 sigma）：sigma=10 十谱型
     |p_w_eff/p_w-1|<=0.04；sigma=30 <=0.08；且 sigma=30 时
     ar200/block32 的 p_w_eff <=0.98*p_w、iid 在 ±0.02 内。
  J4 乙零事件簇聚表：两档 sigma 下 block32/block128 的 P0乙(over
     M2=87.7 次测量) >=5x iid；ar3000 >=1.25x iid；sigma=10 block
     P0乙>=0.25；iid P0乙 sigma=10 in[0.025,0.065]、sigma=30
     in[0.018,0.045]。
  J5 丙边界泄漏：sigma=30、c=18、T_early=0.05 时丙 t_win=4040.61
     距窗上沿远超 2sigma（~134 倍），高斯泄漏上界 <1e-100。
  J6 背景阈值复核（sigma=10，十谱型，Step1 固定 2179）：iid 未知 q
     2% 阈值 r* in[0.004,0.0055]；十谱型 |r*/r*_iid-1|<=0.10。
  J7 整树与 3x3 复核（sigma=10）：iid 总误分类 in[0.004,0.008]；
     十谱型总误分类与 iid 差 <=0.001；3x3 每行和=1（差<=1e-12），
     乙漏检后判丙概率=P0乙；同 rho=5 已知 q 的 O2/整树误差与 iid
     差 <=0.001 且总误差 <=0.02。
  J8 协议稳定性：甲/乙零事件率的前后半样本相对差：甲 block32(s10)
     与 ar200(s30) <=0.03；乙 block128(s10) <=0.05；奇数/偶数结果
     不翻判。

可逆性等级：判据稳健（解析卷积 + 精确阶乘矩/区间并集条件计算 +
高统计 MC 前后半样本稳定；结论只用均值线性不变与零事件簇聚）。

边界：模型内 L=16、T_early=0.05、t_win=4040.61、c=18、sigma_t=10/30
两档；十谱型为第 2184 号同族代表；噪声按真序事件序号赋给 256 站、
每测量重新抽样，跨测量独立；甲单站独立指数、乙单种子+距离线性斜率
a=3（随机种子站）、丙 t_win 平移指数；O2 只看早窗是否见零（效率 eta
只缩预算的假设未在本轮与谱型联合扫描）；Step1 固定第 2179 号 iid
sigma=10 标定，Step1 谱型区分见第 2184 号；模型单位、无真实装置；
不判哪一候选为真。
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
FAMS = [('iid', 'iid', None), ('ar3', 'ar', 3.0), ('ar20', 'ar', 20.0),
        ('ar50', 'ar', 50.0), ('ar200', 'ar', 200.0), ('ar3000', 'ar', 3000.0),
        ('pow1', 'pow', 1.0), ('pow15', 'pow', 1.5),
        ('block32', 'block', 32), ('block128', 'block', 128)]
M_ALPHA = 500000
M_BETA = 100000
CHUNK = 20000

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


# ================= J1: exact anchors + smoke =================
print('=== J1 冒烟/复现 ===')
pw10 = p_w_exact(10.0)
pw30 = p_w_exact(30.0)
pb10 = p_b_exact(10.0)
pb30 = p_b_exact(30.0)
print('exact p_w10 %.8e (9/N %.8e); p_w30 %.8e'
      % (pw10, P_W_NOM, pw30))
print('exact p_B10 %.8e (nom %.8e); p_B30 %.8e; ratio %.4f'
      % (pb10, P_B_NOM, pb30, pb30/pb10))

# ================= J2..J8 scans =================
alpha = {s: {} for s in SIGMAS}
beta = {s: {} for s in SIGMAS}
for si, sigma in enumerate(SIGMAS):
    for fi, (name, kind, param) in enumerate(FAMS):
        seed_a = SEED + 10000*(si+1) + 100*fi
        alpha[sigma][name] = alpha_stats(kind, param, sigma, M_ALPHA, seed_a)
        seed_b = SEED + 50000 + 10000*(si+1) + 100*fi
        beta[sigma][name] = beta_stats(kind, param, sigma, M_BETA, seed_b)
        a = alpha[sigma][name]
        b = beta[sigma][name]
        print('s%-2d %-9s a:meanK %.4f pweff %.5e rel %+.2f%% | b:meanK %.4f pB %.4e P0meas %.5f P0tot %.4f'
              % (sigma, name, a['meanK'], a['pweff'],
                 (a['pweff']/p_w_exact(sigma)-1.0)*100.0,
                 b['meanK'], b['pB'], b['p0meas'], b['p0tot']))

# J1 final
ai0 = alpha[10.0]['iid']
p0_iid_exact = (1.0 - pw10)**N_SIG
j1 = (abs(pw10/P_W_NOM - 1.0) < 0.002
      and abs(pb10/P_B_NOM - 1.0) < 0.10
      and abs(ai0['p0tot']/p0_iid_exact - 1.0) < 0.08
      and 0.02 <= beta[10.0]['iid']['p0tot'] <= 0.07)
report('J1 冒烟/复现：p_w/p_B 解析复现与 iid 零事件锚', j1,
       'p_w10 rel %.3f%%；p_B10 rel %.2f%%；甲 iid P0 %.4e 对 (1-p_w)^N %.4e（rel %+.2f%%）；乙 iid P0 %.4f'
       % ((pw10/P_W_NOM-1)*100, (pb10/P_B_NOM-1)*100, ai0['p0tot'],
          p0_iid_exact, (ai0['p0tot']/p0_iid_exact-1)*100,
          beta[10.0]['iid']['p0tot']))

# J2 mean invariance
mean_dev_a = max(abs(alpha[s][n]['meanK']/(256.0*p_w_exact(s)) - 1.0)
                 for s in SIGMAS for n, _, _ in FAMS)
mean_dev_b = max(abs(beta[s][n]['meanK']/(256.0*p_b_exact(s)) - 1.0)
                 for s in SIGMAS for n, _, _ in FAMS)
ratio_pb = pb30/pb10
j2 = mean_dev_a <= 0.03 and mean_dev_b <= 0.02 and 1.03 <= ratio_pb <= 1.12
report('J2 均值谱不变性：十谱型 x 两档 meanK 与解析差', j2,
       '甲 max|rel| %.2f%%（<=3%%）；乙 max|rel| %.2f%%（<=2%%）；p_B30/p_B10 %.4f'
       % (mean_dev_a*100, mean_dev_b*100, ratio_pb))

# J3 alpha effective rate table
dev_a10 = {n: alpha[10.0][n]['pweff']/pw10 - 1.0 for n, _, _ in FAMS}
dev_a30 = {n: alpha[30.0][n]['pweff']/pw30 - 1.0 for n, _, _ in FAMS}
j3 = (max(abs(v) for v in dev_a10.values()) <= 0.04
      and max(abs(v) for v in dev_a30.values()) <= 0.08
      and dev_a30['ar200'] <= -0.02 and dev_a30['block32'] <= -0.02
      and abs(dev_a30['iid']) <= 0.02)
report('J3 甲零事件有效早窗率表：sigma10 <=4%、sigma30 <=8% 且 ar200/block32 下移', j3,
       's10: ' + ' '.join('%s%+.1f%%' % (n, v*100) for n, v in dev_a10.items())
       + ' | s30: ' + ' '.join('%s%+.1f%%' % (n, v*100) for n, v in dev_a30.items()))

# J4 beta zero-event clustering
b10i = beta[10.0]['iid']['p0tot']
b30i = beta[30.0]['iid']['p0tot']
b10 = beta[10.0]
b30 = beta[30.0]
j4 = (b10['block32']['p0tot'] >= 5.0*b10i and b10['block128']['p0tot'] >= 5.0*b10i
      and b30['block32']['p0tot'] >= 5.0*b30i and b30['block128']['p0tot'] >= 5.0*b30i
      and b10['ar3000']['p0tot'] >= 1.25*b10i and b30['ar3000']['p0tot'] >= 1.25*b30i
      and b10['block32']['p0tot'] >= 0.25
      and 0.025 <= b10i <= 0.065 and 0.018 <= b30i <= 0.045)
report('J4 乙零事件簇聚：block >=5x iid、ar3000 >=1.25x、P0 区间', j4,
       's10: iid %.4f block32 %.4f(x%.1f) block128 %.4f(x%.1f) ar3000 %.4f(x%.2f)'
       % (b10i, b10['block32']['p0tot'], b10['block32']['p0tot']/b10i,
          b10['block128']['p0tot'], b10['block128']['p0tot']/b10i,
          b10['ar3000']['p0tot'], b10['ar3000']['p0tot']/b10i)
       + ' | s30: iid %.4f block32 %.4f(x%.1f) block128 %.4f(x%.1f) ar3000 %.4f(x%.2f)'
       % (b30i, b30['block32']['p0tot'], b30['block32']['p0tot']/b30i,
          b30['block128']['p0tot'], b30['block128']['p0tot']/b30i,
          b30['ar3000']['p0tot'], b30['ar3000']['p0tot']/b30i))

# J5 丙 leakage bound
z_leak = (C_WIN + T_EARLY - T_WIN)/30.0
leak_bound = float(ndtr(z_leak))
j5 = leak_bound < 1e-100
report('J5 丙边界泄漏：窗上沿距 t_win 远超 2sigma，高斯泄漏上界 <1e-100', j5,
       'z=%.1f，上界 %.3e' % (z_leak, leak_bound))

# J6 background threshold sigma=10
rstar = {}
for name, _, _ in FAMS:
    rstar[name] = solve_rho_star(alpha[10.0][name]['pweff'])
r0 = rstar['iid']
j6 = (0.004 <= r0 <= 0.0055
      and all(abs(rstar[n]/r0 - 1.0) <= 0.10 for n, _, _ in FAMS))
report('J6 背景阈值复核（sigma10）：iid r* 区间与十谱型偏移 <=10%', j6,
       'iid r*=%.5f；' % r0
       + ' '.join('%s%+.1f%%' % (n, (rstar[n]/r0-1)*100) for n, _, _ in FAMS))

# J7 tree and 3x3
err10 = {}
eA10 = {}
eC10 = {}
for name, _, _ in FAMS:
    err, eA, eC, _ = tree_err(alpha[10.0][name]['pweff'], 0.0)
    err10[name] = err
    eA10[name] = eA
    eC10[name] = eC
err_iid = err10['iid']
known_err = {}
for name, _, _ in FAMS:
    ke, _, _, _ = tree_err(alpha[10.0][name]['pweff'], 5.0, known=True)
    known_err[name] = ke
# 3x3 matrix for iid/block128/pow15 at q=0, using P0_beta_total from J4
mats = {}
for name, _, _ in FAMS:
    if name not in ('iid', 'block128', 'pow15'):
        continue
    a_ = STEP1_A
    c_ = STEP1_C
    d_ = STEP1_D
    eA = eA10[name]
    eC = eC10[name]
    p0y = beta[10.0][name]['p0tot']
    M = np.zeros((3, 3))
    M[0, 1] = a_
    M[0, 2] = (1.0 - a_)*eA
    M[0, 0] = 1.0 - M[0, 1] - M[0, 2]
    M[1, 1] = d_
    M[1, 2] = (1.0 - d_)*p0y
    M[1, 0] = 1.0 - M[1, 1] - M[1, 2]
    M[2, 1] = c_
    M[2, 0] = (1.0 - c_)*eC
    M[2, 2] = 1.0 - M[2, 1] - M[2, 0]
    mats[name] = M
row_err = max(abs(M.sum(axis=1) - 1.0).max() for M in mats.values())
cell_ok = abs(mats['block128'][1, 2]/(1.0 - STEP1_D)
              - beta[10.0]['block128']['p0tot']) <= 1e-12
j7 = (0.004 <= err_iid <= 0.008
      and all(abs(err10[n] - err_iid) <= 0.001 for n, _, _ in FAMS)
      and row_err <= 1e-12
      and all(abs(known_err[n] - known_err['iid']) <= 0.001 for n, _, _ in FAMS)
      and known_err['iid'] <= 0.02 and cell_ok)
report('J7 整树与 3x3 复核（sigma10）：总误差谱间差 <=0.001、行和=1、乙判丙=P0乙', j7,
       'iid err %.5f；max|谱-iid| %.2e；rowsum差 %.1e；known rho5 iid %.5f max差 %.2e；block乙判丙 %.3f'
       % (err_iid, max(abs(err10[n]-err_iid) for n, _, _ in FAMS), row_err,
          known_err['iid'], max(abs(known_err[n]-known_err['iid']) for n, _, _ in FAMS),
          mats['block128'][1, 2]))

# J8 protocol stability (half split)
def rel_half_alpha(sigma, name):
    h = alpha[sigma][name]['half']
    return abs(h[0]['pweff'] - h[1]['pweff'])/alpha[sigma][name]['pweff']

def rel_half_beta(sigma, name):
    h = beta[sigma][name]['half']
    return abs(h[0]['p0tot'] - h[1]['p0tot'])/beta[sigma][name]['p0tot']

ha1 = rel_half_alpha(10.0, 'block32')
ha2 = rel_half_alpha(30.0, 'ar200')
hb1 = rel_half_beta(10.0, 'block128')
j8 = ha1 <= 0.03 and ha2 <= 0.03 and hb1 <= 0.05
report('J8 协议稳定性：前后半样本 p_w_eff/P0乙 相对差', j8,
       '甲 block32 s10 %.2f%%、ar200 s30 %.2f%%（<=3%%）；乙 block128 s10 %.2f%%（<=5%%）'
       % (ha1*100, ha2*100, hb1*100))

# ================= save =================
out = {
    'M_ALPHA': M_ALPHA, 'M_BETA': M_BETA,
    'exact': {
        'p_w10': pw10, 'p_w30': pw30, 'p_B10': pb10, 'p_B30': pb30,
        'p_w_nom': P_W_NOM, 'p_B_nom': P_B_NOM,
        'p0_iid_exact_s10': p0_iid_exact,
    },
    'alpha': {str(s): {n: {k: v for k, v in alpha[s][n].items() if k != 'half'}
                       for n, _, _ in FAMS} for s in SIGMAS},
    'beta': {str(s): {n: {k: v for k, v in beta[s][n].items() if k != 'half'}
                      for n, _, _ in FAMS} for s in SIGMAS},
    'rho_star_s10': rstar,
    'err10': err10,
    'known_err_rho5_s10': known_err,
    'mats_s10': {n: M.tolist() for n, M in mats.items()},
    'criteria': [dict(tag=t, ok=ok, detail=d) for t, ok, d in RESULTS],
}
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '_p2187_results.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

# ================= figure =================
os.makedirs('验证脚本/images', exist_ok=True)
fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.0))
names = [n for n, _, _ in FAMS]
x = np.arange(len(names))
ax = axes[0, 0]
ax.axhline(1.0, color='0.5', lw=0.8)
ax.plot(x, [alpha[10.0][n]['pweff']/pw10 for n in names], 'o-', label=r'$\sigma_t=10$')
ax.plot(x, [alpha[30.0][n]['pweff']/pw30 for n in names], 's-', label=r'$\sigma_t=30$')
ax.set_xticks(x); ax.set_xticklabels(names, rotation=45, ha='right')
ax.set_ylabel(r'$p_w^{\rm eff}/p_w$')
ax.set_title('甲：零事件有效早窗率（谱型表）')
ax.legend(fontsize=8)
ax = axes[0, 1]
ax.bar(x - 0.18, [beta[10.0][n]['p0tot'] for n in names], width=0.36, label=r'$\sigma_t=10$')
ax.bar(x + 0.18, [beta[30.0][n]['p0tot'] for n in names], width=0.36, label=r'$\sigma_t=30$')
ax.set_yscale('log')
ax.set_xticks(x); ax.set_xticklabels(names, rotation=45, ha='right')
ax.set_ylabel('P(0 | 乙), M2=87.7 次测量')
ax.set_title('乙：早窗零事件概率（簇聚）')
ax.legend(fontsize=8)
ax = axes[1, 0]
ax.plot(x, [rstar[n]/r0 for n in names], 'D-', color='#C44E52')
ax.axhline(1.0, color='0.5', lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(names, rotation=45, ha='right')
ax.set_ylabel(r'$r^*_{\rm fam}/r^*_{\rm iid}$')
ax.set_title('未知背景 2% 阈值相对 iid (sigma=10)')
ax = axes[1, 1]
ax.plot(x, [err10[n] for n in names], 'o-', label='未知 q=0 整树误分类')
ax.plot(x, [known_err[n] for n in names], 's-', label='已知 q rho=5 整树误分类')
ax.set_xticks(x); ax.set_xticklabels(names, rotation=45, ha='right')
ax.set_ylabel('整树总误分类')
ax.set_title('整树误差复核（Step1 取第 2179 号名义）')
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig('验证脚本/images/p2187_o2_early_spectrum.png', dpi=150)
plt.close(fig)

npass = sum(1 for _, ok, _ in RESULTS if ok)
print('=== 汇总：%d/%d 通过 ===' % (npass, len(RESULTS)))
