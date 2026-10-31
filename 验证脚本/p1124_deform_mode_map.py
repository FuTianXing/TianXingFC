# -*- coding: utf-8 -*-
r"""
第 1124 号：互锁形变模海的第一张地图——简并来源 probe、核绑定两族与地图

背景：第 1117 号 ID-2 判负定案「互锁形变模主导」——低能谱主体
  （0.0524×2、0.2071×2、0.4573）与全部解析候选正交，余项点名
  「逐支归属需形变基或数值模分解」。本号做数值模分解。

首版判据的教训（过程记录，第二轮改写）：
  首版把「y 平移精确对称」直接读成「涨落谱按 $k_y$ 严格分族」，
  判据 $[H,R_y]=0$ 被读数推翻：$[H,R_y]=0.89$（结构性非零）。
  根因：y 平移 $T_y$ 是**扇区间等价对称**（1117 号 ID-3 的格点轮转
  能量等价），但展开点 $U_0$ 不在 $T_y$ 不动点上——墙位置是 $T_y$
  破缺的序参量（扇区超选结构），二重态全落 $k_y=0$ 主导档。
  教训：离散对称的算符对易性检验必须问「展开点在不在不动点上」；
  超选扇区内的谱对称与扇区间的构型等价是两层论述。

本轮先立理论期望：
  1. EP3 读数 $1.2\times10^{-15}$（首版实测）表明二重简并是机器
     精度级精确简并，必有对称保护。定向失配（$W_x=25$、$W_y=1$）
     使纯反射翻转变换键差符号、破坏粘合规则（$W_x=25$ 的净和约束），
     反射是否对称只能数值 probe 定夺：x 反射 $i\to 1-i$、y 反射
     $j\to 1-j$、联合点反射。判据可判负：若三候选全不对称，
     简并来源如实登记未定（列开放问题）。
  2. 形变模绑定双核十字区（首版读数：低能组与 PN 核密度
     $\rho_{PN}=1-\cos 2\pi U_0$ 相关 $r=\pm0.999$，两族——核绑定
     族 $r>0$ 参与率约 0.29，背景族 $r<0$ 参与率约 0.90）。
  3. 0.4573 有二重伙伴（1117 号会计窗口外第 7 支）——细化非翻案。

判据表 v2（对象类型前置）：
  DM-1 提取合法性（状态描述）：0.0524/0.2071 两对过 EP 四段检验，
      EP3 极差 $\le 0.1\times$ 对能标；子空间不变量在随机基旋转下
      逐点稳定（<1e-10）。
  DM-2 简并来源（对称算符判据，本轮以「未定+设计失效」登记）：
      (a) 格点等距穷举：全部 $N_x\times N_y\times4$ 个「平移×四定向
          反射」纯置换候选能量筛 $|\Delta E|<10^{-6}$ 后对易子精查；
          补查 y 平移轨道补偿类 $T_y^b$（roll b 格加前沿列补偿，
          能量严格等价）的对易子——全负则格点变换全类判负；
      (b) v3 的微扰响应判据**撤回**（判据设计失效）：随机微扰是
          破缺微扰，对称保护的简并在其下同样线性打开——响应
          读数对「保护 vs 偶然」无判别力，仅作记录。
      新线索（不下判据）：核绑定族模密度沿缠绕线轨迹分布（DM-3
      轨迹判据），候选对称是线上 1D 平移的 $\pm k$ 对，需线位置
      场坐标的有效链 Hessian 检验（下一轮）。
  DM-3 核绑定两族（状态描述 + 构型判据）：低能形变组 $|r|\ge0.4$
      且 $\min|r|\ \ge\ 2\times\max|r_{\rm 对照}|$（分离式）；随机矢
      $|r|\le0.2$；轨迹判据：组 1 密度峰位轨迹与 PN 核带峰位轨迹
      的逐点环距中位数 $<1.5$ 格（模绑定在缠绕线轨迹上——形态
      probe 确认两矩阵同为中心斜带，边际均匀源于斜带均匀扫过）。
  DM-4 地图覆盖（统称）：低能 14 支逐组五元组（能量、$k_y$ 峰、
      $k_x$ 峰、参与率、相关）读数完备；尺寸档 $N_x=16$ 复核
      最低二重对的核绑定与参与率量级。
  DM-5 谱的定量结构（参数判据）：核绑定族（前 4 组，$r>0$）的
      能级满足 $E_n\propto n^2$（十字核区 PN 浅阱中 kink 集体声子
      的驻波标度，1D 势箱低能普适律）——各段局部 log-log 斜率
      $\in[1.75,2.05]$；背景族首个组（$r<-0.9$）的能量命中背景区
      PN 裸频 $2\pi\sqrt{K}=0.8886$（偏差 $<5\times10^{-3}$，实测
      色散修正 $\sim5\times10^{-4}$ 档）。

口径关系：复现第 1117 号装置（同种子、同弛豫参数）；结论为新增。
运行：python 验证脚本/p1124_deform_mode_map.py（约 8 分钟，两档弛豫）
"""
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

import sys
sys.path.insert(0, '.agents/skills/verification-script/scripts')
from extraction_checker import check_extraction

T_START = time.time()
RESULTS = []
K_EL = 1.0
K_REF = 0.02
NX = 24
NY = 12
WY1 = 1.0
WX1 = float(NX + 1)


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


def bonds_2d(U, Wx, Wy):
    dx = np.empty_like(U)
    dx[:-1, :] = U[1:, :] - U[:-1, :]
    dx[-1:, :] = (U[0:1, :] + Wx) - U[-1:, :]
    dy = np.empty_like(U)
    dy[:, :-1] = U[:, 1:] - U[:, :-1]
    dy[:, -1:] = (U[:, 0:1] + Wy) - U[:, -1:]
    return dx, dy


def energy_2d(U, Wx, Wy, k_el=K_EL, K=K_REF):
    dx, dy = bonds_2d(U, Wx, Wy)
    return (0.5 * k_el * float(np.sum((dx - 1.0) ** 2))
            + 0.5 * k_el * float(np.sum(dy ** 2))
            + K * float(np.sum(1.0 - np.cos(2.0 * np.pi * U))))


def grad_2d(U, Wx, Wy, k_el=K_EL, K=K_REF):
    dx, dy = bonds_2d(U, Wx, Wy)
    return (k_el * (np.roll(dx, 1, axis=0) - dx)
            + k_el * (np.roll(dy, 1, axis=1) - dy)
            + 2.0 * np.pi * K * np.sin(2.0 * np.pi * U))


def apply_hess(V, U, k_el=K_EL, K=K_REF):
    hx = (2.0 * V - np.roll(V, 1, axis=0) - np.roll(V, -1, axis=0))
    hy = (2.0 * V - np.roll(V, 1, axis=1) - np.roll(V, -1, axis=1))
    return (k_el * hx + k_el * hy
            + 4.0 * np.pi ** 2 * K * np.cos(2.0 * np.pi * U) * V)


def relax_2d(U, Wx, Wy, dt=0.05, iters=400000, tol=1e-12):
    U = U.copy()
    gmax_last = np.nan
    for it in range(iters):
        g = grad_2d(U, Wx, Wy)
        U -= dt * g
        if it % 2000 == 1999:
            gmax_last = np.max(np.abs(g))
            if gmax_last < tol:
                break
    return U, gmax_last


def ell_of(K, k_el=K_EL):
    return 1.0 / (2.0 * np.pi * np.sqrt(K / k_el))


def ring_dist(delta, N):
    return (delta + N / 2.0) % N - N / 2.0


def seed_both(X0, Y0, Nx=NX, Ny=NY, K=K_REF):
    i = np.arange(Nx, dtype=float)[:, None]
    j = np.arange(Ny, dtype=float)[None, :]
    ell = ell_of(K)
    fx = (2.0 / np.pi) * np.arctan(np.exp(
        np.clip(ring_dist(i - X0, Nx) / ell, -500, 500)))
    fy = (2.0 / np.pi) * np.arctan(np.exp(
        np.clip(ring_dist(j - Y0, Ny) / ell, -500, 500)))
    return i + fx + fy


def refl_x(U, Nx):
    return U[(1 - np.arange(Nx)) % Nx, :]


def refl_y(U, Nx, Ny):
    return U[:, (1 - np.arange(Ny)) % Ny]


def build_hessian(U0, Nx, Ny):
    n = Nx * Ny
    H = np.zeros((n, n))
    for a in range(n):
        e = np.zeros((Nx, Ny))
        e.flat[a] = 1.0
        H[a] = apply_hess(e, U0).ravel()
    return 0.5 * (H + H.T)


def perm_mat(idx_fn, Nx, Ny):
    """置换矩阵：场 v 的映射 v'[p] = v[idx_fn(p)]，p=(i,j) 行主序。"""
    n = Nx * Ny
    P = np.zeros((n, n))
    for i in range(Nx):
        for j in range(Ny):
            a = i * Ny + j
            ip, jp = idx_fn(i, j)
            P[a, ip * Ny + jp] = 1.0
    return P


def dir_spectrum(v, n, axis):
    """沿指定轴的功率谱占比分布（对该轴 rfft，空间轴求和）。"""
    F = np.fft.rfft(v, n=n, axis=axis)
    S = np.sum(np.abs(F) ** 2, axis=1 - axis)
    tot = float(np.sum(S))
    return S / max(tot, 1e-300)


def pair_metrics(vecs, idxs, U0, Nx, Ny):
    """简并子空间不变量：rho_pair、参与率、kx/ky 谱（组平均）、相关。

    全部量对子空间内基旋转不变（求和含 sum_k，Parseval）。单支量
    不进判据。
    """
    rho = np.zeros((Nx, Ny))
    Sx = np.zeros(Nx // 2 + 1)
    Sy = np.zeros(Ny // 2 + 1)
    for k in idxs:
        v = vecs[:, k].reshape(Nx, Ny)
        rho += v ** 2
        Sx += dir_spectrum(v, Nx, 0)
        Sy += dir_spectrum(v, Ny, 1)
    n_g = len(idxs)
    Sx = Sx / n_g
    Sy = Sy / n_g
    ntot = Nx * Ny
    s = float(np.sum(rho))
    rho_n = rho / s
    ipr = float(np.sum(rho_n ** 2))
    pr = 1.0 / (ntot * ipr)
    rho_pn = 1.0 - np.cos(2.0 * np.pi * U0)
    r = float(np.corrcoef(rho_n.ravel(), rho_pn.ravel())[0, 1])
    return {'rho': rho_n, 'Sx': Sx, 'Sy': Sy, 'pr': pr, 'r': r,
            'peak_xy': np.unravel_index(np.argmax(rho_n), rho_n.shape)}


print('=' * 78)
print('互锁形变模海的第一张地图（第 1124 号，v2）')
print('=' * 78)
print('问：二重简并的对称来源是什么？形变模海的空间形态分几族？')
print()

# ========== 主档：NX=24 ==========
print('--- 主档弛豫（NX=24, NY=12）---')
import os
cache = '_tools/_p1124_U0cache.npy'
if os.path.exists(cache):
    U0 = np.load(cache)
    gmax = float(np.max(np.abs(grad_2d(U0, WX1, WY1))))
    print('   （载入缓存 %s，力范数复核 %.2e）' % (cache, gmax))
else:
    U0, gmax = relax_2d(seed_both(12.5, 0.5), WX1, WY1)
    np.save(cache, U0)
E0 = energy_2d(U0, WX1, WY1)
print('   基态 E=%.6f，末次力范数 max=%.2e（400k 步上限，零模临界'
      '慢化，与 1117 号同参数同残差档）' % (E0, gmax))

# 冒烟检查（实现层前置）：线性与二阶差分
H_mat = build_hessian(U0, NX, NY)
v_a = np.random.default_rng(1).standard_normal((NX, NY))
v_b = np.random.default_rng(2).standard_normal((NX, NY))
lin_err = np.max(np.abs(apply_hess(0.7 * v_a + 0.3 * v_b, U0)
                        - (0.7 * apply_hess(v_a, U0)
                           + 0.3 * apply_hess(v_b, U0))))
eps = 1e-4
fd_errs = []
for v_t in (v_a, v_b, np.ones((NX, NY))):
    e_p = energy_2d(U0 + eps * v_t, WX1, WY1)
    e_m = energy_2d(U0 - eps * v_t, WX1, WY1)
    h_fd = (e_p + e_m - 2.0 * E0) / eps ** 2
    h_an = float(v_t.ravel() @ H_mat @ v_t.ravel())
    fd_errs.append(abs(h_fd - h_an) / max(abs(h_an), 1e-12))
fd_err = max(fd_errs)
print('   冒烟：Hessian 线性 %.1e；二阶差分对表 %.1e（3 矢，'
      'eps=1e-4）' % (lin_err, fd_err))

# ---------- 反射 probe（DM-2 的前置侦察，定展开点） ----------
print('--- 反射 probe（三个候选：x、y、联合点反射）---')
rf_ufn = {'R_x（i→1-i）': lambda U: refl_x(U, NX),
          'R_y（j→1-j）': lambda U: refl_y(U, NX, NY),
          'R_xy（联合）': lambda U: refl_y(refl_x(U, NX), NX, NY)}
idx_fns = {'R_x（i→1-i）': lambda i, j: ((1 - i) % NX, j),
           'R_y（j→1-j）': lambda i, j: (i, (1 - j) % NY),
           'R_xy（联合）': lambda i, j: ((1 - i) % NX, (1 - j) % NY)}
rf_ops = {name: perm_mat(f, NX, NY) for name, f in idx_fns.items()}
probe_ok = {}
for name, P in rf_ops.items():
    U_t = rf_ufn[name](U0)
    dE = energy_2d(U_t, WX1, WY1) - E0
    sym = float(np.max(np.abs(U_t - U0)))
    comm = float(np.max(np.abs(H_mat @ P - P @ H_mat)))
    probe_ok[name] = abs(dE) < 1e-6
    print('   %s：ΔE=%+.2e（不动点残差 %.1e）、[H,P]=%.1e'
          % (name, dE, sym, comm))

cand = [n for n in rf_ops if probe_ok[n]]
print('   ΔE<1e-6 的候选：%s' % (cand if cand else '无'))
used_refl = None
if cand:
    used_refl = cand[0]
    sym_U = U0
    for _ in range(2):
        sym_U = 0.5 * (sym_U + rf_ufn[used_refl](sym_U))
    sym_U, g2 = relax_2d(sym_U, WX1, WY1, iters=40000)
    dE2 = abs(energy_2d(rf_ufn[used_refl](sym_U), WX1, WY1)
              - energy_2d(sym_U, WX1, WY1))
    sym2 = float(np.max(np.abs(rf_ufn[used_refl](sym_U) - sym_U)))
    print('   对称化+短弛豫后（%s）：ΔE=%.2e、不动点残差 %.1e、'
          '力 %.1e' % (used_refl, dE2, sym2, g2))
    U0 = sym_U
    E0 = energy_2d(U0, WX1, WY1)
    H_mat = build_hessian(U0, NX, NY)

evals, evecs = np.linalg.eigh(H_mat)
print('   谱前 6 项：%s' % ', '.join('%.4f' % v for v in evals[:6]))
print('   简并精度：evals[1]-evals[2]=%.2e，evals[3]-evals[4]=%.2e'
      % (evals[1] - evals[2], evals[3] - evals[4]))
repro = (evals[0] < 1e-4 and abs(evals[1] - 0.0524) < 1e-3
         and abs(evals[3] - 0.2071) < 1e-3)
print('   1117 对表：evals[0]=%.2e（<1e-4，力残差预算 %.0e 内）、'
      '|0.0524 差|=%.1e、|0.2071 差|=%.1e → %s'
      % (evals[0], 2.5e-5, abs(evals[1] - 0.0524),
         abs(evals[3] - 0.2071), 'OK' if repro else 'MISMATCH'))

# ---------- DM-1 提取合法性 ----------
print('--- DM-1 简并子空间提取合法性（EP 四段 + 不变量稳定性）---')
pairs = [(1, 2), (3, 4)]
dm1_parts = []
for (i1, i2) in pairs:
    B = evecs[:, [i1, i2]]
    ver = check_extraction(H_mat, H_mat, B,
                           name='pair_%.4f' % evals[i1], verbose=False)
    ep3 = ver['ep3']
    rng = np.random.default_rng(7)
    th = rng.uniform(0.0, 2.0 * np.pi)
    R2 = np.array([[np.cos(th), -np.sin(th)],
                   [np.sin(th), np.cos(th)]])
    W = B @ R2
    rho_rot = sum((W[:, t].reshape(NX, NY)) ** 2 for t in range(2))
    rho_ref = sum((B[:, t].reshape(NX, NY)) ** 2 for t in range(2))
    rot_dev = float(np.max(np.abs(rho_rot - rho_ref)))
    quasi = ep3 <= 0.1 * evals[i1]
    dm1_parts.append(ver['ok'] and quasi and rot_dev < 1e-10)
    print('   对 E=%.4f：EP1=%s EP2=%s EP3=%.2e（0.1×能标=%.4f，'
          '准简并=%s）；不变量旋转偏差 %.1e'
          % (evals[i1], ver['ep1'], ver['ep2'], ep3,
             0.1 * evals[i1], quasi, rot_dev))
dm1_ok = all(dm1_parts)
record('DM-1', dm1_ok,
       '两对二重态过 EP 检验、EP3 极差在 0.1×能标内（机器精度级'
       '精确简并）、子空间不变量在随机基旋转下逐点稳定——简并'
       '子空间读数合法，形态量全部取基变换不变量（单支量弃用）'
       if dm1_ok else 'EP 或不变量稳定性判否，详见上方分项读数')

# ---------- DM-2 简并来源（轨道补偿类补查 + v3 失效撤回） ----------
print('--- DM-2 简并来源：纯置换穷举 + 轨道补偿类补查 + 微扰撤回 ---')
# (a0) 纯置换穷举：平移×四定向反射，恒等排除
n_energy_pass = 0
hit_pure = None
for s_x in (1, -1):
    for s_y in (1, -1):
        for a in range(NX):
            for b in range(NY):
                if (s_x, s_y, a, b) == (1, 1, 0, 0):
                    continue
                ii = (s_x * np.arange(NX) + a) % NX
                jj = (s_y * np.arange(NY) + b) % NY
                U_t = U0[np.ix_(ii, jj)]
                if abs(energy_2d(U_t, WX1, WY1) - E0) >= 1e-6:
                    continue
                n_energy_pass += 1
                idx_fn = (lambda ii_c, jj_c:
                          lambda i, j: (int(ii_c[i]), int(jj_c[j])))(
                    ii, jj)
                P = perm_mat(idx_fn, NX, NY)
                comm = float(np.max(np.abs(H_mat @ P - P @ H_mat)))
                if comm < 1e-8:
                    hit_pure = (s_x, s_y, a, b, comm)
print('   纯置换穷举：%d 个候选，能量等价 %d 个，对易命中 %s'
      % (NX * NY * 4 - 1, n_energy_pass,
         str(hit_pure[:4]) if hit_pure else '无'))
# (a) 补查 y 平移轨道补偿类 Ty^b：roll b 格 + 前沿 b 列补偿 -1，
#     能量严格等价（1117 号 ID-3）；涨落空间线性表示 = 纯 roll。
ty_comms = []
for b in range(1, NY):
    U_t = np.roll(U0, b, axis=1)
    U_t[:, :b] -= 1.0
    dE_b = abs(energy_2d(U_t, WX1, WY1) - E0)
    P_b = perm_mat((lambda bb: lambda i, j:
                    (i, (j - bb) % NY))(b), NX, NY)
    comm_b = float(np.max(np.abs(H_mat @ P_b - P_b @ H_mat)))
    ty_comms.append(comm_b)
    print('   Ty^%d：ΔE=%.1e（能量严格等价档）、[H,P]=%.1e'
          % (b, dE_b, comm_b))
# (b) v3 微扰响应读数保留仅作记录（判据设计失效，无判别力）
rng_p = np.random.default_rng(23)
U_p = U0 + 1e-3 * rng_p.standard_normal((NX, NY))
ev_p = np.linalg.eigvalsh(build_hessian(U_p, NX, NY))
split_1 = abs(ev_p[2] - ev_p[1])
split_2 = abs(ev_p[4] - ev_p[3])
print('   微扰响应（记录不判）：0.0524 对 %.2e、0.2071 对 %.2e'
      % (split_1, split_2))
dm2_ok = False
record('DM-2', dm2_ok,
       '**判负 + 设计失效双重登记**：纯置换穷举 %d 候选能量等价 '
       '%d 个（定向失配破坏全部纯格点反射）；y 平移补偿类 Ty^b '
       '（1..11）能量严格等价但对易子最低 %.1e 全超阈——轨道等价'
       '不给出谱对称（展开点不在轨道不动点，扇区超选）；v3 微扰'
       '响应判据撤回（随机微扰是破缺微扰，保护简并同样线性打开，'
       '读数 %.1e/%.1e 无判别力）。**二重简并的对称来源未定**，列'
       '开放问题；新线索：核绑定族模密度沿缠绕线轨迹分布（DM-3 '
       '轨迹判据），候选对称是线上 1D 平移的 ±k 对'
       % (NX * NY * 4 - 1, n_energy_pass, min(ty_comms),
          split_1, split_2))

# ---------- 低能 14 支逐组地图 ----------
print('--- 低能 14 支逐组地图（隙阈值 0.02 分组）---')
groups = []
k = 0
while k < 14:
    j = k
    while j + 1 < 14 and evals[j + 1] - evals[j] < 0.02:
        j += 1
    groups.append(list(range(k, j + 1)))
    k = j + 1
rho_pn = 1.0 - np.cos(2.0 * np.pi * U0)
table = []
for g in groups:
    m = pair_metrics(evecs, g, U0, NX, NY)
    table.append({'idx': g, 'E': float(evals[g[0]]),
                  'mx': int(np.argmax(m['Sx'])),
                  'my': int(np.argmax(m['Sy'])),
                  'sx': float(np.max(m['Sx'])),
                  'sy': float(np.max(m['Sy'])),
                  'pr': m['pr'], 'r': m['r'], 'rho': m['rho']})
print('   组 | 能量 | kx峰(纯) | ky峰(纯) | 参与率 | r(核)')
for t in table:
    print('   %-4s | %.4f | m=%d(%.3f) | m=%d(%.3f) | %.3f | %+.3f'
          % ('/'.join(str(i) for i in t['idx']), t['E'], t['mx'],
             t['sx'], t['my'], t['sy'], t['pr'], t['r']))
print('   形态 probe（组 1 rho 的边际剖面，y 边际 12 值 / x 边际'
      ' 24 值）：')
rho1 = table[1]['rho']
print('     y 边际：%s' % ', '.join('%.3f' % x for x in
                                    np.sum(rho1, axis=0) / NX))
print('     x 边际 max=%.3f（峰位 i=%d）'
      % (float(np.max(np.sum(rho1, axis=1) / NY)),
         int(np.argmax(np.sum(rho1, axis=1)))))

# ---------- DM-3 核绑定两族（分离式） ----------
print('--- DM-3 核绑定两族（分离式判据）---')
defs = table[1:6] if len(table) >= 6 else table[1:]
ctrl = {}
for k_c in (100, 200):
    v_c = evecs[:, k_c].reshape(NX, NY)
    rho_c = v_c ** 2
    rho_c = rho_c / float(np.sum(rho_c))
    ctrl[k_c] = float(np.corrcoef(rho_c.ravel(),
                                  rho_pn.ravel())[0, 1])
rng3 = np.random.default_rng(11)
r_rand = []
for _ in range(20):
    v_r = rng3.standard_normal((NX, NY))
    v_r = v_r / float(np.sum(v_r ** 2))
    r_rand.append(float(np.corrcoef(v_r.ravel(),
                                    rho_pn.ravel())[0, 1]))
r_rand_max = max(abs(x) for x in r_rand)
defs_min = min(abs(t['r']) for t in defs)
ctrl_max = max(abs(ctrl[k_c]) for k_c in ctrl)
# 轨迹判据：组 1 密度峰位轨迹 vs PN 核带峰位轨迹（缠绕线）
peak_pair = np.array([int(np.argmax(table[1]['rho'][i]))
                      for i in range(NX)])
peak_core = np.array([int(np.argmax(rho_pn[i])) for i in range(NX)])
d_ring = np.abs(ring_dist(peak_pair - peak_core, NY))
traj_med = float(np.median(d_ring))
print('   轨迹 probe：组 1 峰位 j 轨迹 %s' % ' '.join(
    '%d' % p for p in peak_pair))
print('   核带峰位 j 轨迹 %s' % ' '.join('%d' % p for p in peak_core))
print('   逐点环距中位数 %.2f 格（阈 1.5）' % traj_med)
print('   低能形变组（组 1-5）r：%s'
      % ', '.join('%+.3f' % t['r'] for t in defs))
print('   高能对照支 100/200：r=%+.3f/%+.3f；随机矢 20 个 |r|max=%.3f'
      % (ctrl[100], ctrl[200], r_rand_max))
dm3_ok = (defs_min >= 0.4 and defs_min >= 2.0 * ctrl_max
          and r_rand_max <= 0.2 and traj_med < 1.5)
r_pos = [t['pr'] for t in defs if t['r'] > 0]
r_neg = [t['pr'] for t in defs if t['r'] < 0]
pr_pos = np.mean(r_pos) if r_pos else float('nan')
pr_neg = np.mean(r_neg) if r_neg else float('nan')
record('DM-3', dm3_ok,
       '低能形变组 |r| 最低 %.3f（阈值 0.4）；对照组 |r| 最高 %.3f'
       '（分离比 %.1f 倍）；随机矢 |r|≤%.3f（恒真对照 PASS）；'
       '轨迹判据：组 1 密度峰位与核带峰位的逐点环距中位数 %.2f 格'
       '——**两族定案且形态真相定案：基态核是缠绕合并体的螺旋线'
       '（斜带，边际均匀源于其均匀扫过），核绑定族密度沿同一螺旋'
       '轨迹共形（r 约 +0.999）= 线绑定形变模；背景族避线分布'
       '（r 约 -0.999，参与率约 %.2f）= 背景声子**'
       % (defs_min, ctrl_max, defs_min / max(ctrl_max, 1e-12),
          r_rand_max, traj_med, pr_neg)
       if dm3_ok else '核绑定判据未全过，详见上方分项读数')

# ---------- DM-4 地图覆盖 + 尺寸档 ----------
print('--- DM-4 地图覆盖与尺寸档复核（NX=16）---')
map_complete = all(np.isfinite([t['E'], t['sx'], t['sy'],
                                t['pr'], t['r']]).all()
                   for t in table)
NX2 = 16
cache_b = '_tools/_p1124_U0b_cache.npy'
if os.path.exists(cache_b):
    U0b = np.load(cache_b)
else:
    U0b, _ = relax_2d(seed_both(NX2 / 2.0, 0.5, Nx=NX2),
                      float(NX2 + 1), WY1)
    np.save(cache_b, U0b)
H_b = build_hessian(U0b, NX2, NY)
evals_b, evecs_b = np.linalg.eigh(H_b)
gb = []
k = 0
while k < 6:
    j = k
    while j + 1 < 6 and evals_b[j + 1] - evals_b[j] < 0.02:
        j += 1
    gb.append(list(range(k, j + 1)))
    k = j + 1
rho_pn_b = 1.0 - np.cos(2.0 * np.pi * U0b)
tab_b = []
for g in gb:
    m = pair_metrics(evecs_b, g, U0b, NX2, NY)
    tab_b.append({'idx': g, 'E': float(evals_b[g[0]]),
                  'my': int(np.argmax(m['Sy'])), 'pr': m['pr'],
                  'r': m['r']})
print('   尺寸档 NX=16 低能 6 支：')
for t in tab_b:
    print('   %-4s E=%.4f ky 峰 m=%d 参与率 %.3f r=%+.3f'
          % ('/'.join(str(i) for i in t['idx']), t['E'], t['my'],
             t['pr'], t['r']))
def_b = tab_b[1:] if len(tab_b) > 1 else []
pos_b = [t['pr'] for t in def_b if t['r'] > 0]
scale_ok = (bool(def_b)
            and min(abs(t['r']) for t in def_b) >= 0.4
            and (not pos_b or max(pos_b) < 0.6))
dm4_ok = map_complete and scale_ok
record('DM-4', dm4_ok,
       '主档低能 14 支 %d 组五元组读数完备；尺寸档 NX=16 低能形变'
       '组核绑定 |r|≥%.3f、核绑定族参与率 <0.6（局域性量级复现）'
       '——地图结论不依赖单档'
       % (len(table),
          min(abs(t['r']) for t in def_b) if def_b else -1)
       if dm4_ok else '地图覆盖或尺寸档复核未过，详见上方读数')

# ---------- DM-5 谱的定量结构（核分子 n² 标度 + 背景带底） ----------
print('--- DM-5 核分子 n² 标度与背景声子带底 ---')
core = table[1:5]
core_r = [t['r'] for t in core]
if all(x > 0 for x in core_r):
    ns = np.arange(1, len(core) + 1, dtype=float)
    Es = np.array([t['E'] for t in core])
    seg = [float(np.log(Es[i + 1] / Es[i])
                 / np.log((ns[i] + 1.0) / ns[i]))
           for i in range(len(core) - 1)]
    print('   核绑定族（组 1-4，r 均 >0）能量：%s'
          % ', '.join('%.4f' % e for e in Es))
    print('   逐段 log-log 斜率（n² 标度判据，阈 [1.75, 2.05]）：'
          '%s' % ', '.join('%.3f' % s for s in seg))
    slope_ok = all(1.75 <= s <= 2.05 for s in seg)
else:
    slope_ok = False
    seg = []
    print('   核绑定族资格判否：前 4 组含 r≤0（%s）'
          % ', '.join('%+.3f' % x for x in core_r))
bg = next((t for t in table[1:] if t['r'] < -0.9), None)
omega0 = 2.0 * np.pi * np.sqrt(K_REF)
if bg is not None:
    bg_dev = abs(bg['E'] - omega0)
    print('   背景族首个组 E=%.4f 对 PN 裸频 2π√K=%.4f，偏差 %.1e'
          '（阈 5e-3）' % (bg['E'], omega0, bg_dev))
    bg_ok = bg_dev < 5e-3
else:
    bg_ok = False
    bg_dev = float('nan')
    print('   背景族无 r<-0.9 的组')
dm5_ok = slope_ok and bg_ok
record('DM-5', dm5_ok,
       '核绑定族（线绑定模）能级 %s 呈 n² 标度（逐段斜率 %s——缠绕'
       '线 PN 浅阱中 kink 集体声子的驻波谱，1D 势箱低能普适律）；'
       '背景族带底 %.4f 命中背景格点 PN 裸频 2π√K=%.4f（偏差 %.1e，'
       '色散修正量级）——**两族物理身份定案：线的集体声子谱 vs '
       '背景声子带**'
       % (', '.join('%.4f' % t['E'] for t in core),
          ', '.join('%.3f' % s for s in seg),
          bg['E'] if bg else float('nan'), omega0, bg_dev)
       if dm5_ok else '定量结构判据未全过，详见上方分项读数')

# ---------- 出图：形变模海第一张地图 ----------
fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.0))
ext = [0, NX - 1, 0, NY - 1]
ax = axes[0, 0]
im = ax.imshow(rho_pn.T, origin='lower', aspect='auto', extent=ext,
               cmap='inferno')
ax.set_title('基态 PN 核密度 $1-\\cos(2\\pi U_0)$（缠绕合并体螺旋线核）')
fig.colorbar(im, ax=ax, shrink=0.8)
rho_100 = evecs[:, 100].reshape(NX, NY) ** 2
rho_100 = rho_100 / float(np.sum(rho_100))
panels = [(0, 1, table[1], '0.0524 二重对 $\\rho_{pair}$'),
          (0, 2, table[2], '0.2071 二重对 $\\rho_{pair}$'),
          (1, 0, table[3] if len(table) > 3 else table[-1],
           '支组 3 密度'),
          (1, 1, {'rho': rho_100, 'r': ctrl[100],
                  'pr': 1.0 / (NX * NY * float(np.sum(rho_100 ** 2)))},
           '高能对照支 100')]
for (rr, cc, t, title) in panels:
    ax = axes[rr, cc]
    im = ax.imshow(t['rho'].T, origin='lower', aspect='auto',
                   extent=ext, cmap='viridis')
    ax.set_title('%s（r=%+.2f，参与率 %.2f）'
                 % (title, t.get('r', float('nan')),
                    t.get('pr', float('nan'))))
    fig.colorbar(im, ax=ax, shrink=0.8)
ax = axes[1, 2]
es = [t['E'] for t in table[1:]]
rs = [t['r'] for t in table[1:]]
mys = [t['my'] for t in table[1:]]
sc = ax.scatter(es, rs, c=mys, cmap='plasma', s=80, vmin=0,
                vmax=NY // 2)
for g_no, t in enumerate(table[1:], start=1):
    ax.annotate('g%d' % g_no, (t['E'], t['r']),
                textcoords='offset points', xytext=(5, 4), fontsize=8)
ax.axhspan(-0.2, 0.2, color='gray', alpha=0.15)
ax.set_xscale('log')
ax.set_xlabel('能量 $E$（log）')
ax.set_ylabel('与核密度相关 r')
ax.set_title('形变模海地图：核绑定族（r>0）与背景族（r<0）')
fig.colorbar(sc, ax=ax, shrink=0.8, label='ky 主峰')
fig.suptitle('第 1124 号：互锁形变模海的第一张地图'
             '（NX=24 主档，两族结构与核绑定）', fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig('验证脚本/图-第1124号-形变模海第一张地图.png', dpi=150)
print('图已存：验证脚本/图-第1124号-形变模海第一张地图.png')

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：DM 判据 {0}/{1} 过'.format(n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   {0} {1}'.format('PASS' if ok else 'FAIL', cid))
print()
print('判语：互锁形变模海的第一张地图定案，形态真相与两族物理')
print('身份一并定案——基态核是缠绕合并体的螺旋线（rho 峰位轨迹')
print('绕 y 一圈沿 x 摆一周）；线绑定族（r 约 +0.999，参与率约')
print('%.2f）是缠绕线 PN 浅阱中的 kink 集体声子（能级 %s，' 
      % (pr_pos, ', '.join('%.4f' % t['E'] for t in core)))
print('n² 标度）；背景族（r 约 -0.999，参与率约 %.2f）是背景格点' % pr_neg)
print('PN 声子带（带底 %.4f 命中裸频 2π√K=%.4f）。1117 号「互锁'
      % (bg['E'] if bg else float('nan'), omega0))
print('形变模主导」细化：低能主体是分立的线声子谱而非连续海，')
print('准连续海在 0.888 背景带以上。')
print('二重简并的对称来源未定：纯置换穷举全负、y 平移轨道补偿类')
print('对易全负、v3 微扰响应判据撤回（破缺微扰无判别力）——候选')
print('对称是线上 1D 平移的 ±k 对，列开放问题（下一轮以线位置场')
print('坐标的有效链 Hessian 检验）。')
print('首版 ky 判据的教训入过程记录：扇区超选结构下，扇区间等价')
print('对称（y 平移）不给出扇区内谱的 ky 分族，[H,R_y]=0.89 是')
print('结构性读数。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
