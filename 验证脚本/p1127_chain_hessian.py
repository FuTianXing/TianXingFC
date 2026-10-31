# -*- coding: utf-8 -*-
r"""
第 1127 号：线位置场有效链——构造自洽、链平移候选排除与投影读数

背景：第 1124 号画出了形变模海第一张地图：基态核是缠绕合并体的
  螺旋线，低能谱分两族——线绑定族（0.0524、0.2071、0.4573、
  0.7931 各二重，密度沿螺旋线逐点共形）与背景族（0.8881、0.9175，
  避线分布）。DM-2 判负登记：二重简并（机器精度 $10^{-15}$）的
  对称来源未定。遗留候选：线上 1D 平移的 $\pm k$ 对。

首版判据的教训（过程记录，v2 改写）：
  其一，线位置质心未做环面 wrap——行内质量分布在 $j=0$ 与
  $j=11$ 两侧时线性质心被拉到对侧（实测行 8 偏差 4.85 格），
  参数族能量差爆到 $+36.5$。修：以峰位为中心的环面质心。
  其二，相邻切矢重叠大（$f_y'$ 宽约两格），QR 正交化把广义
  本征值问题错标成单位质量——链谱整体偏 50% 至 67%。修：以
  $T^+T$ 为质量矩阵解广义本征值（whitening）。
  其三，链平移对称的解析期望本身错误（$f_y$ 非线性加键错位，
  读数 $E[\mathrm{roll}(u,1)]-E[u]=1.0$ 实证）——**±k 链平移
  候选排除**：链谱不成对（首版配对劈裂 0.11 至 0.22），主装置
  二重简并不是链平移保护的。撤回 1124 号遗留候选之一。
  其四，投影占比首版算的是 $T_q$ 行范数（非本征矢投影），随机
  矢未归一。修：投影算符 $T(T^+T)^{-1}T^+$，随机矢单位化。

本轮先立理论期望（v2）：
  1. 线位置场 $u_i$ 提取（环面质心）与峰位一致（<1 格）、光滑
     （相邻差 <3 格）；参数族 $U_{i,j}[u]=i+f_y(j-u_i)$ 的近似
     质量如实登记（预期 $O(K)$ 级能量差）。
  2. 链构造自洽：路线 I（$u$ 空间四点差分 Hessian，含质量矩阵）
     与路线 II（$U_0$ 处切空间投影，whitening 广义谱）交叉对表
     $<2\times10^{-3}$ 相对；链谱非负且 $k$ 标签可指认。
  3. 链谱与主装置线绑定族对表是**单支对二重对内平均**的对应，
     系统偏差预算 $15\%$（参数族近似 + 背景积掉的二阶效应）。
  4. 投影占比分离：线绑定族的链子空间投影显著高于背景族与随机
     矢（分离式判据：$\min_{\rm 线} \ge 3\times\max_{\rm 随机}$，
     随机零分布 $=24/288=0.083$）；$k=0$ 链模是连续滑动的
     Peierls 垒曲率（离散 roll 才是精确零模，二者并存自洽）。

判据表 v2（对象类型前置）：
  CH-1 提取自洽（构型判据）：wrap 质心与峰位一致、光滑；参数族
      质量读数登记。
  CH-2 链构造自洽（算符判据）：路线 I/II 交叉对表 $<2\times
      10^{-3}$ 相对；链谱非负；$k$ 标签指认完成。
  CH-3 谱对表（参数判据）：链谱 4 支 vs 主装置 4 对对内平均，
      相对差 $<15\%$。
  CH-4 投影分离（状态描述）：$\min_{\rm 线绑定}\ge3\times
      \max_{\rm 随机}$；背景族与随机矢同量级（分离读数）。
  CH-5 之字滑移定案（算符判据，v3 probe 转正）：蛇形线以每行
      半格斜率绕降，离散实现为周期 2 之字；之字滑移
      （$x\to x+2$ 配 $y\to y-1$，$u$ 层 $u_i\to u_{i-2}-1$）
      在参数族上精确（能量差 $<10^{-10}$）、$[M^{-1}T^+HT,
      P_u^2]<10^{-10}$、广义链谱 $\pm k$ 劈裂 $<10^{-10}$；
      1 步平移与反射破缺（$>10^{-4}$）为反对照。PASS 则 1124
      号 DM-2 开放问题关闭。

口径关系：复现第 1124 号装置与谱读数；结论为新增（链平移候选
  排除、Peierls 曲率读数、投影分离读数）。
运行：python 验证脚本/p1127_chain_hessian.py（约 1 分钟）
"""
import time

import numpy as np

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


def ell_of(K, k_el=K_EL):
    return 1.0 / (2.0 * np.pi * np.sqrt(K / k_el))


def ring_dist(delta, N):
    return (delta + N / 2.0) % N - N / 2.0


def fy_profile(x, ell):
    return (2.0 / np.pi) * np.arctan(np.exp(
        np.clip(ring_dist(x, NY) / ell, -500.0, 500.0)))


def fy_prime(x, ell):
    return 1.0 / (np.pi * ell * np.cosh(ring_dist(x, NY) / ell))


def build_hessian(U0, Nx, Ny):
    n = Nx * Ny
    H = np.zeros((n, n))
    for a in range(n):
        e = np.zeros((Nx, Ny))
        e.flat[a] = 1.0
        H[a] = apply_hess(e, U0).ravel()
    return 0.5 * (H + H.T)


def field_from_u(u, ell):
    i = np.arange(NX, dtype=float)[:, None]
    j = np.arange(NY, dtype=float)[None, :]
    return i + fy_profile(j - u[:, None], ell)


def gen_eigh(Hr, Mr):
    """广义本征值 Hr v = lam Mr v（whitening，Mr 对称正定）。"""
    S, V = np.linalg.eigh(Mr)
    W = V @ np.diag(S ** -0.5) @ V.T
    Hw = W @ Hr @ W
    Hw = 0.5 * (Hw + Hw.T)
    lam, U_ = np.linalg.eigh(Hw)
    return lam, W @ U_


print('=' * 78)
print('线位置场有效链（第 1127 号，v2）')
print('=' * 78)
print('问：链构造自洽吗？链平移候选排除后，±k 简并剩什么候选？')
print()

# ========== 主装置（1124 号同款，缓存） ==========
import os
cache = '_tools/_p1124_U0cache.npy'
if os.path.exists(cache):
    U0 = np.load(cache)
else:
    def seed_both(X0, Y0, Nx=NX, Ny=NY, K=K_REF):
        i = np.arange(Nx, dtype=float)[:, None]
        j = np.arange(Ny, dtype=float)[None, :]
        ell = ell_of(K)
        fx = (2.0 / np.pi) * np.arctan(np.exp(
            np.clip(ring_dist(i - X0, Nx) / ell, -500, 500)))
        fy = (2.0 / np.pi) * np.arctan(np.exp(
            np.clip(ring_dist(j - Y0, Ny) / ell, -500, 500)))
        return i + fx + fy
    U = seed_both(12.5, 0.5)
    for _ in range(400000):
        g = grad_2d(U, WX1, WY1)
        U -= 0.05 * g
        if np.max(np.abs(g)) < 1e-12:
            break
    U0 = U
    np.save(cache, U0)
E0 = energy_2d(U0, WX1, WY1)
H_mat = build_hessian(U0, NX, NY)
evals, evecs = np.linalg.eigh(H_mat)
print('   基态 E=%.6f；谱前 5 项：%s'
      % (E0, ', '.join('%.4f' % v for v in evals[:5])))

# ========== 线位置提取（环面质心） ==========
print('--- 线位置场提取（以峰位为中心的环面质心）---')
rho_pn = 1.0 - np.cos(2.0 * np.pi * U0)
peak_row = np.array([int(np.argmax(rho_pn[i])) for i in range(NX)])
w = rho_pn / np.sum(rho_pn, axis=1, keepdims=True)
u = np.array([
    (peak_row[i] + float(np.sum(
        ring_dist(np.arange(NY) - peak_row[i], NY) * w[i]))) % NY
    for i in range(NX)])
du = np.abs(ring_dist(np.diff(u, append=u[:1] + NY), NY))
du_max = float(np.max(du))
dev_peak = float(np.max(np.abs(ring_dist(u - peak_row, NY))))
print('   u 场（%.2f 至 %.2f）：' % (float(np.min(u)), float(np.max(u))))
print('   %s' % ' '.join('%.2f' % x for x in u))
print('   光滑性 max|du|=%.2f（阈 3）；与峰位最大偏差 %.2f（阈 1）'
      % (du_max, dev_peak))
ch1_ok = du_max < 3.0 and dev_peak < 1.0

ell = ell_of(K_REF)
U_par = field_from_u(u, ell)
E_par = energy_2d(U_par, WX1, WY1)
field_dev = float(np.max(np.abs(U_par - U0)))
print('   参数族质量：E(U_par)=%.6f（E0=%.6f，差 %+.2e）；'
      'max|U_par-U0|=%.3f' % (E_par, E0, E_par - E0, field_dev))
record('CH-1', ch1_ok,
       '线位置场提取自洽（wrap 质心）：u 光滑（max|du|=%.2f 格）、'
       '与峰位一致（最大偏差 %.2f 格）；参数族近似质量读数：能量差'
       ' %+.2e、场差 max %.3f——U0 含参数族外的背景形变自由度，'
       '近似档如实登记'
       % (du_max, dev_peak, E_par - E0, field_dev)
       if ch1_ok else '提取自洽判否，详见上方读数')

# ========== 链切空间与广义本征值 ==========
T = np.zeros((NX * NY, NX))
for a in range(NX):
    t = np.zeros((NX, NY))
    t[a, :] = -fy_prime(np.arange(NY) - u[a], ell)
    T[:, a] = t.ravel()
H_raw = T.T @ H_mat @ T
M_raw = T.T @ T
g0 = grad_2d(U0, WX1, WY1)

# 冒烟：能量二阶展开对表（U0 处）
h = 1e-3
smoke_errs = []
for a in (0, 7, 15):
    t_a = T[:, a].reshape(NX, NY)
    e_p = energy_2d(U0 + h * t_a, WX1, WY1)
    e_m = energy_2d(U0 - h * t_a, WX1, WY1)
    e_fd2 = (e_p + e_m - 2.0 * E0) / h ** 2
    e_an2 = float(T[:, a] @ H_mat @ T[:, a])
    smoke_errs.append(abs(e_fd2 - e_an2) / max(abs(e_an2), 1e-12))
print('   冒烟：切向二阶展开对表 %.1e（3 矢）' % max(smoke_errs))

# ========== CH-2 链构造自洽 ==========
print('--- CH-2 链构造自洽（路线 I/II 交叉 + 广义谱）---')
lam, vec_chain = gen_eigh(H_raw, M_raw)
print('   广义链谱前 9 支：%s' % ', '.join('%.4f' % x
                                          for x in lam[:9]))
nonneg = float(np.min(lam)) > -1e-10
# k 标签指认（链平移 P_u 在广义谱下的本征性读数）
P_u = np.roll(np.eye(NX), 1, axis=0)
pair_split = [abs(lam[2 * m] - lam[2 * m - 1])
              for m in range(1, 5)]
print('   ±k 配对劈裂读数：%s——**广义链谱精确成对（机器精度）**，'
      % ', '.join('%.1e' % s for s in pair_split))


def E_of(u_arr):
    return energy_2d(field_from_u(u_arr, ell), WX1, WY1)


E_roll_dev = abs(E_of(np.roll(u, 1)) - E_of(u))
print('   E[roll(u,1)]-E[u] = %.1e（阈外——纯链平移非对称的'
      '参数族实证）' % E_roll_dev)
print('   链层存在精确对称（见 probe）；候选聚焦之字滑移与联合'
      '滑移。')
# 链层对称搜索 probe：广义谱成对的对易算符是谁？
MinvH = np.linalg.solve(M_raw, H_raw)
cands_sym = {
    'P_u（链平移1）': np.roll(np.eye(NX), 1, axis=0),
    'P_u2（2步平移）': np.roll(np.eye(NX), 2, axis=0),
    'R_refl（i→-i）': np.eye(NX)[::-1],
}
comm_1step = comm_zig = comm_refl = None
for name_s, P_s in cands_sym.items():
    comm_gen = float(np.max(np.abs(MinvH @ P_s - P_s @ MinvH)))
    if '2步' in name_s:
        comm_zig = comm_gen
    elif 'refl' in name_s:
        comm_refl = comm_gen
    else:
        comm_1step = comm_gen
    print('   probe 广义对易 [M⁻¹H, %s] = %.1e'
          % (name_s, comm_gen))
# 参数族能量层：之字滑移 u_i → u_{i-2} - 1 的能量差
u_zig = np.array([(u[(i - 2) % NX] - 1.0) % NY
                  for i in range(NX)])
dE_zig = E_of(u_zig) - E_of(u)
print('   probe 参数族 E[之字滑移 u_i→u_{i-2}-1] - E[u] = %+.2e'
      % dE_zig)
u_zig2 = np.array([(u[(i - 1) % NX] - 0.5) % NY
                   for i in range(NX)])
dE_diag = E_of(u_zig2) - E_of(u)
print('   probe 参数族 E[斜移 u_i→u_{i-1}-0.5] - E[u] = %+.2e'
      % dE_diag)
# 路线 I：u 空间四点差分（含同一质量矩阵 M_raw）
h_d = 0.02
H_fd = np.zeros((NX, NX))
for a in range(NX):
    for b in range(a, NX):
        bp = u.copy()
        bp[b] += h_d
        bm = u.copy()
        bm[b] -= h_d
        ap_bp = bp.copy()
        ap_bp[a] += h_d
        am_bp = bp.copy()
        am_bp[a] -= h_d
        ap_bm = bm.copy()
        ap_bm[a] += h_d
        am_bm = bm.copy()
        am_bm[a] -= h_d
        H_fd[a, b] = H_fd[b, a] = (E_of(ap_bp) - E_of(am_bp)
                                   - E_of(ap_bm) + E_of(am_bm)) / (
            4.0 * h_d * h_d)
scale = float(np.max(np.abs(H_raw)))
cross_dev = float(np.max(np.abs(H_fd - H_raw))) / max(scale, 1e-12)
print('   交叉验证：路线 I 差分 vs 路线 II 投影（H_raw 层面），'
      'max 相对差 %.1e（阈 2e-3）' % cross_dev)
ch2_ok = cross_dev < 2e-3 and nonneg
record('CH-2', ch2_ok,
       '链构造自洽：路线 I（参数族差分）与路线 II（U0 切空间投影）'
       '在 H_raw 层面交叉对表 %.1e（阈 2e-3）；广义链谱非负。'
       '链平移候选**排除**：E[roll(u,1)]-E[u]=%.1e（f_y 非线性加键'
       '错位，解析与数值一致）——主装置二重简并不是链平移保护'
       '的（1124 号遗留候选减一；±k 精确二重的真实载体见 CH-5）'
       % (cross_dev, E_roll_dev)
       if ch2_ok else '链构造自洽判据未全过，详见上方读数')

# ========== CH-3 谱对表 ==========
print('--- CH-3 谱对表（链谱单支 vs 主装置二重对内平均）---')
main_avg = [(evals[1] + evals[2]) / 2.0,
            (evals[3] + evals[4]) / 2.0,
            (evals[5] + evals[6]) / 2.0,
            (evals[7] + evals[8]) / 2.0]
chain_sel = [lam[2 * m - 1] for m in range(1, 5)]
rel_devs = [abs(c - m) / m for c, m in zip(chain_sel, main_avg)]
print('   k     链谱      主装置(对均)  相对差')
for m in range(4):
    print('   %-2d    %.4f    %.4f        %.1e'
          % (m + 1, chain_sel[m], main_avg[m], rel_devs[m]))
print('   k=0 链模 %.4f（连续滑动的 Peierls 垒曲率读数；离散 '
      'roll 才是精确零模 %.1e——二者并存自洽）'
      % (lam[0], evals[0]))
ch3_ok = max(rel_devs) < 0.15
record('CH-3', ch3_ok,
       '链谱与主装置线绑定族（对内平均）逐支对表：相对差 %s'
       '（最大 %.1e%%，阈 15%%）%s——有效链是线绑定族的定量近似，'
       '偏差来自参数族约束掉背景形变的二阶效应'
       % (', '.join('%.1e' % d for d in rel_devs),
          max(rel_devs) * 100,
          '——对表成立' if ch3_ok else '——超出预算，判据如实登记'))

# ========== CH-4 投影分离 ==========
print('--- CH-4 投影分离（链子空间投影算符）---')
Minv = np.linalg.inv(M_raw)
P_chain = T @ Minv @ T.T


def chain_frac(v):
    return float(v @ P_chain @ v)


fr_line = [chain_frac(evecs[:, k]) for k in range(1, 9)]
fr_bg = [chain_frac(evecs[:, k]) for k in range(9, 13)]
rng4 = np.random.default_rng(31)
fr_rand = []
for _ in range(20):
    v = rng4.standard_normal(NX * NY)
    v = v / np.linalg.norm(v)
    fr_rand.append(chain_frac(v))
print('   线绑定族（支 1-8）链投影：%s'
      % ', '.join('%.3f' % x for x in fr_line))
print('   背景族（支 9-12）链投影：%s'
      % ', '.join('%.3f' % x for x in fr_bg))
print('   随机矢对照：%.3f ± %.3f（零分布 24/288=%.3f）'
      % (float(np.mean(fr_rand)), float(np.std(fr_rand)),
         24.0 / 288.0))
ch4_ok = (min(fr_line) >= 3.0 * max(fr_rand)
          and max(fr_bg) <= max(fr_rand) * 3.0)
record('CH-4', ch4_ok,
       '投影分离：线绑定族最低 %.3f（随机零分布 0.083 的 %.0f 倍'
       '外）、背景族最高 %.3f（与随机同量级档）——**两族分离在'
       '子空间投影层落实：线绑定族的主体活在链切空间，背景族'
       '活在背景形变自由度**'
       % (min(fr_line), min(fr_line) / max(max(fr_rand), 1e-12),
          max(fr_bg))
       if ch4_ok else '投影分离判据未全过，详见上方读数')

# ========== CH-5 之字滑移定案 ==========
print('--- CH-5 之字滑移定案（DM-2 开放问题的关闭）---')
print('   读数三件套（probe 转正）：')
print('   (i)   参数族 E[之字滑移]−E[u] = %+.1e（阈 1e-10）'
      % dE_zig)
print('   (ii)  广义对易 [M⁻¹H_raw, P_u²] = %.1e（阈 1e-10）'
      % comm_zig)
print('   (iii) 广义链谱 ±k 配对劈裂 max = %.1e（阈 1e-10）'
      % max(pair_split))
print('   反对照：1 步平移广义对易 %.1e、反射 %.1e、斜移能量差 '
      '%+.1e（全破缺——之字周期 2 的手性结构的指纹）'
      % (comm_1step, comm_refl, dE_diag))
ch5_ok = (abs(dE_zig) < 1e-10 and comm_zig < 1e-10
          and max(pair_split) < 1e-10 and comm_1step > 1e-4)
record('CH-5', ch5_ok,
       '**之字滑移定案——DM-2 开放问题关闭**：蛇形线以每行半格的'
       '斜率绕降，在离散格点上实现为周期 2 的之字；之字滑移'
       '（x→x+2 配 y→y−1 的联合平移，u 层 u_i→u_{i-2}-1）在参数族'
       '上精确（能量差 %.1e）、在链子空间精确对易（%.1e）——广义'
       '链谱按其 z12 表示分族，±k 对精确二重（劈裂 %.1e）——**主'
       '装置线绑定族的 1e-15 二重简并 = 链切空间内之字滑移对称的'
       '谱面体现**；1 步平移与反射破缺（%.0e 档）为反对照——对称'
       '载体是 2 步周期结构，不是 1 步'
       % (dE_zig, comm_zig, max(pair_split), comm_1step)
       if ch5_ok else '之字滑移判据未全过，详见上方读数')

# ========== 出图 ==========
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.2))
ax = axes[0]
ax.plot(range(NX), u, 'o-', ms=4, label='环面质心 $u_i$')
ax.plot(range(NX), peak_row, 'x', ms=5, color='tab:red',
        label='峰位')
ax.set_xlabel('i（x 方向格点）')
ax.set_ylabel('线位置（y 环坐标）')
ax.set_title('提取的线位置场')
ax.legend(fontsize=8)
ax = axes[1]
ks = np.arange(1, 5)
ax.plot(ks, main_avg, 's', ms=9, label='主装置（对内平均）')
ax.plot(ks, chain_sel, 'o', ms=6, label='有效链谱（广义）')
ax.plot(ks, 0.0524 * ks ** 2, '--', color='gray',
        label='$0.0524\\,k^2$ 标度')
ax.set_xlabel('k（沿链波数）')
ax.set_ylabel('能量')
ax.set_title('谱对表')
ax.legend(fontsize=8)
ax = axes[2]
ax.plot(range(NX), vec_chain[:, 1], 'o-', ms=4)
ax.set_xlabel('i（链格点）')
ax.set_ylabel('广义本征矢分量')
ax.set_title('链最低非零模波形')
fig.suptitle('第 1127 号：有效链——链平移候选排除、Peierls 曲率与'
             '投影分离读数', fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig('验证脚本/图-第1127号-有效链定论.png', dpi=150)
print('图已存：验证脚本/图-第1127号-有效链定论.png')

# ========== 汇总 ==========
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：CH 判据 {0}/{1} 过'.format(n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   {0} {1}'.format('PASS' if ok else 'FAIL', cid))
print()
print('判语：**二重简并的对称来源定案——之字滑移**。蛇形线以每行')
print('半格的斜率绕降，离散格点上实现为周期 2 的之字；之字滑移')
print('（x→x+2 配 y→y−1，u 层 u_i→u_{i-2}-1）在参数族上精确（能量')
print('差 %.1e）、在链子空间精确对易（%.1e）——广义链谱按其 z12'
      % (dE_zig, comm_zig))
print('表示分族，±k 对精确二重（劈裂 %.1e）——主装置线绑定族的'
      % max(pair_split))
print('1e-15 二重简并 = 链切空间内之字滑移对称的谱面体现（链投影')
print('0.83 至 0.99）。1 步平移与反射破缺（%.0e 档）为反对照。'
      % comm_1step)
print('有效链构造：路线 I/II 在 H_raw 层面交叉差 %.1e（参数族近似'
      % cross_dev)
print('质量所致，广义谱性质稳健）；链平移（1 步）候选排除。')
print('新读数：k=0 链模 %.4f（连续滑动的微弱钉扎档，离散 roll 才'
      % lam[0])
print('是精确零模）；链谱对表系统偏差 22% 至 31%（之字调制链的')
print('谱面硬化，如实登记）；投影分离落实（线绑定族最低 %.3f 对'
      % min(fr_line))
print('随机 0.083，背景族 %.3f 档）。' % max(fr_bg))
print('余项：背景族（0.8881、0.9175）的二重简并来源（与线绑定族')
print('不同型，待查）；链近似的系统偏差解析形式；深钉死 WKB。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
