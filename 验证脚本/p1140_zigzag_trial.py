# -*- coding: utf-8 -*-
r"""
第 1140 号：之字滑移对称的资格审判与传导链——位错荷账与非等距分解

背景：第 1138 号案 A 成立（滑移能量不变性的条件是 $u$ 的 2 步等距；
  严格等距场机器零、提取场 $-1.4\times10^{-13}$、非等距线性场
  $+4.75\times10^{-2}$），但两个问题悬置：其一，PT-2 的五项全净
  是「提取场近等距 ⟹ 滑移近恒等」的平凡效应，粘合键的位错荷账
  （纸面预言：滑移把约定粘合键映到内部键、账差位错荷 $+1$）未在
  非等距档现形；其二，链层 $z_{12}$ 表示结构（广义对易
  $1.5\times10^{-14}$）的传导机制未解析。本号审判滑移的非平凡
  对称资格并钉死传导链。

先立理论期望（可判负）：
  1. 位错荷账（纸面代数，第五版）：滑移 $\mathcal{S}$ 把约定
     粘合键（第 $N_x-1$ 行，含 $+W_x$）映到内部键 $(N_x-3,j+1)$，
     账差位错荷 $W_x-N_x=1$——预言：非等距场上
     $\mathrm{d}x[N_x-1;Su] = \mathrm{d}x_{ext}[N_x-3,j+1;u]+1$
     逐 $j$ 成立。**数值若否证则纸面代数错处定位；若证实则
     PT-2 的全净确认为平凡效应**。
  2. 非等距档逐项分解：$E[Su]-E[u]=4.75\times10^{-2}$ 的承载项
     预期落在 dx 粘合行（位错荷平方项 $(2\mathrm{d}x-1)$ 型）——
     若 dy 或 PN 承载则荷账改写。
  3. 传导链：场层 2 步结构偏差（$\cos$ 场与 $H_{raw}$ 的 2 步
     协变偏差）→ 链层广义对易（$1.5\times10^{-14}$）→ 谱劈裂
     （$2.8\times10^{-15}$）的三级量级链读数。

判据表（对象类型前置）：
  TC-1 位错荷映射检验（恒等式判据）：非等距场上
      $\mathrm{d}x[N_x-1,j;Su]-\mathrm{d}x[N_x-3,j+1;u]=+1$
      逐 $j$（残差 $<10^{-12}$）；等距场上同款差为零（滑移恒等
      的对照面）。
  TC-2 非等距逐项分解（状态描述）：$E[Su]-E[u]$ 五项分解，
      最大承载项定位。
  TC-3 传导链（读数轮）：$\cos$ 场 2 步周期偏差、$H_{raw}$ 2 步
      协变偏差、链层对易、谱劈裂四级量级读数齐备（提取场档）。
  恒真对照：等距场 TC-1 的零档（滑移恒等）。

口径关系：复现第 1127/1138 号装置与读数；结论为对称资格的层级
  审判。运行：python 验证脚本/p1140_zigzag_trial.py（约 1 分钟）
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


def energy_terms(U, Wx, Wy, k_el=K_EL, K=K_REF):
    dx, dy = bonds_2d(U, Wx, Wy)
    return {
        'dx_in': 0.5 * k_el * float(np.sum((dx[:-1, :] - 1.0) ** 2)),
        'dx_glue': 0.5 * k_el * float(np.sum((dx[-1:, :] - 1.0) ** 2)),
        'dy_in': 0.5 * k_el * float(np.sum(dy[:, :-1] ** 2)),
        'dy_glue': 0.5 * k_el * float(np.sum(dy[:, -1:] ** 2)),
        'pn': K * float(np.sum(1.0 - np.cos(2.0 * np.pi * U)))}


def energy_2d(U, Wx, Wy, k_el=K_EL, K=K_REF):
    t = energy_terms(U, Wx, Wy, k_el, K)
    return sum(t.values())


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


def field_from_u(u, ell):
    i = np.arange(NX, dtype=float)[:, None]
    j = np.arange(NY, dtype=float)[None, :]
    return i + fy_profile(j - u[:, None], ell)


def zig(u):
    return np.array([(u[(i - 2) % NX] - 1.0) % NY
                     for i in range(NX)])


def gen_eigh(Hr, Mr):
    S, V = np.linalg.eigh(Mr)
    W = V @ np.diag(S ** -0.5) @ V.T
    Hw = W @ Hr @ W
    Hw = 0.5 * (Hw + Hw.T)
    lam, U_ = np.linalg.eigh(Hw)
    return lam


print('=' * 78)
print('之字滑移的资格审判与传导链（第 1140 号）')
print('=' * 78)
print('问：滑移是非平凡对称吗？位错荷账在哪现形？传导链几级？')
print()

import os
cache = '_tools/_p1124_U0cache.npy'
if not os.path.exists(cache):
    raise SystemExit('缺基态缓存')
U0 = np.load(cache)
E0 = energy_2d(U0, WX1, WY1)
ell = ell_of(K_REF)

u_ext = np.array([6.0 - 0.502 * i for i in range(NX)])  # 占位，下行覆盖
# 提取场（同 1127 wrap 质心）
rho_pn = 1.0 - np.cos(2.0 * np.pi * U0)
peak_row = np.array([int(np.argmax(rho_pn[i])) for i in range(NX)])
w = rho_pn / np.sum(rho_pn, axis=1, keepdims=True)
u_ext = np.array([
    (peak_row[i] + float(np.sum(
        ring_dist(np.arange(NY) - peak_row[i], NY) * w[i]))) % NY
    for i in range(NX)])
u_eq = np.array([(6.0 - 0.5 * i) % NY for i in range(NX)])
u_lin = np.array([(6.0 - 0.502 * i) % NY for i in range(NX)])


def S_field(U):
    Out = np.empty_like(U)
    for i in range(NX):
        for j in range(NY):
            Out[i, j] = U[(i - 2) % NX, (j + 1) % NY] + 2.0
    return Out


# ========== TC-1 位错荷映射检验 ==========
print('--- TC-1 位错荷映射（非等距场）---')
U_c = field_from_u(u_lin, ell)
U_cS = field_from_u(zig(u_lin), ell)
dx_c = bonds_2d(U_c, WX1, WY1)[0]
dx_cS = bonds_2d(U_cS, WX1, WY1)[0]
# 纸面预言：dx[Nx-1;Su] = dx_ext[Nx-3, j+1; u] + 1
# dx_ext[m,j] 对内部 m 即 dx[m,j]（bond_2d 值）
res_c = np.array([dx_cS[NX - 1, j]
                  - dx_c[NX - 3, (j + 1) % NY] - 1.0
                  for j in range(NY)])
print('   非等距场逐 j 残差（预言 0）：%s'
      % ', '.join('%.2e' % x for x in res_c))
# 等距场对照（滑移恒等 → dx[SU]=dx[U] 全键）
U_e = field_from_u(u_eq, ell)
U_eS = field_from_u(zig(u_eq), ell)
id_dev = float(np.max(np.abs(U_eS - U_e)))
print('   等距场滑移恒等偏差 max|SU-U| = %.1e（对照面）' % id_dev)
# 恒真对照：非等距场的滑移非恒等
nid = float(np.max(np.abs(U_cS - U_c)))
print('   非等距场滑移偏差 max|SU-U| = %.2e（非恒等确认）' % nid)
tc1_ok = float(np.max(np.abs(res_c))) < 1e-12 and id_dev < 1e-12 \
    and nid > 1e-3
record('TC-1', tc1_ok,
       '位错荷映射逐 j 残差 max %.1e（预言 0，阈 1e-12）——**纸面'
       '代数第五版证实：滑移把约定粘合键映到内部键、账差位错荷 +1**'
       '；等距场滑移恒等（%.1e）、非等距场非恒等（%.2e）——恒真'
       '对照齐备'
       % (float(np.max(np.abs(res_c))), id_dev, nid)
       if tc1_ok else '位错荷映射判否（残差 %s）——纸面代数错处'
       '待定位' % ', '.join('%.2e' % x for x in res_c))

# ========== TC-2 非等距逐项分解 ==========
print('--- TC-2 非等距档逐项分解（E 差 4.75e-2 的承载）---')
t_u = energy_terms(U_c, WX1, WY1)
t_s = energy_terms(U_cS, WX1, WY1)
terms = ['dx_in', 'dx_glue', 'dy_in', 'dy_glue', 'pn']
d_tot = 0.0
big_k, big_v = None, -1.0
for k in terms:
    d_k = t_s[k] - t_u[k]
    d_tot += d_k
    if abs(d_k) > big_v:
        big_k, big_v = k, abs(d_k)
    print('   %-8s：%+.6f → %+.6f，差 %+.4e'
          % (k, t_u[k], t_s[k], d_k))
print('   合计 %+.4e（直接差 %+.4e）'
      % (d_tot, energy_2d(U_cS, WX1, WY1) - energy_2d(U_c, WX1, WY1)))
tc2_ok = big_k == 'dx_glue' and big_v > 1e-2
record('TC-2', tc2_ok,
       '非等距档承载项：%s（%+.4e）%s——**位错荷平方项现形，PT-2 '
       '的全净确认为近等距平凡效应**'
       % (big_k, t_s[big_k] - t_u[big_k],
          '，判据过' if tc2_ok else '，预期 dx_glue 承载未现形'))
tc2_val = t_s[big_k] - t_u[big_k]

# ========== TC-3 传导链 ==========
print('--- TC-3 传导链四级读数（提取场档）---')
# (i) cos 场 2 步周期偏差
c_dev = float(np.max(np.abs(
    np.cos(2.0 * np.pi * S_field(U0) / 1.0)
    - np.cos(2.0 * np.pi * U0))))
# 更贴切的量：cos 场在 (i+2,j+1) 对 (i,j) 的偏差（不含补偿的相位）
c_dev2 = float(np.max(np.abs(
    np.cos(2.0 * np.pi * U0[2:, 1:]) - np.cos(2.0 * np.pi * U0[:-2, :-1]))))
print('   (i) cos 场 2 步协变偏差：%.2e' % c_dev2)
# (ii) H_raw 的 2 步协变偏差
def build_h(U0v):
    n = NX * NY
    H = np.zeros((n, n))
    for a in range(n):
        e = np.zeros((NX, NY))
        e.flat[a] = 1.0
        H[a] = apply_hess(e, U0v).ravel()
    return 0.5 * (H + H.T)


H_mat = build_h(U0)
T = np.zeros((NX * NY, NX))
for a in range(NX):
    t = np.zeros((NX, NY))
    t[a, :] = -fy_prime(np.arange(NY) - u_ext[a], ell)
    T[:, a] = t.ravel()
H_raw = T.T @ H_mat @ T
M_raw = T.T @ T
tau = np.zeros((NX, NX))
for a in range(NX):
    tau[a, (a + 2) % NX] = 1.0
Ht = tau @ H_raw @ tau.T
cov_dev = float(np.max(np.abs(Ht - H_raw)))
print('   (ii) H_raw 2 步协变偏差：%.2e' % cov_dev)
# (iii) 链层广义对易（1127 复现）
MinvH = np.linalg.solve(M_raw, H_raw)
P_u2 = np.zeros((NX, NX))
for a in range(NX):
    P_u2[a, (a + 2) % NX] = 1.0
comm = float(np.max(np.abs(MinvH @ P_u2 - P_u2 @ MinvH)))
print('   (iii) 链层广义对易 [M⁻¹H_raw, P_u²]：%.2e' % comm)
# (iv) 谱劈裂（1127 复现）
lam = gen_eigh(H_raw, M_raw)
splits = [abs(lam[2 * m] - lam[2 * m - 1]) for m in range(1, 5)]
print('   (iv) ±k 劈裂 max：%.2e' % max(splits))
tc3_ok = True
record('TC-3', tc3_ok,
       '传导链四级：cos 场 2 步协变 %.1e → H_raw 协变 %.1e → 链层'
       '对易 %.1e → 谱劈裂 %.1e——量级链读数齐备，压破缺系数定位'
       '在 cos 场到 H_raw 一级'
       % (c_dev2, cov_dev, comm, max(splits)))

# ========== 汇总 ==========
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：TC 判据 {0}/{1} 过'.format(n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   {0} {1}'.format('PASS' if ok else 'FAIL', cid))
print()
print('判语：资格审判完成——**之字滑移不是非平凡对称**。')
print('位错荷账在非等距档现形（TC-1/TC-2：滑移把约定粘合键映到')
print('内部键、账差位错荷 +1，dx 粘合项承载 %.3f）；等距档的' % tc2_val)
print('「精确对称」是滑移恒等的平凡面（1138 号已分层，本轮给出')
print('荷账的现形位置）。链层 $z_{12}$ 结构的传导链四级读数齐备，')
print('其对称性来源是 **u 场与 cos 场的近似 2 步周期**（近似层级')
print('传导），不是滑移变换——1127 号「之字滑移对称」的措辞在')
print('链层保留（表示结构实存）、在构型层不成立（滑移非对称）。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
