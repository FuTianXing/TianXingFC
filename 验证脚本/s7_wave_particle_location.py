# -*- coding: utf-8 -*-
"""
第 933 号：S7 波粒定位可陈述——五问在在案载体上的逐条作答与判据化

规格书 S7 条（内部草稿/规格书-稳定化新元素的设计约束与可检验判据（2026-10-26））：
按心物波粒二象五问，新元素的定位须可陈述——波性侧与粒性侧各是什么、
主导形态在整体还是局域层面、落在五重法则哪一层、物侧读的是相位通道还是
层数通道、相互作用是定域接力还是非定域关联。答不出的构造不落笔。

本轮把五问的答案落成七条可判否的判据，并把两处此前未分辨的定位问题更正：

  L-1 装置腿：复刻 904/916 基线（能量对 4*sqrt(kK)/pi、二阶矩宽度对 ell）
  L-2 扇区账是边界恒等式，不是动力学守恒量（更正 904 号 R-4 的读法）
  L-3 层数插入是变分最优实现而非拓扑保护孤子：a) 步进族有内部极小；
      b) 加一层的边际代价有限且与层数无关
  L-4 宽度由两侧系数共同决定（对 K 的斜率 -1/2、对 k 的斜率 +1/2）
  L-5 能量泛函读层数通道而非相位通道（整步平移判据 + 紧致弹性对照腿）
  L-6 相互作用是定域接力（远端扰动对局域力精确零影响）
  L-7 载体不引入新标度（S7 档位债不恶化那一半的可检验形式）

判语射程：本轮在 1D u 场装置内作答与检验；波性侧（拓扑序层的基态空间投影
量子数）不在本装置射程内，其判据见论文《绕数承载层》§三（toric code 全系
数值），本轮只核「装置测的是哪一侧」这一归属问题。
可逆性：L-1、L-2、L-5、L-7 判据稳健（复刻与恒等式审计）；L-3、L-4、L-6
判据敏感（族构造、斜率拟合、扰动协议）。
运行：python 验证脚本/s7_wave_particle_location.py（约 2 分钟）
"""
import time

import numpy as np

T_START = time.time()
RESULTS = []
K_EL = 1.0

print('=' * 78)
print('S7 波粒定位可陈述：五问在在案载体上的逐条作答（第 933 号）')
print('=' * 78)
print('问：在案载体（均匀缠绕背景 + FK kink 位错）的波性侧与粒性侧各是什么？')
print('    1D 装置实际测的是哪一侧？「绕数保持」是守恒律还是边界账？')
print()


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


# ---------- 装置：1D u 场，非紧致提升，平方弹性 + 周期 PN ----------

def kink_init(r, Nn, k_el=K_EL, x0=None):
    K_pn = r * k_el
    n = np.arange(Nn, dtype=float)
    if x0 is None:
        x0 = Nn / 2.0
    ell = 1.0 / (2.0 * np.pi * np.sqrt(K_pn / k_el))
    u = n + (2.0 / np.pi) * np.arctan(np.exp(np.clip((n - x0) / ell, -500, 500)))
    u[0] = 0.0
    u[-1] = float(Nn)
    return u, ell


def multi_kink_init(W, r, Nn, k_el=K_EL):
    """W 个 kink：总层数超量 W，右端边界条件 u(N-1) = N + (W-1)。"""
    K_pn = r * k_el
    n = np.arange(Nn, dtype=float)
    ell = 1.0 / (2.0 * np.pi * np.sqrt(K_pn / k_el))
    u = n.copy()
    for m in range(W):
        x0 = Nn * (m + 1) / (W + 1)
        u += (2.0 / np.pi) * np.arctan(np.exp(np.clip((n - x0) / ell, -500, 500)))
    u[0] = 0.0
    u[-1] = float(Nn) + (W - 1)
    return u, ell


def step_cfg(nb, r, Nn, k_el=K_EL, j0=None):
    """把一层超量摊到 nb 个键上（nb=1 即单键压缩，904 号 R-3 的构型 B）。"""
    n = np.arange(Nn, dtype=float)
    if j0 is None:
        j0 = Nn // 2
    u = n.copy()
    for m in range(1, nb):
        if j0 + m < Nn:
            u[j0 + m] = float(n[j0 + m]) + m / float(nb)
    if j0 + nb < Nn:
        u[j0 + nb:] = n[j0 + nb:] + 1.0
    u[0] = 0.0
    u[-1] = float(Nn)
    return u


def _frac(u):
    return u - np.floor(u)


def grad_u(u, r, k_el=K_EL):
    K_pn = r * k_el
    g = np.zeros_like(u)
    g[1:-1] = (-k_el * (u[2:] - u[1:-1] - 1.0)
               + k_el * (u[1:-1] - u[:-2] - 1.0)
               + 2.0 * np.pi * K_pn * np.sin(2.0 * np.pi * _frac(u[1:-1])))
    return g


def energy(u, r, k_el=K_EL):
    K_pn = r * k_el
    du = u[1:] - u[:-1]
    fr = _frac(u[:-1])
    return (0.5 * k_el * float(np.sum((du - 1.0) ** 2))
            + K_pn * float(np.sum(1.0 - np.cos(2.0 * np.pi * fr))))


def energy_compact(u, r, k_el=K_EL):
    """对照腿：把平方弹性换成紧致 cos 弹性（论文 §4.3 降级的写法）。"""
    K_pn = r * k_el
    du = u[1:] - u[:-1]
    fr = _frac(u[:-1])
    return (k_el * float(np.sum(1.0 - np.cos(2.0 * np.pi * du)))
            + K_pn * float(np.sum(1.0 - np.cos(2.0 * np.pi * fr))))


def relax(u, r, k_el=K_EL, iters=80000, tol=1e-12):
    dt = 0.08 / k_el
    for it in range(iters):
        g = grad_u(u, r, k_el)
        u[1:-1] -= dt * g[1:-1]
        if it % 1000 == 999 and np.max(np.abs(g[1:-1])) < tol:
            break
    return u


def winding_sum(u):
    return float(np.sum(np.diff(u) - 1.0))


def width_moment(u, k_el=K_EL):
    du = np.diff(u)
    dens = 0.5 * k_el * (du - 1.0) ** 2
    idx = np.arange(len(u) - 1) + 0.5
    tot = float(dens.sum())
    if tot <= 1e-14:
        return 0.0
    c0 = float((dens * idx).sum() / tot)
    r2 = float((dens * (idx - c0) ** 2).sum() / tot)
    return 2.0 * np.sqrt(r2)


R_REF = 0.02

# ---------- L-1 装置腿 ----------
print('--- L-1 装置腿（复刻 904/916 基线）---')
u_ref, ell_ref = kink_init(R_REF, 400)
u_ref = relax(u_ref, R_REF)
E_ref = energy(u_ref, R_REF)
E_ana = 4.0 * np.sqrt(K_EL * R_REF * K_EL) / np.pi
res_ref = float(np.max(np.abs(grad_u(u_ref, R_REF)[1:-1])))
w_ref = width_moment(u_ref)
W_ref = winding_sum(u_ref)
dev_e = abs(E_ref - E_ana) / E_ana
# 论文 §4.3 表格两点复刻（r=0.0005 与 r=0.02，表中二阶矩宽 12.90 与 2.01）
u_tab, _ = kink_init(0.0005, 1200)
u_tab = relax(u_tab, 0.0005)
w_tab = width_moment(u_tab)
dev_t1 = abs(w_tab / 12.90 - 1.0)
dev_t2 = abs(w_ref / 2.01 - 1.0)
# 二阶矩宽与 ell 的解析比：2*sqrt(<s^2>) = pi/sqrt(3)
ratio_ana = np.pi / np.sqrt(3.0)
dev_ratio = abs(w_ref / ell_ref / ratio_ana - 1.0)
print('   N=400：E=%.6f 对 4*sqrt(kK)/pi=%.6f（相对差 %.3f%%）；残余力 %.1e'
      % (E_ref, E_ana, dev_e * 100, res_ref))
print('   二阶矩宽 r=0.0005：%.4f 对论文表 12.90（差 %.2f%%）；r=0.02：%.4f 对 2.01'
      '（差 %.2f%%）' % (w_tab, dev_t1 * 100, w_ref, dev_t2 * 100))
print('   二阶矩宽/ell = %.4f 对解析 pi/sqrt(3)=%.4f（差 %.2f%%）；扇区账 %.12f'
      % (w_ref / ell_ref, ratio_ana, dev_ratio * 100, W_ref))
l1_ok = (dev_e <= 0.03) and (dev_t1 <= 5e-3) and (dev_t2 <= 5e-3) \
    and (dev_ratio <= 0.03) and (res_ref <= 1e-10)
record('L-1', l1_ok,
       'E 相对差 %.2f%%；论文表两点复刻差 %.2f%% 与 %.2f%%；二阶矩宽/ell 对解析'
       ' pi/sqrt(3) 差 %.2f%%（宽度口径澄清：二阶矩宽 = 1.814*ell，不是 ell 本身）；'
       '残余力 %.1e' % (dev_e * 100, dev_t1 * 100, dev_t2 * 100, dev_ratio * 100,
                      res_ref))

# ---------- L-2 扇区账恒等式审计 ----------
print('--- L-2 扇区账是边界恒等式（更正 904 号 R-4 的读法）---')
N = 400
rng = np.random.default_rng(20261028)
u_noise = u_ref.copy()
u_noise[1:-1] = rng.uniform(-3.0, 3.0, N - 2)
E_noise = energy(u_noise, R_REF)
W_noise = winding_sum(u_noise)
W_dev = abs(W_noise - W_ref)
E_ratio = E_noise / E_ref
print('   把内部 %d 个格点换成 [-3,3] 均匀噪声：E=%.4f（升 %.0f 倍），扇区账 %.12f'
      % (N - 2, E_noise, E_ratio, W_noise))
print('   扇区账偏离 %.1e；其解析形式为 u[N-1]-u[0]-(N-1)，只由两端边界条件决定'
      % W_dev)
l2_ok = (W_dev <= 1e-12) and (E_ratio >= 10.0)
record('L-2', l2_ok,
       '任意内部形变（能量升 %.0f 倍）下扇区账偏离 %.1e——该读数是边界恒等式，'
       '不是动力学守恒量；904 号 R-4 的绕数腿因此无信息量（拓扑整值由构造所给，'
       '其「保持」不构成对守恒律的检验）' % (E_ratio, W_dev))

# ---------- L-3 层数插入：变分极小与加层代价 ----------
print('--- L-3a 层数插入的变分极小（步进族扫描）---')
scan = []
for nb in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 28, 40):
    u_s = step_cfg(nb, R_REF, 400)
    scan.append((nb, energy(u_s, R_REF)))
    print('   摊到 %2d 键：E=%.6f（对 kink %+0.6f，相对超量 %+0.3f）'
          % (nb, energy(u_s, R_REF), energy(u_s, R_REF) - E_ref,
             (energy(u_s, R_REF) - E_ref) / E_ref))
nbs = np.array([s[0] for s in scan], dtype=float)
Es = np.array([s[1] for s in scan])
i_min = int(np.argmin(Es))
nb_min = int(nbs[i_min])
E_min = float(Es[i_min])
interior = 0 < i_min < len(scan) - 1
mono_left = bool(np.all(np.diff(Es[:i_min + 1]) < 0))
mono_right = bool(np.all(np.diff(Es[i_min:]) > 0))
excess_single = (float(Es[0]) - E_ref) / E_ref
print('   极小在 nb=%d（E=%.6f）；左段单调降 %s、右段单调升 %s；nb=1 超量 %.3f'
      % (nb_min, E_min, mono_left, mono_right, excess_single))
l3a_ok = interior and mono_left and mono_right and (E_min >= E_ref - 1e-9)
record('L-3a', l3a_ok,
       '步进族在 nb=%d 取内部极小（两侧均上升），且极小 %.6f 不低于平滑 kink '
       '%.6f——层数插入是变分最优实现，不是拓扑强制；单键压缩超量 %.2f 倍'
       '（复刻 904 号 R-3）' % (nb_min, E_min, E_ref, excess_single))

print('--- L-3b 加一层的边际代价有限且与层数无关 ---')
# 误差预算：kink 能量的 PN 注册调制（格心 vs 键心，两者均为对称点、弛豫不改其注册）
Nm = 800
reg = []
for x0 in (400.0, 400.5):
    u_g, _ = kink_init(R_REF, Nm, x0=x0)
    u_g = relax(u_g, R_REF)
    reg.append(energy(u_g, R_REF))
    print('   注册扫描 x0=%.1f：E=%.9f' % (x0, reg[-1]))
reg_amp = abs(reg[0] - reg[1]) / E_ref
print('   PN 注册调制幅度 %.3e（相对）——这是本判据的数值地板' % reg_amp)
multi = []
for W in (0, 1, 2, 3):
    u_m, _ = multi_kink_init(W, R_REF, Nm)
    u_m = relax(u_m, R_REF)
    E_W = energy(u_m, R_REF)
    multi.append((W, E_W))
    print('   W=%d：E=%.6f（每层 %.6f）' % (W, E_W, E_W / W if W else 0.0))
marg = np.array([E_W / W for W, E_W in multi[1:]])
dev_marg = np.abs(marg / E_ref - 1.0)
worst = float(dev_marg.max())
print('   每层代价对 W=1 的最大偏差 %.3e（地板 %.3e，阈值 3 倍地板 %.3e）'
      % (worst, reg_amp, 3.0 * reg_amp))
l3b_ok = (worst <= 3.0 * reg_amp) and (float(marg.max()) < 2.0 * E_ref)
record('L-3b', l3b_ok,
       '每层边际代价 %.6f，对 W=1 的最大偏差 %.1e <= 3 倍 PN 注册地板 %.1e——'
       '1D 中层数账的边际代价有限且不随层数增长，故扇区标号不受拓扑保护；'
       '保护住在波性侧（拓扑序层的基态空间投影量子数，论文 §三），不住在弹性层'
       % (float(marg.mean()), worst, reg_amp))

# ---------- L-4 宽度由两侧系数共同决定 ----------
print('--- L-4 宽度两侧耦合（双对数斜率）---')
rs = (0.0002, 0.0005, 0.001, 0.002)
wr = []
for r in rs:
    u_s, ell = kink_init(r, 1200)
    u_s = relax(u_s, r)
    wr.append(width_moment(u_s))
    print('   r=%.4f：ell=%.4f，二阶矩宽 %.4f' % (r, ell, wr[-1]))
slope_r = float(np.polyfit(np.log(np.array(rs)), np.log(np.array(wr)), 1)[0])
print('   对 r 的斜率 %.5f（预期 -0.500）' % slope_r)

ks = (0.5, 1.0, 2.0, 4.0)
K_fix = 0.0004
wk = []
for k_el in ks:
    r = K_fix / k_el
    u_s, ell = kink_init(r, 1600, k_el=k_el)
    u_s = relax(u_s, r, k_el)
    wk.append(width_moment(u_s, k_el))
    print('   k=%.1f（r=%.4f）：ell=%.4f，二阶矩宽 %.4f' % (k_el, r, ell, wk[-1]))
slope_k = float(np.polyfit(np.log(np.array(ks)), np.log(np.array(wk)), 1)[0])
print('   对 k 的斜率 %.5f（预期 +0.500）' % slope_k)
l4_ok = (abs(slope_r + 0.5) <= 0.02) and (abs(slope_k - 0.5) <= 0.02)
record('L-4', l4_ok,
       '宽度对 K 的斜率 %.4f、对 k 的斜率 %.4f（均对 0.5 差 <=0.02）——宽度由'
       'PN 锁定（粒性侧）与键弹性（两侧耦合层）共同决定，任一侧单独不给出宽度'
       % (slope_r, slope_k))

# ---------- L-5 能量泛函读层数通道 ----------
print('--- L-5 层数通道判据（整步平移 + 紧致弹性对照腿）---')
j0 = 20
d_bond = float(u_ref[j0 + 1] - u_ref[j0])
u_shift = u_ref.copy()
u_shift[j0 + 1:] += 1.0
ph_err = float(np.max(np.abs(np.exp(2j * np.pi * _frac(u_shift))
                            - np.exp(2j * np.pi * _frac(u_ref)))))
dE = energy(u_shift, R_REF) - E_ref
dE_pred = 0.5 * K_EL * (2.0 * d_bond - 1.0)
print('   整步平移：逐点紧致相位最大差 %.2e；dE=%.9f 对解析 (k/2)(2d-1)=%.9f'
      % (ph_err, dE, dE_pred))
dE_cmp = energy_compact(u_shift, R_REF) - energy_compact(u_ref, R_REF)
print('   对照腿（cos 弹性）：dE=%.3e' % dE_cmp)
l5_ok = (ph_err <= 1e-13) and (abs(dE - dE_pred) <= 1e-9) and (dE >= 0.4) \
    and (abs(dE_cmp) <= 1e-9)
record('L-5', l5_ok,
       '紧致相位逐点相同（%.1e）而能量差 %.6f 精确等于解析值——能量泛函不是'
       '紧致相位的函数，它读的是层数（非紧致提升的整数结构）；对照腿 cos 弹性'
       '在同一平移下 dE=%.1e，证明该判据区分得开两种弹性书写而非恒真'
       % (ph_err, dE, dE_cmp))

# ---------- L-6 相互作用定域 ----------
print('--- L-6 相互作用定域（远端扰动对局域力）---')
jp = 20
u_pert = u_ref.copy()
u_pert[jp] += 0.1
g0 = grad_u(u_ref, R_REF)
g1 = grad_u(u_pert, R_REF)
dg = g1 - g0
idx = np.arange(N)
far = np.abs(idx - jp) > 1
far_max = float(np.max(np.abs(dg[far])))
near_max = float(np.max(np.abs(dg[~far])))
dE_loc = abs(energy(u_pert, R_REF) - E_ref)
print('   扰动 u[%d] += 0.1：邻域力变 %.3e，远场力变 %.1e（逐位精确零）'
      % (jp, near_max, far_max))
print('   全局能量变 %.3e（非零）' % dE_loc)
l6_ok = (far_max == 0.0) and (near_max > 1e-3) and (dE_loc > 1e-12)
record('L-6', l6_ok,
       '远端力变精确为 0（%.1e）、邻域力变 %.3e、全局能量变 %.1e——相互作用'
       '是最近邻逐键接力；层数账与绕数是非定域「读数」而非非定域「相互作用」，'
       '两者须分辨' % (far_max, near_max, dE_loc))

# ---------- L-7 无新标度 ----------
print('--- L-7 载体不引入新标度（档位债不恶化）---')
scales = ((1.0, 0.02), (2.0, 0.04), (0.5, 0.01), (4.0, 0.08))
nd_e, nd_w = [], []
for k_el, K_pn in scales:
    r = K_pn / k_el
    u_s, ell = kink_init(r, 400, k_el=k_el)
    u_s = relax(u_s, r, k_el)
    nd_e.append(energy(u_s, r, k_el) / np.sqrt(k_el * K_pn))
    nd_w.append(width_moment(u_s, k_el) * np.sqrt(K_pn / k_el))
    print('   (k,K)=(%.2f,%.3f)：E/sqrt(kK)=%.9f，宽*sqrt(K/k)=%.9f'
          % (k_el, K_pn, nd_e[-1], nd_w[-1]))
nd_e = np.array(nd_e)
nd_w = np.array(nd_w)
sp_e = float((nd_e.max() - nd_e.min()) / abs(nd_e.mean()))
sp_w = float((nd_w.max() - nd_w.min()) / abs(nd_w.mean()))
print('   无量纲读数散布：能量 %.1e、宽度 %.1e' % (sp_e, sp_w))
l7_ok = (sp_e <= 1e-8) and (sp_w <= 1e-8)
record('L-7', l7_ok,
       '四组绝对标度下无量纲读数散布 %.1e 与 %.1e——载体只用 {k, K_pn} 与无量纲'
       '比 r=K_pn/k，不引入新的独立标度，S7 档位债不恶化那一半成立'
       % (sp_e, sp_w))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：L 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('五问作答（据以上判据）：')
print('  Q1 波性侧 = 拓扑序层基态空间投影量子数（电荷保护，本装置射程外）；')
print('     粒性侧 = kappa_phi 锁定绑定能（质量）与层数账（整数、非紧致）')
print('  Q2 局域层面粒主波从（位错核），整体层面层数账为全局读数')
print('  Q3 互根（整数台阶与相位扭转是同一 u 的两读数）+ 互斥（L-3a 有限宽度极小）')
print('  Q4 层数通道（L-5：能量依赖整数结构而非紧致相位）')
print('  Q5 定域接力（L-6：逐键），非定域的是读数不是相互作用')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
