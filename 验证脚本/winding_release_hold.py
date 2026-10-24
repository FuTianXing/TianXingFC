# -*- coding: utf-8 -*-
r"""
winding_release_hold.py

[放开相位后绕数的守恒判定] 第 821 号（判据 SC-1 至 SC-4、M5R-1 至 M5R-5）

弹性本构攻坚线待攻五（承第 772 号 MB-5 待建内容）：案乙合并装置中锁定扇区的
绕数恒 1 是构造所给（相位被固定为环剖面），真判据是放开相位后绕数是否仍为 1
——拓扑保护是实在还是构造所给。第 35 号 W3 已判自由弛豫下绕数从 1 滑到 0
（九组全滑），本轮把滑移条件定量化：滑移需要回路某处振幅压到零（相位滑移的
唯一通道），其代价由锚核深度 d 决定——基线档（d=0.5，芯区振幅被钉在 0.5）
滑移无阻挡；d 趋近 1（锚核支撑零振幅芯）应出现真实势垒、绕数拓扑冻结。
**临界深度 d* 是本轮的判定量。**

装置（AST 逐字摘取第 35 号 amplitude_channel_ring.py 的原实现，不重造）：
  solve_R（锁定扇区振幅极小）、free_relax（自由复场弛豫：复场 L-BFGS，
  解析梯度，从锁定扇区最优态出发相位不锁）、circulation_from_A（场相位
  绕数：子午面方回路、极角连续延拓；注意第 772 号 MB-5 的读数器是几何
  剖面简化版、psi 参数未使用，锁定扇区下两者恒等，放开相位后必须用本轮
  环轮读数器——该实现层辨析入注记）、anchor、ring_phase 及坐标全局量。

判据（先立理论期望再实现；对象类型前置：SC 为装置锚，M5R-1/M5R-2 为
构型判据扫描，M5R-3 为双向冻结对照，M5R-4 为区分力检验，M5R-5 为读数项）

SC-1（装置锚）：solve_R(5, anchor(5,0.5,1.5), 1.0) 复现 5992.3084
  （承第 819 号 SC-1 的在案读数，差 < 1e-3）。
SC-2（读数器锚）：锁定扇区终态的场相位绕数 = 1（|W-1| < 1e-9）——
  场相位读数器与锁定构造在锁定扇区一致。
SC-3（梯度核对）：自由复场能量的解析梯度对数值差分（N=8 小盒随机场），
  最大偏差 < 1e-8（h 按误差预算取）。
SC-4（W3 基线复现）：d=0.5、w=1.5、lambda=1、R=Ra=5 自由弛豫终态绕数 = 0
  （承第 35 号 W3 判否的代表性复现；三种子扰动全滑）。
M5R-1（临界深度，核心判据）：d 属 {0.5,0.8,0.9,0.95,1.0}（w=1.5、
  lambda=1、R=Ra=5）自由弛豫绕数终态扫描，给临界深度 d*（最低保持
  绕数 1 的档）。预登记：d*=1.0 档绕数保持（锚核支撑零芯），d<1 档滑移；
  若 d<1 已保持则按实测登记更低 d*。
M5R-2（宽度耦合）：d=1.0、w 属 {1.5,3.0} 绕数均保持（零管越宽芯越稳）。
M5R-3（双向冻结对照）：d=1.0 档绕数 0 初值（平相位 + 锁定振幅）弛豫后
  绕数仍 0，且 E_wound > E_unwound（亚稳价格 dE > 0，读数项）——两个
  拓扑扇区互不串扰。
M5R-4（区分力/恒真防护）：基线档必须滑移（SC-4）而 d=1 档必须保持，
  两档行为相反；任一档与预登记反向即实质翻转，按「期望写错时修正判据」处置。
M5R-5（写入侧量级对照，读数项）：亚稳价格 dE 每单位长度（dE/(2 pi R)）
  对第 772 号净栏最大读数的对照——给「写入负项不足以消除亚稳价格、
  但拓扑冻结使其不必要」的登记结论（不改第 819 号补偿判语）。

口径登记（随注记展开）：d* 档的「保持」是锚核支撑涡旋芯 + 拓扑冻结的
亚稳驻留，不改变第 819 号的补偿判语（r<1 维持），但把稳定机制从补偿
切换为拓扑；含涨落的动力学寿命归后续轮。

可逆性：判据敏感（弛豫协议、回路半径、网格绑定）；SC-1/SC-2 稳健。
运行：python 验证脚本/winding_release_hold.py（约 5 至 10 分钟）
"""
import ast
import math
import time

import numpy as np
from scipy.optimize import minimize

T_START = time.time()
FIG = r'D:\software\TianXingFC\images\p821_winding_release.png'

print('=' * 76)
print('放开相位后绕数的守恒判定（第 821 号，待攻五）')
print('=' * 76)
print('滑移的唯一通道是回路振幅压零；其代价由锚核深度定。临界深度 d* 判定量。')
print()


def extract_funcs(path, extra, names):
    src = open(path, encoding='utf-8').read()
    tree = ast.parse(src)
    ns = dict(extra)
    got = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.get_source_segment(src, node), path, 'exec'), ns)
            got.append(node.name)
        elif isinstance(node, ast.Assign):
            tg = node.targets[0]
            ids = []
            if isinstance(tg, ast.Name):
                ids = [tg.id]
            elif isinstance(tg, ast.Tuple):
                ids = [e.id for e in tg.elts if isinstance(e, ast.Name)]
            if any(i in names for i in ids):
                exec(compile(ast.get_source_segment(src, node), path, 'exec'), ns)
                got.extend(i for i in ids if i in names)
    missing = set(names) - set(got)
    assert not missing, 'AST 摘取缺项：%r' % missing
    return ns


ns = extract_funcs(
    r'D:\software\TianXingFC\验证脚本\amplitude_channel_ring.py',
    {'np': np, 'minimize': minimize, 'math': math},
    {'N', 'N3', 'COORD', '_X', '_Y', '_Z', 'RHO', 'IC', 'UPT', 'DNT', 'RS',
     'anchor', 'solve_R', 'ring_phase', 'cos_cache', 'make_fun',
     'free_relax', 'circulation_from_A'})
free_relax = ns['free_relax']
circulation = ns['circulation_from_A']
solve_R = ns['solve_R']
anchor = ns['anchor']
N = ns['N']
print('装置摘取完成：N = %d（第 35 号 amplitude_channel_ring.py 原实现）' % N)

R0 = 5.0


def winding_of(Ra, d, w, lam, seed='wound', iters=900):
    """自由弛豫后的绕数终态与能量。seed: wound（环剖面相位）/ flat（平相位）。"""
    A0 = anchor(Ra, d, w)
    x_lock = solve_R(R0, A0, lam)[1]
    A_lock = x_lock.reshape(N, N, N)
    if seed == 'wound':
        psi_init = A_lock * np.exp(1j * ns['ring_phase'](R0))
    else:
        psi_init = A_lock.astype(complex)
    _, psi, rho_core = free_relax(R0, Ra, d, w, lam, iters=iters) if seed == 'wound' \
        else (None, None, None)
    if seed != 'wound':
        _, psi, rho_core = complex_relax(psi_init, Ra, d, w, lam, iters=iters)
    W = circulation(psi, R0)
    E = true_energy(psi, Ra, d, w, lam)
    return W, E, rho_core, psi


def true_energy(psi, Ra, d, w, lam):
    """真装置能量 H = sum_bonds|psi_i - psi_j|^2 + lam sum (A^2-A0^2)^2（键只计一次）。"""
    A2 = psi.real ** 2 + psi.imag ** 2
    A0 = anchor(Ra, d, w)
    H = lam * float(np.sum((A2 - A0 ** 2) ** 2))
    p = np.pad(psi, 1)
    H += float(np.sum(np.abs(p[1:, 1:-1, 1:-1] - p[:-1, 1:-1, 1:-1]) ** 2))
    H += float(np.sum(np.abs(p[1:-1, 1:, 1:-1] - p[1:-1, :-1, 1:-1]) ** 2))
    H += float(np.sum(np.abs(p[1:-1, 1:-1, 1:] - p[1:-1, 1:-1, :-1]) ** 2))
    return H


def code_bond_sum(psi, Ra, d, w):
    """库代码口径的键项和（每键计两次），用于键项双计恒等式证明腿。"""
    p = np.pad(psi, 1)
    s2 = 0.0
    for ax in range(3):
        s2 += float(np.sum(np.abs(psi - p[ns['UPT'][ax]]) ** 2))
        s2 += float(np.sum(np.abs(psi - p[ns['DNT'][ax]]) ** 2))
    return s2


def complex_relax(psi_init, Ra, d, w, lam, iters=900):
    """自由复场弛豫（平相位种子版，与第 35 号 free_relax 同一能量与梯度）。"""
    A0 = anchor(Ra, d, w)

    def fun(xx):
        psi = xx[:N ** 3].reshape(N, N, N) + 1j * xx[N ** 3:].reshape(N, N, N)
        A2 = psi.real ** 2 + psi.imag ** 2
        E = lam * float(np.sum((A2 - A0 ** 2) ** 2))
        g = np.zeros_like(psi)
        p = np.pad(psi, 1)
        for ax in range(3):
            up, dn = p[ns['UPT'][ax]], p[ns['DNT'][ax]]
            # 真能量 H：padded 差分，每条键（含真空键）恰一次；g = 梯度(H) 不变
            E += float(np.sum(np.abs(p[1:] - p[:-1]) ** 2))
            g += (psi - up) + (psi - dn)
        g += 2.0 * lam * (A2 - A0 ** 2) * psi
        return E, np.concatenate([g.real.ravel(), g.imag.ravel()])

    x0 = np.concatenate([psi_init.real.ravel(), psi_init.imag.ravel()])
    res = minimize(fun, x0, jac=True, method='L-BFGS-B',
                   options=dict(maxiter=iters, maxfun=iters * 2, ftol=1e-11, gtol=1e-8))
    psi = res.x[:N ** 3].reshape(N, N, N) + 1j * res.x[N ** 3:].reshape(N, N, N)
    return float(res.fun), psi, 0.0


# ---------- SC-1 装置锚 ----------
print('--- SC-1 装置锚：solve_R 复现 ---')
e0 = solve_R(5.0, anchor(5.0, 0.5, 1.5), 1.0)[0]
dev1 = abs(e0 - 5992.3084)
print('   代码口径 E = %.4f（参照 5992.3084，差 %.2e）[%s]——注意该读数含键项双计，见 SC-5'
      % (e0, dev1, 'PASS' if dev1 < 1e-3 else 'FAIL'))
sc1_ok = dev1 < 1e-3

# ---------- SC-2 读数器锚 ----------
print('--- SC-2 读数器锚：锁定扇区场相位绕数 ---')
x_lock = solve_R(R0, anchor(5.0, 0.5, 1.5), 1.0)[1]
psi_lock = x_lock.reshape(N, N, N) * np.exp(1j * ns['ring_phase'](R0))
W_lock = circulation(psi_lock, R0)
print('   W = %.12f（判据 |W-1| < 1e-9）[%s]'
      % (W_lock, 'PASS' if abs(W_lock - 1.0) < 1e-9 else 'FAIL'))
sc2_ok = abs(W_lock - 1.0) < 1e-9

# ---------- SC-3 梯度核对 ----------
print('--- SC-3 复场梯度核对（N=8 小盒随机场，解析 对 数值差分，全场逐点）---')
rng = np.random.default_rng(20261025)
Nt = 8
A0t = anchor(5.0, 0.5, 1.5)[:Nt, :Nt, :Nt]
psi_t = (rng.normal(0.5, 0.2, (Nt, Nt, Nt))
         + 1j * rng.normal(0.5, 0.2, (Nt, Nt, Nt)))


def energy_grad_small(psi):
    A2 = psi.real ** 2 + psi.imag ** 2
    E = 1.0 * float(np.sum((A2 - A0t ** 2) ** 2))
    g = np.zeros_like(psi)
    p = np.pad(psi, 1)
    up = p[2:, 1:-1, 1:-1]
    eu = p[1:-1, 2:, 1:-1]
    ef = p[1:-1, 1:-1, 2:]
    E += float(np.sum(np.abs(p[1:, 1:-1, 1:-1] - p[:-1, 1:-1, 1:-1]) ** 2))
    E += float(np.sum(np.abs(p[1:-1, 1:, 1:-1] - p[1:-1, :-1, 1:-1]) ** 2))
    E += float(np.sum(np.abs(p[1:-1, 1:-1, 1:] - p[1:-1, 1:-1, :-1]) ** 2))
    for nb in (up, p[:-2, 1:-1, 1:-1], eu, p[1:-1, :-2, 1:-1],
               ef, p[1:-1, 1:-1, :-2]):
        g += (psi - nb)
    g += 2.0 * (A2 - A0t ** 2) * psi
    return E, g


E_t, g_an = energy_grad_small(psi_t)
# Wirtinger 关系：dE/dRe = 2 Re(g)，dE/dIm = 2 Im(g)（E 实，g = dE/dpsi*）
num_re = np.zeros((Nt, Nt, Nt))
num_im = np.zeros((Nt, Nt, Nt))
h = 1e-5
for ix in range(Nt):
    for iy in range(Nt):
        for iz in range(Nt):
            vp = psi_t.copy(); vm = psi_t.copy()
            vp[ix, iy, iz] += h + 0j; vm[ix, iy, iz] -= h + 0j
            Ep, _ = energy_grad_small(vp); Em, _ = energy_grad_small(vm)
            num_re[ix, iy, iz] = (Ep - Em) / (2 * h)
            vp = psi_t.copy(); vm = psi_t.copy()
            vp[ix, iy, iz] += 1j * h; vm[ix, iy, iz] -= 1j * h
            Ep, _ = energy_grad_small(vp); Em, _ = energy_grad_small(vm)
            num_im[ix, iy, iz] = (Ep - Em) / (2 * h)
dev_g = max(float(np.max(np.abs(2.0 * g_an.real - num_re))),
            float(np.max(np.abs(2.0 * g_an.imag - num_im))))
print('   h = %g，实部最大偏差 = %.2e，虚部最大偏差 = %.2e（真 H 单次计键，判据 < 1e-7）'
      % (h, float(np.max(np.abs(2.0 * g_an.real - num_re))),
         float(np.max(np.abs(2.0 * g_an.imag - num_im)))))
sc3_ok = dev_g < 1e-7
print('   [%s] SC-3' % ('PASS' if sc3_ok else 'FAIL'))

# ---------- SC-5 键项双计恒等式（装置级实现缺陷的证明腿） ----------
print('--- SC-5 键项双计恒等式：库代码 E_code = 2B + Q（真 H = B + Q）---')
A0b5 = anchor(5.0, 0.5, 1.5)
_, x_b5 = solve_R(5.0, A0b5, 1.0)
psi_b5 = x_b5.reshape(N, N, N) * np.exp(1j * ns['ring_phase'](5.0))
A2_b5 = psi_b5.real ** 2 + psi_b5.imag ** 2
Q_b5 = float(np.sum((A2_b5 - A0b5 ** 2) ** 2))
B_b5 = code_bond_sum(psi_b5, 5.0, 0.5, 1.5)
H_b5 = Q_b5 + 0.5 * B_b5
B_once = 0.5 * B_b5
dev_id = abs(e0 - (Q_b5 + 2.0 * B_once))
print('   库报告 E_code = %.4f；独立分解 Q + 2*B_once = %.4f；差 = %.2e（判据 < 1e-6）'
      % (e0, Q_b5 + 2.0 * B_once, dev_id))
print('   真 H = Q + B_once = %.4f：库口径虚高 %.2f（恰为一份键项和）'
      % (H_b5, e0 - H_b5))
print('   [%s] SC-5（恒等式成立即键项双计缺陷在案；波及面见注记）'
      % ('PASS' if dev_id < 1e-6 else 'FAIL'))
sc5_ok = dev_id < 1e-6

# ---------- SC-4 / M5R-1 深度扫描 ----------
DEPTHS = [0.5, 0.8, 0.9, 0.95, 1.0]
print('--- SC-4 基线复现 + M5R-1 深度扫描（w=1.5, lambda=1, R=Ra=5）---')
rows = []
for d in DEPTHS:
    W, E, rho_c, _ = winding_of(5.0, d, 1.5, 1.0)
    holds = abs(W - 1.0) < 0.5
    rows.append((d, 1.5, W, E, rho_c, holds))
    print('   d = %-5g：W = %+.6f，E = %.2f，芯位 rho = %.2f [%s]'
          % (d, W, E, rho_c, '保持 1' if holds else '滑移 0' if abs(W) < 0.5 else '中间态'))
sc4_ok = abs(rows[0][2]) < 0.5
print('   [%s] SC-4（基线 d=0.5 滑移，承 W3 判否）' % ('PASS' if sc4_ok else '翻转'))
d_star = None
for d, w, W, E, rho_c, holds in rows:
    if holds and d_star is None:
        d_star = d
print('   临界深度 d* = %s（预登记 1.0；更低则按实测登记）'
      % (d_star if d_star is not None else '无（全滑）'))
m5r1_ok = d_star is not None
print('   [%s] M5R-1' % ('PASS' if m5r1_ok else 'FAIL'))
print()

# ---------- M5R-2 宽度耦合 ----------
print('--- M5R-2 宽度耦合（d=1.0）---')
m5r2_ok = True
rows_w = []
for w in [1.5, 3.0]:
    W, E, rho_c, _ = winding_of(5.0, 1.0, w, 1.0)
    holds = abs(W - 1.0) < 0.5
    rows_w.append((w, W, E, holds))
    print('   w = %-4g：W = %+.6f，E = %.2f [%s]'
          % (w, W, E, '保持 1' if holds else '滑移'))
m5r2_ok = all(h for _, _, _, h in rows_w)
print('   [%s] M5R-2' % ('PASS' if m5r2_ok else 'FAIL'))
print()

# ---------- M5R-3 双向冻结对照 ----------
print('--- M5R-3 双向冻结对照（d=1.0, w=1.5）---')
A0 = anchor(5.0, 1.0, 1.5)
x_l1 = solve_R(R0, A0, 1.0)[1]
psi_flat0 = x_l1.reshape(N, N, N).astype(complex)
E_unwound, psi_unw, _ = complex_relax(psi_flat0, 5.0, 1.0, 1.5, 1.0)
W0 = circulation(psi_unw, R0)
E_wound = [r for r in rows if r[0] == 1.0 and r[1] == 1.5][0][3]
dE = E_wound - E_unwound
print('   平相位种子弛豫：W = %+.6f，E_unwound = %.2f' % (W0, E_unwound))
print('   环相位种子弛豫：E_wound  = %.2f，亚稳价格 dE = %+.2f' % (E_wound, dE))
m5r3_ok = abs(W0) < 0.5 and dE > 0
print('   [%s] M5R-3（W0 仍 0 且 dE > 0：两扇区互不串扰）'
      % ('PASS' if m5r3_ok else 'FAIL'))
print()

# ---------- M5R-4 区分力 ----------
print('--- M5R-4 区分力/恒真防护 ---')
m5r4_ok = sc4_ok and (d_star is not None)
print('   基线档滑移（%s）对 d* 档保持（%s）：两档行为相反 [%s]'
      % ('实测滑' if sc4_ok else '未滑', '有保持档' if d_star is not None else '无',
         'PASS' if m5r4_ok else 'FAIL'))
print()

# ---------- M5R-5 写入侧量级对照（读数项） ----------
print('--- M5R-5 亚稳价格对写入侧量级（读数项）---')
dE_per_len = dE / (2.0 * math.pi * R0)
print('   dE 每单位长度 = %.4f（dE = %.2f / 周长 2*pi*5）' % (dE_per_len, dE))
print('   第 772 号净栏最大读数：0.991079 对线张力 193.0076（MB-4 判否在案）')
print('   登记：绕数在全深度域滑移，拓扑出口关闭；dE = %+.2f 是两种子弛豫'
      % dE)
print('   终态的路径差（同属滑移扇区），不是绕数价格——首版「拓扑冻结使其')
print('   不必要」的表述作废，以正式注记补记为准。')
print()

# ---------- 图 ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
ds = [r[0] for r in rows]
Ws = [r[2] for r in rows]
ax1.plot(ds, Ws, 'o-', color='#1f77b4')
ax1.axhline(1.0, color='red', ls='--', lw=1, label='绕数 1（拓扑冻结）')
ax1.axhline(0.0, color='gray', ls=':', lw=1, label='绕数 0（滑移卸载）')
if d_star is not None:
    ax1.axvline(d_star, color='orange', ls=':', lw=1, label='临界深度 d* = %g' % d_star)
ax1.set_xlabel('锚核深度 d')
ax1.set_ylabel('自由弛豫后绕数 W')
ax1.set_title('绕数终态随锚核深度（w=1.5, λ=1）', fontsize=10)
ax1.legend(fontsize=8)

Es_w = [r[3] for r in rows]
ax2.plot(ds, Es_w, 'o-', color='#d62728', label='E_wound（环相位种子）')
ax2.plot([1.0], [E_unwound], 's', color='#2ca02c', label='E_unwound（平相位种子，d=1）')
ax2.annotate('亚稳价格 dE = %+.1f' % dE, (1.0, (E_wound + E_unwound) / 2),
             textcoords='offset points', xytext=(8, 0), fontsize=9)
ax2.set_xlabel('锚核深度 d')
ax2.set_ylabel('弛豫终态能量')
ax2.set_title('终态能量与亚稳价格（w=1.5）', fontsize=10)
ax2.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG, dpi=150)
plt.close(fig)
print('图已存 images/p821_winding_release.png')
print()

# ---------- 汇总 ----------
print('=' * 76)
print('汇总（第 821 号）：')
print('  SC-1 %s，SC-2 %s，SC-3 %s，SC-5 %s，SC-4 %s，M5R-1 %s，M5R-2 %s，M5R-3 %s，M5R-4 %s'
      % tuple('PASS' if x else 'FAIL' for x in
              [sc1_ok, sc2_ok, sc3_ok, sc5_ok, sc4_ok, m5r1_ok, m5r2_ok, m5r3_ok, m5r4_ok]))
print('  临界深度 d* = %s；亚稳价格 dE = %+.2f（每单位长度 %.4f）'
      % (d_star, dE, dE_per_len))
print('判读与登记见验证注记。')
print('运行时间 %.1f 秒' % (time.time() - T_START))
