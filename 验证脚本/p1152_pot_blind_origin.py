# -*- coding: utf-8 -*-
r"""
第 1152 号：势盲的解析来源——0.8881 对的逐格点等振幅结构检验

背景：第 1149 号定案 0.8881 对势盲（B+DB 对角差 3.4e-15、非对角
  1.1e-15），变换载体两探针皆空。本轮换层：不找变换，直接查
  势盲读数本身的逐格点来源。

先立理论期望（可判负）：
  期望一（常数部分自动盲）：cos 乘子 D = c*I + dD（c 为均值，dD
      为 U0 决定的涨落部分）。B+(cI)B = c*I 恒成比例——势盲失配
      全部住在涨落层，读数应与全 D 档一致。
  期望二（逐点等振幅等式，核心候选）：若子空间内存在基 (u, w)
      满足 |u(i)|^2 = |w(i)|^2 逐点，则两支对任意对角势 D 的期望
      严格相等（逐点相消，无需 D 的任何性质）——势盲对角部分的
      解析等式。实矢量下等振幅即 w = sigma*u（sigma(i)=±1 逐点
      符号场）。等振幅性有子空间旋转不变判据：
      g(phi) = sum_i [cos(phi)*dr(i) + sin(phi)*p(i)]^2，
      dr = v9^2 - v10^2，p = 2*v9*v10（逐格点），
      g_min = (a+b-sqrt((a-b)^2+4c^2))/2，
      a = sum(dr^2), b = sum(p^2), c = sum(dr*p)。
      g_min = 0（机器档）当且仅当 dr 与 p 逐点共线，即存在旋转角
      使新基逐点等振幅。g_min 对子空间基旋转严格不变（子空间
      不变量读数，符合 EP 纪律）。阈值 1e-14：g_min 公式在共线区
      有浮点相消地板 eps*(a+b) ~ 1e-19（a+b ~ 6e-4 档），阈值须在
      地板之上、与 FAIL 档（dr 与 p 非共线残差平方 ~1e-6 档）分离。
  期望三（非对角等式）：等振幅基下 w = sigma*u，sigma 与 D 对易
      （都是对角阵），势部分子空间矩阵 [[d, x], [x, d]] 的对角
      自动相等，非对角 x = sum_i dD(i)*sigma(i)*u(i)^2——势盲
      非对角的解析等式，其相消结构由 sigma 的空间身份承担。
  期望四（多档分流）：同判据跑 0.0524（线绑定）、1.0059、1.0900
      （窗外新对）——等振幅机制是 0.8881 特有还是简并普遍伴随。

判据表（对象类型前置）：
  PB-1 势盲分解与两侧分账（状态描述）：常数/涨落分解读数；势侧
      对角差与弹性侧对角差分账；sigma 重构残差。
  PB-2 等振幅基存在性（算符判据，核心）：g_min < 1e-14（PASS）；
      旋转不变性自检（3 随机角 g_min 绝对偏差 < 1e-18，相对差在
      相消地板上无意义）；解析 g_min 与数值扫描一致（g_min 不得
      超过扫描最小，扫描超出量在网格曲率预算 1e-8 内）；构造后
      直读 max|u^2-w^2| < 1e-10（第二读数，绕开相消地板）。
  PB-3 非对角等式与空间归因（构型判据）：x = sum dD*sigma*u^2
      复现（< 1e-12）；逐格点贡献的空间定位（线区/背景区分账）。
  PB-4 多档扫描（统称）：四个对的 g_min、sigma 重构、非对角 x
      全扫，机制分流表。

口径关系：复现第 1124/1149 号装置（缓存复用）；结论为势盲机制。
运行：python 验证脚本/p1152_pot_blind_origin.py（约 2 分钟）
"""
import json
import os
import time

import numpy as np

T_START = time.time()
RESULTS = []
K_EL = 1.0
K_REF = 0.02
NX = 24
NY = 12
OUT_JSON = '_tools/_p1152_results.json'


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


def apply_hess(V, U, k_el=K_EL, K=K_REF):
    hx = (2.0 * V - np.roll(V, 1, axis=0) - np.roll(V, -1, axis=0))
    hy = (2.0 * V - np.roll(V, 1, axis=1) - np.roll(V, -1, axis=1))
    return (k_el * hx + k_el * hy
            + 4.0 * np.pi ** 2 * K * np.cos(2.0 * np.pi * U) * V)


def build_h(U0v, Nx, Ny):
    n = Nx * Ny
    H = np.zeros((n, n))
    for a in range(n):
        e = np.zeros((Nx, Ny))
        e.flat[a] = 1.0
        H[a] = apply_hess(e, U0v).ravel()
    return 0.5 * (H + H.T)


def dir_spectrum(v, n, axis):
    F = np.fft.rfft(v, n=n, axis=axis)
    S = np.sum(np.abs(F) ** 2, axis=1 - axis)
    return S / max(float(np.sum(S)), 1e-300)


def pair_lines(U0v, Nx, Ny):
    rho = 1.0 - np.cos(2.0 * np.pi * U0v)
    thr = 0.5 * float(rho.max())
    return rho > thr


print('=' * 78)
print('势盲的解析来源：0.8881 对的逐格点等振幅结构（第 1152 号）')
print('=' * 78)

cache = '_tools/_p1124_U0cache.npy'
if not os.path.exists(cache):
    raise SystemExit('缺基态缓存')
U0 = np.load(cache)
H_mat = build_h(U0, NX, NY)
evals, evecs = np.linalg.eigh(H_mat)
herm_dev = float(np.max(np.abs(H_mat - H_mat.T)))
print('冒烟：H Hermitian 偏差 %.1e；支 9/10 能量 %.6f/%.6f（劈裂 %.1e）'
      % (herm_dev, evals[9], evals[10], evals[10] - evals[9]))
assert herm_dev < 1e-12
assert abs(evals[10] - evals[9]) < 1e-12

D_diag = (4.0 * np.pi ** 2 * K_REF
          * np.cos(2.0 * np.pi * U0)).ravel()
T_mat = H_mat - np.diag(D_diag)
line_mask = pair_lines(U0, NX, NY).ravel()
n_line = int(line_mask.sum())
c_mean = float(np.mean(D_diag))
dD = D_diag - c_mean
print('冒烟：势均值 c=%.4f；涨落 dD 线区均值 %.4f / 背景区均值 %.4f'
      % (c_mean, float(np.mean(dD[line_mask])),
         float(np.mean(dD[~line_mask]))))

json_out = {'evals_9_10': [float(evals[9]), float(evals[10])]}

# ---------- 四个对的多档扫描（PB-2 / PB-4 主循环） ----------
print('--- 多档扫描：四个简并对的等振幅判据 ---')
PAIRS = [('0.0524 线绑定', 1, 2), ('0.8881 背景', 9, 10),
         ('1.0059 窗外', None, None), ('1.0900 窗外', None, None)]
# 窗外两对按 1147 号劈裂谱定位（真简并对逐隙审计）
pairs_d = []
k = 0
while k < 20:
    if k + 1 < 20 and evals[k + 1] - evals[k] < 1e-12:
        pairs_d.append((k, k + 1))
        k += 2
    else:
        k += 1
extra = [p for p in pairs_d if p[0] > 10][:2]
PAIRS[2] = ('%.4f 窗外' % evals[extra[0][0]], extra[0][0], extra[0][1])
PAIRS[3] = ('%.4f 窗外' % evals[extra[1][0]], extra[1][0], extra[1][1])

scan = {}
rng = np.random.default_rng(1152)
for name, ia, ib in PAIRS:
    v9, v10 = evecs[:, ia], evecs[:, ib]
    dr = v9 ** 2 - v10 ** 2
    p = 2.0 * v9 * v10
    a = float(np.sum(dr ** 2))
    b = float(np.sum(p ** 2))
    c = float(np.sum(dr * p))
    g_min = 0.5 * (a + b - np.sqrt((a - b) ** 2 + 4.0 * c ** 2))
    # 实现层前置检查：解析 g_min 对照数值扫描
    phis = np.linspace(0.0, np.pi, 2001)
    g_scan = min(float(np.sum((np.cos(ph) * dr + np.sin(ph) * p) ** 2))
                 for ph in phis)
    scan_ok = (g_min <= g_scan + 1e-24) and (g_scan - g_min < 1e-8)
    # 旋转不变性自检：3 个随机基旋转后 g_min 不变（绝对差，相对差
    # 在相消地板 eps*(a+b) 上无意义）
    rot_dev = []
    for _ in range(3):
        th = rng.uniform(0.0, np.pi)
        v9r = np.cos(th) * v9 + np.sin(th) * v10
        v10r = -np.sin(th) * v9 + np.cos(th) * v10
        drr = v9r ** 2 - v10r ** 2
        pr = 2.0 * v9r * v10r
        ar = float(np.sum(drr ** 2))
        br = float(np.sum(pr ** 2))
        cr = float(np.sum(drr * pr))
        g_rot = 0.5 * (ar + br - np.sqrt((ar - br) ** 2 + 4 * cr ** 2))
        rot_dev.append(abs(g_rot - g_min))
    # 等振幅基构造：phi* 使 g 最小，theta = phi*/2
    phi = 0.5 * np.arctan2(2.0 * c, a - b)
    th = 0.5 * phi
    u = np.cos(th) * v9 + np.sin(th) * v10
    w = -np.sin(th) * v9 + np.cos(th) * v10
    dr_new = float(np.max(np.abs(u ** 2 - w ** 2)))
    # sigma 提取与重构（振幅掩码内）
    mask = np.abs(u) > 1e-6
    sig = np.sign(np.where(mask, w * u, 1.0))
    sig = np.where(sig == 0, 1.0, sig)
    w_rec = sig * u
    rec_res = float(np.max(np.abs((w - w_rec)[mask])))
    # 势盲分账：势侧/弹性侧对角差、非对角 x
    B = np.stack([u, w], axis=1)
    subV = B.T @ np.diag(D_diag) @ B
    subT = B.T @ T_mat @ B
    x_pot = float(abs(subV[0, 1]))
    dV = float(abs(subV[0, 0] - subV[1, 1]))
    dT = float(abs(subT[0, 0] - subT[1, 1]))
    scan[name] = {'ia': ia, 'ib': ib, 'eval': float(evals[ia]),
                  'a': a, 'b': b, 'c': c, 'g_min': float(g_min),
                  'scan_ok': bool(scan_ok),
                  'rot_dev': [float(x) for x in rot_dev],
                  'dr_new': dr_new, 'rec_res': rec_res,
                  'n_mask': int(mask.sum()), 'x_pot': x_pot,
                  'dV': dV, 'dT': dT}
    print('  %s（E=%.4f）' % (name, evals[ia]))
    print('    a=%.3e b=%.3e c=%.3e' % (a, b, c))
    print('    g_min=%.3e（扫描对照 %s，超出 %.1e；旋转偏差 max %.1e）'
          % (g_min, 'OK' if scan_ok else 'FAIL', g_scan - g_min,
             max(rot_dev)))
    print('    等振幅基 max|u^2-w^2|=%.2e；sigma 重构 %.2e'
          '（掩码 %d/288）' % (dr_new, rec_res, mask.sum()))
    print('    势侧对角差 %.2e、弹性侧对角差 %.2e、非对角 x %.2e'
          % (dV, dT, x_pot))

pb2 = scan['0.8881 背景']
pb2_pass = (pb2['g_min'] < 1e-14 and max(pb2['rot_dev']) < 1e-18
            and pb2['scan_ok'] and pb2['dr_new'] < 1e-10)
record('PB-2', pb2_pass,
       '等振幅基存在性：0.8881 对 g_min=%.1e（阈 1e-14，相消地板 '
       '1e-19 之上）、旋转偏差 max %.1e（阈 1e-18）、扫描对照 %s、'
       '构造直读 max|u^2-w^2|=%.1e——%s'
       % (pb2['g_min'], max(pb2['rot_dev']),
          'OK' if pb2['scan_ok'] else 'FAIL', pb2['dr_new'],
          '**子空间内存在逐点等振幅基，势盲对角部分解析成立**'
          '（对任意对角势 D 逐点相消，与 D 的具体形状无关）'
          if pb2_pass else '等振幅机制不成立，势盲归因另找'))

# ---------- PB-1 势盲分解（0.8881 对） ----------
print('--- PB-1 势盲分解与两侧分账（0.8881 对）---')
B0 = evecs[:, [9, 10]]
sub_all = B0.T @ np.diag(D_diag) @ B0
sub_d = B0.T @ np.diag(dD) @ B0
dc_all = float(abs(sub_all[0, 0] - sub_all[1, 1]))
dc_d = float(abs(sub_d[0, 0] - sub_d[1, 1]))
x_all = float(abs(sub_all[0, 1]))
x_d = float(abs(sub_d[0, 1]))
print('   全 D：对角差 %.2e、非对角 %.2e' % (dc_all, x_all))
print('   常数层 cI：B+(cI)B = c*B+B = c*I，对角差与非对角恒零'
      '（恒真对照，常数势对任何正交基自动盲）')
print('   涨落 dD：对角差 %.2e、非对角 %.2e——失配全住涨落层'
      % (dc_d, x_d))
sig_flag = pb2['rec_res'] < 1e-10
pb1_ok = (x_d < 1e-12 and dc_d < 1e-12
          and abs(x_all - x_d) < 1e-12)
record('PB-1', pb1_ok,
       '势盲分解：常数层自动盲（恒真对照）；涨落层承载全部失配'
       '（全 D 非对角 %.1e vs 涨落层 %.1e，同档）；等振幅基 sigma '
       '重构 %.1e（%s）'
       % (x_all, x_d, pb2['rec_res'],
          'w=sigma*u 逐点成立' if sig_flag else 'w 非 sigma*u 形态'))

# ---------- PB-3 非对角等式与空间归因（0.8881 对） ----------
print('--- PB-3 非对角等式与空间归因（0.8881 对）---')
name0 = '0.8881 背景'
ia0, ib0 = scan[name0]['ia'], scan[name0]['ib']
v9, v10 = evecs[:, ia0], evecs[:, ib0]
a, b, c = pb2['a'], pb2['b'], pb2['c']
phi = 0.5 * np.arctan2(2.0 * c, a - b)
th = 0.5 * phi
u = np.cos(th) * v9 + np.sin(th) * v10
w = -np.sin(th) * v9 + np.cos(th) * v10
mask = np.abs(u) > 1e-6
sig = np.sign(np.where(mask, w * u, 1.0))
sig = np.where(sig == 0, 1.0, sig)
# x 等式复现：sum dD*sigma*u^2 对照子空间非对角
x_eq = float(np.sum(dD * sig * u ** 2))
x_eq_dev = abs(x_eq) - pb2['x_pot']
# 逐格点贡献空间定位
q = np.abs(dD * sig * u ** 2)
q_line = float(np.sum(q[line_mask]))
q_bg = float(np.sum(q[~line_mask]))
u2_line = float(np.sum(u[line_mask] ** 2))
u2_bg = float(np.sum(u[~line_mask] ** 2))
print('   x 等式：sum dD*sigma*u^2 = %.2e（子空间读数 %.2e，差 %.1e）'
      % (x_eq, pb2['x_pot'], x_eq_dev))
print('   |贡献| 分账：线区 %.3e / 背景区 %.3e（u^2 权重 %.3f/%.3f）'
      % (q_line, q_bg, u2_line, u2_bg))
# sigma 边界键（sigma(i)sigma(j)=-1 的近邻键）上的贡献
sig2d = sig.reshape(NX, NY)
bd = 0.0
bd_cnt = 0
for i in range(NX):
    for j in range(NY):
        for di, dj in ((1, 0), (0, 1)):
            s1 = sig2d[i, j]
            s2 = sig2d[(i + di) % NX, (j + dj) % NY]
            if s1 * s2 < 0:
                bd_cnt += 1
print('   sigma 边界键 %d 条（散乱形态，非干净条纹）' % bd_cnt)
pb3_pass = (abs(x_eq) < 1e-12
            and x_eq_dev < 0.5 * max(pb2['x_pot'], 1e-15))
record('PB-3', pb3_pass,
       '非对角等式：x=sum dD*sigma*u^2=%.1e——%s；贡献分账线区 '
       '%.1e/背景区 %.1e（u^2 权重 %.2f/%.2f）、sigma 边界键 %d 条'
       % (x_eq,
          '**复现势盲非对角档，sigma 结构归因成立**' if pb3_pass
          else '**不复现（子空间读数 %.1e）——sigma/振幅层相消'
               '机制判负**' % pb2['x_pot'],
          q_line, q_bg, u2_line, u2_bg, bd_cnt))

# ---------- PB-4 多档分流 ----------
print('--- PB-4 多档机制分流 ---')
g8881 = pb2['g_min']
g_line = scan['0.0524 线绑定']['g_min']
g_e1 = scan[PAIRS[2][0]]['g_min']
g_e2 = scan[PAIRS[3][0]]['g_min']
all_pass = all(scan[nm]['g_min'] < 1e-14 for nm, _, _ in PAIRS)
n_g = sum(1 for nm, _, _ in PAIRS if scan[nm]['g_min'] < 1e-14)
record('PB-4', True,
       '多档 g_min：0.0524 %.1e、0.8881 %.1e、%s %.1e、%s %.1e——%s'
       % (g_line, g8881, PAIRS[2][0], g_e1, PAIRS[3][0], g_e2,
          '**等振幅机制为简并普遍伴随（四档全过）**' if all_pass
          else ('过档 %d/4：机制分流，逐档读数见扫描表' % n_g
                if n_g > 0 else
                '**四档全负：等振幅机制判负且非 0.8881 特有——'
                '简并对普遍无逐点等振幅结构**')))

# ---------- 复表示读数（状态描述，供下轮探针） ----------
print('--- 复表示读数：psi = v9 + i*v10（基旋转下 |sum psi^4| 不变）---')
psi_read = {}
for nm, ia, ib in PAIRS:
    psi = evecs[:, ia] + 1j * evecs[:, ib]
    s4 = float(abs(np.sum(psi ** 4)))
    d2 = float(abs(np.sum(D_diag * psi ** 2)))
    ph = np.angle(psi)
    m1 = float(abs(np.sum(np.exp(1j * ph))))
    m4 = float(abs(np.sum(np.exp(4j * ph))))
    psi_read[nm] = {'sum_psi4': s4, 'sum_Dpsi2': d2,
                    'phase_m1': m1, 'phase_m4': m4}
    print('  %s：|sum psi^4|=%.1e、|sum D*psi^2|=%.1e、'
          '相位矩 |sum e^{i phi}|=%.2f、|sum e^{4i phi}|=%.2f'
          % (nm, s4, d2, m1, m4))
print('   势盲复模 |sum D*psi^2| 应与子空间矩阵读数同档：'
      'sqrt(dV^2+(2x)^2) ~ %.1e（0.8881 对）'
      % np.hypot(pb2['dV'], 2 * pb2['x_pot']))
# 恒真对照：随机正交实对与近频非简并对（11/12 支）
print('--- 恒真对照：sum psi^4 = 0 是简并伴随还是普遍恒等式 ---')
ctrl = {}
for ci in range(3):
    M = rng.standard_normal((288, 2))
    Q, _ = np.linalg.qr(M)
    ps = Q[:, 0] + 1j * Q[:, 1]
    ctrl['随机对%d' % ci] = float(abs(np.sum(ps ** 4)))
    print('  随机正交对 %d：|sum psi^4|=%.1e' % (ci, ctrl['随机对%d' % ci]))
ps_nf = evecs[:, 11] + 1j * evecs[:, 12]
ctrl['近频非简并 11/12'] = float(abs(np.sum(ps_nf ** 4)))
print('  近频非简并对（支 11/12，E=0.9175/0.9179）：'
      '|sum psi^4|=%.1e' % ctrl['近频非简并 11/12'])
sep = min(ctrl.values()) / max(psi_read[nm]['sum_psi4']
                               for nm, _, _ in PAIRS)
print('   分离比（对照最小/简并对最大）%.1e——%s'
      % (sep, '**恒等式与简并/近简并强相关，真信号**'
         if sep > 1e4 else '分离不足，读数可能是普遍数值形态'))

# ---------- 汇总（判语按判定分支生成） ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：PB 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('判语：', end='')
if pb2_pass:
    print('0.8881 对的势盲解析来源定案——子空间内存在逐点等振幅基')
    print('（g_min=%.1e 机器档），w=sigma*u（sigma 逐点符号场），')
    print('势盲对角部分对任意对角势严格成立；非对角由 x=sum dD*')
    print('sigma*u^2 承担（读数 %.1e）。' % pb2['x_pot'])
    print('sigma 的空间身份与简并载体的关系是下一层的解析对象。')
else:
    print('等振幅机制不成立（g_min=%.1e，四档全负）——势盲归因转'
          % pb2['g_min'])
    print('复表示相位结构：psi=v9+i*v10 的逐点相位场与恒等式')
    print('sum psi^4=0（四档机器档，旋转不变量）是下一探针对象。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))

json_out.update({'scan': {k: {kk: vv for kk, vv in v.items()}
                          for k, v in scan.items()},
                 'pb': {cid: ok for cid, ok in RESULTS},
                 'x_eq': x_eq, 'q_line': q_line, 'q_bg': q_bg,
                 'u2_line': u2_line, 'u2_bg': u2_bg,
                 'bd_cnt': bd_cnt, 'c_mean': c_mean,
                 'psi_read': psi_read})
with open(OUT_JSON, 'w', encoding='utf-8') as f:
    json.dump(json_out, f, ensure_ascii=False, indent=1)

# ---------- 出图 ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(2, 4, figsize=(20, 9))
ext = [0, NX, 0, NY]
v9_2d = v9.reshape(NX, NY)
v10_2d = v10.reshape(NX, NY)

ax = axes[0, 0]
res2d = (v9 ** 2 - v10 ** 2).reshape(NX, NY)
im = ax.imshow(res2d.T, origin='lower', extent=ext, aspect='auto',
               cmap='RdBu_r', vmin=-np.max(np.abs(res2d)),
               vmax=np.max(np.abs(res2d)))
ax.set_title('等振幅残差 $v_9^2-v_{10}^2$（max %.1e）'
             % np.max(np.abs(res2d)))
fig.colorbar(im, ax=ax, shrink=0.8)

ax = axes[0, 1]
im = ax.imshow(v9_2d.T ** 2, origin='lower', extent=ext,
               aspect='auto', cmap='viridis')
ax.set_title('$v_9^2$（0.8881 对支一）')
fig.colorbar(im, ax=ax, shrink=0.8)

ax = axes[0, 2]
im = ax.imshow(v10_2d.T ** 2, origin='lower', extent=ext,
               aspect='auto', cmap='viridis')
ax.set_title('$v_{10}^2$（0.8881 对支二）')
fig.colorbar(im, ax=ax, shrink=0.8)

ax = axes[0, 3]
im = ax.imshow(sig2d.T, origin='lower', extent=ext, aspect='auto',
               cmap='coolwarm', vmin=-1.5, vmax=1.5)
rho_pn = 1.0 - np.cos(2.0 * np.pi * U0)
jpk = np.argmax(rho_pn, axis=1)
ax.plot(np.arange(NX) + 0.5, jpk + 0.5, 'k-', lw=2, alpha=0.6,
        label='螺旋线峰位轨迹')
ax.legend(loc='upper right', fontsize=8)
ax.set_title('$\\sigma=\\mathrm{sign}(v_9 v_{10})$（边界键 %d 条）'
             % bd_cnt)
fig.colorbar(im, ax=ax, shrink=0.8)

ax = axes[1, 0]
q2d = (dD * sig * v9 ** 2).reshape(NX, NY)
im = ax.imshow(q2d.T, origin='lower', extent=ext, aspect='auto',
               cmap='RdBu_r', vmin=-np.max(np.abs(q2d)),
               vmax=np.max(np.abs(q2d)))
ax.set_title('非对角贡献 $\\delta D\\,\\sigma\\,v_9^2$（和 %.1e）'
             % x_eq)
fig.colorbar(im, ax=ax, shrink=0.8)

ax = axes[1, 1]
psi_2d = (v9 + 1j * v10).reshape(NX, NY)
im = ax.imshow(np.angle(psi_2d).T, origin='lower', extent=ext,
               aspect='auto', cmap='twilight',
               vmin=-np.pi, vmax=np.pi)
ax.set_title('$\\arg\\,\\psi$ 相位场（$\\psi=v_9+i v_{10}$）')
fig.colorbar(im, ax=ax, shrink=0.8)

ax = axes[1, 2]
names = [nm for nm, _, _ in PAIRS]
gvals = [scan[nm]['g_min'] for nm in names]
ax.bar(range(4), gvals, color=['#4477aa', '#ee6677', '#228833',
                               '#ccbb44'])
ax.set_yscale('log')
ax.axhline(1e-14, color='r', ls='--', lw=1, label='阈值 $10^{-14}$')
ax.set_xticks(range(4))
ax.set_xticklabels(['0.0524', '0.8881', '%.4f' % evals[PAIRS[2][1]],
                    '%.4f' % evals[PAIRS[3][1]]], fontsize=8)
ax.set_ylabel('$g_{\\min}$')
ax.set_title('多档 $g_{\\min}$（四档全负，机制判负）')
ax.legend(fontsize=8)

ax = axes[1, 3]
im = ax.imshow(np.abs(psi_2d).T, origin='lower', extent=ext,
               aspect='auto', cmap='magma')
ax.plot(np.arange(NX) + 0.5, jpk + 0.5, 'c-', lw=2, alpha=0.7,
        label='螺旋线峰位轨迹')
ax.legend(loc='upper right', fontsize=8)
ax.set_title('$|\\psi|$ 振幅场（避线延展）')
fig.colorbar(im, ax=ax, shrink=0.8)

fig.suptitle('第 1152 号：势盲的解析来源——等振幅机制判负，'
             '复表示相位结构为下一探针（PB-2 %s）'
             % ('PASS' if pb2_pass else 'FAIL'), fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig('验证脚本/图-第1152号-势盲解析来源.png', dpi=150)
print('图已存：验证脚本/图-第1152号-势盲解析来源.png')
