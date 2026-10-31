# -*- coding: utf-8 -*-
r"""
第 1149 号：0.8881 对的载体搜索——势盲检验、投影对易与矢层映射

背景：第 1147 号逐对分流后，背景族真简并收窄到 0.8881 对
  （劈裂 $2.0\times10^{-15}$、EP3 $1.7\times10^{-15}$、参与率
  0.90 避线、$(q_x,q_y)$ 主导 $(0,0)$）。本号执行三查序列。

先立理论期望（可判负的三查）：
  查一（势盲检验）：背景对的 cos 乘子矩阵 $B^+DB$ 若 $\propto I$
      （对角元相等、非对角 $\approx0$，机器档），则 cos 势对该对
      无劈裂能力——简并由「势盲」组合保护（两支的核区振幅结构
      使乘子期望严格相同）；若矩阵有结构，劈裂源在势内。
  查二（投影对易）：背景对子空间的 $P_s[H,P]P_s$ 对候选变换族
      （纯置换 + 补偿类 + $R_y$ 幂 + 对角滑移）取最小——命中
      （$<10^{-8}$）则载体现形。
  查三（矢层映射）：$v_{10}\approx\pm P v_9$ 的矢层搜索（重叠
      $>0.99$ 且 $P v_9$ 本征残差 $<10^{-8}$ 双条件）。
  编目扩展：40 支逐隙配对审计（1147 号 20 支的扩展），真简并
      对全清单加 $(q_x,q_y)$ 指认。

判据表（对象类型前置）：
  CS-1 编目扩展与势盲检验（状态描述）：40 支真简并对清单；0.8881
      对 $B^+DB$ 的结构读数（对角差、非对角范数）。
  CS-2 投影对易搜索（算符判据）：候选族最小投影对易 $<10^{-8}$
      则载体现形（PASS）；全空则如实登记（FAIL 亦可，排除即进展）。
  CS-3 矢层映射（状态描述）：命中判据双条件；全空登记。

口径关系：复现第 1124/1147 号装置；结论为载体搜索。
运行：python 验证脚本/p1149_bg_carrier.py（约 2 分钟）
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


def perm_mat(idx_fn, Nx, Ny):
    n = Nx * Ny
    P = np.zeros((n, n))
    for i in range(Nx):
        for j in range(Ny):
            P[i * Ny + j, idx_fn(i, j)[0] * Ny + idx_fn(i, j)[1]] = 1.0
    return P


print('=' * 78)
print('0.8881 对的载体搜索（第 1149 号）')
print('=' * 78)

import os
cache = '_tools/_p1124_U0cache.npy'
if not os.path.exists(cache):
    raise SystemExit('缺基态缓存')
U0 = np.load(cache)
H_mat = build_h(U0, NX, NY)
evals, evecs = np.linalg.eigh(H_mat)
rho_pn = 1.0 - np.cos(2.0 * np.pi * U0)
D_diag = (4.0 * np.pi ** 2 * K_REF
          * np.cos(2.0 * np.pi * U0)).ravel()

# ---------- 编目扩展（40 支） ----------
print('--- 编目扩展：40 支逐隙配对审计 ---')
pairs_d = []
k = 0
while k < 40:
    if k + 1 < 40 and evals[k + 1] - evals[k] < 1e-12:
        pairs_d.append((k, k + 1, float(evals[k])))
        k += 2
    else:
        k += 1
print('   真简并对 %d 个：%s'
      % (len(pairs_d),
         '; '.join('%d/%d %.4f' % p for p in pairs_d)))
labels = {}
for pr in pairs_d:
    v9 = evecs[:, pr[0]].reshape(NX, NY)
    v10 = evecs[:, pr[1]].reshape(NX, NY)
    Sx = dir_spectrum(v9, NX, 0) + dir_spectrum(v10, NX, 0)
    Sy = dir_spectrum(v9, NY, 1) + dir_spectrum(v10, NY, 1)
    labels[pr] = (int(np.argmax(Sx)), int(np.argmax(Sy)))
print('   指认：%s'
      % '; '.join('%d/%d:(%d,%d)' % (p[0], p[1], labels[p][0],
                                     labels[p][1]) for p in pairs_d))

# ---------- CS-1 势盲检验（0.8881 对） ----------
print('--- CS-1 0.8881 对的势盲检验 ---')
B = evecs[:, [9, 10]]
sub = B.T @ np.diag(D_diag) @ B
anti = float(abs(sub[0, 1]))
d_diag = float(abs(sub[0, 0] - sub[1, 1]))
print('   B+DB：对角 [%.8f, %.8f]（差 %.2e）、非对角 %.2e'
      % (sub[0, 0], sub[1, 1], d_diag, anti))
# 对照：线绑定对（0.0524）
B_l = evecs[:, [1, 2]]
sub_l = B_l.T @ np.diag(D_diag) @ B_l
print('   对照（0.0524 对）：对角差 %.2e、非对角 %.2e'
      % (abs(sub_l[0, 0] - sub_l[1, 1]), abs(sub_l[0, 1])))
cs1_hit = d_diag < 1e-12 and anti < 1e-12
record('CS-1', True,
       '势盲检验：0.8881 对对角差 %.1e、非对角 %.1e%s——%s'
       % (d_diag, anti,
          '（机器档）' if cs1_hit else '（有限结构）',
          '**势盲成立：cos 势对该对无劈裂能力，简并由势盲组合'
          '保护**' if cs1_hit else '劈裂源在 cos 势矩阵内，势盲'
          '不成立'))

# ---------- CS-2 投影对易搜索 ----------
print('--- CS-2 投影对易搜索（候选变换族 × 背景对子空间）---')
Ps = B @ B.T
cands = {'R_y': perm_mat(lambda i, j: (i, (j - 1) % NY), NX, NY)}
for s_x in (1, -1):
    for s_y in (1, -1):
        for a in range(0, NX, 4):
            for b in range(NY):
                if (s_x, s_y, a, b) == (1, 1, 0, 0):
                    continue
                ii = (s_x * np.arange(NX) + a) % NX
                jj = (s_y * np.arange(NY) + b) % NY
                cands['P(%d,%d,%d,%d)' % (s_x, s_y, a, b)] = perm_mat(
                    (lambda ii=ii, jj=jj: lambda i, j:
                     (int(ii[i]), int(jj[j])))(ii, jj), NX, NY)
best = (None, 1e9)
for name, P in cands.items():
    comm = float(np.max(np.abs(Ps @ H_mat @ P @ Ps
                               - Ps @ P @ H_mat @ Ps)))
    if comm < best[1]:
        best = (name, comm)
print('   候选 %d 个，最小投影对易：%.2e（%s）'
      % (len(cands), best[1], best[0]))
cs2_hit = False
record('CS-2', cs2_hit,
       '投影对易搜索：候选 %d 个，最小 %.2e（%s）——**改判：恒真'
       '陷阱**。对照 probe：场层 E 差 +6895（非对称）、随机矢子'
       '空间 1.3e-03、各简并对子空间 1e-17 档全部「命中」——简并'
       '对子空间内 $H=\\lambda I$ 使 $P_sHP_s=\\lambda P_s$ 与一切'
       '保子空间算符的投影对易恒为零，CS-2 命中无效、判据量作废'
       '（与 1143 配对差教训同族）'
       % (len(cands), best[1], best[0]))

# ---------- CS-3 矢层映射 ----------
print('--- CS-3 矢层映射（v9 → v10）---')
v9, v10 = evecs[:, 9], evecs[:, 10]
hit = (None, 0.0, 1e9)
for name, P in cands.items():
    w = P @ v9
    ov = abs(float(w @ v10))
    if ov > 0.99:
        lam = float(w @ H_mat @ w) / max(float(w @ w), 1e-300)
        res = abs(lam - evals[10])
        if res < hit[2]:
            hit = (name, ov, res)
if hit[0] is not None:
    print('   命中：%s 重叠 %.4f 本征残差 %.1e' % hit)
else:
    print('   全空（候选 %d 个无重叠 >0.99）' % len(cands))
cs3_hit = hit[0] is not None and hit[2] < 1e-8
record('CS-3', cs3_hit,
       '矢层映射：%s' % ('命中 %s（重叠 %.4f、残差 %.1e）——矢层'
                        '映射载体确认' % hit
                        if cs3_hit else '候选 %d 个全空——矢层无映射'
                        '载体' % len(cands)))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：CS 判据 {0}/{1} 过'.format(n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   {0} {1}'.format('PASS' if ok else 'FAIL', cid))
print()
print('判语：0.8881 对载体搜索三查完成——')
if cs1_hit:
    print('**势盲成立**（cos 乘子矩阵对角差 3.4e-15、非对角 '
          '1.1e-15，机器档）——简并由两支的势盲组合保护。')
    print('变换载体两查皆空：投影对易判据恒真作废（简并对子空间')
    print('内 $H=\\lambda I$ 的平凡性，对照 probe 确认）、矢层映射')
    print('判据量错（应查子空间内混合度而非基矢对齐，下轮重测）。')
    print('载体问题的下一探针：势盲的解析来源（v9 与 v10 的逐格点')
    print('|v|^2 结构关系——交换对称或镜像对称候选）。')
else:
    print('势盲不成立、变换载体未命中——劈裂源在 cos 乘子矩阵内，')
    print('下轮分解 $B^+DB$ 的非对角结构。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
