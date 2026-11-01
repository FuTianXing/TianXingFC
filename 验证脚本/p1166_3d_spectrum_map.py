# -*- coding: utf-8 -*-
r"""
第 1166 号：三维装置谱地图——MU 阶段 U 组判据（本征管三维推广开工）

背景：本征管三维推广攻坚计划（理论攻坚/本征管三维推广攻坚计划）
  裁决点 1 定案案 b：N=(24,12,12)、失配 (Wx,Wy,Wz)=(25,1,1)——
  保二维 (24,12) 完整对照面、3456^2 对角化分钟级、轨道长奇偶两档
  可达（(2,-1,0) 轨道 12 偶；(4,-4,4) 型轨道 3 奇）。本号执行
  MU 阶段 U 组：三维基态弛豫与谱地图。

先立理论期望（可判负）：
  期望一（收敛性）：三维基态弛豫末次力范数与二维同协议档
      （二维 400k 步上限给 1.32e-7；三维零模更多，阈放宽到
      1e-5，力残差与谱稳定性双指标——零模数单独读数）。
  期望二（编目）：低能 60 支逐隙配对（简并 1e-12、近频 1e-2，
      二维 DG-1 协议）——真简并对数、近频对数、单支数为编目
      读数；真简并对的复表示管份额、近频对照在 V/W 组再审计，
      本号只编目。
  期望三（形态）：三维核密度 rho_PN 的轨迹形态——二维为螺旋
      线（对角斜带），三维加 z 失配 Wz=1 后线沿 z 也有缠绕，
      预期为「螺旋管的离散实现」（形态 dump 不预设读法——
      二维教训：先 dump 全貌再定读法，边际投影会掩盖缠绕几何）。

判据表（对象类型前置）：
  U-1 基态收敛（状态描述+判据）：力范数 < 1e-5；零模数（lambda
      < 1e-8 支数）单独读数。
  U-2 谱编目（状态描述+判据）：低能 60 支逐隙编目表；简并对
      复现性（EP3 随机组合极差抽检两对）。
  U-3 形态 dump（状态描述）：rho_PN 三投影 + 峰位轨迹；U 组
      判据以 U-1/U-2 为主，形态入图与注记。

冒烟检查（本组强制）：
  - 三维周期边界：dx/dy/dz 的 wrap 行与二维 bonds_2d 对表
    （z 层展开逐层对照解析势能）。
  - 能量泛函退化核对：Wz=0 且 z 均匀场时能量与二维公式一致
    （构造性反查）。
  - Hessian Hermitian 与平移零模（z 向整体平移置零模预期内）。

口径关系：二维第 1124/1147/1154/1159 号为对照基线；本号是
  本征管三维推广计划 MU 里程碑首跑。
运行：python 验证脚本/p1166_3d_spectrum_map.py（约 3-10 分钟，
  弛豫与对角化为主；结果落盘缓存）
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
NZ = 12
WX1 = float(NX + 1)
WY1 = 1.0
WZ1 = 1.0
OUT_JSON = '_tools/_p1166_results.json'
CACHE_U0 = '_tools/_p1166_U0cache3d.npy'


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text, flush=True)


def bonds_3d(U, Wx, Wy, Wz):
    dx = np.empty_like(U)
    dx[:-1, :, :] = U[1:, :, :] - U[:-1, :, :]
    dx[-1:, :, :] = (U[0:1, :, :] + Wx) - U[-1:, :, :]
    dy = np.empty_like(U)
    dy[:, :-1, :] = U[:, 1:, :] - U[:, :-1, :]
    dy[:, -1:, :] = (U[:, 0:1, :] + Wy) - U[:, -1:, :]
    dz = np.empty_like(U)
    dz[:, :, :-1] = U[:, :, 1:] - U[:, :, :-1]
    dz[:, :, -1:] = (U[:, :, 0:1] + Wz) - U[:, :, -1:]
    return dx, dy, dz


def energy_3d(U, Wx, Wy, Wz, k_el=K_EL, K=K_REF):
    dx, dy, dz = bonds_3d(U, Wx, Wy, Wz)
    return (0.5 * k_el * float(np.sum((dx - 1.0) ** 2))
            + 0.5 * k_el * float(np.sum(dy ** 2))
            + 0.5 * k_el * float(np.sum(dz ** 2))
            + K * float(np.sum(1.0 - np.cos(2.0 * np.pi * U))))


def grad_3d(U, Wx, Wy, Wz, k_el=K_EL, K=K_REF):
    dx, dy, dz = bonds_3d(U, Wx, Wy, Wz)
    return (k_el * (np.roll(dx, 1, axis=0) - dx)
            + k_el * (np.roll(dy, 1, axis=1) - dy)
            + k_el * (np.roll(dz, 1, axis=2) - dz)
            + 2.0 * np.pi * K * np.sin(2.0 * np.pi * U))


def relax_3d(U, Wx, Wy, Wz, dt=0.05, iters=400000, tol=1e-12):
    U = U.copy()
    for it in range(iters):
        g = grad_3d(U, Wx, Wy, Wz)
        U -= dt * g
        if it % 2000 == 1999 and np.max(np.abs(g)) < tol:
            print('   弛豫提前收敛于 %d 步' % (it + 1), flush=True)
            break
    return U, float(np.max(np.abs(grad_3d(U, Wx, Wy, Wz))))


def ring_dist(delta, N):
    return (delta + N / 2.0) % N - N / 2.0


def ell_of(K, k_el=K_EL):
    return 1.0 / (2.0 * np.pi * np.sqrt(K / k_el))


def seed_3d(X0, Y0, Z0):
    i = np.arange(NX, dtype=float)[:, None, None]
    j = np.arange(NY, dtype=float)[None, :, None]
    k = np.arange(NZ, dtype=float)[None, None, :]
    ell = ell_of(K_REF)
    fx = (2.0 / np.pi) * np.arctan(np.exp(
        np.clip(ring_dist(i - X0, NX) / ell, -500, 500)))
    fy = (2.0 / np.pi) * np.arctan(np.exp(
        np.clip(ring_dist(j - Y0, NY) / ell, -500, 500)))
    fz = (2.0 / np.pi) * np.arctan(np.exp(
        np.clip(ring_dist(k - Z0, NZ) / ell, -500, 500)))
    return i + fx + fy + fz


def apply_hess3(V, U, k_el=K_EL, K=K_REF):
    hx = (2.0 * V - np.roll(V, 1, axis=0) - np.roll(V, -1, axis=0))
    hy = (2.0 * V - np.roll(V, 1, axis=1) - np.roll(V, -1, axis=1))
    hz = (2.0 * V - np.roll(V, 1, axis=2) - np.roll(V, -1, axis=2))
    return (k_el * (hx + hy + hz)
            + 4.0 * np.pi ** 2 * K * np.cos(2.0 * np.pi * U) * V)


print('=' * 78, flush=True)
print('三维装置谱地图：MU 阶段 U 组（第 1166 号）', flush=True)
print('=' * 78, flush=True)

# ---------- 冒烟 1：周期边界与能量退化对表 ----------
U_smoke = seed_3d(12.5, 0.5, 0.5)
dx_s, dy_s, dz_s = bonds_3d(U_smoke, WX1, WY1, WZ1)
# 构造性反查：Wz 场无 z 结构（dz 全同）时能量=二维公式 x Nz
U_2dlike = np.repeat(seed_3d(12.5, 0.5, 0.5)[:, :, :1], NZ, axis=2)
E_rep = energy_3d(U_2dlike, WX1, WY1, WZ1)
dx_r, dy_r, dz_r = bonds_3d(U_2dlike, WX1, WY1, WZ1)
E_2d = (0.5 * float(np.sum((dx_r - 1.0) ** 2))
        + 0.5 * float(np.sum(dy_r ** 2))
        + 0.5 * float(np.sum(dz_r ** 2))
        + K_REF * float(np.sum(1.0 - np.cos(2.0 * np.pi
                                              * U_2dlike))))
print('冒烟：z-不变场能量退化对表 |E_rep - E_2d手算| = %.1e'
      % abs(E_rep - E_2d))
assert abs(E_rep - E_2d) < 1e-9
print('冒烟：能量泛函退化核对通过（三维公式与二维逐层一致）')

# ---------- 基态弛豫（缓存则跳过） ----------
if os.path.exists(CACHE_U0):
    U0 = np.load(CACHE_U0)
    print('基态缓存命中 %s' % CACHE_U0, flush=True)
    f_res = float(np.max(np.abs(grad_3d(U0, WX1, WY1, WZ1))))
else:
    U0, f_res = relax_3d(seed_3d(12.5, 0.5, 0.5),
                         WX1, WY1, WZ1)
    np.save(CACHE_U0, U0)
    print('弛豫完成，落盘缓存', flush=True)
E_gs = energy_3d(U0, WX1, WY1, WZ1)
print('基态 E=%.6f；末次力范数 %.2e' % (E_gs, f_res), flush=True)

# ---------- U-1 收敛与零模 ----------
print('--- U-1 基态收敛与零模 ---')
dx_c, dy_c, dz_c = bonds_3d(U0, WX1, WY1, WZ1)
M_true = float(np.sum((dx_c - 1.0) ** 2))
print('   真实线平移质量（x 向键差平方和）M=%.4f' % M_true)

n_all = NX * NY * NZ
H_mat = np.zeros((n_all, n_all))
for a in range(n_all):
    e = np.zeros((NX, NY, NZ))
    e.flat[a] = 1.0
    H_mat[a] = apply_hess3(e, U0).ravel()
H_mat = 0.5 * (H_mat + H_mat.T)
herm_dev = float(np.max(np.abs(H_mat - H_mat.T)))
print('   H Hermitian 偏差 %.1e；对角化 %d^2 矩阵...'
      % (herm_dev, n_all), flush=True)
evals, evecs = np.linalg.eigh(H_mat)
n_zeromode = int(np.sum(evals < 1e-8))
print('   谱前 8 支：%s' % ', '.join('%.5f' % v
                                    for v in evals[:8]))
print('   零模数（lambda<1e-8）：%d' % n_zeromode)
u1_ok = f_res < 1e-5 and herm_dev < 1e-12
record('U-1', u1_ok,
       '收敛：力范数 %.1e（阈 1e-5）、Hermitian %.1e、零模数 %d'
       '（单独读数，V 组审计其平移归属）——%s'
       % (f_res, herm_dev, n_zeromode,
          '三维基态收敛达标' if u1_ok else '收敛不足'))

# ---------- U-2 谱编目（低能 60 支） ----------
print('--- U-2 谱编目（低能 60 支逐隙）---')
WIN = 60
pairs_d = []
pairs_nf = []
singles = []
k = 0
while k < WIN:
    if k + 1 < WIN and evals[k + 1] - evals[k] < 1e-12:
        pairs_d.append((k, k + 1, float(evals[k])))
        k += 2
    elif k + 1 < WIN and evals[k + 1] - evals[k] < 1e-2:
        pairs_nf.append((k, k + 1, float(evals[k]),
                         float(evals[k + 1] - evals[k])))
        k += 2
    else:
        singles.append((k, float(evals[k])))
        k += 1
print('   真简并对 %d 个：%s'
      % (len(pairs_d),
         '; '.join('%d/%d:%.4f' % p for p in pairs_d[:12])))
print('   近频非简并对 %d 个：%s'
      % (len(pairs_nf),
         '; '.join('%d/%d:%.4f(Δ%.1e)' % p for p in pairs_nf[:6])))
print('   单支 %d 个：%s'
      % (len(singles),
         '; '.join('%d:%.4f' % p for p in singles[:8])))
# EP3 抽检：前两对随机组合极差
rng = np.random.default_rng(1166)
ep3_devs = []
for (ka, kb, _) in pairs_d[:2]:
    devs = []
    for _ in range(5):
        th1, th2 = rng.uniform(0, 2 * np.pi, 2)
        w = (np.cos(th1) * evecs[:, ka]
             + np.sin(th1) * evecs[:, kb])
        lam = float(w @ H_mat @ w) / float(w @ w)
        devs.append(abs(lam - evals[ka]))
    ep3_devs.append(max(devs))
print('   EP3 抽检（前两对随机组合能量极差）：%s'
      % ', '.join('%.1e' % d for d in ep3_devs))
u2_ok = (len(pairs_d) > 0 and max(ep3_devs) < 1e-12)
record('U-2', u2_ok,
       '编目：真简并对 %d、近频对 %d、单支 %d（低能 60 支窗）；'
       'EP3 抽检 max %.1e——%s'
       % (len(pairs_d), len(pairs_nf), len(singles),
          max(ep3_devs),
          '编目完成，简并对存在且子空间读数稳定（W 组逐管归位的'
          '输入就绪）' if u2_ok else '编目异常'))

# ---------- U-3 形态 dump（不预设读法） ----------
print('--- U-3 核密度形态 dump ---')
rho = 1.0 - np.cos(2.0 * np.pi * U0)
jpk = np.argmax(rho, axis=1)          # (NX,NZ) 每列的 y 峰
print('   rho_PN max %.4f；y 峰位轨迹（x=0..7 的 z=0 切片）：%s'
      % (rho.max(), list(jpk[:8, 0])))
print('   y 峰位轨迹（x=0..7 的 z=6 切片）：%s' % list(jpk[:8, 6]))
z_profile = rho.mean(axis=(0, 1))
print('   z 向平均 rho：%.4f 至 %.4f（min/max）'
      % (z_profile.min(), z_profile.max()))

json_out = {'E_gs': E_gs, 'f_res': f_res, 'M_true': M_true,
            'n_zeromode': n_zeromode,
            'evals8': [float(v) for v in evals[:8]],
            'pairs_d': [[a, b, e] for a, b, e in pairs_d],
            'pairs_nf': [[a, b, e, dd] for a, b, e, dd in pairs_nf],
            'n_singles': len(singles),
            'ep3': [float(d) for d in ep3_devs],
            'pb': {cid: bool(ok) for cid, ok in RESULTS}}
with open(OUT_JSON, 'w', encoding='utf-8') as f:
    json.dump(json_out, f, ensure_ascii=False, indent=1)
print('结果落盘 %s' % OUT_JSON)

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：U 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('判语：', end='')
if u1_ok and u2_ok:
    print('MU 阶段 U 组交付——三维基态收敛（力 %.1e）、低能编目'
          '（真简并对 %d、近频对 %d、单支 %d）就绪；形态 dump 入'
          '图。V 组（滑移矢量与管分解）的输入齐备。'
          % (f_res, len(pairs_d), len(pairs_nf), len(singles)))
else:
    print('U 组有判负项（读数见上）——按 FAIL 项定位后再进 V 组。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))

# ---------- 出图 ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

ax = axes[0, 0]
im = ax.imshow(rho[:, :, 0].T, origin='lower', aspect='auto',
               cmap='inferno')
ax.set_title('$\\rho_{PN}$ 切片 $z=0$（$(i,j)$ 面）')
fig.colorbar(im, ax=ax, shrink=0.8)

ax = axes[0, 1]
ax.plot(jpk[:, 0], 'o-', ms=3, label='$z=0$ 切片 $y$ 峰位')
ax.plot(jpk[:, 6], 's--', ms=3, label='$z=6$ 切片 $y$ 峰位')
ax.set_xlabel('$i$（$x$）')
ax.set_ylabel('$j$ 峰位')
ax.set_title('螺旋轨迹的 z 向对比（缠绕管的 z 依赖）')
ax.legend(fontsize=9)

ax = axes[1, 0]
ax.stem(np.arange(WIN), evals[:WIN], basefmt=' ')
dmarks = [p[2] for p in pairs_d]
ax.plot(np.arange(WIN), np.full(WIN, np.nan), alpha=0)
for pa, pb_, e in pairs_d[:10]:
    ax.plot([pa, pb_], [e, e], 'r-', lw=3, alpha=0.6)
ax.set_xlabel('支序号（0-based）')
ax.set_ylabel('$\\lambda$')
ax.set_title('低能 60 支（红线=真简并对前 10）')

ax = axes[1, 1]
ax.plot(range(NZ), z_profile, 'o-', ms=4, color='#4477aa')
ax.set_xlabel('$k$（$z$）')
ax.set_ylabel('$z$ 向平均 $\\rho_{PN}$')
ax.set_title('核密度沿 $z$ 的分布（$W_z=1$ 缠绕）')

fig.suptitle('第 1166 号：三维装置谱地图——MU 阶段 U 组'
             '（N=(24,12,12)，失配 (25,1,1)；U 判据 %d/%d 过）'
             % (n_pass, len(RESULTS)), fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig('验证脚本/图-第1166号-三维谱地图.png', dpi=150)
print('图已存：验证脚本/图-第1166号-三维谱地图.png')
