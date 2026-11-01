# -*- coding: utf-8 -*-
r"""
第 1172 号：三维滑移矢量与本征管分解——MV 里程碑 V 组判据

背景：第 1166 号 MU 交付（三维基态收敛、低能 60 支编目真简并对
  28 个且出现「对的对」结构）。本号执行 V 组：滑移矢量的数值
  搜索、线性层协变（引理 A 三维版）、管分解与零模归属。

先立理论期望（可判负）：
  期望一（V-1 滑移矢量搜索）：基态势场 D = cos(2 pi U0) 存在非
      平凡的格点平移不变矢量 v——二维对应 (2,-1,0)（z 不动的
      层内之字步）在三维层内应保持（各 z 层的 (x,y) 图案相同，
      U-3 读数）；搜索全空间 24x12x12 个候选平移，筛 D 的机器
      档不变矢量（残差 < 1e-11；二维档 2.6e-13）。候选的轨道
      长读数（二维 (2,-1,0) 轨道 12）。
  期望二（V-2 线性层协变）：引理 A 维数无关（常数曲率项 + 整数
      移相脱落的解析结构），[H, Z_v] 机器档（阈 1e-10，三维
      3456 项浮点预算放宽）；恒真对照 [H_el, Z_v]（平移不变，
      应机器零）；破缺对照：非滑移平移（如 T_y 单独轴）应对
      称破缺（二维 0.89 档）。
  期望三（V-3 管分解）：按滑移本征相位分管（相位档数 = 轨道
      长），[H, P_c] 全管机器档——管块对角在三维保持。
  附加（零模归属）：U-1 留下的零模数 1——其本征矢的空间形态
      （沿哪轴、均匀还是局域）定其平移身份。

判据表（对象类型前置）：
  V-1 滑移矢量搜索（构型判据）：D 不变矢量候选清单（残差、轨
      道长）；二维对应 (2,-1,0) 的三维残差单独读数。
  V-2 线性层协变（算符判据）：[H, Z_v] < 1e-10；恒真对照
      [H_el, Z_v] 机器零；破缺对照 [H, T_y] 读数。
  V-3 管分解（算符判据）：[H, P_c] 全管 max < 1e-10。
  附 零模归属（状态描述）。

口径关系：复现第 1154/1166 号装置（三维缓存复用）；判据协议
  沿用二维 PE 组（第 1154 号），阈值按 N^3 浮点预算放宽一档。
运行：python 验证脚本/p1172_3d_tube_decomp.py（约 3-6 分钟）
"""
import json
import os
import time

import numpy as np

T_START = time.time()
RESULTS = []
K_REF = 0.02
NX = 24
NY = 12
NZ = 12
WX1 = float(NX + 1)
WY1 = 1.0
WZ1 = 1.0
OUT_JSON = '_tools/_p1172_results.json'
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


def apply_hess3(V, U, k_el=1.0, K=K_REF):
    hx = (2.0 * V - np.roll(V, 1, axis=0) - np.roll(V, -1, axis=0))
    hy = (2.0 * V - np.roll(V, 1, axis=1) - np.roll(V, -1, axis=1))
    hz = (2.0 * V - np.roll(V, 1, axis=2) - np.roll(V, -1, axis=2))
    return (k_el * (hx + hy + hz)
            + 4.0 * np.pi ** 2 * K * np.cos(2.0 * np.pi * U) * V)


def perm_3d(vx, vy, vz):
    """格点平移置换矩阵：r -> r + (vx,vy,vz)。"""
    n = NX * NY * NZ
    P = np.zeros((n, n))
    idx = np.arange(n).reshape(NX, NY, NZ)
    tgt = np.roll(np.roll(np.roll(idx, -vx, axis=0),
                          -vy, axis=1), -vz, axis=2)
    P[idx.ravel(), tgt.ravel()] = 1.0
    return P


def orbit_len(vx, vy, vz):
    k = 1
    while k <= 200:
        if ((k * vx) % NX == 0 and (k * vy) % NY == 0
                and (k * vz) % NZ == 0):
            return k
        k += 1
    return -1


print('=' * 78, flush=True)
print('三维滑移矢量与本征管分解：V 组（第 1172 号）', flush=True)
print('=' * 78, flush=True)

assert os.path.exists(CACHE_U0), '缺三维基态缓存'
U0 = np.load(CACHE_U0)
D3d = np.cos(2.0 * np.pi * U0)      # 势乘子形状（省公共因子）
n_all = NX * NY * NZ

# ---------- V-1 滑移矢量搜索 ----------
print('--- V-1 D 场平移不变矢量搜索（全空间 3456 候选）---', flush=True)
cands = []
for vx in range(NX):
    for vy in range(NY):
        for vz in range(NZ):
            if vx == 0 and vy == 0 and vz == 0:
                continue
            dev = float(np.max(np.abs(
                D3d - np.roll(np.roll(np.roll(D3d, -vx, axis=0),
                                      -vy, axis=1), -vz, axis=2))))
            if dev < 1e-11:
                cands.append((vx, vy, vz, dev,
                              orbit_len(vx, vy, vz)))
print('   机器档不变矢量 %d 个（残差 < 1e-11）' % len(cands))
for c in cands[:8]:
    print('     v=(%d,%d,%d) 残差 %.1e 轨道长 %d'
          % (c[0], c[1], c[2], c[3], c[4]))
dev_2d = float(np.max(np.abs(
    D3d - np.roll(np.roll(D3d, -2, axis=0), 1, axis=1))))
print('   二维对应 v=(2,-1,0) 的三维残差单独读数：%.1e' % dev_2d)
v_main = None
for c in cands:
    if c[:3] == (2, NY - 1, 0):
        v_main = c[:3]
        break
v1_ok = len(cands) > 0 and dev_2d < 1e-11
record('V-1', v1_ok,
       '滑移矢量搜索：机器档候选 %d 个、二维对应残差 %.1e——%s'
       % (len(cands), dev_2d,
          '**D 场之字不变性在三维保持**' if v1_ok else
          '三维层内之字不变性不成立'))

# ---------- V-2 线性层协变 ----------
print('--- V-2 线性层协变（主滑移矢量）---', flush=True)
if v_main is None:
    v_main = (cands[0][0], cands[0][1], cands[0][2]) if cands \
        else (2, NY - 1, 0)
vx, vy, vz = v_main
Lorb = orbit_len(vx, vy, vz)
print('   主滑移矢量 v=(%d,%d,%d)，轨道长 %d' % (vx, vy, vz, Lorb))
Z_op = perm_3d(vx, vy, vz)
H_mat = np.zeros((n_all, n_all))
for a in range(n_all):
    e = np.zeros((NX, NY, NZ))
    e.flat[a] = 1.0
    H_mat[a] = apply_hess3(e, U0).ravel()
H_mat = 0.5 * (H_mat + H_mat.T)
comm_H = float(np.max(np.abs(H_mat @ Z_op - Z_op @ H_mat)))
# 恒真对照：弹性部分（去掉对角势）
diag_D = (4.0 * np.pi ** 2 * K_REF * np.cos(2.0 * np.pi * U0)).ravel()
Hel = H_mat - np.diag(diag_D)
comm_el = float(np.max(np.abs(Hel @ Z_op - Z_op @ Hel)))
# 破缺对照：单独 y 轴平移
Ty = perm_3d(0, 1, 0)
comm_ty = float(np.max(np.abs(H_mat @ Ty - Ty @ H_mat)))
print('   [H, Z_v] = %.2e（阈 1e-10）' % comm_H)
print('   恒真对照 [H_el, Z_v] = %.1e；破缺对照 [H, T_y] = %.3f'
      % (comm_el, comm_ty))
v2_ok = comm_H < 1e-10 and comm_el < 1e-11 and comm_ty > 0.05
record('V-2', v2_ok,
       '线性层协变：[H, Z_v]=%.1e（恒真对照 %.1e、破缺对照 %.2f）'
       '——%s' % (comm_H, comm_el, comm_ty,
                  '**引理 A 三维版成立：滑移线性层精确协变**'
                  if v2_ok else '线性层破缺或对照异常'))

# ---------- V-3 管分解 ----------
print('--- V-3 管分解（轨道长 %d 管）---' % Lorb, flush=True)
# 相位档：平面波 e^{-2 pi i(q.v/N)} 在 Z_v 下乘 e^{-2 pi i(q.v/N)}
# 管标号 p(q) = (qx*vx/NX + qy*vy/NY + qz*vz/NZ) * Lorb mod Lorb
mx = np.arange(NX)[:, None, None]
my = np.arange(NY)[None, :, None]
mz = np.arange(NZ)[None, None, :]
phase = (mx * vx / NX + my * vy / NY + mz * vz / NZ) * Lorb
tube_id = np.rint(phase % Lorb).astype(int) % Lorb
masks = [tube_id == c for c in range(Lorb)]
print('   管大小分布：min %d max %d（期望 %d）'
      % (min(int(m.sum()) for m in masks),
         max(int(m.sum()) for m in masks), n_all // Lorb))
proj = []
for c in range(Lorb):
    Pc = np.zeros((n_all, n_all), dtype=complex)
    for a in range(n_all):
        e = np.zeros((NX, NY, NZ))
        e.flat[a] = 1.0
        fh = np.fft.fftn(e)
        fh[~masks[c]] = 0.0
        Pc[:, a] = np.fft.ifftn(fh).ravel()
    proj.append(Pc)
comm_pc = max(float(np.max(np.abs(H_mat @ Pc - Pc @ H_mat)))
              for Pc in proj)
print('   [H, P_c] 全 %d 管 max = %.2e（阈 1e-10）' % (Lorb, comm_pc))
v3_ok = comm_pc < 1e-10
record('V-3', v3_ok,
       '管分解：全 %d 管 max %.1e——%s'
       % (Lorb, comm_pc,
          '**H 按滑移本征管精确块对角（三维保持）**'
          if v3_ok else '管块对角不成立'))

# ---------- 零模归属 ----------
print('--- 零模归属（状态描述）---')
evals, evecs = np.linalg.eigh(H_mat)
psi0 = evecs[:, 0]
psi3d = np.abs(psi0.reshape(NX, NY, NZ))
var_axes = [float(np.var(psi3d.mean(axis=(1, 2)))),
            float(np.var(psi3d.mean(axis=(0, 2)))),
            float(np.var(psi3d.mean(axis=(0, 1))))]
print('   零模模方沿 x/y/z 平均后的方差：%s'
      % ', '.join('%.2e' % v for v in var_axes))
print('   （方差小的轴 = 零模沿该轴均匀 = 该轴平移零模）')

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：V 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('判语：', end='')
if v1_ok and v2_ok and v3_ok:
    print('MV 阶段 V 组交付——D 场之字不变性三维保持（候选 %d 个），'
          '滑移线性层精确协变（[H,Z_v]=%.1e），H 按轨道长 %d 的本征'
          '管精确块对角（[H,P_c]=%.1e）——引理 A 与管分解的维数对应'
          '定案，W 组（28 对逐管归位与实型管数）输入齐备。'
          % (len(cands), comm_H, Lorb, comm_pc))
else:
    print('V 组有判负项（读数见上）——按 FAIL 项定位后再进 W 组。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))

json_out = {'v_main': list(v_main), 'Lorb': Lorb,
            'n_cands': len(cands), 'dev_2d': dev_2d,
            'comm_H': comm_H, 'comm_el': comm_el,
            'comm_ty': comm_ty, 'comm_pc': comm_pc,
            'zeromode_var': var_axes,
            'pb': {cid: bool(ok) for cid, ok in RESULTS}}
with open(OUT_JSON, 'w', encoding='utf-8') as f:
    json.dump(json_out, f, ensure_ascii=False, indent=1)
print('结果落盘 %s' % OUT_JSON)

# ---------- 出图 ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(2, 2, figsize=(14, 9))

ax = axes[0, 0]
im = ax.imshow(D3d[:, :, 0].T, origin='lower', aspect='auto',
               cmap='coolwarm')
ax.set_title('$D=\\cos(2\\pi U_0)$ 切片 $z=0$')
fig.colorbar(im, ax=ax, shrink=0.8)

ax = axes[0, 1]
dev_map = np.abs(D3d - np.roll(np.roll(D3d, -vx, axis=0),
                               -vy, axis=1))
im = ax.imshow(dev_map.max(axis=2).T, origin='lower',
               aspect='auto', cmap='viridis',
               vmin=0, vmax=max(float(dev_map.max()), 1e-15))
ax.set_title('D 的滑移不变残差（沿 z max，%.1e）'
             % float(dev_map.max()))
fig.colorbar(im, ax=ax, shrink=0.8)

ax = axes[1, 0]
tube_sizes = [int(m.sum()) for m in masks]
ax.bar(range(Lorb), tube_sizes, color='#4477aa')
ax.set_xlabel('管 $c$')
ax.set_ylabel('波数数')
ax.set_title('管大小分布（轨道长 %d，期望每管 %d）'
             % (Lorb, n_all // Lorb))

ax = axes[1, 1]
sl = psi3d.mean(axis=2)
im = ax.imshow(sl.T, origin='lower', aspect='auto', cmap='magma')
ax.set_title('零模模方 $z$ 平均投影（归属读数：方差 %s）'
             % ', '.join('%.1e' % v for v in var_axes))
fig.colorbar(im, ax=ax, shrink=0.8)

fig.suptitle('第 1172 号：三维滑移矢量与本征管分解——V 组'
             '（V 判据 %d/%d 过）' % (n_pass, len(RESULTS)),
             fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig('验证脚本/图-第1172号-三维管分解.png', dpi=150)
print('图已存：验证脚本/图-第1172号-三维管分解.png')
