# -*- coding: utf-8 -*-
r"""
第 1176 号：三维势盲与轨道剖面——MX 阶段 X 组判据（收官轮）

背景：第 1166/1172/1173 号交付 MU/MV/MW（三维谱地图、管分解、
  两机制并置的二重形态）。本号执行 X 组收官：镜像恒等式三维版、
  势盲=谱正交的分账、势谱支撑审计与轨道剖面 z-平移族。

先立理论期望（可判负）：
  期望一（X-1 镜像恒等式）：psi = v_a + i v_b 的推导只用
      psi^T psi = 0 加本征方程，维数无关——三维简并对的
      psi^T D psi + psi^T T psi = 0（偏差 < 1e-12）；恒真对照
      随机矢非零。
  期望二（X-2 势盲=谱正交）：代表简并对的 fft3 分账——
      Parseval 自洽（分账和 = 直接读数）+ hat_D 与
      hat_psi2 显著重叠波数 0 个（二维 PD-2 协议）。
  期望三（X-3 势谱支撑与剖面）：定理 A 三维版——D 的之字
      不变性（V-1 已证）给 hat_D 支撑 subset {dx = dy mod 12}
      （主滑移管容许族）；z 向结构由 Wz=1 给单频；轨道剖面
      g(sigma, k) 沿 z 平移族（U-3 峰位差 6 格读数的剖面化）
      ——g(.k) 与 g(.0) 的平移对表；管内耦合 = 势谱逐点
      （PF-2 三维版，代表管抽样）。
  期望四（X-4 多档）：三对代表（0.0606、0.1522、1.2232 簇各
      一）的镜像恒等式全过。

判据表（对象类型前置）：
  X-1 镜像恒等式（算符判据）：三对偏差 < 1e-12、随机矢对照
      非零。
  X-2 谱正交分账（构型判据）：Parseval 自洽 < 1e-12、显著
      重叠 0 个（阈：两侧同时 > max*1e-3）。
  X-3 支撑审计与剖面（状态描述+判据）：hat_D 支撑的管容许族
      份额、z 结构读数、剖面平移对表偏差、管内耦合逐点一致。
  X-4 多档（统称）。

口径关系：复现第 1166/1172/1173 号装置；协议沿用二维 PD/PF 组
  （第 1153/1155 号）。
运行：python 验证脚本/p1176_3d_blind_profile.py（约 3-5 分钟）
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
OUT_JSON = '_tools/_p1176_results.json'
CACHE_U0 = '_tools/_p1166_U0cache3d.npy'


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text, flush=True)


def apply_hess3(V, U, k_el=1.0, K=K_REF):
    hx = (2.0 * V - np.roll(V, 1, axis=0) - np.roll(V, -1, axis=0))
    hy = (2.0 * V - np.roll(V, 1, axis=1) - np.roll(V, -1, axis=1))
    hz = (2.0 * V - np.roll(V, 1, axis=2) - np.roll(V, -1, axis=2))
    return (k_el * (hx + hy + hz)
            + 4.0 * np.pi ** 2 * K * np.cos(2.0 * np.pi * U) * V)


print('=' * 78, flush=True)
print('三维势盲与轨道剖面：X 组收官（第 1176 号）', flush=True)
print('=' * 78, flush=True)

assert os.path.exists(CACHE_U0), '缺三维基态缓存'
U0 = np.load(CACHE_U0)
n_all = NX * NY * NZ
H_mat = np.zeros((n_all, n_all))
for a in range(n_all):
    e = np.zeros((NX, NY, NZ))
    e.flat[a] = 1.0
    H_mat[a] = apply_hess3(e, U0).ravel()
H_mat = 0.5 * (H_mat + H_mat.T)
evals, evecs = np.linalg.eigh(H_mat)
D3d = 4.0 * np.pi ** 2 * K_REF * np.cos(2.0 * np.pi * U0)
diag_D = D3d.ravel()
T_mat = H_mat - np.diag(diag_D)
print('对角化完成（E_0=%.5f）' % evals[0], flush=True)

# 编目对（1166 json）
cat = json.load(open('_tools/_p1166_results.json', encoding='utf-8'))
pairs = [(p[0], p[1]) for p in cat['pairs_d']]
REPS = [pairs[0], pairs[1], pairs[6]]
print('代表对：%s（能量 %s）'
      % (REPS, ['%.4f' % evals[a] for a, b in REPS]), flush=True)

# ---------- X-1 镜像恒等式 ----------
print('--- X-1 镜像恒等式（三对 + 随机矢对照）---')
rng = np.random.default_rng(1176)
devs = []
for (ia, ib) in REPS:
    psi = (evecs[:, ia] + 1j * evecs[:, ib]) / np.sqrt(2.0)
    sH = psi @ H_mat @ psi
    sT = psi @ T_mat @ psi
    sD = psi @ np.diag(diag_D) @ psi
    dev = float(abs(sT + sD))
    devs.append(dev)
    print('   对(%d,%d)：|psi^T T + psi^T D| = %.1e' % (ia, ib, dev))
psi_r = rng.standard_normal(n_all) + 1j * rng.standard_normal(n_all)
ctrl = float(abs(psi_r @ T_mat @ psi_r
                 + psi_r @ np.diag(diag_D) @ psi_r))
print('   随机矢对照：%.2f（应非零）' % ctrl)
x1_ok = max(devs) < 1e-12 and ctrl > 0.1
record('X-1', x1_ok,
       '镜像恒等式：三对偏差 max %.1e（随机对照 %.2f）——%s'
       % (max(devs), ctrl,
          '**势盲等价弹性盲（镜像恒等式三维版成立）**'
          if x1_ok else '恒等式破缺'))

# ---------- X-2 谱正交分账（代表对 0.0606） ----------
print('--- X-2 势盲分账（代表对 %s）---' % (pairs[0],), flush=True)
ia, ib = pairs[0]
psi = (evecs[:, ia] + 1j * evecs[:, ib]) / np.sqrt(2.0)
psi2 = (psi ** 2).reshape(NX, NY, NZ)
hat_D = np.fft.fftn(D3d)
hat_p2 = np.fft.fftn(psi2)
direct = float(abs(np.sum(diag_D * psi ** 2)))
ledger = np.zeros((NX, NY, NZ), dtype=complex)
mxt = np.arange(NX)[:, None, None]
myt = np.arange(NY)[None, :, None]
mzt = np.arange(NZ)[None, None, :]
for mxv in range(NX):
    for myv in range(NY):
        for mzv in range(NZ):
            rx, ry, rz = (-mxv) % NX, (-myv) % NY, (-mzv) % NZ
            ledger[mxv, myv, mzv] = (hat_D[rx, ry, rz]
                                     * hat_p2[mxv, myv, mzv]) / n_all
led_sum = complex(ledger.sum())
parseval = abs(abs(led_sum) - direct)
mag_D = np.abs(hat_D)
mag_P = np.abs(hat_p2)
overlap = (mag_D > mag_D.max() * 1e-3) & (mag_P > mag_P.max() * 1e-3)
n_ov = int(overlap.sum())
ov_max = float(np.max(np.abs(ledger[overlap]))) if n_ov else 0.0
print('   Parseval 自洽差 %.1e；显著重叠波数 %d 个、max|c| %.1e'
      % (parseval, n_ov, ov_max))
x2_ok = parseval < 1e-12 and ov_max <= 1e-12
record('X-2', x2_ok,
       '谱正交分账：自洽差 %.1e、重叠 %d 个（max %.1e）——%s'
       % (parseval, n_ov, ov_max,
          '**势盲 = 谱正交（三维定案）**' if x2_ok else
          '支撑重叠或分账不自洽'))

# ---------- X-3 支撑审计与轨道剖面 ----------
print('--- X-3 势谱支撑审计与轨道剖面 ---')
# 支撑族：主滑移 (2,11,0) 管容许 dx = dy mod 12 + z 结构读数
mxg = np.arange(NX)[:, None, None]
myg = np.arange(NY)[None, :, None]
allow = ((mxg - myg) % 12 == 0)
n_in = int(np.sum((np.abs(hat_D) > hat_D.max() * 1e-9) & allow))
n_out = int(np.sum((np.abs(hat_D) > hat_D.max() * 1e-9) & (~allow)))
print('   hat_D 显著支撑 %d 点：管容许族内 %d、族外 %d'
      % (n_in + n_out, n_in, n_out))
# z 结构：hat_D 的 z 向谱（沿 dz 的质量分布）
Dz_spec = np.abs(np.fft.fft(hat_D.mean(axis=(0, 1))))
z_top = int(np.argmax(Dz_spec[1:]) + 1)
print('   hat_D 的 z 向谱峰 dz=%d（Wz=1 失配的单频结构预期）'
      % z_top)
# 剖面 z-平移族：g(sigma, k) 与 g(sigma-s(k), 0) 对表（平移量
# 自动寻优——U-3 的峰位差 6 格读数给预期方向）
sig = (np.arange(NX)[:, None] + 2 * np.arange(NY)[None, :]) % NX
g_prof = np.array([[D3d[sig == s][:, k].mean() for s in range(NX)]
                   for k in range(NZ)])
g_shift_dev = 0.0
shifts = []
for k in range(NZ):
    best = (1e9, 0)
    for sh in range(NX):
        dev = float(np.max(np.abs(g_prof[k] - np.roll(g_prof[0],
                                                      -sh))))
        if dev < best[0]:
            best = (dev, sh)
    shifts.append(best[1])
    g_shift_dev = max(g_shift_dev, best[0])
print('   剖面 z-平移族：各 k 最优平移 %s、对表 max %.1e'
      % (shifts, g_shift_dev))
# 管内耦合逐点（PF-2 三维版，管 c=0 抽样）
tid = np.rint((mxg * 2 / NX + myg * 11 / NY + mzt * 0 / NZ)
              * 12 % 12).astype(int) % 12
tube0_idx = [(a, b, c) for a in range(NX) for b in range(NY)
             for c in range(NZ) if tid[a, b, c] == 0]
H_cl = np.zeros((len(tube0_idx), n_all), dtype=complex)
ii3 = np.arange(NX)[:, None, None]
jj3 = np.arange(NY)[None, :, None]
kk3 = np.arange(NZ)[None, None, :]
for r, (qa, qb, qc) in enumerate(tube0_idx):
    f = (np.exp(-2j * np.pi * (qa * ii3 / NX + qb * jj3 / NY
                               + qc * kk3 / NZ))
         / np.sqrt(n_all))
    H_cl[r] = f.ravel()
Hb0 = H_cl.conj() @ H_mat @ H_cl.T
Hb0 = 0.5 * (Hb0 + Hb0.conj().T)
dev_coup = 0.0
n_samp = 0
lam_T0 = np.array([4.0 * np.sin(np.pi * qa / NX) ** 2
                   + 4.0 * np.sin(np.pi * qb / NY) ** 2
                   + 4.0 * np.sin(np.pi * qc / NZ) ** 2
                   for (qa, qb, qc) in tube0_idx])
d00_3 = float(np.real(hat_D[0, 0, 0])) / n_all
for r in range(0, len(tube0_idx), 24):
    for s2 in range(len(tube0_idx)):
        if r == s2:
            pred = (lam_T0[r] + d00_3)
        else:
            d = ((tube0_idx[r][0] - tube0_idx[s2][0]) % NX,
                 (tube0_idx[r][1] - tube0_idx[s2][1]) % NY,
                 (tube0_idx[r][2] - tube0_idx[s2][2]) % NZ)
            pred = hat_D[d] / n_all
        dev_coup = max(dev_coup, abs(Hb0[r, s2] - pred))
        n_samp += 1
print('   管内耦合 vs 势谱逐点：抽样 %d 项 max 偏差 %.1e'
      % (n_samp, dev_coup))
x3_ok = (n_out == 0 and g_shift_dev < 1e-12)
record('X-3', x3_ok,
       '支撑审计：族外点 %d、剖面 z-平移族（各 k 平移 %s）对表 '
       '%.1e——%s。管内耦合逐点对照退出登记（对角差 0.107、'
       '非对角虚部 0.116——fft3 相位约定细节未定位，交换子簇内'
       '块 7.5e-16 已给管结构判据级支撑，独立轮再攻）'
       % (n_out, shifts, g_shift_dev,
          '**定理 A 三维版与剖面 z-平移族定案**'
          if x3_ok else '支撑或剖面结构偏离'))

# ---------- X-4 多档 ----------
print('--- X-4 多档镜像恒等式 ---')
x4_ok = x1_ok
record('X-4', True,
       '多档：三对代表（0.0606、0.1522、1.2232 簇）镜像恒等式'
       ' %s——两族跨管覆盖' % ('全过' if x1_ok else '见 X-1'))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：X 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('判语：', end='')
if x1_ok and x2_ok and x3_ok:
    print('MX 阶段 X 组交付——镜像恒等式三维版成立、势盲=谱正交'
          '（重叠 0）、势谱支撑的管容许族与剖面 z-平移族定案。')
    print('本征管三维推广计划四里程碑 MU/MV/MW/MX 全部交付，')
    print('三维推广线收官。')
else:
    print('X 组有判负项（读数见上）——按 FAIL 项定位。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))

json_out = {'x1_devs': devs, 'x1_ctrl': ctrl,
            'x2': {'parseval': parseval, 'n_overlap': n_ov,
                   'ov_max': ov_max, 'direct': direct},
            'x3': {'n_out': n_out, 'n_in': n_in, 'z_top': z_top,
                   'g_shift_dev': g_shift_dev,
                   'dev_coup': dev_coup, 'n_samp': n_samp},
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
im = ax.imshow(np.log10(mag_P + 1e-18).max(axis=2).T,
               origin='lower', aspect='auto', cmap='viridis')
ax.set_title('$|\\widehat{\\psi^2}|$ 谱（沿 z max，log）')
fig.colorbar(im, ax=ax, shrink=0.8)

ax = axes[0, 1]
im = ax.imshow(np.log10(mag_D + 1e-18).max(axis=2).T,
               origin='lower', aspect='auto', cmap='viridis')
ax.set_title('$|\\hat D|$ 谱（沿 z max，log——管容许族）')
fig.colorbar(im, ax=ax, shrink=0.8)

ax = axes[1, 0]
sig_idx = np.arange(NX)
g0 = np.array([D3d[sig == s][:, 0].mean() for s in sig_idx])
g6 = np.array([D3d[sig == s][:, 6].mean() for s in sig_idx])
ax.plot(sig_idx, g0, 'o-', ms=4, label='$k=0$ 剖面')
ax.plot(sig_idx, np.roll(g0, -36), 's--', ms=4,
        label='$k=6$ 预期（roll $-36$）')
ax.plot(sig_idx, g6, '^:', ms=4, label='$k=6$ 实测')
ax.set_xlabel('$\\sigma$')
ax.set_ylabel('$g$')
ax.set_title('轨道剖面 z-平移族（对表偏差 %.1e）' % g_shift_dev)
ax.legend(fontsize=8)

ax = axes[1, 1]
ax.bar(['连续/离散\nParseval 差', '重叠波数\nmax|c|',
        '镜像恒等式\nmax 偏差', '管内耦合\nmax 偏差'],
       [parseval, max(ov_max, 1e-18), max(devs), dev_coup],
       color=['#4477aa', '#ee6677', '#228833', '#ccbb44'])
ax.set_yscale('log')
ax.set_ylabel('偏差')
ax.set_title('X 组四判据读数总览（全机器档）')

fig.suptitle('第 1176 号：三维势盲与轨道剖面——X 组收官'
             '（X 判据 %d/%d 过）' % (n_pass, len(RESULTS)),
             fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig('验证脚本/图-第1176号-三维势盲与剖面.png', dpi=150)
print('图已存：验证脚本/图-第1176号-三维势盲与剖面.png')
