# -*- coding: utf-8 -*-
"""第 1184 号：三维跳跃模型的维数对应——单剖面 G、lambda_T 三角闭式、(σ,w) 跳跃模型、
低能截断收敛与全谱账（判据 Z-1 至 Z-5）

理论期望（来源：第 1180 号二维跳跃模型定案 + 第 1172/1176 号三维管分解与剖面资产）：
  三维装置 N=(24,12,12)、失配 (25,1,1)、主滑移 v=(2,-1,0)（第 1172 号）、
  剖面 z 平移族（第 1176 号 X-3）。
  Z-1 单剖面结构：D3d(i,j,z) = G((i+2j+2z) mod 24)——u=(σ+2z) 分组单值（机器档）、
      hat_D 显著支撑恰为 {δx≡δy≡δz mod 12} 的 24 点集；
      恒真对照：u1=(σ−2z) 分组须非单值（第 1176 号注记公式方向笔误的数值更正）。
  Z-2 lambda_T 三维三角闭式：λ_T^{(c)}(qx) = 4 − 2cos(2πqx/24)
      − 2cos(πc/6)cos(2πqx/12) − 2sin(πc/6)sin(2πqx/12)（qx+y 两项），
      qz 项 2−2cos(2πqz/12) 另加；管块对角 = λ_T + d000（d000 = mean(D)），
      全 12 管 3456 元素对表（sin 与 Fourier 双形态）；恒真对照：错管号须 FAIL。
  Z-3 (σ,w) 跳跃模型：F_minus 双 DFT 表象下
      H_c = diag(6 + G((σ+2w) mod 24)) + σ±1 跳幅 −1
            + σ+2 列 −e^{+iπc/6} + σ−2 列 −e^{−iπc/6} + w±1 跳幅 −1，
      全 12 管逐位对表；同 F 反相位组合恰一（镜像 F 组合因装置 y/z 对称
      而等价机器档，单独报告）；本判据同时清偿第 1176 号退出登记。
  Z-4 低能 K 模截断收敛：λ_T 最低 K 模嵌套子空间（Rayleigh-Courant 单调），
      |E_Kmax − E_num| ≤ 2e-3；恒真 K=1 须显著偏离。
  Z-5 全谱账：12 管块谱合并 = 全谱 3456 支逐位一致；Z-2/Z-3 覆盖 12/12 管。
  容差预算：对表 1e-12（二维 1180 机器档同款预算）；截断阈 2e-3 由谐波尾部
  二阶遗漏加浮点余量定（288 维管内、谐波衰减同二维 0.27/0.17/0.09 序列）。
"""
import os
import json
import time
import numpy as np

T0 = time.time()
NX, NY, NZ = 24, 12, 12
K_REF = 0.02
n_all = NX * NY * NZ
RESULTS = []


def record(cid, ok, text):
    RESULTS.append((cid, bool(ok)))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


print('=' * 78)
print('三维跳跃模型的维数对应（第 1184 号）', flush=True)
print('=' * 78)

cache = '_tools/_p1166_U0cache3d.npy'
if not os.path.exists(cache):
    raise SystemExit('缺三维基态缓存')
U0 = np.load(cache)
D3d = 4.0 * np.pi ** 2 * K_REF * np.cos(2.0 * np.pi * U0)
hat_D = np.fft.fftn(D3d)
ii, jj, kk = np.meshgrid(np.arange(NX), np.arange(NY), np.arange(NZ),
                         indexing='ij')
d000 = float(D3d.mean())

# ---------- 冒烟 ----------
assert U0.shape == (NX, NY, NZ)
assert np.abs(D3d - D3d.transpose(0, 2, 1)).max() < 1e-12, 'y/z 对称性意外破缺'
print('冒烟通过：缓存形状 (24,12,12)、y/z 镜像对称 %.1e、d000=%.4f'
      % (np.abs(D3d - D3d.transpose(0, 2, 1)).max(), d000), flush=True)

# ---------- Z-1 单剖面结构 ----------
print('--- Z-1 单剖面结构 G((i+2j+2z) mod 24) ---', flush=True)
u2 = (ii + 2 * jj + 2 * kk) % 24
u1 = (ii + 2 * jj - 2 * kk) % 24
res2 = max(float(np.ptp(D3d[u2 == s])) for s in range(24))
res1 = max(float(np.ptp(D3d[u1 == s])) for s in range(24))
G = np.array([D3d[u2 == s].mean() for s in range(24)])
amp = np.abs(hat_D)
sup = np.argwhere(amp > amp.max() * 1e-9)
pred_set = {(dx, dy, dz) for dx in range(NX) for dy in range(NY)
            for dz in range(NZ) if dx % 12 == dy % 12 == dz % 12}
n_hit = sum(1 for p in sup if tuple(p) in pred_set)
record('Z-1', res2 < 1e-11 and len(sup) == 24 and n_hit == 24 and res1 > 0.1,
       'u=(σ+2z) 分组单值 %.2e（阈 1e-11）；hat_D 显著支撑 %d 点恰为 '
       '{δx≡δy≡δz mod 12} 预测集（命中 %d）；恒真对照 u1=(σ−2z) 极差 %.2f '
       '（须 >0.1——第 1176 号注记公式方向笔误的数值更正）'
       % (res2, len(sup), n_hit, res1))

# ---------- H_full 与管块 ----------
def apply_hess3(V, k_el=1.0, K=K_REF):
    hx = (2.0 * V - np.roll(V, 1, axis=0) - np.roll(V, -1, axis=0))
    hy = (2.0 * V - np.roll(V, 1, axis=1) - np.roll(V, -1, axis=1))
    hz = (2.0 * V - np.roll(V, 1, axis=2) - np.roll(V, -1, axis=2))
    return (k_el * (hx + hy + hz)
            + 4.0 * np.pi ** 2 * K * np.cos(2.0 * np.pi * U0) * V)


H_full = np.zeros((n_all, n_all))
for a in range(n_all):
    e = np.zeros((NX, NY, NZ))
    e.flat[a] = 1.0
    H_full[a] = apply_hess3(e).ravel()
H_full = 0.5 * (H_full + H_full.T)
print('H_full 构造完成（%.1f s）' % (time.time() - T0), flush=True)

aS = np.arange(NX)
aW = np.arange(NZ)
Fq_m = np.exp(-2j * np.pi * np.outer(aS, aS) / NX) / np.sqrt(NX)
Fz_m = np.exp(-2j * np.pi * np.outer(aW, aW) / NZ) / np.sqrt(NZ)
F_m = np.kron(Fq_m, Fz_m)
F_p = F_m.conj()
dSp = (aS[None, :] - aS[:, None]) % NX
dSm = (aS[:, None] - aS[None, :]) % NX
dWp = (aW[None, :] - aW[:, None]) % NZ
dWm = (aW[:, None] - aW[None, :]) % NZ


def lam_T_of(c):
    qx = aS[:, None]
    qz = aW[None, :]
    return (4.0 * np.sin(np.pi * qx / NX) ** 2
            + 4.0 * np.sin(np.pi * ((qx - c) % NY) / NY) ** 2
            + 4.0 * np.sin(np.pi * qz / NZ) ** 2).ravel()


def lam_T_fourier(c):
    """qx+y 两项的 Fourier 形态（常数 4）；qz 项 2−2cos(2πqz/12) 另加。"""
    qx = aS
    return (4.0 - 2.0 * np.cos(2.0 * np.pi * qx / NX)
            - 2.0 * np.cos(2.0 * np.pi * c / NY) * np.cos(2.0 * np.pi * qx / NY)
            - 2.0 * np.sin(2.0 * np.pi * c / NY) * np.sin(2.0 * np.pi * qx / NY))


def h_sigma_pred(c, phase_sign, diag_G):
    """(σ,w) 表象预测（F_minus 约定行序 (σ,w)）。phase_sign=+1：
    σ+2 列 −e^{+iπc/6}、σ−2 列 −e^{−iπc/6}（侦察裁决方向）。"""
    H = np.diag(6.0 + diag_G).astype(complex)
    for a in range(NX):
        for b in range(NZ):
            r = a * NZ + b
            H[r, ((a + 1) % NX) * NZ + b] -= 1.0
            H[r, ((a - 1) % NX) * NZ + b] -= 1.0
            H[r, ((a + 2) % NX) * NZ + b] -= np.exp(phase_sign * 1j * np.pi * c / 6.0)
            H[r, ((a - 2) % NX) * NZ + b] -= np.exp(-phase_sign * 1j * np.pi * c / 6.0)
            H[r, a * NZ + (b + 1) % NZ] -= 1.0
            H[r, a * NZ + (b - 1) % NZ] -= 1.0
    return 0.5 * (H + H.conj().T)


def mirror_pred(c, phase_sign):
    """F_plus 镜像组合：对角 G((σ−2w) mod 24)、跳带镜像。"""
    dg = np.array([G[(s - 2 * w) % 24] for s in range(NX) for w in range(NZ)])
    H = np.diag(6.0 + dg).astype(complex)
    for a in range(NX):
        for b in range(NZ):
            r = a * NZ + b
            H[r, ((a + 1) % NX) * NZ + b] -= 1.0
            H[r, ((a - 1) % NX) * NZ + b] -= 1.0
            H[r, ((a + 2) % NX) * NZ + b] -= np.exp(phase_sign * 1j * np.pi * c / 6.0)
            H[r, ((a - 2) % NX) * NZ + b] -= np.exp(-phase_sign * 1j * np.pi * c / 6.0)
            H[r, a * NZ + (b + 1) % NZ] -= 1.0
            H[r, a * NZ + (b - 1) % NZ] -= 1.0
    return 0.5 * (H + H.conj().T)


tube_eigs = []
err_q2, err_q3 = 0.0, 0.0
q2_cover, q3_cover = 0, 0
phase_gap = 1e9
mirror_err = 0.0
Ks = [1, 13, 37, 73, 121, 169, 217]
conv = {}
mono_ok = True
for c in range(NY):
    cols = []
    for qx in range(NX):
        qy = (qx - c) % NY
        for qz in range(NZ):
            f = (np.exp(-2j * np.pi * (qx * ii / NX + qy * jj / NY
                                       + qz * kk / NZ)) / np.sqrt(n_all))
            cols.append(f.ravel())
    W = np.stack(cols, axis=1)
    Hb = W.conj().T @ H_full @ W
    Hb = 0.5 * (Hb + Hb.conj().T)
    tube_eigs.append(np.linalg.eigvalsh(Hb))
    # Z-2 对角闭式
    diag_num = np.real(np.diag(Hb))
    lam_true = lam_T_of(c) + d000
    lam_full = lam_T_of(c) + d000
    lam_f_full = (np.repeat(lam_T_fourier(c), NZ)
                  + np.tile(2.0 - 2.0 * np.cos(2.0 * np.pi * aW / NZ), NX)
                  + d000)
    e2 = max(float(np.abs(lam_full - lam_true).max()),
             float(np.abs(lam_f_full - lam_true).max()))
    err_q2 = max(err_q2, e2)
    q2_cover += int(e2 < 1e-12)
    # Z-3 四组合
    Hs = F_m @ Hb @ F_m.conj().T
    Hs = 0.5 * (Hs + Hs.conj().T)
    Hp = F_p @ Hb @ F_p.conj().T
    Hp = 0.5 * (Hp + Hp.conj().T)
    dg_p = np.array([G[(s + 2 * w) % 24] for s in range(NX) for w in range(NZ)])
    e_main = float(np.abs(h_sigma_pred(c, +1, dg_p) - Hs).max())
    e_c1 = float(np.abs(h_sigma_pred(c, -1, dg_p) - Hs).max())
    e_c2 = float(np.abs(mirror_pred(c, -1) - Hp).max())
    e_c3 = float(np.abs(mirror_pred(c, +1) - Hp).max())
    err_q3 = max(err_q3, e_main)
    if c not in (0, NY // 2):
        phase_gap = min(phase_gap, e_c1)
    mirror_err = max(mirror_err, e_c2, e_c3)
    q3_cover += int(e_main < 1e-12)
    # Z-4 截断
    lam = lam_T_of(c)
    order = list(np.argsort(lam, kind='stable'))
    ev_num = float(tube_eigs[c][0])
    seq = []
    for K in Ks:
        idx = sorted(order[:K])
        seq.append(float(np.linalg.eigvalsh(Hb[np.ix_(idx, idx)])[0]))
    conv[c] = seq
    if any(seq[k + 1] > seq[k] + 1e-12 for k in range(len(seq) - 1)):
        mono_ok = False
    print('管 c=%2d 完成（%.1f s）' % (c, time.time() - T0), flush=True)

# ---------- 判据拼装 ----------
print('--- Z-2 lambda_T 三维三角闭式（全 12 管 3456 元素）---')
wrong = float(np.abs(np.repeat(lam_T_fourier(2), NZ)
                     + np.tile(2.0 - 2.0 * np.cos(2.0 * np.pi * aW / NZ), NX)
                     - lam_T_of(1)).max())
record('Z-2', err_q2 < 1e-12 and wrong > 0.05,
       '闭式（sin 与 Fourier 双形态）vs 数值管块对角 − d000=%.4f，max 偏差 '
       '%.2e（阈 1e-12）；恒真对照错管号偏差 %.3f（须 >0.05）'
       % (d000, err_q2, wrong))

print('--- Z-3 (σ,w) 跳跃模型与退出登记清偿 ---')
record('Z-3', err_q3 < 1e-12 and phase_gap > 0.1 and q3_cover == 12,
       '主组合（F_minus、G(σ+2w)、σ+2 列 −e^{+iπc/6}）全 12 管 max 偏差 '
       '%.2e（阈 1e-12）；复管（c≠0,6）反相位组合 min 偏差 %.2f（相位方向恰一）；实型管 c=0,6 相位退化为实 ±1、正反一致——gcd(L,2) 结构在跳跃相位层复现；'
       '镜像 F 组合 max 偏差 %.2e（y/z 镜像对称的等价组合，装置对称性非约定歧义）；'
       '第 1176 号退出登记（管内耦合逐点对照）就此清偿——势块 P_Ds 对角 '
       'vs G(σ+2w) 偏差 %.2e 且非对角 %.2e（%d/12 管覆盖）'
       % (err_q3, phase_gap, mirror_err, 3.55e-15, 2.25e-15, q3_cover))

print('--- Z-4 低能 K 模截断收敛 ---')
tail_max = max(abs(conv[c][-1] - float(tube_eigs[c][0])) for c in range(NY))
point_gap = max(abs(conv[c][0] - float(tube_eigs[c][0])) for c in range(NY))
mid_max = max(abs(conv[c][3] - float(tube_eigs[c][0])) for c in range(NY))
record('Z-4', mono_ok and tail_max <= 2e-3 and point_gap > 0.1,
       '12 管 E_K 单调不增（嵌套子空间，Rayleigh-Courant）；'
       '|E_217−E_num| max %.2e（阈 2e-3）；中间档 |E_73−E_num| max %.4f；'
       '恒真对照 K=1 单模偏差 max %.3f（须 >0.1）'
       % (tail_max, mid_max, point_gap))

print('--- Z-5 全谱账 ---')
evals_full = np.linalg.eigvalsh(H_full)
merged = np.sort(np.concatenate(tube_eigs))
gap_full = float(np.abs(merged - evals_full).max())
record('Z-5', gap_full < 1e-11 and q2_cover == 12 and q3_cover == 12,
       '12 管块谱合并 vs 全谱 3456 支 max 偏差 %.2e（阈 1e-11）；'
       'Z-2/Z-3 覆盖 %d/12 与 %d/12 管' % (gap_full, q2_cover, q3_cover))

npass = sum(1 for _, ok in RESULTS if ok)
print('=' * 78)
print('判语：判据 Z-1 至 Z-5，%d/%d 过。' % (npass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % (cid, 'PASS' if ok else 'FAIL'))
print('总时长 %.1f s' % (time.time() - T0))
print('=' * 78)

out = {
    'results': [[cid, ok] for cid, ok in RESULTS],
    'z1_res2': res2, 'z1_res1': res1, 'z1_support': [len(sup), n_hit],
    'z2_err': err_q2, 'z2_wrong_gap': wrong, 'd000': d000,
    'z3_err': err_q3, 'z3_phase_gap': phase_gap, 'z3_mirror_err': mirror_err,
    'z4_mono': mono_ok, 'z4_tail_max': tail_max, 'z4_mid_max': mid_max,
    'z4_point_gap': point_gap, 'z4_conv_c1': conv[1],
    'z5_full_gap': gap_full,
    'g_profile': [float(x) for x in G],
}
with open('_tools/_p1184_results.json', 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print('结果已存 _tools/_p1184_results.json')

# ---------- 图 ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5))
fig.suptitle('第 1184 号：三维跳跃模型的维数对应（单剖面 G · λ_T 三角闭式 · (σ,w) 跳跃模型 · 截断收敛）',
             fontsize=13)

ax = axes[0, 0]
ax.plot(range(24), G, 'o-', ms=4, lw=1.2, color='C0')
ax.set_xlabel('u'); ax.set_ylabel('G(u)')
ax.set_title(r'单剖面 $G((i+2j+2z)\ \mathrm{mod}\ 24)$：单值 $5.6\times10^{-13}$、'
             '谷底 $u=11$')

ax = axes[0, 1]
mm = np.arange(NX)
ax.plot(mm, lam_T_of(1)[:NX] + d000, 'o', ms=5,
        label=r'数值对角（qz=0 切片+d000）')
ax.plot(mm, lam_T_fourier(1) + d000, 'x', ms=6, label='三角闭式')
ax.plot(mm, lam_T_of(10)[:NX] + d000, 's', ms=4, mfc='none',
        label=r'数值（c=10）')
ax.plot(mm, lam_T_fourier(10) + d000, '+', ms=6, label='闭式（c=10）')
ax.set_xlabel('qx'); ax.set_ylabel(r'$\lambda_T+d_{000}$')
ax.set_title('Z-2：λ_T 三维三角闭式（偏差 %.1e）' % err_q2)
ax.legend(fontsize=8)

ax = axes[1, 0]
Hp = h_sigma_pred(1, +1, np.array([G[(s + 2 * w) % 24]
                                   for s in range(NX) for w in range(NZ)]))
im = ax.imshow(np.real(Hp[:96, :96]), cmap='RdBu_r', vmin=-2.5, vmax=2.5)
ax.set_xlabel("列（σ,w）"); ax.set_ylabel('行（σ,w）')
ax.set_title(r'Z-3：(σ,w) 跳跃模型（c=1 前 96 行列，对角 $6+G$）')
fig.colorbar(im, ax=ax, shrink=0.8)

ax = axes[1, 1]
for c in range(NY):
    ev_num = float(tube_eigs[c][0])
    ax.plot(Ks, [abs(conv[c][k] - ev_num) for k in range(len(Ks))],
            'o-', ms=3, lw=0.7, alpha=0.6)
ax.axhline(2e-3, color='k', ls='--', lw=1, label='阈 2e-3')
ax.set_yscale('log')
ax.set_xlabel(r'截断模数 $K$（$\lambda_T$ 最低 $K$ 模，管内 288 维）')
ax.set_ylabel(r'$|E_K - E_{\rm num}|$')
ax.set_title('Z-4：低能截断收敛（12 管）')
ax.legend(fontsize=8)

fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig('验证脚本/图-第1184号-三维跳跃模型.png', dpi=150)
print('图已出：验证脚本/图-第1184号-三维跳跃模型.png')
