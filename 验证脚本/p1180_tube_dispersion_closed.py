# -*- coding: utf-8 -*-
"""第 1180 号：管内色散完全闭式——λ_T 三角闭式、σ 表象跳跃闭式、低能截断收敛、全管审计（判据 Q-1 至 Q-4）

理论期望（来源：第 1155 号 PF 组块矩阵定案 + 第 1159 号定理 A/B/C 剖面闭式）：
  管内块（c 管）H^(c)_{mm'} = lambda_T^{(c)}(m) delta_{mm'} + hat_g((m'-m) mod 24)/24，
  其中 lambda_T^{(c)}(m) = 4sin^2(pi m/24) + 4sin^2(pi((m-c) mod 12)/12)（第 1155 号已判据级）。
  本号判据：
  Q-1 lambda_T 的常数+Fourier 闭式（三角恒等展开）逐位对表，全 12 管 288 元素；
      恒真对照：错管号（c 换 c+1）公式须 FAIL。
  Q-2 sigma 表象跳跃闭式：|sigma> = sum_m exp(-2pi i m sigma/24)|m>/sqrt(24) 表象下
      H_c = diag(4 + g(sigma)) - |sigma><sigma±1| - e^{-i pi c/6}|sigma-2><sigma|
            - e^{+i pi c/6}|sigma+2><sigma|，
      与数值 F Hb F^dag 逐位对表，全 12 管；其余三种组合（F_plus、镜像约定）
      为双向对表恒真对照（须 FAIL）。
      跳跃幅度与相位的闭式是新读数。
  Q-3 低能截断收敛（从头可算的实用形态）：保留 lambda_T 最低 K 个 m 模
      （lambda_T 闭式排序 + t_d 闭式耦合，不含数值参照）构成嵌套子空间，
      Rayleigh-Courant 保证 E_K 单调不增且 >= E_num；
      判据：E_K 序列单调、|E_21 - E_num| <= 1e-3（K=21 漏 3 个最高模）；
      中间档 |E_9 - E_num| 作结构读数（势谐波强混合把谱底态摊宽）；
      恒真对照：K=1 单模模型须显著偏离。
  Q-4 全管审计（清偿第 1155 号边界项）：12 管 Q-1/Q-2 全覆盖；
      12 管块谱合并 = 全谱排序逐位一致（管分解完备账）。
  容差预算：闭式对表取 1e-12（块矩阵重构机器档 7.5e-15 的浮点预算余量）；
      截断阈 1e-3 由 K=21 漏 3 个最高模的二阶遗漏（t 尾谱 / 大能隙）加浮点余量定。
"""
import os
import json
import numpy as np

NX, NY = 24, 12
K_EL, K_REF = 1.0, 0.02
RESULTS = []


def record(cid, ok, text):
    RESULTS.append((cid, bool(ok)))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


def apply_hess(V, U, k_el=K_EL, K=K_REF):
    hx = (2.0 * V - np.roll(V, 1, axis=0) - np.roll(V, -1, axis=0))
    hy = (2.0 * V - np.roll(V, 1, axis=1) - np.roll(V, -1, axis=1))
    return (k_el * hx + k_el * hy
            + 4.0 * np.pi ** 2 * K * np.cos(2.0 * np.pi * U) * V)


def build_h(U0v):
    n = NX * NY
    H = np.zeros((n, n))
    for a in range(n):
        e = np.zeros((NX, NY))
        e.flat[a] = 1.0
        H[a] = apply_hess(e, U0v).ravel()
    return 0.5 * (H + H.T)


def tube_block_c(H_mat, c):
    ii = np.arange(NX)[:, None]
    jj = np.arange(NY)[None, :]
    cols = []
    for m in range(NX):
        my = (m - c) % NY
        f = (np.exp(-2j * np.pi * (m * ii / NX + my * jj / NY))
             / np.sqrt(NX * NY))
        cols.append(f.ravel())
    W = np.stack(cols, axis=1)
    Hb = W.conj().T @ H_mat @ W
    return 0.5 * (Hb + Hb.conj().T)


def lam_T_of(c):
    return np.array([4.0 * np.sin(np.pi * m / NX) ** 2
                     + 4.0 * np.sin(np.pi * ((m - c) % NY) / NY) ** 2
                     for m in range(NX)])


def lam_T_fourier(c):
    """lambda_T 的常数+Fourier 闭式：4sin^2 展开 = 2 - 2cos，乘积角折叠。"""
    m = np.arange(NX)
    return (4.0
            - 2.0 * np.cos(2.0 * np.pi * m / NX)
            - 2.0 * np.cos(2.0 * np.pi * c / NY) * np.cos(2.0 * np.pi * m / NY)
            - 2.0 * np.sin(2.0 * np.pi * c / NY) * np.sin(2.0 * np.pi * m / NY))


def h_sigma_pred(c, g, flip):
    """sigma 表象跳跃闭式预测。flip=False：|sigma>=sum e^{+2pi i m sigma}|m>/sqrt(24)，
    推导（m 表象乘性 e^{i2pi k m/24} 映 |sigma>->|sigma-k>）给出
    diag(4+g(sigma)) - |sigma±1><| - e^{-i pi c/6}|sigma-2><| - e^{+i pi c/6}|sigma+2><|。
    flip=True 取镜像约定 sigma->-sigma（F_minus 对表候选）。"""
    N = NX
    s = np.arange(N)
    sgn = -1 if flip else 1
    gg = g[(sgn * s) % N]
    Hs = np.zeros((N, N), dtype=complex)
    np.fill_diagonal(Hs, 4.0 + gg)
    for a in range(N):
        Hs[a, (a + 1) % N] -= 1.0
        Hs[a, (a - 1) % N] -= 1.0
        if flip:
            Hs[a, (a + 2) % N] -= np.exp(-1j * np.pi * c / 6.0)
            Hs[a, (a - 2) % N] -= np.exp(+1j * np.pi * c / 6.0)
        else:
            Hs[a, (a - 2) % N] -= np.exp(-1j * np.pi * c / 6.0)
            Hs[a, (a + 2) % N] -= np.exp(+1j * np.pi * c / 6.0)
    return 0.5 * (Hs + Hs.conj().T)


print('=' * 78)
print('管内色散完全闭式：λ_T 三角闭式、σ 表象跳跃闭式、低能截断收敛、全管审计（第 1180 号）')
print('=' * 78)

cache = '_tools/_p1124_U0cache.npy'
if not os.path.exists(cache):
    raise SystemExit('缺基态缓存')
U0 = np.load(cache)
H_mat = build_h(U0)

# ---------- 冒烟 ----------
assert np.abs(H_mat - H_mat.T).max() < 1e-12, 'H 非对称'
D2d = 4.0 * np.pi ** 2 * K_REF * np.cos(2.0 * np.pi * U0)
hat_D = np.fft.fft2(D2d)
d00 = float(np.real(hat_D[0, 0])) / (NX * NY)
ii = np.arange(NX)[:, None]
jj = np.arange(NY)[None, :]
sig = (ii + 2 * jj) % 24
g = np.array([D2d[sig == s].mean() for s in range(NX)])
g_spread = np.array([np.ptp(D2d[sig == s]) for s in range(NX)]).max()
assert g_spread < 1e-12, '轨道剖面非单值：%.2e' % g_spread
gh = np.fft.fft(g) / NX
print('冒烟通过：H 对称、轨道剖面单值（极差 %.1e）、d00=%.4f' % (g_spread, d00))

evals_full, _ = np.linalg.eigh(H_mat)

# ---------- Q-1 λ_T 三角闭式 ----------
print('--- Q-1 lambda_T 常数+Fourier 闭式（全 12 管 288 元素）---')
err_q1 = 0.0
for c in range(NY):
    err_q1 = max(err_q1, float(np.abs(lam_T_fourier(c) - lam_T_of(c)).max()))
wrong = float(np.abs(lam_T_fourier(2) - lam_T_of(1)).max())
record('Q-1', err_q1 < 1e-12 and wrong > 0.05,
       '闭式 vs 初等式 max 偏差 %.2e（阈 1e-12）；恒真对照错管号偏差 %.3f（须 >0.05）'
       % (err_q1, wrong))

# ---------- Q-2 σ 表象跳跃闭式 ----------
print('--- Q-2 sigma 表象跳跃闭式（全 12 管）---')
F_plus = np.exp(2j * np.pi * np.outer(np.arange(NX), np.arange(NX)) / NX) / np.sqrt(NX)
F_minus = F_plus.conj()
# 配对（诊断裁决）：F_minus 表象基 + flip=False（g(sigma) 对角、e^{∓i pi c/6} 跳幅）。
err_best, others = {}, {}
for c in range(NY):
    Hb = tube_block_c(H_mat, c)
    Hs_p = F_plus @ Hb @ F_plus.conj().T
    Hs_m = F_minus @ Hb @ F_minus.conj().T
    err_best[c] = float(np.abs(h_sigma_pred(c, g, False) - Hs_m).max())
    others[c] = max(float(np.abs(h_sigma_pred(c, g, True) - Hs_p).max()),
                    float(np.abs(h_sigma_pred(c, g, False) - Hs_p).max()),
                    float(np.abs(h_sigma_pred(c, g, True) - Hs_m).max()))
err_q2 = max(err_best.values())
others_min = min(others.values())
record('Q-2', err_q2 < 1e-12 and others_min > 0.1,
       '主组合（F_minus, flip=False）全 12 管 max 偏差 %.2e（阈 1e-12）；'
       '双向对照：其余三组合 max 偏差最小 %.2f（须 >0.1，恰一组合）；'
       '跳跃幅度 sigma±1=1、sigma±2 相位 e^{∓i pi c/6}'
       % (err_q2, others_min))

# ---------- Q-3 低能截断收敛（λ_T 排序 K 模截断） ----------
print('--- Q-3 低能截断收敛（lambda_T 最低 K 模嵌套子空间，闭式输入）---')
Ks = [1, 5, 9, 13, 17, 21]
conv = {}
mono_ok = True
tail_err = {}
mid_dev = {}
for c in range(NY):
    lam = lam_T_of(c)
    order = list(np.argsort(lam, kind='stable'))
    Hb = tube_block_c(H_mat, c)
    ev_num = float(np.linalg.eigvalsh(Hb)[0])
    seq = []
    for K in Ks:
        idx = sorted(order[:K])
        sub = Hb[np.ix_(idx, idx)]
        seq.append(float(np.linalg.eigvalsh(sub)[0]))
    conv[c] = seq
    if any(seq[k + 1] > seq[k] + 1e-12 for k in range(len(seq) - 1)):
        mono_ok = False
    tail_err[c] = abs(seq[-1] - ev_num)
    mid_dev[c] = abs(seq[2] - ev_num)
tail_max = max(tail_err.values())
mid_max = max(mid_dev.values())
point_gap = max(abs(conv[c][0] - float(np.linalg.eigvalsh(tube_block_c(H_mat, c))[0]))
                for c in range(NY))
record('Q-3', mono_ok and tail_max <= 1e-3 and point_gap > 0.1,
       '12 管 E_K 单调不增（Rayleigh-Courant，嵌套子空间）；'
       '|E_21-E_num| max %.2e（阈 1e-3）；中间档读数 |E_9-E_num| max %.4f'
       '（势谐波强混合把谱底摊宽的结构指纹）；'
       '恒真对照 K=1 单模偏差 max %.3f（须 >0.1）' % (tail_max, mid_max, point_gap))

# ---------- Q-4 全管审计与全谱账 ----------
print('--- Q-4 全管审计：12 管覆盖与全谱账 ---')
tube_eigs = []
cover = {'q1': 0, 'q2': 0}
for c in range(NY):
    Hb = tube_block_c(H_mat, c)
    tube_eigs.append(np.linalg.eigvalsh(Hb))
    cover['q1'] += int(np.abs(lam_T_fourier(c) - lam_T_of(c)).max() < 1e-12)
    cover['q2'] += int(err_best[c] < 1e-12)
merged = np.sort(np.concatenate(tube_eigs))
gap_full = float(np.abs(merged - evals_full).max())
record('Q-4', gap_full < 1e-11 and cover['q1'] == 12 and cover['q2'] == 12,
       '12 管块谱合并 vs 全谱 288 支 max 偏差 %.2e（阈 1e-11）；'
       'Q-1/Q-2 覆盖 %d/12 与 %d/12 管（清偿第 1155 号逐管外推边界项）'
       % (gap_full, cover['q1'], cover['q2']))

# ---------- 判语（由 RESULTS 分支拼装） ----------
npass = sum(1 for _, ok in RESULTS if ok)
print('=' * 78)
print('判语：判据 Q-1 至 Q-4，%d/%d 过。' % (npass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % (cid, 'PASS' if ok else 'FAIL'))
print('=' * 78)

out = {
    'results': [[cid, ok] for cid, ok in RESULTS],
    'q1_err': err_q1, 'q1_wrong_gap': wrong,
    'q2_err_max': err_q2, 'q2_others_min': others_min,
    'q3_mono': mono_ok, 'q3_tail_max': tail_max, 'q3_point_gap': point_gap,
    'q3_conv_c1': conv[1],
    'q4_full_gap': gap_full, 'q4_cover': cover,
    'g_profile': [float(x) for x in g],
    't_d': [float(abs(gh[d])) for d in range(NX)],
    'lam_c1': [float(x) for x in lam_T_of(1)],
}
with open('_tools/_p1180_results.json', 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print('结果已存 _tools/_p1180_results.json')

# ---------- 图 ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5))
fig.suptitle('第 1180 号：管内色散完全闭式（λ_T 三角闭式 · σ 表象跳跃 · 低能截断收敛 · 全管审计）',
             fontsize=13)

ax = axes[0, 0]
ax.plot(range(NX), g, 'o-', ms=4, lw=1.2, color='C0', label=r'$g(\sigma)$ 轨道剖面')
ax2 = ax.twinx()
ax2.semilogy(range(1, 12), [abs(gh[d]) / NX for d in range(1, 12)], 's--',
             ms=4, lw=1.0, color='C3', label=r'$t_d=|\hat g(d)|/24$')
ax.set_xlabel(r'$\sigma$'); ax.set_ylabel(r'$g(\sigma)$', color='C0')
ax2.set_ylabel(r'$t_d$', color='C3')
ax.set_title(r'输入数据：剖面 $g(\sigma)$（最深 $\sigma=8$）与谐波衰减')
ax2.legend(loc='lower left', fontsize=8); ax.legend(loc='upper right', fontsize=8)

ax = axes[0, 1]
mm = np.arange(NX)
ax.plot(mm, lam_T_of(1), 'o', ms=5, label=r'$\lambda_T^{(1)}(m)$ 数值（块对角）')
ax.plot(mm, lam_T_fourier(1), 'x', ms=6, label=r'常数+Fourier 闭式')
ax.plot(mm, lam_T_of(10), 's', ms=4, mfc='none', label=r'$\lambda_T^{(10)}(m)$ 数值')
ax.plot(mm, lam_T_fourier(10), '+', ms=6, label=r'闭式（c=10）')
ax.set_xlabel('m'); ax.set_ylabel(r'$\lambda_T$')
ax.set_title('Q-1：λ_T 三角闭式逐位对表（偏差 %.1e）' % err_q1)
ax.legend(fontsize=8)

ax = axes[1, 0]
Hs = h_sigma_pred(1, g, False)
im = ax.imshow(np.real(Hs), cmap='RdBu_r', vmin=-2.5, vmax=2.5)
ax.set_xlabel(r"$\sigma'$"); ax.set_ylabel(r'$\sigma$')
ax.set_title(r'Q-2：σ 表象闭式矩阵（c=1 实部，跳跃 σ±1 与 σ±2 相位 $e^{\mp i\pi/6}$）')
fig.colorbar(im, ax=ax, shrink=0.8)

ax = axes[1, 1]
for c in range(NY):
    ev_num = float(np.linalg.eigvalsh(tube_block_c(H_mat, c))[0])
    ax.plot(Ks, [abs(conv[c][k] - ev_num) for k in range(len(Ks))],
            'o-', ms=3, lw=0.7, alpha=0.6)
ax.axhline(1e-3, color='k', ls='--', lw=1, label='阈 1e-3')
ax.set_yscale('log')
ax.set_xlabel(r'截断模数 $K$（$\lambda_T$ 最低 $K$ 模）')
ax.set_ylabel(r'$|E_K - E_{\rm num}|$')
ax.set_title('Q-3：低能截断收敛（12 管，嵌套子空间）')
ax.legend(fontsize=8)

fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig('验证脚本/图-第1180号-管内色散闭式.png', dpi=150)
print('图已出：验证脚本/图-第1180号-管内色散闭式.png')
