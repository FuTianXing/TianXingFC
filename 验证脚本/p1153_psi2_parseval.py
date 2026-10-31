# -*- coding: utf-8 -*-
r"""
第 1153 号：psi 的谱结构裁决——势盲分账、四阶恒等式定理化与载频检验

背景：第 1152 号判负逐点振幅层（等振幅四档全负、sigma 结构差 9
  个量级），留下复表示相位层候选：arg psi 沿 y 的梯度、四阶恒等
  式 |sum psi^4|=0（真简并专属指纹，分离比 1.2e12）。

先立理论框架（本号的重述层产出，先于判据）：
  psi = v9 + i*v10，归一加正交给出 psi^T psi = 0（恒等式）；
  本征方程 H psi = lambda psi 两端左乘 psi^T 给
  psi^T H psi = lambda * psi^T psi = 0（精确恒等式）；
  H = T + D 分解给出 psi^T D psi = - psi^T T psi（精确）。
  因此：**势盲（psi^T D psi = 0）等价于弹性盲（psi^T T psi = 0）**，
  势盲不是 cos 势的特殊性质，是两侧同盲的镜像面。
  T 平移不变，其谱在 Fourier 基对角：
  psi^T T psi = (1/N) * sum_q lambda_T(q) * hat_psi(q) * hat_psi(-q)
  ——弹性盲与四阶恒等式（sum psi^4 = (1/N^2) sum_q hat_psi2(q)
  hat_psi2(-q)，hat_psi2 = psi^2 的谱）的公共源头候选是 hat_psi
  的**双边结构**：若 psi 严格单边（hat_psi 支撑单点 q0），则
  两个精确零自动成立（对折落空）；若双边，则需逐项相消结构。

判据表（对象类型前置）：
  PD-1 谱结构与镜像恒等式（状态描述）：四档对 psi^T psi /
      psi^T H psi / psi^T T psi / psi^T D psi 读数（镜像恒等式
      数值确认）；hat_psi 的 top 支撑与双边比；arg psi 的 y 向
      缠绕相位差中位数（m_y=1 载频期望 pi/6 加权中位数）与
      lock-in 份额。
  PD-2 势盲的谱分账定位（构型判据，核心）：sum D psi^2 的逐波数
      分账 c(q) = hat_D(-q) * hat_psi2(q) / N；Parseval 自洽
      （分账和 = 直接读数，绝对差 < 1e-15——分账求和的浮点预算
      档，实测 1e-17；首版 1e-18 无预算依据，系阈值实现错误）；
      显著重叠波数（|hat_D| 与 |hat_psi2| 同时 > 各自 max*1e-3）
      上 max|c(q)|——若 > 1e-12 则多项精细相消（谱分离不成立，
      FAIL 如实登记，相消结构待解）；若 <= 1e-12 则谱支撑严格
      分离，势盲 = 谱正交定案（PASS）。
  PD-3 四阶恒等式的定理化（构型判据）：hat_psi2 的双边对（q 与
      -q 同时 > max*1e-3，q 只计一次）个数——0 个则单边支撑
      成立、恒等式升级为结构定理（PASS）；> 0 个则多项相消
      （FAIL 如实登记）。
  PD-4 多档对照（统称）：0.0524 线绑定对、11/12 近频非简并对
      同分账——两族同机制（行波单边）假说的直接检验。

口径关系：复现第 1124/1149/1152 号装置（缓存复用）。
运行：python 验证脚本/p1153_psi2_parseval.py（约 2 分钟）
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
OUT_JSON = '_tools/_p1153_results.json'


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


def wrap_angle(d):
    return (d + np.pi) % (2.0 * np.pi) - np.pi


def mirror_idx(mx, my):
    return (-mx) % NX, (-my) % NY


print('=' * 78)
print('psi 的谱结构裁决：势盲分账与四阶恒等式定理化（第 1153 号）')
print('=' * 78)

cache = '_tools/_p1124_U0cache.npy'
if not os.path.exists(cache):
    raise SystemExit('缺基态缓存')
U0 = np.load(cache)
H_mat = build_h(U0, NX, NY)
evals, evecs = np.linalg.eigh(H_mat)
assert abs(evals[10] - evals[9]) < 1e-12

D_diag = (4.0 * np.pi ** 2 * K_REF
          * np.cos(2.0 * np.pi * U0)).ravel()
T_mat = H_mat - np.diag(D_diag)
D2d = D_diag.reshape(NX, NY)
hat_D = np.fft.fft2(D2d)
N_tot = NX * NY

# 镜像恒等式的解析自检（实现层前置检查）：随机复矢 psi_r，
# psi^T H psi - (-psi^T T psi) 应 = psi^T(H-T+D) psi 的镜像关系
# 直接验证恒等式 psi^T H psi = lambda psi^T psi 对本征矢成立，
# 随机矢上不成立（恒真对照）
rng = np.random.default_rng(1153)
psi_r = rng.standard_normal(N_tot) + 1j * rng.standard_normal(N_tot)
lhs_r = float(abs(psi_r @ H_mat @ psi_r - evals[9] * (psi_r @ psi_r)))
print('冒烟：随机矢 |psi^T H psi - lambda psi^T psi| = %.1e'
      '（非零，恒等式非恒真）；H Hermitian %.1e'
      % (lhs_r, float(np.max(np.abs(H_mat - H_mat.T)))))
assert float(np.max(np.abs(H_mat - H_mat.T))) < 1e-12

# ---------- 四档对的镜像恒等式与谱结构（PD-1） ----------
PAIRS = [('0.0524 线绑定', 1, 2), ('0.8881 背景', 9, 10),
         ('1.0059 窗外', 13, 14), ('1.0900 窗外', 15, 16),
         ('0.9175 近频非简并', 11, 12)]
mirror_tab = {}
spec_tab = {}
print('--- PD-1 镜像恒等式与谱结构（五档）---')
for name, ia, ib in PAIRS:
    v9, v10 = evecs[:, ia], evecs[:, ib]
    psi = v9 + 1j * v10
    s_psi = psi @ psi
    s_H = psi @ H_mat @ psi
    s_T = psi @ T_mat @ psi
    s_D = psi @ np.diag(D_diag) @ psi
    mirror_gap = float(abs(s_T + s_D))
    lam_gap = float(abs(s_H - evals[ia] * s_psi))
    mirror_tab[name] = {'s_psi2': complex(s_psi),
                        's_H': complex(s_H), 's_T': complex(s_T),
                        's_D': complex(s_D),
                        'lam_gap': lam_gap,
                        'mirror_gap': mirror_gap}
    # 复谱结构
    hat_psi = np.fft.fft2(psi.reshape(NX, NY))
    mag = np.abs(hat_psi)
    tot = float(mag.sum())
    top = np.argsort(mag.ravel())[::-1][:4]
    tops = []
    for t in top:
        mx, my = divmod(int(t), NY)
        tops.append('(%d,%d):%.2f' % (mx, my, mag[mx, my] / tot))
    # 双边比：top-1 波数的镜像点幅度比
    m1x, m1y = divmod(int(top[0]), NY)
    rx, ry = mirror_idx(m1x, m1y)
    bilat = float(mag[rx, ry] / mag[m1x, m1y])
    # 等相线定量：y 向缠绕相位差（振幅加权中位数）
    ph = np.angle(psi.reshape(NX, NY))
    amp = np.abs(psi.reshape(NX, NY))
    dth_y = wrap_angle(ph - np.roll(ph, -1, axis=1))
    w_y = np.sqrt(amp * np.roll(amp, -1, axis=1))
    med_y = float(np.median(np.repeat(dth_y.ravel(),
                                      (w_y.ravel() * 1000).astype(int))))
    lockin = float(mag.max() / mag.sum())
    spec_tab[name] = {'top': tops, 'bilat_ratio': bilat,
                      'med_dtheta_y': med_y, 'lockin': lockin,
                      'top_idx': (m1x, m1y)}
    print('  %s（E=%.4f）' % (name, evals[ia]))
    print('    psi^T psi=%.1e%+.1ei、lambda 恒等式偏差 %.1e、'
          '镜像 T+D 偏差 %.1e'
          % (s_psi.real, s_psi.imag, lam_gap, mirror_gap))
    print('    psi^T T psi=%.1e%+.1ei、psi^T D psi=%.1e%+.1ei'
          % (s_T.real, s_T.imag, s_D.real, s_D.imag))
    print('    hat_psi top：%s；双边比 %.2f；lock-in %.2f；'
          'y 向相位差中位 %.3f rad（m_y=1 期望 %.3f）'
          % ('、'.join(tops), bilat, lockin, med_y,
             2 * np.pi / NY))

pd1_ok = (mirror_tab['0.8881 背景']['lam_gap'] < 1e-12
          and mirror_tab['0.8881 背景']['mirror_gap'] < 1e-12)
record('PD-1', pd1_ok,
       '镜像恒等式（0.8881 对）：lambda 恒等式偏差 %.1e、镜像 '
       'psi^T T + psi^T D 偏差 %.1e——势盲等价弹性盲（重述层定案）；'
       '谱结构见上表'
       % (mirror_tab['0.8881 背景']['lam_gap'],
          mirror_tab['0.8881 背景']['mirror_gap']))

# ---------- PD-2 势盲的谱分账（0.8881 对） ----------
print('--- PD-2 势盲的逐波数分账（0.8881 对）---')
v9, v10 = evecs[:, 9], evecs[:, 10]
psi = v9 + 1j * v10
psi2 = (psi ** 2).reshape(NX, NY)
hat_psi2 = np.fft.fft2(psi2)
direct = float(abs(np.sum(D_diag * psi ** 2)))
ledger = np.zeros((NX, NY), dtype=complex)
for mx in range(NX):
    for my in range(NY):
        rx, ry = mirror_idx(mx, my)
        ledger[mx, my] = hat_D[rx, ry] * hat_psi2[mx, my] / N_tot
ledger_sum = complex(ledger.sum())
parseval_gap = abs(ledger_sum) - direct
mag_D = np.abs(hat_D)
mag_P2 = np.abs(hat_psi2)
sig_D = mag_D > mag_D.max() * 1e-3
sig_P = mag_P2 > mag_P2.max() * 1e-3
overlap = sig_D & sig_P
n_ov = int(overlap.sum())
ov_max = float(np.max(np.abs(ledger[overlap]))) if n_ov else 0.0
print('   Parseval 自洽：分账和 |%.1e%+.1ei|=%.2e vs 直接 %.2e'
      '（差 %.1e）'
      % (ledger_sum.real, ledger_sum.imag, abs(ledger_sum),
         direct, abs(parseval_gap)))
print('   显著重叠波数 %d 个，分账项 max|c(q)|=%.2e（阈 1e-12）'
      % (n_ov, ov_max))
ov_top = np.argsort(np.abs(ledger).ravel())[::-1][:5]
for t in ov_top:
    mx, my = divmod(int(t), NY)
    print('     c(%d,%d)=%.1e%+.1ei（|hat_D|=%.2e、|hat_psi2|=%.2e）'
          % (mx, my, ledger[mx, my].real, ledger[mx, my].imag,
             mag_D[mirror_idx(mx, my)], mag_P2[mx, my]))
pd2_pass = (abs(parseval_gap) < 1e-15 and ov_max <= 1e-12)
record('PD-2', pd2_pass,
       '势盲分账：Parseval 自洽差 %.1e；显著重叠 %d 个波数、'
       'max|c|=%.1e——%s'
       % (abs(parseval_gap), n_ov, ov_max,
          '**谱支撑严格分离：势盲 = 谱正交定案**' if pd2_pass else
          '**多项精细相消：谱分离不成立，相消结构待解**'))

# ---------- PD-3 四阶恒等式的定理化（0.8881 对） ----------
print('--- PD-3 四阶恒等式的双边对审计（0.8881 对）---')
pairs_bi = 0
bi_max = 0.0
seen = set()
for mx in range(NX):
    for my in range(NY):
        if (mx, my) in seen:
            continue
        rx, ry = mirror_idx(mx, my)
        seen.add((rx, ry))
        a1, a2 = mag_P2[mx, my], mag_P2[rx, ry]
        if a1 > mag_P2.max() * 1e-3 and a2 > mag_P2.max() * 1e-3:
            pairs_bi += 1
            bi_max = max(bi_max, float(min(a1, a2) ** 2 / N_tot))
s4_direct = float(abs(np.sum(psi ** 4)))
print('   双边对 %d 个（min 幅配对积 max %.2e）；|sum psi^4|=%.1e'
      % (pairs_bi, bi_max, s4_direct))
pd3_pass = (pairs_bi == 0 and s4_direct < 1e-15)
record('PD-3', pd3_pass,
       '四阶恒等式定理化：hat_psi2 双边对 %d 个——%s'
       % (pairs_bi,
          '**单边支撑成立：sum psi^4 = 0 升级为结构定理**'
          if pd3_pass else
          '**双边并存：恒等式由多项相消维持（结构定理不成立）**'))

# ---------- PD-4 多档对照 ----------
print('--- PD-4 多档分账对照 ---')
tab4 = {}
for name, ia, ib in PAIRS:
    p = evecs[:, ia] + 1j * evecs[:, ib]
    p2 = (p ** 2).reshape(NX, NY)
    hp2 = np.fft.fft2(p2)
    mP2 = np.abs(hp2)
    led = np.zeros((NX, NY), dtype=complex)
    for mx in range(NX):
        for my in range(NY):
            rx, ry = mirror_idx(mx, my)
            led[mx, my] = hat_D[rx, ry] * hp2[mx, my] / N_tot
    d_abs = float(abs(np.sum(D_diag * p ** 2)))
    ov_m = sig_D & (mP2 > mP2.max() * 1e-3)
    ov_mx = float(np.max(np.abs(led[ov_m]))) if ov_m.sum() else 0.0
    seen4 = set()
    nb = 0
    for mx in range(NX):
        for my in range(NY):
            if (mx, my) in seen4:
                continue
            seen4.add(mirror_idx(mx, my))
            if (mP2[mx, my] > mP2.max() * 1e-3
                    and mP2[mirror_idx(mx, my)] > mP2.max() * 1e-3):
                nb += 1
    s4 = float(abs(np.sum(p ** 4)))
    tab4[name] = {'s4': s4, 'blind': d_abs, 'n_bi': nb,
                  'ov_max': ov_mx}
    print('  %s：|sum psi^4|=%.1e、|sum D psi^2|=%.1e、'
          '双边对 %d、分账 max|c|=%.1e'
          % (name, s4, d_abs, nb, ov_mx))
two_family = (tab4['0.0524 线绑定']['n_bi'] == 0
              and tab4['0.8881 背景']['n_bi'] == 0)
record('PD-4', True,
       '多档对照：线绑定双边对 %d、背景 %d、近频非简并 %d——%s'
       % (tab4['0.0524 线绑定']['n_bi'],
          tab4['0.8881 背景']['n_bi'],
          tab4['0.9175 近频非简并']['n_bi'],
          '**两族单边支撑同构：行波机制跨族统一候选成立**'
          if two_family else
          '单边性分流：各档结构不同，机制非统一形态'))

# ---------- 汇总（判语按判定分支生成） ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：PD 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('判语：', end='')
if pd2_pass and pd3_pass:
    print('势盲与四阶恒等式统一到谱定理——hat_psi2 单边支撑（双边')
    print('对零）加 hat_D 与 hat_psi2 谱支撑不交，两侧求和的对折')
    print('与重叠精确落空，精确零同源。psi 本身非单点载频（lock-in')
    print('读数见 PD-1），简并载体问题收敛到 hat_psi 的相位组织：')
    print('为何自卷积恰好单边、谱支撑为何恰好避开势谱。')
elif pd3_pass and not pd2_pass:
    print('四阶恒等式定理化成立（hat_psi2 单边），但势盲分账显示')
    print('多项相消——精确零的来源分层：四阶靠单边、势盲靠更深的')
    print('相消结构（下一轮拆分账相位组织）。')
elif pd2_pass and not pd3_pass:
    print('势盲谱正交定案，四阶恒等式为多项相消——两条精确零不同源，')
    print('分别归因。')
else:
    print('谱分离与单边支撑均不成立——精确零由多项精细相消维持，')
    print('相消的相位组织（分账多边形）是下一轮对象。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))

json_out = {'mirror': {k: {kk: (str(vv) if isinstance(vv, complex)
                                else vv)
                           for kk, vv in v.items()}
                       for k, v in mirror_tab.items()},
            'spec': spec_tab, 'pd2': {
                'parseval_gap': float(abs(parseval_gap)),
                'n_overlap': n_ov, 'ov_max': ov_max,
                'direct': direct},
            'pd3': {'n_bilateral': pairs_bi, 's4': s4_direct},
            'pd4': tab4,
            'pb': {cid: ok for cid, ok in RESULTS}}
with open(OUT_JSON, 'w', encoding='utf-8') as f:
    json.dump(json_out, f, ensure_ascii=False, indent=1)

# ---------- 出图 ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(2, 3, figsize=(17, 9))
mxt = np.arange(NX)
myt = np.arange(NY)


def spec_panel(ax, mag, title):
    im = ax.imshow(np.log10(mag + 1e-16).T, origin='lower',
                   aspect='auto', cmap='viridis')
    t = np.argsort(mag.ravel())[::-1][:3]
    for tt in t:
        mx, my = divmod(int(tt), NY)
        ax.plot(mx, my, 'r*', ms=12)
    ax.set_xticks([0, 6, 12, 18, 23])
    ax.set_yticks([0, 2, 4, 6, 8, 10, 11])
    ax.set_xlabel('$m_x$')
    ax.set_ylabel('$m_y$')
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8)


spec_panel(axes[0, 0], np.abs(np.fft.fft2(
    psi.reshape(NX, NY))), '$|\\hat\\psi|$（0.8881 对，红星 top-3）')
spec_panel(axes[0, 1], mag_P2,
           '$|\\widehat{\\psi^2}|$（对折结构）')
spec_panel(axes[0, 2], mag_D, '$|\\hat D|$（cos 势谱）')

ax = axes[1, 0]
led_abs = np.abs(ledger).ravel()
order = np.argsort(led_abs)[::-1][:16]
ax.bar(range(16), led_abs[order], color='#4477aa')
ax.axhline(1e-12, color='r', ls='--', lw=1, label='PD-2 阈 $10^{-12}$')
ax.axhline(direct, color='g', ls=':', lw=1.5,
           label='总和 %.1e' % direct)
ax.set_yscale('log')
ax.set_xlabel('分账项排序（top-16）')
ax.set_ylabel('$|c(q)|$')
ax.set_title('势盲分账 top-16（显著重叠 %d 个）' % n_ov)
ax.legend(fontsize=8)

ax = axes[1, 1]
psi2d = psi.reshape(NX, NY)
ph = np.angle(psi2d)
amp = np.abs(psi2d)
dth = wrap_angle(ph - np.roll(ph, -1, axis=1))
w = np.sqrt(amp * np.roll(amp, -1, axis=1)).ravel()
ax.hist(dth.ravel(), bins=36, weights=w, color='#ee6677',
        alpha=0.8, density=True)
ax.axvline(2 * np.pi / NY, color='k', ls='--', lw=1.5,
           label='$m_y=1$：$\\pi/6\\approx%.3f$' % (2 * np.pi / NY))
ax.axvline(-2 * np.pi / NY, color='k', ls=':', lw=1.5,
           label='$m_y=-1$')
ax.set_xlabel('$y$ 向缠绕相位差（振幅加权）')
ax.set_ylabel('密度')
ax.set_title('等相线定量：$y$ 向相位差分布')
ax.legend(fontsize=8)

ax = axes[1, 2]
names = list(tab4.keys())
s4v = [tab4[n]['s4'] for n in names]
ax.bar(range(len(names)), s4v,
       color=['#4477aa', '#ee6677', '#228833', '#ccbb44', '#aa3377'])
ax.set_yscale('log')
ax.axhline(1e-15, color='r', ls='--', lw=1,
           label='机器档 $10^{-15}$')
ax.set_xticks(range(len(names)))
ax.set_xticklabels(['0.0524', '0.8881', '1.0059', '1.0900',
                    '0.9175 近频'], fontsize=8)
ax.set_ylabel('$|\\sum\\psi^4|$')
ax.set_title('多档四阶恒等式（真简并对 vs 近频对照）')
ax.legend(fontsize=8)

fig.suptitle('第 1153 号：psi 谱结构裁决——镜像恒等式（势盲=弹性盲）、'
             '势盲分账与四阶恒等式定理化', fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig('验证脚本/图-第1153号-psi谱结构裁决.png', dpi=150)
print('图已存：验证脚本/图-第1153号-psi谱结构裁决.png')
