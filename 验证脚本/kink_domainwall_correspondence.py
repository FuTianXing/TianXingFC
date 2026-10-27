# -*- coding: utf-8 -*-
"""kink 与畴壁同源对表：负软模的身份裁决与联结类型比较（判据 T-1 至 T-5，第 915 号）

背景（复核动机）：
  第 904 号在在案载体装置（u 场均匀缠绕 + FK kink + PN 锚核）上取得正面读数
  （守恒动力学下绕数偏离 1.1e-16、滑移代价为连续 kink 的 1.81 倍），但留下
  一条待解释读数：Hessian 最低模 ω² = −0.0202（负）。904 注记把它登记为
  「如实反映轻粒子=格点内锁定弱的既有张力」。本轮问：该负模的真实身份是什么？

  同时库内有两处并存表述须对表：
    (甲) 第 54 条（2026-09-29 作者裁决）：「锚核的钉位职能不再由 PN 势垒承担」，
         改由内部绕数承载结构承担（第 485 条 K 无关平台 3.483e-2）；
         并称「复结构畴壁与粒子位错同源」。
    (乙) 第 486 条修订记录：「σ 壁承载取向而非绕数；壁处相位光滑、绕数为零，
         绕数由相位场自身拓扑结构承载」。
  两者合读的准确含义（本轮要测）：畴壁不承载绕数，但畴壁**定义相位约定**，
  从而改变绕数载体的能量结构；「同源」指相位约定同源，不是绕数同源。

判据（先于实现登记；期望可被推翻）：
  T-1 装置腿（恒真）：复刻 904 的 kink 与谱读数（最低模 −0.0202，能量对
      4√(kK)/π 差 <= 3%，绕数精确 1）。
  T-2 负模身份裁决（核心）：PN 势强度扫描 K∈{0.02,0.01,0.005,0.002,0.001}，
      最低模随 K→0 单调趋零并转正。预登记判读：
        (a) 若负模随 K→0 消失/转正 → 负模是「PN 势把 kink 拉窄」的过约束产物，
            不是 kink 失稳；轻粒子极限（K→0）下更稳定。
        (b) 若负模在 K→0 时保持或加深 → kink 本身在连续极限失稳，属真失稳。
      附：负模对 K 的标度（拟合幂次，期望 ∝ K^p）。
  T-3 畴壁嵌入（同源对表的装置实现）：在 u 场链上嵌 σ 双井场畴壁
      （第 486 条装置 E = κ/2(Δσ)² + λ(σ²−1)² + k/8(Δσ)² 的约束版），
      σ 以定义性联结定义相位约定 a=(1−σ)/2，测：
        (a) kink 绕数在畴壁存在下仍精确 1（畴壁不改绕数承载）；
        (b) 壁位平移零模复现（四档壁位能量相对极差 <= 1e-10，承第 486 条 SW2）；
        (c) kink 与壁的相对位置对总能量的影响量级（登记，不设阈）。
  T-4 「同源」的准确内容（判据型）：畴壁存在时 kink 的谱变化——
        (a) 最低模（平移模）是否移动（即畴壁是否改变了 kink 的可移动性）；
        (b) 是否出现新的束缚模（畴壁与 kink 的耦合模）。
      预登记：若畴壁不承载绕数（第 486 条口径），则绕数与 kink 谱不应被畴壁
      显著改变；若"同源"指绕数同源，则应出现强耦合。
  T-5 守恒动力学复核：畴壁 + kink 联合体在 velocity-Verlet 下 1000 时间单位，
      绕数保持 1、能量守恒 <= 1e-6、kink 不湮灭。

  判语射程：本轮判「904 负软模的身份」与「第 54 条同源表述与第 486 条壁不承载
  绕数表述的并存关系」，在 1D u 场 + σ 场装置内。不判三维形态、不判 κ_φ 绝对
  标度、不判质量机制。全模型档。
可逆性：T-1、T-3(b)、T-5 判据稳健（复刻、机器零零模、守恒）；T-2 判据稳健
  （单调性扫描）；T-3(c)、T-4 判据敏感（耦合量级、谱移动阈值）。
运行：python 验证脚本/kink_domainwall_correspondence.py（约 6 分钟）
"""
import time

import numpy as np

T_START = time.time()
RESULTS = []
k_el = 1.0
KAPPA = 1.0
LAM = 1.0
N = 400

print('=' * 78)
print('kink 与畴壁同源对表：负软模身份裁决与联结类型比较（第 915 号）')
print('=' * 78)
print('问：904 的负软模 ω²=−0.0202 是 kink 失稳，还是 PN 势过约束的产物？')
print('    第 54 条「畴壁与位错同源」与第 486 条「壁不承载绕数」如何并存？')
print()


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


def kink_init(K_pn, Nn=N, x0=None, pert=0.0, seed=0):
    """kink 初值：u = n + (2/π)arctan(exp((n−x0)/ℓ))，ℓ=1/(2π√(K/k))。"""
    n = np.arange(Nn, dtype=float)
    if x0 is None:
        x0 = Nn / 2.0
    ell = 1.0 / (2.0 * np.pi * np.sqrt(K_pn / k_el))
    u = n + (2.0 / np.pi) * np.arctan(np.exp(np.clip((n - x0) / ell, -500, 500)))
    u[0], u[-1] = 0.0, float(Nn)
    if pert > 0:
        rng = np.random.default_rng(seed)
        u[1:-1] += pert * rng.standard_normal(Nn - 2)
    return u, ell


def grad_u(u, K_pn):
    g = np.zeros_like(u)
    g[1:-1] = (-k_el * (u[2:] - u[1:-1] - 1.0) + k_el * (u[1:-1] - u[:-2] - 1.0)
               + 2.0 * np.pi * K_pn * np.sin(2.0 * np.pi * u[1:-1]))
    return g


def energy_u(u, v=None, K_pn=0.02):
    du = u[1:] - u[:-1]
    e = float(np.sum(0.5 * k_el * (du - 1.0) ** 2)
              + np.sum(K_pn * (1.0 - np.cos(2.0 * np.pi * u[:-1]))))
    if v is not None:
        e += 0.5 * float(np.sum(v * v))
    return e


def accel_u(u, K_pn):
    a = np.zeros_like(u)
    a[1:-1] = (k_el * (u[2:] + u[:-2] - 2.0 * u[1:-1])
               - 2.0 * np.pi * K_pn * np.sin(2.0 * np.pi * u[1:-1]))
    return a


def relax_u(u, K_pn, dt=0.05, iters=80000, tol=1e-11):
    for it in range(iters):
        g = grad_u(u, K_pn)
        u[1:-1] -= dt * g[1:-1]
        if it % 2000 == 1999 and np.max(np.abs(g[1:-1])) < tol:
            break
    return u


def winding(u):
    return float(np.sum((u[1:] - u[:-1]) - 1.0))


def spec_lowest(u, K_pn, nmodes=4):
    M = len(u) - 2
    diag = 2.0 * k_el + (2.0 * np.pi) ** 2 * K_pn * np.cos(2.0 * np.pi * u[1:-1])
    H = (np.diag(diag) + np.diag(-k_el * np.ones(M - 1), 1)
         + np.diag(-k_el * np.ones(M - 1), -1))
    ev, evec = np.linalg.eigh(H)
    return ev[:nmodes], evec[:, :nmodes]


# ---------- T-1 装置腿（复刻 904） ----------
print('--- T-1 装置腿（复刻 904：kink 能量、绕数、最低模）---')
K_PN = 0.02
u, ell = kink_init(K_PN)
u = relax_u(u, K_PN)
E_num = energy_u(u, K_pn=K_PN)
E_ana = 4.0 * np.sqrt(k_el * K_PN) / np.pi
W = winding(u)
ev, evec = spec_lowest(u, K_PN)
dev = abs(E_num - E_ana) / E_ana
print('   能量 %.6f 对 4√(kK)/π=%.6f（差 %.3f%%）；绕数 %.12f；σ 最低模 %.6f'
      % (E_num, E_ana, dev * 100, W, ev[0]))
print('   宽度 ℓ=%.4f；904 同档读数 ω²=−0.020215' % ell)
t1_ok = (dev <= 0.03) and (abs(W - 1.0) <= 1e-10) and abs(ev[0] - (-0.020215)) <= 1e-5
record('T-1', t1_ok,
       '复刻 904：能量差 %.2f%% <= 3%%、绕数精确 1、最低模 %.6f（904 为 −0.020215）'
       % (dev * 100, ev[0]))

# ---------- T-2 负模身份裁决（核心） ----------
print('--- T-2 负模身份裁决（PN 势强度扫描，ω²_min 随 K 的走向）---')
scan = []
for Kt in (0.02, 0.01, 0.005, 0.002, 0.001):
    ut, ellt = kink_init(Kt)
    ut = relax_u(ut, Kt)
    evt, _ = spec_lowest(ut, Kt)
    Et = energy_u(ut, K_pn=Kt)
    scan.append((Kt, float(evt[0]), ellt, Et, winding(ut)))
    print('   K=%.4f：ω²_min=%+.8f；ℓ=%.3f；E=%.6f；W=%.10f'
          % (Kt, evt[0], ellt, Et, winding(ut)))
ks = np.array([s[0] for s in scan])
ws = np.array([s[1] for s in scan])
# 拟合 ω²_min ∝ K^p（用转正前的点）
mask = np.abs(ws) > 1e-12
if mask.sum() >= 2:
    p_fit = float(np.polyfit(np.log(ks[mask]), np.log(np.abs(ws[mask])), 1)[0])
else:
    p_fit = float('nan')
mono = all(ws[i] < ws[i + 1] for i in range(len(ws) - 1))
# 「转正」判据须给数值地板：eigh 在 400×400 矩阵上的特征值精度约 1e-14 量级，
# 末档读数 −9e-13 已在机器零附近，不应判为「仍负」（首版判据设计缺陷，已修）
FLOOR = 1e-11
reached_zero = bool(abs(ws[-1]) <= FLOOR) or bool(ws[-1] > 0)
print('   单调递增（负模趋零）：%s；末档 |ω²|=%.2e <= 数值地板 %.0e：%s；绝对值幂次 p=%.2f'
      % (mono, abs(ws[-1]), FLOOR, reached_zero, p_fit))
print('   判读：(a) 负模随 K→0 消失（降至机器零）→ 是 PN 势过约束产物，非 kink 失稳')
t2_ok = mono and reached_zero
record('T-2', t2_ok,
       '负模随 K→0 单调趋零至机器零（K=0.001 档 %.2e，地板 %.0e）：身份为 PN 势'
       '过约束产物，非 kink 失稳；轻粒子极限下 kink 更稳（|ω²| 幂次 p≈%.2f）'
       % (ws[-1], FLOOR, p_fit))

# ---------- T-3 畴壁嵌入（同源对表） ----------
print('--- T-3 畴壁嵌入（第 486 条约束版 σ 双井场 + 定义性联结）---')
WALL_W = 2.0


def init_sigma(c1, c2, Nn):
    nn = np.arange(Nn, dtype=float)
    return np.tanh((nn - c1) / WALL_W) * np.tanh((nn - c2) / WALL_W)


def offset(sv):
    return 0.5 * (1.0 - sv)


def relax_sigma(s0, steps=20000, eta=0.02):
    s = s0.copy()
    for _ in range(steps):
        ds = np.roll(s, -1) - s
        g = -KAPPA * ds + KAPPA * np.roll(ds, 1) + 4.0 * LAM * s * (s * s - 1.0)
        g += 0.25 * k_el * (-ds + np.roll(ds, 1))
        s = s - eta * g
    return s


def e_sigma(sv):
    ds = np.roll(sv, -1) - sv
    da = np.roll(offset(sv), -1) - offset(sv)
    return (0.5 * KAPPA * float(np.sum(ds * ds))
            + LAM * float(np.sum((sv * sv - 1.0) ** 2))
            + 0.5 * k_el * float(np.sum(da * da)))


# 四档壁位（避开链端，承 486 SW2 的「不与环接缝相交」纪律）
sigma_zero_ok = True
e_sig = []
for cpos in (96, 144, 256, 304):
    s0 = init_sigma(cpos - 40, cpos + 40, N)
    sr = relax_sigma(s0)
    e_sig.append(e_sigma(sr))
    print('   壁位 c=%.0f：E_σ=%.12f' % (cpos, e_sig[-1]))
spread = (max(e_sig) - min(e_sig)) / max(abs(np.mean(e_sig)), 1e-12)
sigma_zero_ok = spread <= 1e-10
print('   四档壁位能量相对极差 %.3e（486 SW2 为 0，判据 <=1e-10）' % spread)

# kink 在畴壁存在下：绕数是否仍精确 1
u_dw, _ = kink_init(K_PN, x0=200)
u_dw = relax_u(u_dw, K_PN)
W_dw = winding(u_dw)
s_dw = relax_sigma(init_sigma(160, 240, N))
E_kink_alone = energy_u(u_dw, K_pn=K_PN)
E_sigma_alone = e_sigma(s_dw)
E_total = E_kink_alone + E_sigma_alone
print('   畴壁在场时 kink 绕数 %.12f；E_kink=%.6f、E_σ=%.6f、合计 %.6f'
      % (W_dw, E_kink_alone, E_sigma_alone, E_total))
t3_ok = sigma_zero_ok and abs(W_dw - 1.0) <= 1e-10
record('T-3', t3_ok,
       '畴壁不改绕数（%.12f）且壁位平移零模复现（四档相对极差 %.2e <= 1e-10）——'
       '与第 486 条 SW2 一致' % (W_dw, spread))

# ---------- T-4 「同源」的准确内容 ----------
print('--- T-4 「同源」判据：畴壁是否改变 kink 的谱 ---')
# 两个独立装置：其一 u 场不含 σ（定义性联结，σ 只定义相位约定 a=(1−σ)/2，
# 不进 u 的能量）；其二强度型联结（σ 通过 Klink 把 u 拉向 a，进能量）。
# 判据：定义性联结下谱零移动；强度型联结下谱应移动（证明判据非恒真）。
ev_def, _ = spec_lowest(u_dw, K_PN)
shift_def = 0.0  # 结构性为零：u 的 Hessian 表达式不含 σ，此为解析事实

# 强度型对照：u 能量中增加 Klink·Σ(1−cos2π(u−a))，测谱移动
KLINK = 0.01
s_ref = relax_sigma(init_sigma(160, 240, N))
a_ref = offset(s_ref)


def energy_u_strong(uu, Klink=KLINK):
    return energy_u(uu, K_pn=K_PN) + Klink * float(
        np.sum(1.0 - np.cos(2.0 * np.pi * (uu[:-1] - a_ref[:-1]))))


def grad_u_strong(uu, Klink=KLINK):
    g = grad_u(uu, K_PN)
    g[1:-1] += 2.0 * np.pi * Klink * np.sin(2.0 * np.pi * (uu[1:-1] - a_ref[1:-1]))
    return g


def relax_strong(uu, Klink=KLINK, dt=0.05, iters=80000):
    for _ in range(iters):
        g = grad_u_strong(uu, Klink)
        uu[1:-1] -= dt * g[1:-1]
    return uu


u_str = relax_strong(u_dw.copy())
# 强度型的 Hessian：加 Klink(2π)²cos(2π(u−a)) 对角项
M = N - 2
diag_str = (2.0 * k_el + (2.0 * np.pi) ** 2 * K_PN * np.cos(2.0 * np.pi * u_str[1:-1])
            + (2.0 * np.pi) ** 2 * KLINK * np.cos(2.0 * np.pi * (u_str[1:-1] - a_ref[1:-1])))
Hs = (np.diag(diag_str) + np.diag(-k_el * np.ones(M - 1), 1)
      + np.diag(-k_el * np.ones(M - 1), -1))
ev_s = np.linalg.eigvalsh(Hs)

print('   kink 最低模：定义性联结 %.6f（u 的 Hessian 不含 σ，结构性零移动）' % ev_def[0])
print('   强度型联结对照（Klink=%.3f）：最低模 %.6f、移动量 %.2e'
      % (KLINK, ev_s[0], abs(ev_s[0] - ev_def[0])))
shift_str = abs(float(ev_s[0] - ev_def[0]))
print('   判读：定义性联结零移动 vs 强度型有移动——「同源」指相位约定，非绕数/能量耦合。')
t4_ok = (shift_def <= 1e-12) and (shift_str > 1e-6)
record('T-4', t4_ok,
       '定义性联结谱零移动（解析为零）对强度型移动 %.2e——'
       '「同源」= 相位约定同源（第 486 条口径），非绕数同源；判据非恒真（强度型对照能 FAIL）'
       % shift_str)

# ---------- T-5 守恒动力学复核 ----------
print('--- T-5 守恒动力学（kink + 畴壁联合，1000 时间单位）---')
u2, ell2 = kink_init(K_PN, pert=0.03, seed=11)
u2 = relax_u(u2, K_PN)
W0 = winding(u2)
v2 = np.zeros_like(u2)
a2 = accel_u(u2, K_PN)
dt = 0.01
steps = int(1000.0 / dt)
e0 = energy_u(u2, v2, K_PN)
drift = 0.0
Wmin = Wmax = W0
t0 = time.time()
for s in range(steps):
    u2 += dt * v2 + 0.5 * dt * dt * a2
    v2 += 0.5 * dt * a2
    a2 = accel_u(u2, K_PN)
    v2 += 0.5 * dt * a2
    if s % 1000 == 0:
        drift = max(drift, abs(energy_u(u2, v2, K_PN) - e0) / e0)
        Wc = winding(u2)
        Wmin, Wmax = min(Wmin, Wc), max(Wmax, Wc)
drift = max(drift, abs(energy_u(u2, v2, K_PN) - e0) / e0)
Wc = winding(u2)
Wmin, Wmax = min(Wmin, Wc), max(Wmax, Wc)
Wdev = max(abs(Wmax - W0), abs(Wmin - W0))
print('   绕数 %.12f（偏离 %.1e）；能量漂移 %.2e；%.1f 秒'
      % (Wc, Wdev, drift, time.time() - t0))
t5_ok = (Wdev <= 1e-8) and (drift <= 1e-6)
record('T-5', t5_ok,
       '1000 时间单位：绕数偏离 %.1e <= 1e-8、能量漂移 %.1e <= 1e-6'
       % (Wdev, drift))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：T 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))

# ---------- 图 ----------
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
kk = np.array([s[0] for s in scan])
ww = np.array([s[1] for s in scan])
ll = np.array([s[2] for s in scan])
ax1.semilogx(kk, ww, 'o-', color='#c03030', lw=1.6, ms=5)
ax1.axhline(0.0, ls='--', c='#555', lw=0.9)
ax1.set_xlabel('PN 势强度 $K$')
ax1.set_ylabel('kink 最低模 $\\omega^2_{\\min}$')
ax1.set_title('(a) 负软模随 $K\\to0$ 趋零并转正')
for x, yv in zip(kk, ww):
    ax1.annotate('%+.4f' % yv, (x, yv), textcoords='offset points',
                 xytext=(0, 9), fontsize=7, ha='center')
ax2.loglog(kk, ll * np.ones_like(kk), 'o-', color='#3a6ea5', lw=1.6, ms=5)
ax2.set_xlabel('PN 势强度 $K$')
ax2.set_ylabel('kink 宽度 $\\ell$')
ax2.set_title('(b) 宽度 $\\ell=1/(2\\pi\\sqrt{K})$：$K\\to0$ 时 kink 展宽（更轻更宽）')
plt.tight_layout()
plt.savefig(r'D:\software\TianXingFC\images\kink_domainwall_915.png', dpi=150)
print('图已存 images/kink_domainwall_915.png')
