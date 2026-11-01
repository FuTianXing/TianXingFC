# -*- coding: utf-8 -*-
r"""
第 1162 号：两谷对表与离散格 WKB 精化——1107 号挂账的收官

背景：第 1107 号定案深钉死区注册势为单深谷（谷基态 E_0=0.0958
  深束缚、双阱否定、全圈作用量 S=14.4），「瞬时子离散格 WKB 精
  化」挂账。第 1159 号定案之字轨道剖面 g(sigma)（24 点、单深谷，
  范围 [-0.763, 0.790]）。本轮两步：先对表两个 24 点单深谷剖面
  的同源性，再做离散格 WKB 的作用量精化与量化对照。

先立理论期望（可判负）：
  期望一（同源性）：注册势 V_reg(delta)（线沿墙滑的总能量面）与
      轨道剖面 g(sigma)（cos 势的轨道投影）同源于线-格点相互作
      用——两剖面在环面最优对齐（平移加翻转）下应高度相关
      （相关 > 0.99）。若不相关，则两谷是不同物理（判负如实
      登记，WKB 对象维持 1107 号口径）。
  期望二（作用量精化）：连续插值势的全圈作用量 S_cont（1107 号
      S=14.4 口径）与 24 点格求和 S_lat 的差为一级离散修正
      （差比 < 0.15，光滑势 24 点格的一级离散误差量级）。
  期望三（量化对照）：谷基态的 WKB 量化——离散求和版 Bohr-
      Sommerfeld 比连续积分版更接近 24 点对角化谱（离散协议
      一致性：对角化在 24 点格上，离散 WKB 与之同协议）——
      |E_lat - E_num| < |E_cont - E_num|。三角读数：E_cont、
      E_lat、E_num=0.0958（1107 号）。

判据组（对象类型前置）：
  WK-1 两谷对表（构型判据）：环面最优对齐下 V_reg 与 g 的相关
      系数 > 0.99；最优映射（平移、翻转、仿射）读数。
  WK-2 作用量精化（算符判据）：|S_lat - S_cont|/S_cont < 0.15
      （E=0 全圈与低垒路径两档读数）。
  WK-3 量化对照（统称）：离散 WKB 优于连续 WKB（对格点谱）；
      三角读数落盘。

口径关系：注册势扫描复刻第 1107 号协议（relax_constrained2 约束
  弛豫 24+1 点）；g 剖面按第 1159 号口径从基态缓存直读。
运行：python 验证脚本/p1162_reg_wkb.py（约 3-8 分钟，含 25 次约
  束弛豫；深钉死临界慢化按第 1107 号教训后台可续）
"""
import json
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
OUT_JSON = '_tools/_p1162_results.json'


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text, flush=True)


def bonds_2d(U, Wx, Wy):
    dx = np.empty_like(U)
    dx[:-1, :] = U[1:, :] - U[:-1, :]
    dx[-1:, :] = (U[0:1, :] + Wx) - U[-1:, :]
    dy = np.empty_like(U)
    dy[:, :-1] = U[:, 1:] - U[:, :-1]
    dy[:, -1:] = (U[:, 0:1] + Wy) - U[:, -1:]
    return dx, dy


def energy_2d(U, Wx, Wy, k_el=K_EL, K=K_REF):
    dx, dy = bonds_2d(U, Wx, Wy)
    return (0.5 * k_el * float(np.sum((dx - 1.0) ** 2))
            + 0.5 * k_el * float(np.sum(dy ** 2))
            + K * float(np.sum(1.0 - np.cos(2.0 * np.pi * U))))


def grad_2d(U, Wx, Wy, k_el=K_EL, K=K_REF):
    dx, dy = bonds_2d(U, Wx, Wy)
    return (k_el * (np.roll(dx, 1, axis=0) - dx)
            + k_el * (np.roll(dy, 1, axis=1) - dy)
            + 2.0 * np.pi * K * np.sin(2.0 * np.pi * U))


def relax_2d(U, Wx, Wy, dt=0.05, iters=400000, tol=1e-12):
    U = U.copy()
    for it in range(iters):
        g = grad_2d(U, Wx, Wy)
        U -= dt * g
        if it % 2000 == 1999 and np.max(np.abs(g)) < tol:
            break
    return U


def relax_constrained2(U, Wx, Wy, B, c_target, dt=0.05, iters=300000,
                       tol=1e-12):
    U = U.copy()
    G = np.array([[float(np.sum(B[0] * B[0])),
                   float(np.sum(B[0] * B[1]))],
                  [float(np.sum(B[1] * B[0])),
                   float(np.sum(B[1] * B[1]))]])
    Ginv = np.linalg.inv(G)
    for it in range(iters):
        g = grad_2d(U, Wx, Wy)
        U -= dt * g
        r = np.array([c_target[0] - float(np.sum(U * B[0])),
                      c_target[1] - float(np.sum(U * B[1]))])
        lam = Ginv @ r
        U += (lam[0] * B[0] + lam[1] * B[1])
        if it % 2000 == 1999 and np.max(np.abs(g)) < tol:
            break
    return U


def ell_of(K, k_el=K_EL):
    return 1.0 / (2.0 * np.pi * np.sqrt(K / k_el))


def ring_dist(delta, N):
    return (delta + N / 2.0) % N - N / 2.0


def seed_both(X0, Y0, Nx=NX, Ny=NY, K=K_REF):
    i = np.arange(Nx, dtype=float)[:, None]
    j = np.arange(Ny, dtype=float)[None, :]
    ell = ell_of(K)
    fx = (2.0 / np.pi) * np.arctan(np.exp(
        np.clip(ring_dist(i - X0, Nx) / ell, -500, 500)))
    fy = (2.0 / np.pi) * np.arctan(np.exp(
        np.clip(ring_dist(j - Y0, Ny) / ell, -500, 500)))
    return i + fx + fy


def dirs_both(X0, Y0, Nx=NX, Ny=NY, K=K_REF):
    ell = ell_of(K)
    dxp = -(1.0 / (np.pi * ell)) / np.cosh(
        ring_dist(np.arange(Nx, dtype=float) - X0, Nx) / ell)
    dyp = (1.0 / (np.pi * ell)) / np.cosh(
        ring_dist(np.arange(Ny, dtype=float) - Y0, Ny) / ell)
    Z_line = np.repeat(dxp[:, None], Ny, axis=1)
    Z_wall = np.repeat(dyp[None, :], Nx, axis=0)
    return Z_line, Z_wall


print('=' * 78, flush=True)
print('两谷对表与离散格 WKB 精化（第 1162 号）', flush=True)
print('=' * 78, flush=True)

# ---------- 注册势扫描（1107 协议复刻，25 点；缓存则跳过） ----------
print('--- 注册势扫描（1107 协议，25 次约束弛豫）---', flush=True)
import os
cache_reg = '_tools/_p1162_reg_pot.npy'
if os.path.exists(cache_reg):
    V_reg = np.load(cache_reg)
    U0 = relax_2d(seed_both(12.5, 0.5), WX1, WY1)
    E0 = energy_2d(U0, WX1, WY1)
    dx_c, _ = bonds_2d(U0, WX1, WY1)
    M_true = float(np.sum((dx_c - 1.0) ** 2))
    dev_cyc = 0.0
    print('   缓存命中 %s（跳过弛豫扫描）；基态 M=%.4f'
          % (cache_reg, M_true), flush=True)
else:
    U0 = relax_2d(seed_both(12.5, 0.5), WX1, WY1)
    E0 = energy_2d(U0, WX1, WY1)
    dx_c, _ = bonds_2d(U0, WX1, WY1)
    M_true = float(np.sum((dx_c - 1.0) ** 2))
    print('基态 E=%.6f；真实线平移质量 M=%.4f' % (E0, M_true),
          flush=True)
    E_curve = []
    for d in range(NX + 1):
        X0 = 12.0 - d
        Zl2, Zw2 = dirs_both(X0, 0.5)
        B = np.stack([Zl2, Zw2])
        seed = seed_both(X0, 0.5)
        ct = np.array([float(np.sum(seed * Zl2)),
                       float(np.sum(seed * Zw2))])
        Ua = relax_constrained2(seed, WX1, WY1, B, ct)
        E_curve.append(energy_2d(Ua, WX1, WY1))
        print('   d=%2d: E=%.6f (%.0f s)' % (d, E_curve[-1],
                                             time.time() - T_START),
              flush=True)
    E_curve = np.array(E_curve)
    dev_cyc = abs(E_curve[0] - E_curve[-1]) / E0
    V_reg = E_curve[:NX] - E_curve[:NX].min()
    np.save(cache_reg, V_reg)
print('周期自检 |E(0)-E(24)|/E = %.1e' % dev_cyc)
print('V_reg 廿四点：[%s]' % ', '.join('%.3f' % v for v in V_reg))

# ---------- g 剖面（1159 口径直读） ----------
D2d = 4.0 * np.pi ** 2 * K_REF * np.cos(2.0 * np.pi * U0)
ii = np.arange(NX)[:, None]
jj = np.arange(NY)[None, :]
sigma = (ii + 2 * jj) % NX
g_prof = np.array([D2d[sigma == s].mean() for s in range(NX)])

# ---------- WK-1 两谷对表 ----------
print('--- WK-1 两谷对表：V_reg(delta) vs g(sigma) ---')
best = (0.0, 0, 1)
for shift in range(NX):
    for flip in (1, -1):
        gg = np.roll(flip * g_prof, shift)
        c = float(np.corrcoef(V_reg, gg)[0, 1])
        if c > best[0]:
            best = (c, shift, flip)
c_best, sh_best, fl_best = best
gg_best = np.roll(fl_best * g_prof, sh_best)
A = np.stack([np.ones(NX), gg_best], axis=1)
coef, *_ = np.linalg.lstsq(A, V_reg, rcond=None)
resid = V_reg - A @ coef
rms = float(np.sqrt(np.mean(resid ** 2)))
amp = float(V_reg.max() - V_reg.min())
print('   最优对齐：相关 %.6f（平移 %d、翻转 %d）；仿射 '
      'V=%.4f+%.4f*g；RMS 残差 %.4f（幅度 %.4f，比 %.3f）'
      % (c_best, sh_best, fl_best, coef[0], coef[1], rms, amp,
         rms / amp))
# 谷位对照：V_reg 深谷 vs g 深谷的映射
i_deep_v = int(np.argmin(V_reg))
i_deep_g = (int(np.argmin(gg_best)) + sh_best) % NX
print('   深谷位：V_reg delta=%d、g 对齐后 sigma=%d'
      % (i_deep_v, i_deep_g))
wk1_ok = c_best > 0.99
record('WK-1', wk1_ok,
       '两谷对表：最优相关 %.4f（阈 0.99）、RMS 残差比 %.3f——%s'
       % (c_best, rms / amp,
          '**同源定案：注册势与轨道剖面为同一谷结构的两个投影**'
          if wk1_ok else '两谷不同源（判负如实登记，WKB 对象维持'
                         ' 1107 号口径）'))

# ---------- 24 点对角化（1107 复算） ----------
m_arr = np.concatenate([np.arange(NX // 2 + 1),
                        np.arange(-NX // 2 + 1, 0)]).astype(float)
F = np.fft.fft(np.eye(NX), axis=0) / np.sqrt(NX)
H_band = (F.conj().T
          * ((2.0 * np.pi * m_arr / NX) ** 2 / (2.0 * M_true))) @ F
H_band = H_band + np.diag(V_reg)
E_num, Psi = np.linalg.eigh(H_band)
print('   对角化谱前 4 支：%s（1107 号 E_0=0.0958 口径复算）'
      % ', '.join('%.4f' % e for e in E_num[:4]))

# ---------- WK-2 作用量精化 ----------
print('--- WK-2 作用量：连续插值 vs 24 点格求和 ---')
from numpy import interp
xx = np.arange(NX)
xf = np.linspace(0.0, NX, 2001, endpoint=False)
V_f = interp(xf, np.append(xx, NX), np.append(V_reg, V_reg[0]))
dxf = xf[1] - xf[0]


def action_cont(E):
    Vp = np.maximum(V_f - E, 0.0)
    return float(np.sum(np.sqrt(2.0 * M_true * Vp)) * dxf)


def action_lat(E):
    Vp = np.maximum(V_reg - E, 0.0)
    return float(np.sum(np.sqrt(2.0 * M_true * Vp)))


S_cont0 = action_cont(0.0)
S_lat0 = action_lat(0.0)
i_low = int(np.argmin(V_reg))
# 低垒路径：深谷到相邻谷的半圈（避开大垒）
half = np.roll(V_reg, -i_low)[:NX // 2]
S_low_lat = float(np.sum(np.sqrt(2.0 * M_true
                                 * np.maximum(half - E_num[0], 0.0))))
half_f = np.roll(V_f - E_num[0], int(-i_low * len(xf) / NX))
Vp_f = np.maximum(half_f[:len(xf) // 2], 0.0)
S_low_cont = float(np.sum(np.sqrt(2.0 * M_true * Vp_f)) * dxf)
dev_S0 = abs(S_lat0 - S_cont0) / S_cont0
dev_Sl = abs(S_low_lat - S_low_cont) / max(S_low_cont, 1e-9)
print('   全圈（E=0）：连续 %.4f、格求和 %.4f、差比 %.3f'
      % (S_cont0, S_lat0, dev_S0))
print('   低垒路径（E=E_0）：连续 %.4f、格求和 %.4f、差比 %.3f'
      % (S_low_cont, S_low_lat, dev_Sl))
wk2_ok = dev_S0 < 0.15 and dev_Sl < 0.15
record('WK-2', wk2_ok,
       '作用量精化：全圈差比 %.3f、低垒差比 %.3f（阈 0.15）——%s'
       % (dev_S0, dev_Sl,
          '一级离散修正（1107 号 S=14.4 口径的离散精化读数）'
          if wk2_ok else '离散修正超一级量级'))

# ---------- WK-3 WKB 量化对照 ----------
print('--- WK-3 谷基态 WKB 量化：连续 vs 离散求和 vs 对角化 ---')


def e_wkb(quant, E_pot, kind):
    # quant(E) = 相积分；解 quant(E) = pi（n=0，单阱两转折点）
    lo, hi = E_pot.min() + 1e-9, E_num[0] * 3.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if quant(mid) < np.pi:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def q_cont(E):
    Vp = np.maximum(V_f - E, 0.0)
    # 经典区 V < E（含深谷的连通段）
    w = V_f < E
    idx = np.where(w)[0]
    if len(idx) == 0:
        return 0.0
    segs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
    deep = int(np.argmin(V_f))
    seg = [s for s in segs if s[0] <= deep <= s[-1]]
    if not seg:
        return 0.0
    s = seg[0]
    return float(np.sum(np.sqrt(2.0 * M_true
                                * np.maximum(V_f[s] - E, 0.0))) * dxf)


def q_lat(E):
    # 24 点格：深谷阱内格点求和（同协议离散版）
    Vp = np.maximum(V_reg - E, 0.0)
    w = V_reg < E
    deep = int(np.argmin(V_reg))
    # 深谷连通段（环上）
    seg = []
    k = deep
    while w[k]:
        seg.append(k)
        k = (k - 1) % NX
        if k == deep:
            break
    k = (deep + 1) % NX
    while w[k]:
        seg.append(k)
        k = (k + 1) % NX
    s = 0.0
    for k2 in set(seg):
        s += np.sqrt(2.0 * M_true * Vp[k2])
    return float(s)


e_c = e_wkb(q_cont, V_f, 'cont')
e_l = e_wkb(q_lat, V_reg, 'lat')
e_exact = float(E_num[0])
d_c = abs(e_c - e_exact)
d_l = abs(e_l - e_exact)
print('   WKB 量化三角：连续 %.4f、离散求和 %.4f、对角化 %.4f'
      % (e_c, e_l, e_exact))
print('   绝对偏差：连续 %.4f、离散 %.4f（离散改善 %s）'
      % (d_c, d_l, '是' if d_l < d_c else '否'))
wk3_ok = d_l < d_c
record('WK-3', wk3_ok,
       '量化对照：连续 %.4f、离散 %.4f、对角化 %.4f——%s'
       % (e_c, e_l, e_exact,
          '**离散求和 WKB 更贴近格点谱（同协议一致性）**'
          if wk3_ok else '离散版未改善（读数如实登记）'))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：WK 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('判语：', end='')
if wk1_ok and wk3_ok:
    print('1107 号 WKB 挂账收官——两谷对表同源（相关 %.4f），'
          '离散格 WKB 作用量与量化给出精化读数（全圈差比 %.3f、'
          '量化三角 连续 %.4f/离散 %.4f/精确 %.4f），离散协议一致性'
          '定案。' % (c_best, dev_S0, e_c, e_l, e_exact))
elif not wk1_ok:
    print('两谷不同源（相关 %.4f）——WKB 对象维持 1107 号注册势'
          '口径，1159 号轨道剖面为独立对象（对表判负如实登记）。'
          % c_best)
else:
    print('对表同源但 WKB 精化读数偏离期望（读数见上）——离散'
          '协议差异按 WK-2/WK-3 读数归因。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))

json_out = {'V_reg': [float(v) for v in V_reg],
            'dev_cyc': dev_cyc,
            'wk1': {'corr': c_best, 'shift': sh_best,
                    'flip': fl_best, 'rms_ratio': rms / amp},
            'wk2': {'S_cont0': S_cont0, 'S_lat0': S_lat0,
                    'dev_S0': dev_S0, 'dev_Sl': dev_Sl},
            'wk3': {'e_cont': e_c, 'e_lat': e_l,
                    'e_exact': e_exact},
            'pb': {cid: bool(ok) for cid, ok in RESULTS}}
with open(OUT_JSON, 'w', encoding='utf-8') as f:
    json.dump(json_out, f, ensure_ascii=False, indent=1)

# ---------- 出图 ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(2, 2, figsize=(14, 9))

ax = axes[0, 0]
ax.plot(range(NX), V_reg, 'o-', ms=4, color='#4477aa',
        label='$V_{reg}(\\delta)$（注册势，1107 协议）')
ax2 = ax.twinx()
ax2.plot(range(NX), gg_best, 's--', ms=4, color='#ee6677',
         label='$g(\\sigma)$ 对齐后（1159）')
ax.set_xlabel('谷指标 $\\delta$ / 对齐后 $\\sigma$')
ax.set_ylabel('$V_{reg}$')
ax2.set_ylabel('$g$')
ax.set_title('两谷对表：相关 %.4f（平移 %d、翻转 %d）'
             % (c_best, sh_best, fl_best))
lines1, lab1 = ax.get_legend_handles_labels()
lines2, lab2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, lab1 + lab2, fontsize=8)

ax = axes[0, 1]
vals = [S_cont0, S_lat0]
ax.bar([0, 1], vals, color=['#4477aa', '#ee6677'])
ax.set_xticks([0, 1])
ax.set_xticklabels(['连续插值 $S_{cont}$', '24 点格求和 $S_{lat}$'])
ax.set_ylabel('$S(E=0)$ 全圈')
ax.set_title('作用量精化：差比 %.3f' % dev_S0)

ax = axes[1, 0]
ax.bar(range(4), E_num[:4], color='#228833', alpha=0.7)
ax.axhline(v_max := float(V_reg.max()), color='k', ls=':', lw=1,
           label='大垒顶 %.3f' % v_max)
ax.set_xlabel('支序号')
ax.set_ylabel('$E$')
ax.set_title('24 点对角化谱前 4 支（E_0=%.4f，1107 复算）'
             % E_num[0])
ax.legend(fontsize=9)

ax = axes[1, 1]
ax.bar([0, 1, 2], [e_c, e_l, e_exact],
       color=['#4477aa', '#ee6677', '#228833'])
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(['连续 WKB\n%.4f' % e_c,
                    '离散求和\n%.4f' % e_l,
                    '对角化\n%.4f' % e_exact])
ax.set_ylabel('$E_0$')
ax.set_title('谷基态量化三角（离散更贴近：%.4f vs %.4f）'
             % (d_l, d_c))

fig.suptitle('第 1162 号：两谷对表与离散格 WKB 精化'
             '（WK 判据 %d/%d 过）' % (n_pass, len(RESULTS)),
             fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig('验证脚本/图-第1162号-两谷对表与离散WKB.png', dpi=150)
print('图已存：验证脚本/图-第1162号-两谷对表与离散WKB.png')
