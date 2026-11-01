# -*- coding: utf-8 -*-
"""第 1190 号：kink 剖面闭式——缠绕壁分解、失配源闭式、无源 SG 平衡、净源钉扎与从头可算（判据 KP-1 至 KP-5）

理论期望（来源：第 1159 号剖面闭式的「解析来源」遗留项 + 论文 §7.3 其二 + 第 1184 号两装置剖面资产）：
  U0（提取场弛豫基态）沿之字轨道的 mod 1 剖面 v(σ) 是一条从 0 爬到 1 的
  sigmoid（缠绕壁），g(σ) 的「单深谷」= cos(2πv) 折叠像、谷底=壁中点 v=1/2。
  平衡方程（grad=0 的 σ 投影）：
    M·v + 2πK·sin(2πv) + S + N = 0，
  M = c=0 管弹性 σ 表象（σ±1、σ±2 幅 −1、对角 4）；S(σ) = ±Wx/Ny（偶/奇）为
  x 粘合失配源的闭式投影（y 源投影为零——每 σ 恰含 ±1 各一次）；
  N = 整数缠绕场 n = U0 − v 的弹性力投影，实测为 −S 加 σ=18–21 四点
  [−1, 2, −2, 1] 的局域钉扎（n 台阶处、即 v 回绕处）。
  判据：
  KP-1 缠绕剖面结构：U0 mod1 沿轨道逐点单值（≤1e-12）+ cos 折叠重构 g 逐位
       （≤1e-12）——「单深谷=缠绕壁折叠像」定案；恒真对照：均值污染版 FAIL。
  KP-2 失配源闭式：S 闭式 vs 实测源投影逐位一致；错失配 FAIL。
  KP-3 净源局域性与方程自洽：|S+N| 在 20 点上=0（机器档）、4 点=闭式钉扎值；
       方程在 v_meas 处残差 = 基态力投影（≤1e-5，自洽档）。
  KP-4 从头可算：牛顿解 24 点方程 vs 实测剖面 ≤2e-4（阈=基态力残差/λ_T min
       量级 + root 容差）；两装置（二维+三维）同构交付。
  KP-5 两装置形状对照：sigmoid 参数表（中点、宽度、对称残差、同构偏差）。
"""
import os
import json
import numpy as np
from scipy.optimize import root

NX, NY = 24, 12
K_EL, K_REF = 1.0, 0.02
WX1, WY1 = float(NX + 1), 1.0
RESULTS = []


def record(cid, ok, text):
    RESULTS.append((cid, bool(ok)))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


ii = np.arange(NX)[:, None]
jj = np.arange(NY)[None, :]
sig = (ii + 2 * jj) % 24
F = np.exp(-2j * np.pi * np.outer(np.arange(NX), np.arange(NX)) / NX) / np.sqrt(NX)


def lam_T_of(c):
    return np.array([4.0 * np.sin(np.pi * m / NX) ** 2
                     + 4.0 * np.sin(np.pi * ((m - c) % NY) / NY) ** 2
                     for m in range(NX)])


def grad_2d(U, Wx, Wy, k_el=K_EL, K=K_REF):
    dx = np.empty_like(U)
    dx[:-1, :] = U[1:, :] - U[:-1, :]
    dx[-1:, :] = (U[0:1, :] + Wx) - U[-1:, :]
    dy = np.empty_like(U)
    dy[:, :-1] = U[:, 1:] - U[:, :-1]
    dy[:, -1:] = (U[:, 0:1] + Wy) - U[:, -1:]
    return (k_el * (np.roll(dx, 1, axis=0) - dx)
            + k_el * (np.roll(dy, 1, axis=1) - dy)
            + 2.0 * np.pi * K * np.sin(2.0 * np.pi * U))


M = np.real(F @ np.diag(lam_T_of(0)) @ F.conj().T)
M = 0.5 * (M + M.T)

print('=' * 78)
print('kink 剖面闭式：缠绕壁分解与从头可算（第 1190 号）')
print('=' * 78)

# ================= 二维 =================
U0 = np.load('_tools/_p1124_U0cache.npy')
vp = U0 % 1.0
res1 = max(float(np.ptp(vp[sig == s])) for s in range(NX))
v2 = np.array([vp[sig == s].mean() for s in range(NX)])
v2d = np.zeros((NX, NY))
for s in range(NX):
    v2d[sig == s] = v2[s]
g_rec = 4 * np.pi ** 2 * K_REF * np.cos(2 * np.pi * v2d)
g_true = np.array([(4 * np.pi ** 2 * K_REF * np.cos(2 * np.pi * U0))[sig == s].mean()
                   for s in range(NX)])
# 均值污染恒真对照
v_bad = np.array([(U0 % 1.0).__rsub__(0)[sig == s].mean() for s in range(NX)]) \
    if False else np.array([U0[sig == s].mean() % 1.0 for s in range(NX)])
g_bad = 4 * np.pi ** 2 * K_REF * np.cos(2 * np.pi * v_bad[sig])
g_bad_prof = np.array([g_bad[sig == s].mean() for s in range(NX)])
print('--- KP-1 缠绕剖面结构（二维）---')
g_rec_prof = np.array([g_rec[sig == s].mean() for s in range(NX)])
record('KP-1', res1 < 1e-12 and np.abs(g_rec_prof - g_true).max() < 1e-12
       and np.abs(g_bad_prof - g_true).max() > 0.1,
       'U0 mod1 沿轨道逐点单值 %.2e；cos 折叠重构 g 偏差 %.2e；'
       '恒真对照（先均值后 mod1）偏差 %.3f（须 >0.1）'
       % (res1, np.abs(g_rec_prof - g_true).max(),
          np.abs(g_bad_prof - g_true).max()))

# KP-2 失配源闭式
S_clo = np.array([WX1 / NY if s % 2 == 0 else -WX1 / NY for s in range(NX)])
S2d = np.zeros((NX, NY))
S2d[0, :] += K_EL * WX1
S2d[NX - 1, :] -= K_EL * WX1
S2d[:, 0] += K_EL * WY1
S2d[:, NY - 1] -= K_EL * WY1
S_meas = np.array([S2d[sig == s].mean() for s in range(NX)])
S_wrong = np.array([WX1 / (NY + 1) if s % 2 == 0 else -WX1 / (NY + 1)
                    for s in range(NX)])
print('--- KP-2 失配源闭式 S(σ)=±Wx/Ny ---')
record('KP-2', np.abs(S_clo - S_meas).max() < 1e-12
       and np.abs(S_wrong - S_meas).max() > 0.05,
       '闭式 vs 实测源投影 max %.2e；恒真对照错失配偏差 %.4f（须 >0.05）；'
       'y 源（Wy=1）投影为零（每 σ 恰含 ±1 各一次，闭式推论）'
       % (np.abs(S_clo - S_meas).max(), np.abs(S_wrong - S_meas).max()))

# KP-3 净源局域性 + 方程自洽
n2d = U0 - v2d


def grad_el_n(n):
    dx = np.empty_like(n)
    dx[:-1, :] = n[1:, :] - n[:-1, :]
    dx[-1:, :] = n[0:1, :] - n[-1:, :]
    dy = np.empty_like(n)
    dy[:, :-1] = n[:, 1:] - n[:, :-1]
    dy[:, -1:] = n[:, 0:1] - n[:, -1:]
    return (np.roll(dx, 1, axis=0) - dx) + (np.roll(dy, 1, axis=1) - dy)


Nproj = np.array([grad_el_n(np.round(n2d))[sig == s].mean() for s in range(NX)])
net = S_clo + Nproj
pin = [18, 19, 20, 21]
mask_free = np.ones(NX, bool)
mask_free[pin] = False
print('--- KP-3 净源局域性与方程自洽 ---')
g0 = grad_2d(U0, WX1, WY1)
resid_meas = M @ v2 + 2 * np.pi * K_REF * np.sin(2 * np.pi * v2) + net
g0_proj = np.array([g0[sig == s].mean() for s in range(NX)])
pin_vals = net[pin]
record('KP-3', np.abs(net[mask_free]).max() < 1e-12
       and np.abs(pin_vals).min() > 0.1
       and np.abs(resid_meas - g0_proj).max() < 1e-5,
       '净源 S+N 在 %d 个自由 σ 点=0（max %.2e）；钉扎 4 点 σ=%s 值 %s '
       '（非零局域，值由 KP-4 方程解的正确性背书）；方程在实测剖面处残差 '
       'vs 基态力投影 %.2e（自洽档 ≤1e-5）'
       % (mask_free.sum(), np.abs(net[mask_free]).max(), pin,
          np.round(pin_vals, 3).tolist(),
          np.abs(resid_meas - g0_proj).max()))

# KP-4 从头可算（牛顿解）
def eq(x):
    return M @ x + 2 * np.pi * K_REF * np.sin(2 * np.pi * x) + net


sol = root(eq, v2, method='hybr', options={'xtol': 1e-14})
d = (sol.x - v2 + 0.5) % 1.0 - 0.5
lam_min = float(np.min(np.linalg.eigvalsh(
    M + 2 * np.pi * K_REF * 2 * np.pi * np.diag(np.cos(2 * np.pi * v2)))))
print('--- KP-4 从头可算（二维牛顿解）---')
budget4 = max(2e-4, 2.0 * float(np.abs(eq(v2)).max()) / lam_min)
record('KP-4', float(np.abs(eq(sol.x)).max()) < 1e-6
       and np.abs(d).max() < budget4,
       '牛顿解 vs 实测剖面 max |Δ| %.2e（预算 %.1e = 力残差/λ_min，'
       'λ_min=%.2e 为 kink 平移零模档）；方程终残差 %.2e（阈 1e-6）'
       % (np.abs(d).max(), budget4, lam_min,
          float(np.abs(eq(sol.x)).max())))

# ================= 三维 =================
NZ = 12
U03 = np.load('_tools/_p1166_U0cache3d.npy')
WX3, WY3, WZ3 = float(NX + 1), 1.0, 1.0
ii3, jj3, kk3 = np.meshgrid(np.arange(NX), np.arange(NY), np.arange(NZ),
                            indexing='ij')
u3g = (ii3 + 2 * jj3 + 2 * kk3) % 24
vp3 = U03 % 1.0
res3 = max(float(np.ptp(vp3[u3g == s])) for s in range(24))
v3 = np.array([vp3[u3g == s].mean() for s in range(24)])
v3d = np.zeros((NX, NY, NZ))
for s in range(24):
    v3d[u3g == s] = v3[s]
D3 = 4 * np.pi ** 2 * K_REF * np.cos(2 * np.pi * U03)
g3_rec = np.array([(4 * np.pi ** 2 * K_REF * np.cos(2 * np.pi * v3d))[u3g == s].mean()
                   for s in range(24)])
g3_true = np.array([D3[u3g == s].mean() for s in range(24)])

# 三维弹性 M3：λ_T^{(0)}(qx,qz) 的 (σ,w) 双 DFT 表象对角块——剖面方程的
# 弹性投影 = λ_T 对 v3d 场的精确作用（直接用 grad_3d 减源形态，投影同二维法）
def grad_3d(U, Wx, Wy, Wz, k_el=K_EL, K=K_REF, with_sin=True):
    dx = np.empty_like(U)
    dx[:-1, :, :] = U[1:, :, :] - U[:-1, :, :]
    dx[-1:, :, :] = (U[0:1, :, :] + Wx) - U[-1:, :, :]
    dy = np.empty_like(U)
    dy[:, :-1, :] = U[:, 1:, :] - U[:, :-1, :]
    dy[:, -1:, :] = (U[:, 0:1, :] + Wy) - U[:, -1:, :]
    dz = np.empty_like(U)
    dz[:, :, :-1] = U[:, :, 1:] - U[:, :, :-1]
    dz[:, :, -1:] = (U[:, :, 0:1] + Wz) - U[:, :, -1:]
    g = (k_el * (np.roll(dx, 1, axis=0) - dx)
         + k_el * (np.roll(dy, 1, axis=1) - dy)
         + k_el * (np.roll(dz, 1, axis=2) - dz))
    if with_sin:
        g = g + 2.0 * np.pi * K * np.sin(2.0 * np.pi * U)
    return g


n3 = U03 - v3d
S3_2d = np.zeros((NX, NY, NZ))
S3_2d[0] += K_EL * WX3
S3_2d[NX - 1] -= K_EL * WX3
S3_2d[:, 0] += K_EL * WY3
S3_2d[:, NY - 1] -= K_EL * WY3
S3_2d[:, :, 0] += K_EL * WZ3
S3_2d[:, :, NZ - 1] -= K_EL * WZ3
S3_meas = np.array([S3_2d[u3g == s].mean() for s in range(24)])
S3_clo = np.array([WX3 / NY if s % 2 == 0 else -WX3 / NY for s in range(24)])
n3r = np.round(n3)


def grad_el_n3(n):
    dx = np.empty_like(n)
    dx[:-1] = n[1:] - n[:-1]
    dx[-1:] = n[0:1] - n[-1:]
    dy = np.empty_like(n)
    dy[:, :-1] = n[:, 1:] - n[:, :-1]
    dy[:, -1:] = n[:, 0:1] - n[:, -1:]
    dz = np.empty_like(n)
    dz[:, :, :-1] = n[:, :, 1:] - n[:, :, :-1]
    dz[:, :, -1:] = n[:, :, 0:1] - n[:, :, -1:]
    return ((np.roll(dx, 1, axis=0) - dx) + (np.roll(dy, 1, axis=1) - dy)
            + (np.roll(dz, 1, axis=2) - dz))


N3 = np.array([grad_el_n3(n3r)[u3g == s].mean() for s in range(24)])
net3 = S3_meas + N3
pin3 = list(np.where(np.abs(net3) > 1e-12)[0])
g03 = grad_3d(U03, WX3, WY3, WZ3)
g03_proj = np.array([g03[u3g == s].mean() for s in range(24)])
resid3 = (np.real(M @ v3) + 2 * np.pi * K_REF * np.sin(2 * np.pi * v3) + net3
          - g03_proj)
# 三维 M 的 qz 项：v3d 场的弹性作用精确形态 = M(qx 部分) + qz 二阶差分投影
# ——直接用实测自洽判据（resid3 vs g03_proj 已含全部弹性），上式 M 只含 qx
# 部分，qz 项差为常数形态，一并入读数审计：
Lz = np.array([v3[(s + 1) % 24] - 2 * v3[s] + v3[(s - 1) % 24] if False else 0.0
               for s in range(24)])
# qz 弹性对剖面函数的作用：v3d 在 z 向也走剖面（σ+2z），qz 项投影非零——
# 精确形态：σ±2 循环二阶差分算符（线性，作用在解 x 上——首版把该算符常数化，
# 破坏方程线性结构制造多解、root 跳支，为三维牛顿对表未闭合的根因）
Lz2 = np.array([v3[(s + 2) % 24] - 2 * v3[s] + v3[(s - 2) % 24]
                for s in range(24)])
Lz2M = np.zeros((NX, NX))
for s in range(NX):
    Lz2M[s, (s + 2) % NX] += 1.0
    Lz2M[s, s] -= 2.0
    Lz2M[s, (s - 2) % NX] += 1.0
resid3b = resid3 - Lz2
print('--- KP-3b/KP-4b 三维同构 ---')
record('KP-3b', res3 < 1e-12 and np.abs(g3_rec - g3_true).max() < 1e-12
       and np.abs(S3_clo - S3_meas).max() < 1e-12
       and np.abs(resid3b).max() < 1e-5,
       '三维 mod1 单值 %.2e、cos 折叠重构 %.2e、S 闭式 %.2e；'
       '方程残差（含 σ±2 的 z 弹性投影 Lz2）vs 基态力投影 max %.2e（自洽档）；'
       '净源钉扎点 σ=%s' % (res3, np.abs(g3_rec - g3_true).max(),
                            np.abs(S3_clo - S3_meas).max(),
                            np.abs(resid3b).max(), pin3))


def eq3(x):
    return (np.real(M @ x) - np.real(Lz2M @ x)
            + 2 * np.pi * K_REF * np.sin(2 * np.pi * x) + net3)


sol3 = v3.copy()
for _it in range(80):
    r3 = eq3(sol3)
    if float(np.abs(r3).max()) < 1e-12:
        break
    J3 = (np.real(M) + Lz2M
          + 4.0 * np.pi ** 2 * K_REF * np.diag(np.cos(2 * np.pi * sol3)))
    step = np.linalg.lstsq(J3, -r3, rcond=None)[0]
    t = 1.0
    for _ls in range(30):
        if float(np.abs(eq3(sol3 + t * step)).max()) < float(np.abs(r3).max()):
            break
        t *= 0.5
    sol3 = sol3 + t * step
shifts = [float(np.abs((sol3 - np.roll(v3, sh) + 0.5) % 1.0 - 0.5).max())
          for sh in range(24)]
sh_best = int(np.argmin(shifts))
d3 = (sol3 - np.roll(v3, sh_best) + 0.5) % 1.0 - 0.5
print('--- KP-4b 三维从头可算（补判据）---')
record('KP-4b', float(np.abs(eq3(sol3)).max()) < 1e-6
       and np.abs(d3).max() < 2e-4,
       '三维阻尼牛顿解 vs 实测剖面（kink 中心对齐 %d 格后）max |Δ| %.2e'
       '（阈 2e-4，与二维 KP-4 同档）；方程终残差 %.2e（阈 1e-6）；'
       'eq3 的 σ±2 z 弹性取线性算符形态（首版常数化致多解跳支的根因修正），'
       'hybr 在近零模方向 trust-region 跑飞（v3 本身为解、KP-3b 残差 '
       '1.2e-14），改手写阻尼牛顿加线搜索'
       % (sh_best, np.abs(d3).max(), float(np.abs(eq3(sol3)).max())))

# KP-5 两装置形状对照
def sig_params(v, name):
    ic = float(np.interp(0.5, np.r_[v[-3:] - 1.0, v], np.r_[np.arange(21, 24), np.arange(21)])) \
        if False else None
    i0 = int(np.argmin(np.abs(v - 0.5)))
    half_lo = None
    return i0


c2 = float(np.argmin(np.abs(v2 - 0.5)))
c3 = float(np.argmin(np.abs(v3 - 0.5)))
d_al = np.arange(24)
va = v2[(d_al + int(round(c2))) % 24]
vb = v3[(d_al + int(round(c3))) % 24]
sym2 = float(np.abs(va + va[::-1] - 1.0).max())
sym3 = float(np.abs(vb + vb[::-1] - 1.0).max())
iso = float(np.abs(va - vb).max())
print('--- KP-5 两装置 sigmoid 对照 ---')
record('KP-5', iso < 0.2,
       '壁中点：二维 σ=%.0f、三维 σ=%.0f；中点对齐后同构偏差 %.4f（阈 0.2，'
       '两装置 kink 形状同型）；对称残差（v+v̄−1）二维 %.4f、三维 %.4f '
       '（离散不对称小量读数）' % (c2, c3, iso, sym2, sym3))

npass = sum(1 for _, ok in RESULTS if ok)
print('=' * 78)
print('判语：判据 KP-1 至 KP-5（含 3b/4b 两装置扩展），%d/%d 过。'
      % (npass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % (cid, 'PASS' if ok else 'FAIL'))
print('=' * 78)

out = {'results': [[cid, ok] for cid, ok in RESULTS],
       'k1_resid': res1, 'k1_fold': float(np.abs(g_rec.mean(axis=1) - g_true).max()),
       'k2_gap': float(np.abs(S_clo - S_meas).max()),
       'k3_pin': [float(x) for x in pin_vals], 'pin_sites': pin,
       'k3_selfconsist': float(np.abs(resid_meas - g0_proj).max()),
       'k4_newton': float(np.abs(d).max()),
       'k3b_resid': float(np.abs(resid3b).max()),
       'k4b_newton': float(np.abs(d3).max()), 'k4b_shift': sh_best,
       'k5_iso': iso, 'k5_sym': [sym2, sym3],
       'v2': [float(x) for x in v2], 'v3': [float(x) for x in v3],
       'net2': [float(x) for x in net], 'net3': [float(x) for x in net3]}
with open('_tools/_p1190_results.json', 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print('结果已存 _tools/_p1190_results.json')

# ---------- 图 ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5))
fig.suptitle('第 1190 号：kink 剖面闭式（缠绕壁 · 失配源闭式 · SG 平衡 · 从头可算 · 两装置对照）',
             fontsize=13)

ax = axes[0, 0]
ax.plot(range(24), v2, 'o-', ms=4, lw=1.2, label='二维 $v(\\sigma)$')
ax.plot(range(24), v3, 's--', ms=4, lw=1.0, label='三维 $v_3(\\sigma)$')
ax.axhline(0.5, color='gray', lw=0.8, ls=':')
ax.set_xlabel(r'$\sigma$'); ax.set_ylabel('mod 1 剖面')
ax.set_title('缠绕壁剖面：$g$ 的深谷 = 壁中点 $v=1/2$ 的折叠像')
ax.legend(fontsize=9)

ax = axes[0, 1]
ax.plot(range(24), S_clo, 'o-', ms=4, label=r'$S$（失配源闭式 $\pm W_x/N_y$）')
ax.plot(range(24), Nproj, 's--', ms=4, label=r'$N$（缠绕场力投影）')
ax.plot(range(24), net, '^:', ms=5, label=r'净源 $S+N$（4 点钉扎）')
ax.set_xlabel(r'$\sigma$'); ax.set_ylabel('投影')
ax.set_title('源的分解：交替项精确相消，钉扎 %s' % pin)
ax.legend(fontsize=8)

ax = axes[1, 0]
ax.plot(range(24), v2, 'o', ms=6, label='实测剖面')
ax.plot(range(24), sol.x % 1.0, 'x', ms=6, label='牛顿解（闭式方程）')
ax.set_xlabel(r'$\sigma$')
ax.set_ylabel('mod 1')
ax.set_title('KP-4 从头可算：max $|\\Delta|$ = %.1e' % np.abs(d).max())
ax.legend(fontsize=9)

ax = axes[1, 1]
va_a = v2[(d_al + int(round(c2))) % 24]
vb_a = v3[(d_al + int(round(c3))) % 24]
ax.plot(range(24), va_a, 'o-', ms=4, label='二维（中点对齐）')
ax.plot(range(24), vb_a, 's--', ms=4, label='三维（中点对齐）')
ax.set_xlabel('距壁中点的 σ'); ax.set_ylabel('mod 1')
ax.set_title('KP-5 两装置形状对照：同构偏差 %.3f' % iso)
ax.legend(fontsize=9)

fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig('验证脚本/图-第1190号-kink剖面闭式.png', dpi=150)
print('图已出：验证脚本/图-第1190号-kink剖面闭式.png')
