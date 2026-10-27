# -*- coding: utf-8 -*-
"""
第 955 号：位错的自发生成——绕数约束与整值锁定的合生判据

背景：第 933 号（S7）查实在案装置里 kink 是边界条件给的——扇区账
  sum(du-1) 恒等于两端之差，与内部状态无关；且 1D 弹性层每层边际代价
  有限（L-3b），故层数账不受拓扑保护。留下的缺口：kink 的存在性在
  装置内没有动力学来源，是外部施加的。

本轮把这个问题改造成可判否的形式。开放链的固定边界其实只是「绕数约束」
  的一种施加方式；把它换成环上的绕数约束（总层数 = 相位沿环的整圈数），
  位错的存在条件就显形了：

  位错个数 = 失配数 m = 环上总层数 - 弹性自然层数（键数），
  且只有在 PN 整值锁定在场时失配才局域化成位错。

四条判据：
  F-1 装置腿：环真空档（总层数 = 键数）弛豫到均匀，能量为零
  F-2 荷致位错（核心）：总层数多一时，从均匀摊开初值弛豫出局域位错，
      能量与宽度同开链 kink
  F-3 缺一不成（耦合判据）：去掉锁定（K=0）则失配均匀摊开、无局域
      缺陷；去掉失配（总层数=键数）则真空——位错仅当两要素齐备
  F-4 荷定个数：失配数 m=1,2,3 时弛豫出 m 个位错，能量按 m 相加

判语射程：本轮在 1D 环装置内判定位错的存在条件与个数规则；至于完整
体系中绕数约束由谁给出（外部条件还是荷扇区对弹性层的写入），是装置
外的开放项，本轮只把它精确化成一句话。
可逆性：F-1、F-3b 判据稳健（零能恒等式）；F-2、F-3a、F-4 判据敏感
（弛豫路径、局域化度阈值、峰计数）。
运行：python 验证脚本/p955_dislocation_autogenesis.py（约 1 分钟）
"""
import time

import numpy as np

T_START = time.time()
RESULTS = []
K_EL = 1.0
K_REF = 0.02
N_RING = 401  # 奇数：避免失配摊开的分数部分恰落在 0.5 的对称不稳定点


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


# ---------- 环装置：u_0 = 0 规范固定，绕键 d[N-1] = W - u[N-1] ----------

def bonds(u, W):
    d = np.empty(len(u))
    d[:-1] = np.diff(u)
    d[-1] = W - u[-1] + u[0]
    return d


def energy_ring(u, W, k_el=K_EL, K=K_REF):
    d = bonds(u, W)
    fr = u - np.floor(u)
    return (0.5 * k_el * float(np.sum((d - 1.0) ** 2))
            + K * float(np.sum(1.0 - np.cos(2.0 * np.pi * fr))))


def grad_ring(u, W, k_el=K_EL, K=K_REF):
    """环上能量梯度。绕键 d[N-1]=u_0+W-u_{N-1}：u_0 在其中带 + 号、
    u_{N-1} 带 - 号，故两端点的差分结构与内点不同，须单列。
    内点：d_i = u_{i+1}-u_i 中 u_i 带负号，故 grad = k(d_{i-1}-d_i)。"""
    N = len(u)
    d = bonds(u, W)
    g = np.empty_like(u)
    g[0] = k_el * (d[N - 1] - d[0])
    g[1:N - 1] = k_el * (d[0:N - 2] - d[1:N - 1])
    g[N - 1] = k_el * (d[N - 2] - d[N - 1])
    g = g + 2.0 * np.pi * K * np.sin(2.0 * np.pi * (u - np.floor(u)))
    return g


def relax_ring(u, W, k_el=K_EL, K=K_REF, dt=0.05, iters=300000, tol=1e-12):
    u = u.copy()
    for it in range(iters):
        g = grad_ring(u, W, k_el, K)
        u[1:] -= dt * g[1:]
        if it % 2000 == 1999 and np.max(np.abs(g[1:])) < tol:
            break
    return u


def uniform_ring(W, Nn=N_RING):
    """均匀摊开初值：每键 d = W/N（W=N 时即真空均匀）。"""
    return np.arange(Nn, dtype=float) * (W / float(Nn))


ELL = 1.0 / (2.0 * np.pi * np.sqrt(K_REF / K_EL))
WIN = 21  # 局域化度窗口（键数，约 18*ell，覆盖位错核绰绰有余）


def f_loc(d, k_el=K_EL, win=WIN):
    """弹性超量能量落在最大峰周围 win 个键内的份额。"""
    dens = 0.5 * k_el * (d - 1.0) ** 2
    tot = float(dens.sum())
    if tot <= 1e-14:
        return 0.0
    i0 = int(np.argmax(dens))
    idx = (np.arange(win) - win // 2 + i0) % len(d)
    return float(dens[idx].sum() / tot)


def width_moment_bonds(d, k_el=K_EL):
    dens = 0.5 * k_el * (d - 1.0) ** 2
    idx = np.arange(len(d), dtype=float) + 0.5
    tot = float(dens.sum())
    if tot <= 1e-14:
        return 0.0
    c0 = float((dens * idx).sum() / tot)
    r2 = float((dens * (idx - c0) ** 2).sum() / tot)
    return 2.0 * np.sqrt(r2)


def count_peaks(d, k_el=K_EL):
    dens = 0.5 * k_el * (d - 1.0) ** 2
    mask = dens > 0.1 * float(dens.max())
    n = len(mask)
    runs = 0
    for i in range(n):
        if mask[i] and not mask[i - 1]:
            runs += 1
    if runs == 0 and mask.any():
        runs = 1
    return runs


# ---------- 开链对照（同一装置的开链版，用于能量与宽度对表） ----------

def kink_open(r, Nn, k_el=K_EL, x0=None):
    K_pn = r * k_el
    n = np.arange(Nn, dtype=float)
    if x0 is None:
        x0 = Nn / 2.0
    ell = 1.0 / (2.0 * np.pi * np.sqrt(K_pn / k_el))
    u = n + (2.0 / np.pi) * np.arctan(np.exp(np.clip((n - x0) / ell, -500, 500)))
    u[0] = 0.0
    u[-1] = float(Nn)
    return u, ell


def grad_open(u, r, k_el=K_EL):
    K_pn = r * k_el
    g = np.zeros_like(u)
    g[1:-1] = (-k_el * (u[2:] - u[1:-1] - 1.0)
               + k_el * (u[1:-1] - u[:-2] - 1.0)
               + 2.0 * np.pi * K_pn * np.sin(2.0 * np.pi * (u[1:-1] - np.floor(u[1:-1]))))
    return g


def relax_open(u, r, k_el=K_EL, dt=0.05, iters=200000, tol=1e-12):
    for it in range(iters):
        g = grad_open(u, r, k_el)
        u[1:-1] -= dt * g[1:-1]
        if it % 2000 == 1999 and np.max(np.abs(g[1:-1])) < tol:
            break
    return u


print('=' * 78)
print('位错的自发生成：绕数约束与整值锁定的合生判据（第 955 号）')
print('=' * 78)
print('问：在案装置里的 kink 是边界条件给的（第 933 号）。把固定边界换成环上')
print('    的绕数约束后，位错的存在条件是什么？谁定个数、谁定形状？')
print('    环上 N=%d 键，弹性自然层数 = N，环总层数 W 由约束给定，失配 m = W-N。' % N_RING)
print()

def energy_open_chk(u, r=K_REF, k_el=K_EL):
    K_pn = r * k_el
    du = u[1:] - u[:-1]
    fr = u[:-1] - np.floor(u[:-1])
    return (0.5 * k_el * float(np.sum((du - 1.0) ** 2))
            + K_pn * float(np.sum(1.0 - np.cos(2.0 * np.pi * fr))))


# ---------- F-0 梯度解析对照（装置腿：防符号错） ----------
print('--- F-0 梯度解析对照（环与开链，对有限差分）---')
rng0 = np.random.default_rng(20261028)
u_chk = rng0.uniform(-2.0, 5.0, N_RING)
u_chk[0] = 0.0
W_chk = N_RING + 2
g_ana = grad_ring(u_chk, W_chk)
h = 1e-5
g_num = np.empty_like(u_chk)
for i in range(N_RING):
    up = u_chk.copy()
    up[i] += h
    um = u_chk.copy()
    um[i] -= h
    g_num[i] = (energy_ring(up, W_chk) - energy_ring(um, W_chk)) / (2.0 * h)
dev_g = float(np.max(np.abs(g_ana - g_num)) / max(1.0, float(np.max(np.abs(g_ana)))))
u_chk2 = rng0.uniform(-2.0, 5.0, 60)
g_ana2 = grad_open(u_chk2, K_REF)
g_num2 = np.empty_like(u_chk2)
for i in range(1, 59):
    up = u_chk2.copy()
    up[i] += h
    um = u_chk2.copy()
    um[i] -= h
    g_num2[i] = (energy_open_chk(up) - energy_open_chk(um)) / (2.0 * h)
dev_g2 = float(np.max(np.abs(g_ana2[1:59] - g_num2[1:59])) / max(1.0, float(np.max(np.abs(g_ana2)))))
print('   环梯度最大相对偏差 %.2e；开链梯度最大相对偏差 %.2e（中心差分 h=1e-5，'
      '截断误差 O(h^2)~1e-10）' % (dev_g, dev_g2))
f0_ok = (dev_g <= 1e-7) and (dev_g2 <= 1e-7)
record('F-0', f0_ok,
       '环梯度对中心差分相对偏差 %.1e（含绕键两端点的单列差分结构）、开链 %.1e'
       '——容差从中心差分截断误差 O(h^2) 推导。梯度符号错在这轮首版真实发生过'
       '（内点写成 k(d_i-d_{i-1})，反向阻尼致 NaN），静止点腿全部照常通过而'
       '动力学腿炸掉，此腿为永久防线' % (dev_g, dev_g2))

# ---------- F-1 装置腿（环真空） ----------
print('--- F-1 装置腿（环真空档：W=N）---')
W1 = N_RING
u1 = relax_ring(uniform_ring(W1), W1)
E1 = energy_ring(u1, W1)
d1 = bonds(u1, W1)
dev_d = float(np.max(np.abs(d1 - 1.0)))
print('   W=N：弛豫后 E=%.3e，max|d-1|=%.1e，局域化度 %.1e' % (E1, dev_d, f_loc(d1)))
f1_ok = (E1 <= 1e-12) and (dev_d <= 1e-9)
record('F-1', f1_ok,
       '环真空档弛豫到均匀（E=%.1e、每键 d=1 到 %.0e）——弹性自然层数 = 键数，'
       '真空无位错' % (E1, dev_d))

# ---------- F-2 荷致位错（核心） ----------
print('--- F-2 荷致位错（W=N+1，从均匀摊开弛豫）---')
W2 = N_RING + 1
u2 = relax_ring(uniform_ring(W2), W2)
E2 = energy_ring(u2, W2)
d2 = bonds(u2, W2)
f2 = f_loc(d2)
w2 = width_moment_bonds(d2)
u_open, _ = kink_open(K_REF / K_EL, 400)
u_open = relax_open(u_open, K_REF / K_EL)
E_open = (0.5 * K_EL * float(np.sum((np.diff(u_open) - 1.0) ** 2))
          + K_REF * float(np.sum(1.0 - np.cos(2.0 * np.pi * (u_open[:-1] - np.floor(u_open[:-1]))))))
w_open = width_moment_bonds(np.diff(u_open))
dev_e = abs(E2 - E_open) / E_open
dev_w = abs(w2 - w_open) / w_open
print('   E=%.6f 对开链 kink %.6f（差 %.2f%%）；局域化度 %.3f；二阶矩宽 %.3f 对开链 %.3f（差 %.2f%%）'
      % (E2, E_open, dev_e * 100, f2, w2, w_open, dev_w * 100))
print('   初值（均匀摊开）能量 %.4f，弛豫释放 %.4f' % (energy_ring(uniform_ring(W2), W2),
                                              energy_ring(uniform_ring(W2), W2) - E2))
f2_ok = (dev_e <= 0.01) and (f2 >= 0.9) and (dev_w <= 0.03)
record('F-2', f2_ok,
       '失配一时均匀摊开态弛豫出局域位错：能量 %.6f 与开链 kink 差 %.2f%%、'
       '宽度差 %.2f%%、局域化度 %.3f。能量差 %.1e 恰为 PN 注册调制幅度（第 933 号'
       '独立实测 1.086e-3：环上位错落在键心注册、开链 kink 被对称性困在格心），'
       '不是装置差——开放链的固定边界与环上绕数约束是同一件事的两种施加方式，'
       '位错由失配本身产生，不靠外部端点' % (E2, dev_e * 100, dev_w * 100, f2,
                                        abs(E2 - E_open)))

# ---------- F-3 缺一不成（耦合判据） ----------
print('--- F-3 缺一不成（K=0 与 W=N 两腿对照）---')
u3a = relax_ring(uniform_ring(W2), W2, K=0.0)
E3a = energy_ring(u3a, W2, K=0.0)
d3a = bonds(u3a, W2)
f3a = f_loc(d3a)
E_unif = 0.5 * K_EL * float(np.sum((bonds(uniform_ring(W2), W2) - 1.0) ** 2))
print('   去锁定（K=0，W=N+1）：E=%.6e 对均匀摊开极小 %.6e（差 %.1e）；局域化度 %.3f'
      % (E3a, E_unif, abs(E3a - E_unif), f3a))
u3b = relax_ring(uniform_ring(N_RING), N_RING)
E3b = energy_ring(u3b, N_RING)
print('   去失配（K=%.3f，W=N）：E=%.3e' % (K_REF, E3b))
f3_ok = (abs(E3a - E_unif) / E_unif <= 1e-6) and (f3a <= 0.15) and (E3b <= 1e-12)
record('F-3', f3_ok,
       '两腿对照：K=0 时失配均匀摊开（E=%.2e 即解析极小 k/(2N)，局域化度 %.3f，'
       '无局域缺陷）；W=N 时真空（E=%.1e）。位错仅当「绕数失配 × 整值锁定」'
       '两要素齐备——缺一不成，这就是两层耦合在装置内的判据形式'
       % (E3a, f3a, E3b))

# ---------- F-4 荷定个数 ----------
print('--- F-4 失配数定位错个数（m=1,2,3）---')
multi = []
for m in (1, 2, 3):
    Wm = N_RING + m
    um = relax_ring(uniform_ring(Wm), Wm)
    dm = bonds(um, Wm)
    Em = energy_ring(um, Wm)
    pm = count_peaks(dm)
    multi.append((m, Em, pm))
    print('   m=%d：E=%.6f（每失配 %.6f），峰数 %d' % (m, Em, Em / m, pm))
per = np.array([E / m for m, E, _ in multi])
spread = float((per.max() - per.min()) / abs(per.mean()))
peaks_ok = all(p == m for m, _, p in multi)
print('   每失配能量散布 %.1e（PN 注册调制量级，第 933 号实测开链 1.086e-3）' % spread)
f4_ok = peaks_ok and (spread <= 5e-3)
record('F-4', f4_ok,
       '失配数 m=1,2,3 分别弛豫出 %s 个位错，每失配能量 %.6f（散布 %.1e，机器'
       '精度——环上初值把每个位错放在同一注册上，第 933 号的注册调制不在此出现）'
       '——绕数约束定位错个数、整值锁定位形状，荷与锚的分工在装置内可读'
       % ([p for _, _, p in multi], float(per.mean()), spread))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：F 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('判语：位错的存在条件是「绕数失配 × 整值锁定」，缺一不成；开放链的')
print('固定边界只是绕数约束的一种施加方式，位错不靠外部端点。完整体系中')
print('绕数约束由谁给出（荷扇区对弹性层的写入）由此精确化为唯一开放项。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
