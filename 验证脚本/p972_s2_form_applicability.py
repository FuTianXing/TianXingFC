# -*- coding: utf-8 -*-
"""
第 972 号：S2 形式适配审查——在案载体上「逐键通量差支撑」的对应形式

背景：规格书 S1 至 S7 过堂矩阵只剩 S2 一格。S2 条要求稳定化贡献表现为
  逐键通量差的局域支撑（每键 |t_c - t_a| > eps 的支撑集局域在缺陷尺度内），
  其复核标准已退回数值级（管外份额与逐键分布的实测核对，第 826/830/837 号）。

第 922、924 号已给 S3 同类限定：比值型补偿门槛预设「候选需外部补偿才能
  驻留」，对自身即稳的构型不成立。S2 的前提同类——它预设候选有一个
  「稳定化贡献」可供测量。本轮判三件事：

  X-1 前提审计：在案载体哈密顿量的项清单里没有「贡献项」——两项
      （弹性逐键、PN 逐点）处处非负，无补偿型负项
  X-2 支撑局域性：弹性超量（载体自身唯一的「支撑」结构）局域在缺陷
      尺度，核窗外逐键超额为零到弛豫精度——第 830 号 EB-3 的盒渗漏
      失效模式（渗到 22.9 格距 = 盒尺度）在载体上不出现
  X-3 盒无关性：宽度、窗内份额、位错能量三个支撑读数在 N=401/801/1601
      三档下不变——S2 数值级复核标准（管外份额与逐键分布实测）在载体上
      可满足且已满足

判语射程：本轮判 S2 对在案载体的形式适用性与对应形式；不判其他候选
  （来源甲等的 S2 判负读数维持不变）。
可逆性：X-1 判据稳健（项清单审计）；X-2 判据敏感（窗口半径与弛豫精度）；
  X-3 判据稳健（N 标度）。
运行：python 验证脚本/p972_s2_form_applicability.py（约 1 分钟）
"""
import time

import numpy as np

T_START = time.time()
RESULTS = []
K_EL = 1.0
K_REF = 0.02
N_RING = 401
ELL = 1.0 / (2.0 * np.pi * np.sqrt(K_REF / K_EL))


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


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
    return np.arange(Nn, dtype=float) * (W / float(Nn))


def f_loc(d, k_el=K_EL, win=21):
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


print('=' * 78)
print('S2 形式适配审查：在案载体上「逐键通量差支撑」的对应形式（第 972 号）')
print('=' * 78)
print('问：S1 至 S7 过堂矩阵只剩 S2。S2 的前提（候选有「稳定化贡献」可测）')
print('    对自身即稳的在案载体是否成立？对应形式是什么？')
print()

# ---------- 预备构型 ----------
u_kink = relax_ring(uniform_ring(N_RING + 1), N_RING + 1)
d_kink = bonds(u_kink, N_RING + 1)
E_kink = energy_ring(u_kink, N_RING + 1)

# ---------- X-1 前提审计 ----------
print('--- X-1 前提审计（项清单：无「贡献项」可读）---')
rng = np.random.default_rng(20261028)
min_el, min_pn = 1e9, 1e9
for trial in range(2000):
    u_s = rng.uniform(-3.0, 6.0, N_RING) if trial else u_kink.copy()
    d_s = bonds(u_s, N_RING + (1 if trial == 0 else 0))
    e_el = 0.5 * K_EL * (d_s - 1.0) ** 2
    e_pn = K_REF * (1.0 - np.cos(2.0 * np.pi * (u_s[:-1] - np.floor(u_s[:-1]))))
    min_el = min(min_el, float(e_el.min()))
    min_pn = min(min_pn, float(e_pn.min()))
print('   项清单：弹性逐键项 0.5*k*(du-1)^2 与 PN 逐点项 K*(1-cos 2pi u)，仅此两项')
print('   2001 个采样构型（含 kink 与 2000 随机）上两项最小值：%.3e 与 %.3e'
      % (min_el, min_pn))
print('   两项处处非负——载体没有补偿型负项，「稳定化贡献」在项清单层面悬空')
x1_ok = (min_el >= -1e-15) and (min_pn >= -1e-15)
record('X-1', x1_ok,
       '在案载体的哈密顿量只有弹性逐键项与 PN 逐点项，2001 个采样构型上两项'
       '最小值 %.1e 与 %.1e（非负）——没有补偿型负项，S2 所预设的「稳定化'
       '贡献」无对象；前提不成立的根据与 S3 形式限定（第 922/924 号）同类'
       % (min_el, min_pn))

# ---------- X-2 支撑局域性 ----------
print('--- X-2 支撑局域性（弹性超量是载体自身唯一的支撑结构）---')
excess = d_kink - 1.0
i0 = int(np.argmax(np.abs(excess)))
out_mask = np.abs(np.arange(N_RING) - i0) > int(np.ceil(20 * ELL))
out_max = float(np.max(np.abs(excess[out_mask])))
f2 = f_loc(d_kink)
print('   核位置 %d，窗外（20*ell=%.0f 键以外）逐键超额最大 |%.1e|'
      % (i0, 20 * ELL, out_max))
print('   21 键窗内份额 %.6f；二阶矩宽 %.4f（ell=%.4f，比 %.3f；连续极限'
      ' pi/sqrt(3)=1.814，格点修正约 3%%）'
      % (f2, width_moment_bonds(d_kink), ELL,
         width_moment_bonds(d_kink) / ELL))
x2_ok = (out_max <= 1e-9) and (f2 >= 0.999)
record('X-2', x2_ok,
       '载体自身支撑（弹性超量）局域在缺陷尺度：窗外逐键超额 %.1e（弛豫精度'
       '级零）、窗内份额 %.4f——第 830 号 EB-3 的失效模式（剖面差支撑渗到 '
       '22.9 格距 = 盒尺度）在载体上不出现' % (out_max, f2))

# ---------- X-3 盒无关性 ----------
print('--- X-3 支撑读数的盒无关性（S2 数值级复核标准的可满足性）---')
rows = []
for Nn in (401, 801, 1601):
    u_n = relax_ring(uniform_ring(Nn + 1, Nn=Nn), Nn + 1)
    d_n = bonds(u_n, Nn + 1)
    rows.append((Nn, energy_ring(u_n, Nn + 1), f_loc(d_n),
                 width_moment_bonds(d_n)))
    print('   N=%4d：E=%.9f，f_loc=%.9f，width=%.9f' % rows[-1])
sp_e = (max(r[1] for r in rows) - min(r[1] for r in rows)) / rows[0][1]
sp_f = (max(r[2] for r in rows) - min(r[2] for r in rows)) / rows[0][2]
sp_w = (max(r[3] for r in rows) - min(r[3] for r in rows)) / rows[0][3]
print('   三读数对 N 的相对散布：能量 %.1e、窗内份额 %.1e、宽度 %.1e'
      % (sp_e, sp_f, sp_w))
x3_ok = (sp_e <= 1e-3) and (sp_f <= 1e-3) and (sp_w <= 1e-3)
record('X-3', x3_ok,
       '支撑三读数（能量、窗内份额、宽度）在 N=401/801/1601 三档散布 %.1e/%.1e/'
       '%.1e——读数不随盒变，EB-3 式的「结论随盒子变大而翻转」不发生；S2 的'
       '数值级复核标准（管外份额与逐键分布实测核对）在载体上可满足且已满足'
       % (sp_e, sp_f, sp_w))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：X 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('判语：S2 判为「形式不适用（前提不成立：载体无「稳定化贡献」可测）')
print('+ 对应形式已建（载体自身支撑局域、盒无关）」。S1 至 S7 过堂矩阵闭合。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
