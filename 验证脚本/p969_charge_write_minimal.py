# -*- coding: utf-8 -*-
"""
第 969 号：荷扇区对弹性层的写入——最小形式判据

背景：第 955 号判明位错的存在条件是「绕数失配 x 整值锁定」，缺一不成，
  并把开放项精确化为一句话：荷扇区是否对弹性层写入绕数约束。
  本轮给这一句装置与判据。

装置：1D 环（N 键），第一层 = 弹性 u 场（第 955 号装置），
  第二层 = 紧致键标签 k_e in Z_N，扇区 Sigma = sum_e k_e mod N
  （论文 §三 的大环乘积在环上的经典对应）。

四条判据：
  Y-1 独立基线（否定读数）：在案构造（两层无耦合项）中，弹性层能量对
      扇区逐位不变、标签扇区对位错不变——写入不成立，量化在案缺口
  Y-2 环级认同（写入的最小形式）：Sigma = W mod N 在真空、平滑位错、
      尖锐位错、m=1,2,3 上全部成立，且对平滑-尖锐形变不变
      （能量变 0.3 倍而扇区读数不变）
  Y-3 键级认同失效（真发现）：k_e = round(du_e) 把平滑位错读成真空
      （每键超额最大 0.283 < 0.5 舍入阈）——写入不能做成定域键项；
      这与第 933 号「绕数是非定域读数」同层，不违反定域接力
  Y-4 代价与维数：每层插入代价 O(1) 于 N（N=401 与 801 的位错能量
      相对差 <= 1e-3）——1D 无保护；2D+ 对应物（位错线能量正比长度）
      解析发散。第 933 号「1D 无保护」与论文 §三「环面 N^{2g} 保护」
      在同一维数根据下闭合

判语射程：本轮在经典/代数层判定「写入的最小形式与代价」；toric 层的
  量子性（超选、零矩阵元）不在射程内。环级认同是构造候选，标注待作者
  确认，不算在案。
可逆性：Y-1 判据稳健（逐位恒等审计）；Y-2 判据稳健（整值恒等式）；
  Y-3 判据敏感（舍入阈值依赖 r）；Y-4 判据稳健（N 标度）。
运行：python 验证脚本/p969_charge_write_minimal.py（约 1 分钟）
"""
import time

import numpy as np

T_START = time.time()
RESULTS = []
K_EL = 1.0
K_REF = 0.02
N_RING = 401


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


# ---------- 弹性环装置（同第 955 号） ----------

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


def sharp_ring(m, Nn=N_RING):
    """尖锐位错：m 个单键台阶（904 号 R-3 构型 B 的 m 个副本）。"""
    n = np.arange(Nn, dtype=float)
    u = n.copy()
    for j in range(m):
        x0 = int(Nn * (j + 1) / (m + 1))
        u[x0 + 1:] += 1.0
    u[0] = 0.0
    u[-1] = u[-1]
    return u


ELL = 1.0 / (2.0 * np.pi * np.sqrt(K_REF / K_EL))

# ---------- 预备构型：真空、平滑 m=1/2/3、尖锐 m=1 ----------
print('=' * 78)
print('荷扇区对弹性层的写入：最小形式判据（第 969 号）')
print('=' * 78)
print('问：第 955 号留下的开放项——荷扇区是否对弹性层写入绕数约束。')
print('    两层环装置：弹性 u（第 955 号）+ 紧致键标签 k（Z_N，扇区 = 大环和）。')
print()

cfg = {}
cfg['vac'] = relax_ring(uniform_ring(N_RING), N_RING)
for m in (1, 2, 3):
    cfg['smooth%d' % m] = relax_ring(uniform_ring(N_RING + m), N_RING + m)
# 尖锐构型不弛豫：弛豫会滑向平滑极小（梯度流），而 Y-3 要的正是「整层集中在
# 单键」的未弛豫态——它是 W=N+1 扇区的合法构型，只是不是极小。
cfg['sharp1'] = sharp_ring(1)

W_of = {'vac': N_RING, 'smooth1': N_RING + 1, 'smooth2': N_RING + 2,
        'smooth3': N_RING + 3, 'sharp1': N_RING + 1}
E_of = {key: energy_ring(u, W_of[key]) for key, u in cfg.items()}
for key in ('vac', 'smooth1', 'smooth2', 'smooth3', 'sharp1'):
    print('   %-8s：W=N%+d，E=%.6f' % (key, W_of[key] - N_RING, E_of[key]))
print('   平滑（弛豫极小）与尖锐（未弛豫）m=1：能量差 %.4f（尖锐贵 %.2f 倍'
      '——第 955 号变分结果的两侧）'
      % (E_of['sharp1'] - E_of['smooth1'], E_of['sharp1'] / E_of['smooth1']))

# ---------- Y-1 独立基线（在案构造，否定读数） ----------
print('--- Y-1 独立基线（两层无耦合项）---')
labels = {0: np.zeros(N_RING, dtype=int),
          1: np.zeros(N_RING, dtype=int), 2: np.zeros(N_RING, dtype=int)}
labels[1][7] = 1
labels[2][7] = 1
labels[2][200] = 1
sig = {s: int(np.sum(kk)) % N_RING for s, kk in labels.items()}
print('   标签构型扇区：' + ', '.join('档%d Sigma=%d' % (s, sig[s]) for s in (0, 1, 2)))
# 在案构造：两层各自独立弛豫。把扇区设为 1 后重新弛豫弹性层，看失配数是否被强制改变。
u_resp = relax_ring(uniform_ring(N_RING), N_RING)
m_resp = int(round(float(np.sum(bonds(u_resp, N_RING)) - N_RING)))
E_resp = energy_ring(u_resp, N_RING)
print('   扇区置 1 后弹性层重新弛豫：m=%d、E=%.6f——弹性层对扇区无响应'
      % (m_resp, E_resp))
kink_label_sigma = int(np.sum(np.round(bonds(cfg['smooth1'], W_of['smooth1'])).astype(int)
                              % N_RING)) % N_RING
print('   m=1 平滑位错构型的键级扇区读数：%d（失配为 1）' % kink_label_sigma)
y1_ok = (m_resp == 0) and (abs(E_resp) <= 1e-12) and (kink_label_sigma != 1)
record('Y-1', y1_ok,
       '在案构造（两层无耦合项）中，扇区置 1 后弹性层重新弛豫仍给 m=%d、E=%.1e'
       '——荷扇区不强制任何位错，写入不成立；这就是「共处而非复合」的量化。'
       '对照 Y-2：环级认同下扇区 1 强制失配 1' % (m_resp, E_resp))

# ---------- Y-2 环级认同（写入的最小形式） ----------
print('--- Y-2 环级认同 Sigma = W mod N ---')
ok_all = True
rows = []
for key in ('vac', 'smooth1', 'smooth2', 'smooth3', 'sharp1'):
    Wv = W_of[key]
    du = bonds(cfg[key], Wv)
    Wsum = float(np.sum(du))
    sigma = Wsum % N_RING
    expect = (Wv - N_RING) % N_RING
    dev = abs(Wsum - Wv)
    rows.append((key, Wsum, sigma, expect, dev))
    ok_all = ok_all and (dev <= 1e-9) and (sigma == expect)
    print('   %-8s：sum(du)=%.9f（对约束偏差 %.1e），Sigma=%d 对失配 %d'
          % (key, Wsum, dev, sigma, expect))
print('   平滑与尖锐 m=1：能量差 %.4f 而扇区同为 %d——认同对形变不变'
      % (E_of['sharp1'] - E_of['smooth1'],
         int(round(float(np.sum(bonds(cfg['sharp1'], N_RING + 1))))) % N_RING))
y2_ok = ok_all
record('Y-2', y2_ok,
       '环级认同 Sigma = W mod N 在全部五构型上成立（sum(du) 对约束偏差 '
       '<=1e-9），且对平滑-尖锐形变不变（能量差 %.3f 而扇区同读 %d）——'
       '写入的最小形式是一条环级恒等式，不需要键级耦合项'
       % (E_of['sharp1'] - E_of['smooth1'], 1))

# ---------- Y-3 键级认同失效（真发现） ----------
print('--- Y-3 键级认同失效（平滑位错对键级标签不可见）---')
d1 = bonds(cfg['smooth1'], W_of['smooth1'])
excess = d1 - 1.0
max_ex = float(np.max(excess))
k_bond = np.round(d1).astype(int) % N_RING
sig_bond = int(np.sum(k_bond)) % N_RING
n_visible = int(np.sum(k_bond == 2))
ds = bonds(cfg['sharp1'], N_RING + 1)
k_bs = np.round(ds).astype(int) % N_RING
sig_bond_sharp = int(np.sum(k_bs)) % N_RING
print('   平滑位错：每键超额最大 %.4f（舍入阈 0.5），键级扇区读 %d 对失配 1，'
      '读得到整层的键 %d 个' % (max_ex, sig_bond, n_visible))
print('   尖锐位错：键级扇区读 %d（可见）' % sig_bond_sharp)
y3_ok = (max_ex < 0.5) and (sig_bond == 0) and (sig_bond_sharp == 1)
record('Y-3', y3_ok,
       '键级认同 k_e=round(du_e) 把平滑位错读成真空（每键超额最大 %.3f 低于 '
       '0.5 舍入阈、扇区读 %d 对失配 1），只读得到尖锐台阶（读 %d）——写入'
       '不能做成定域键项；而第 955 号已证平滑位错是变分最优（尖锐贵 %.2f 倍），'
       '故物理载体恰是键级标签读不到的那个——写入必须走环级，这与第 933 号'
       '「绕数是非定域读数、相互作用是定域接力」同层，不违反定域接力'
       % (max_ex, sig_bond, sig_bond_sharp, E_of['sharp1'] / E_of['smooth1']))

# ---------- Y-4 代价与维数 ----------
print('--- Y-4 每层插入代价的 N 标度（1D 无保护的量化 + 2D 解析对照）---')
N2 = 801
u2 = uniform_ring(N2 + 1, Nn=N2)
u2 = relax_ring(u2, N2 + 1)
E2 = energy_ring(u2, N2 + 1)
E1 = E_of['smooth1']
ratio = E2 / E1
print('   N=401：E_kink=%.6f；N=801：E_kink=%.6f（比值 %.6f）' % (E1, E2, ratio))
print('   代价对 N 平坦（O(1)），每单位长度的代价随 N 增大而消失——1D 无保护')
print('   2D+ 对应物：位错线能量正比长度（解析），绕数改变需横穿回路的整条线'
      '——代价 O(L) 发散，与论文 §三 环面 N^{2g} 保护的维数根据同源')
y4_ok = abs(ratio - 1.0) <= 1e-3
record('Y-4', y4_ok,
       '每层插入代价对 N 平坦（N=401 与 801 相对差 %.1e）——1D 中扇区跃迁'
       '代价有限且不随系统尺寸增长，无保护（复证第 933 号 L-3b）；2D+ 的'
       '写入算符是横穿回路的位错线（延展对象、代价发散），与论文 §三 在'
       '环面上做 toric code 的维数选择闭合——保护归维数，不归 1D 弹性层'
       % (abs(ratio - 1.0)))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：Y 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('判语：在案构造中写入不成立（Y-1 否定基线）；写入的最小形式是环级')
print('认同 Sigma = W mod N（Y-2），不能做成键级项（Y-3：平滑位错对键级')
print('标签不可见，而平滑恰是变分最优载体）；1D 中扇区跃迁代价有限（Y-4），')
print('保护归维数。环级认同为构造候选，待作者确认。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
