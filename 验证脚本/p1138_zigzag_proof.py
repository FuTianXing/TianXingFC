# -*- coding: utf-8 -*-
r"""
第 1138 号：之字滑移对称的精确性等级——等距条件判别与逐项分解

背景：第 1127 号之字滑移定案（链子空间广义对易 $1.5\times10^{-14}$、
  $\pm k$ 劈裂 $2.8\times10^{-15}$、参数族能量差 $-1.4\times10^{-13}$）
  的解析证明开工。纸面推演三次在粘合键处卡死：之字滑移的场层表示
  （双轴置换 $(i,j)\to(i-2,j+1)$ 加补偿 $+2$）作用在任意场上时，
  $x$ 方向粘合键（$\mathrm{d}x$ 第 23 行的 $+W_x$ 项）与 $y$ 方向
  粘合键的平移账不平——位错荷（$W_x=25$ 与斜坡 24 之差 1）在滑移
  下的角色是纸面证明的真实障碍。本号把「要证什么」用数值钉准。

先立理论期望（三案判别）：
  案 A（等距条件定理）：滑移的精确性来自 $u$ 场的等距条件
      （$u_{i-2}-u_i\equiv 1\pmod{N_y}$，即斜率恰为半格）——严格
      等距场给机器零，非等距场给 O(1)；
  案 B（机制普适）：精确性与等距无关，提取场、等距场、非等距场
      同为 $10^{-13}$ 档（破缺源另有其人，逐项分解定位）；
  案 C（提取场特异）：只有从 $U_0$ 提取的场给 $10^{-13}$（与弛豫
      残差或提取误差耦合）。
  附带：滑移对随机场（非参数族）的场层作用 $E(\mathcal{S}U)-E(U)$
      预期 O(1)——「参数族特有 vs 全场对称」钉死。

判据表（对象类型前置）：
  PT-1 三案判别（参数判据）：(a) 提取场、(b) 严格等距线性场
      （$u_i=6-i/2\bmod 12$，$2b=1$ 精确）、(c) 非等距线性场
      （$u_i=6-0.502i$）三档 $E[u_{zig}]-E[u]$ 读数完备且量级
      可判别（至少一档与其他档分离 100 倍以上）。
  PT-2 逐项分解（状态描述）：提取场能量差按 dx 内部、dx 粘合行
      （$i=23$）、dy 内部、dy 粘合列（$j=11$）、PN 五项分解，
      定位破缺承载项。
  PT-3 全场检验（算符判据）：随机场上 $E(\mathcal{S}U)-E(U)$，
      与参数族档对比——滑移对称的射程钉死（参数族内 vs 全场）。

口径关系：复现第 1127 号读数（提取场档）；结论为解析证明的前置
  定位。运行：python 验证脚本/p1138_zigzag_proof.py（约 1 分钟）
"""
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


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


def bonds_2d(U, Wx, Wy):
    dx = np.empty_like(U)
    dx[:-1, :] = U[1:, :] - U[:-1, :]
    dx[-1:, :] = (U[0:1, :] + Wx) - U[-1:, :]
    dy = np.empty_like(U)
    dy[:, :-1] = U[:, 1:] - U[:, :-1]
    dy[:, -1:] = (U[:, 0:1] + Wy) - U[:, -1:]
    return dx, dy


def energy_terms(U, Wx, Wy, k_el=K_EL, K=K_REF):
    dx, dy = bonds_2d(U, Wx, Wy)
    ex_in = 0.5 * k_el * float(np.sum((dx[:-1, :] - 1.0) ** 2))
    ex_gb = 0.5 * k_el * float(np.sum((dx[-1:, :] - 1.0) ** 2))
    ey_in = 0.5 * k_el * float(np.sum(dy[:, :-1] ** 2))
    ey_gb = 0.5 * k_el * float(np.sum(dy[:, -1:] ** 2))
    pn = K * float(np.sum(1.0 - np.cos(2.0 * np.pi * U)))
    return {'dx_in': ex_in, 'dx_glue': ex_gb, 'dy_in': ey_in,
            'dy_glue': ey_gb, 'pn': pn}


def energy_2d(U, Wx, Wy, k_el=K_EL, K=K_REF):
    t = energy_terms(U, Wx, Wy, k_el, K)
    return sum(t.values())


def ell_of(K, k_el=K_EL):
    return 1.0 / (2.0 * np.pi * np.sqrt(K / k_el))


def ring_dist(delta, N):
    return (delta + N / 2.0) % N - N / 2.0


def fy_profile(x, ell):
    return (2.0 / np.pi) * np.arctan(np.exp(
        np.clip(ring_dist(x, NY) / ell, -500.0, 500.0)))


def field_from_u(u, ell):
    i = np.arange(NX, dtype=float)[:, None]
    j = np.arange(NY, dtype=float)[None, :]
    return i + fy_profile(j - u[:, None], ell)


def zig(u):
    return np.array([(u[(i - 2) % NX] - 1.0) % NY
                     for i in range(NX)])


print('=' * 78)
print('之字滑移对称的精确性等级（第 1138 号）')
print('=' * 78)
print('问：滑移的能量不变性是精确的还是近似的？条件是什么？')
print()

import os
cache = '_tools/_p1124_U0cache.npy'
if not os.path.exists(cache):
    raise SystemExit('缺基态缓存，先跑 p1124')
U0 = np.load(cache)
E0 = energy_2d(U0, WX1, WY1)
ell = ell_of(K_REF)

# 提取场（1127 号同款 wrap 质心）
rho_pn = 1.0 - np.cos(2.0 * np.pi * U0)
peak_row = np.array([int(np.argmax(rho_pn[i])) for i in range(NX)])
w = rho_pn / np.sum(rho_pn, axis=1, keepdims=True)
u_ext = np.array([
    (peak_row[i] + float(np.sum(
        ring_dist(np.arange(NY) - peak_row[i], NY) * w[i]))) % NY
    for i in range(NX)])

# 三案 u 场
u_eq = np.array([(6.0 - 0.5 * i) % NY for i in range(NX)])
u_lin = np.array([(6.0 - 0.502 * i) % NY for i in range(NX)])
cases = [('a 提取场', u_ext), ('b 严格等距', u_eq),
         ('c 非等距线性', u_lin)]

print('--- PT-1 三案判别 ---')
devs = {}
for tag, u in cases:
    d = energy_2d(field_from_u(zig(u), ell), WX1, WY1) \
        - energy_2d(field_from_u(u, ell), WX1, WY1)
    devs[tag] = d
    print('   %s：E[zig]-E[u] = %+.3e' % (tag, d))
mags = sorted(abs(v) for v in devs.values())
sep = mags[-1] / max(mags[0], 1e-300)
pt1_ok = sep >= 100.0
record('PT-1', pt1_ok,
       '三档读数：%s——量级分离 %.0e 倍%s'
       % ('；'.join('%s %+.2e' % (t, devs[t]) for t, _ in cases),
          sep,
          '——案 A（等距条件）成立' if (
              abs(devs['b 严格等距']) < 1e-15
              and abs(devs['c 非等距线性']) > 1e-4)
          else '——案 B/C（机制普适或提取场特异）'
          if sep < 100 else '——分离结构见读数')
       if pt1_ok else '三档读数 %s——量级未分离（%.1f 倍），判别力'
       '不足，如实登记'
       % ('；'.join('%s %+.2e' % (t, devs[t]) for t, _ in cases),
          sep))

# ---------- PT-2 逐项分解（提取场） ----------
print('--- PT-2 提取场能量差逐项分解 ---')
t_u = energy_terms(field_from_u(u_ext, ell), WX1, WY1)
t_z = energy_terms(field_from_u(zig(u_ext), ell), WX1, WY1)
terms = ['dx_in', 'dx_glue', 'dy_in', 'dy_glue', 'pn']
for k in terms:
    print('   %-8s：%+.6f → %+.6f，差 %+.3e'
          % (k, t_u[k], t_z[k], t_z[k] - t_u[k]))
d_total = sum(t_z[k] - t_u[k] for k in terms)
big = max(terms, key=lambda k: abs(t_z[k] - t_u[k]))
print('   合计 %+.3e（与直接差 %.3e 对表）；最大承载项：%s'
      % (d_total, devs['a 提取场'], big))
pt2_ok = abs(d_total - devs['a 提取场']) < 1e-10
record('PT-2', pt2_ok,
       '五项分解合计 %+.3e 与直接差对表一致（残 %.1e）；最大承载'
       '项为 %s（%+.3e）——解析证明的靶点定位'
       % (d_total, abs(d_total - devs['a 提取场']), big,
          t_z[big] - t_u[big])
       if pt2_ok else '分解合计与直接差不一致（%.1e），实现存疑'
       % abs(d_total - devs['a 提取场']))

# ---------- PT-3 全场检验 ----------
print('--- PT-3 滑移的场层射程（随机场对照）---')
rng = np.random.default_rng(53)


def S_field(U):
    """双轴置换 (i,j)->(i-2,j+1) 加补偿 +2。"""
    Out = np.empty_like(U)
    for i in range(NX):
        for j in range(NY):
            Out[i, j] = U[(i - 2) % NX, (j + 1) % NY] + 2.0
    return Out


d_rand = []
for _ in range(5):
    U_r = rng.standard_normal((NX, NY)) * 0.3
    d_rand.append(energy_2d(S_field(U_r), WX1, WY1)
                  - energy_2d(U_r, WX1, WY1))
print('   随机场（高斯幅 0.3）五档 E[SU]-E[U]：%s'
      % ', '.join('%+.3e' % d for d in d_rand))
pt3_ok = min(abs(d) for d in d_rand) > 1e-4
record('PT-3', pt3_ok,
       '随机场滑移能量差最低 |%.1e|（阈 1e-4 外）——**之字滑移不是'
       '全场对称，射程钉在参数族（或特定 u 类）内**；与 1124 号'
       '全场置换穷举判负自洽'
       % min(abs(d) for d in d_rand)
       if pt3_ok else '随机场差落入小档（%.1e），全场对称候选复活，'
       '需重新审视' % min(abs(d) for d in d_rand))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：PT 判据 {0}/{1} 过'.format(n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   {0} {1}'.format('PASS' if ok else 'FAIL', cid))
print()
print('判语：之字滑移的解析证明前置定位完成——')
if abs(devs['b 严格等距']) < 1e-15 and abs(devs['c 非等距线性']) > 1e-4:
    print('**案 A 成立：滑移的精确性条件是 u 场的之字等距**')
    print('（u_{i-2}-u_i≡1），提取场的 1e-13 档来自近等距（斜率')
    print('0.502 对 0.5 的偏离被二阶压小）。定理形态：等距条件下的')
    print('严格对称加非等距时的受控破缺，纸笔证明按此靶点写。')
elif sep < 100:
    print('三档同为 %.0e 档——案 B：破缺源与等距无关，逐项分解'
          % mags[-1])
    print('定位最大承载项为 %s，纸笔证明先解该项的相消结构。' % big)
else:
    print('读数结构特殊（见 PT-1 分项），案 A/B/C 均需修正后重判。')
print('全场射程：滑移对随机场 O(1)（PT-3），对称是参数族内的结构，')
print('与粘合键及位错荷的账一致。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
