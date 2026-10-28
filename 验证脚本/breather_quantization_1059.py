# -*- coding: utf-8 -*-
"""第 1059 号：呼吸子的半经典量子化（DHN 谱）与三类质量对象的分工。

对象类型前置：被测量有三，不可混称。
    m      —— 场量子（线性化能隙）质量，M_1 在首阶与之等值
    M_K    —— 拓扑孤子（kink）的静止能量，= (4 k_b/pi) m_e = 8 m_e（第 1052 号）
    M_n    —— 第 n 档呼吸子（量子化后的束缚态），n = 1..[8 pi/beta^2]
第 1055 号给的是经典连续谱 M_B(Omega)=16 sqrt(1-Omega^2)；本号量的是它的
半经典量子化结果，即 Omega 塌成离散值后每一档的静止能量。

DHN 首阶谱（Dashen-Hasslacher-Neveu）：
    M_n = (16 m / beta^2) sin( n beta^2 / 16 ),   n = 1, 2, ..., < 8 pi / beta^2
对应的经典参数：
    Omega_n = cos( n beta^2 / 16 )
端点：n -> 8 pi/beta^2 时 sin -> 1，M_n -> 16 m / beta^2 = 2 M_K（与经典端点接上）
最低档：M_1 = (16 m / beta^2) sin(beta^2/16) = m [1 - beta^4/1536 + ...]，即场量子质量。
"""
import numpy as np

L = 160.0
N = 2001
A = L / N
ME_MEV = 0.510998950
K_B = 2.0 * np.pi

M_K_OVER_ME = 4.0 * K_B / np.pi      # = 8（第 1052 号）


def V_sg(p):
    return 1.0 - np.cos(p)


def breather_sg(x, omega):
    s = np.sqrt(np.maximum(1.0 - omega * omega, 0.0))
    return 4.0 * np.arctan2(s, omega * np.cosh(s * x))


def energy(phi, a, V):
    gp = np.gradient(phi, a)
    return a * float((0.5 * gp ** 2 + V(phi)).sum())


def dhn_spectrum(beta2, m=1.0):
    """返回 (n 数组, M_n 数组, n 上限)。n 的上界为 beta2 使 n*beta2/16 < pi/2 的最大整数。"""
    n_max = int(np.floor(8.0 * np.pi / beta2 - 1e-12))
    n = np.arange(1, n_max + 1)
    M = (16.0 * m / beta2) * np.sin(n * beta2 / 16.0)
    return n, M, n_max


rows = []
x = (np.arange(N) - (N - 1) / 2.0) * A

# ---- L1 DHN 首阶表与经典能量积分逐档一致（beta=1，25 档）----
n1, M1, nmax1 = dhn_spectrum(1.0)
k1 = []
for ni, Mi in zip(n1, M1):
    om = np.cos(ni / 16.0)
    e = energy(breather_sg(x, om), A, V_sg)
    k1.append((int(ni), om, e, Mi, abs(e - Mi) / Mi))
d_k1 = max(r[4] for r in k1)
ok_L1 = d_k1 < 5e-3

# ---- L2 最低档即场量子：M_1 / m ----
M_1 = M1[0]
d_L2 = abs(M_1 - 1.0)
ok_L2 = d_L2 < 5e-3

# ---- L3 端点：n_max = 25 且 M_{n_max} -> 2 M_K ----
M_last = M1[-1]
d_L3 = abs(M_last - 16.0) / 16.0
ok_L3 = (nmax1 == 25) and (d_L3 < 5e-3)

# ---- L4 beta 稳健性：M_1(beta)/m 偏离 1 的幅度，判据限于首阶稳定域 ----
beta2_list = [0.5, 1.0, 2.0, 3.0, 5.0]
l4 = []
for b2 in beta2_list:
    n_, M_, nm_ = dhn_spectrum(b2)
    l4.append((b2, nm_, M_[0], abs(M_[0] - 1.0)))
# 首阶展开 M_1/m = 1 - beta^4/1536 + ...，稳定域取 beta^2 <= 3（偏离 <1%）
# beta^2=5 档超出首阶适用范围，只作趋势读数（须仍 <2%，即偏离缓慢而非发散）
ok_L4 = (all(d < 1e-2 for b2, _, _, d in l4 if b2 <= 3.0)
         and l4[-1][3] < 2e-2
         and all(l4[i][3] < l4[i + 1][3] for i in range(len(l4) - 1)))

# 修正阶读数：gamma = beta^2/(1-beta^2/8pi)，E_1 = (16/gamma) sin(gamma/16)
def m1_corrected(beta2):
    gam = beta2 / (1.0 - beta2 / (8.0 * np.pi))
    return (16.0 / gam) * np.sin(gam / 16.0)
l4_fix = [(b2, m1_corrected(b2)) for b2 in beta2_list]

# ---- L5 近整数性：低档 M_n/m 与整数 n 的偏差 ----
l5 = []
for ni, Mi in zip(n1[:5], M1[:5]):
    l5.append((int(ni), Mi, abs(Mi - ni) / ni))
ok_L5 = all(d < 0.02 for *_, d in l5)

# ---- L6 三类对象的分工表（读数）----
M_K_MEV = M_K_OVER_ME * ME_MEV
l6 = [
    ("场量子 m", 1.0, 1.0 * ME_MEV),
    ("最低呼吸子 M_1", M_1, M_1 * ME_MEV),
    ("拓扑孤子 M_K", M_K_OVER_ME, M_K_MEV),
    ("最高呼吸子 M_25", M_last, M_last * ME_MEV),
]

print("=" * 96)
print("第 1059 号：呼吸子半经典量子化（DHN 谱）与三类质量对象的分工")
print("=" * 96)
print(f"格点 L={L}, N={N}, dx={A:.4f}；m_e={ME_MEV} MeV；M_K=4k_b/pi·m_e={M_K_OVER_ME:.6f} m_e")
print("-" * 96)

print("[L1] DHN 首阶 25 档与经典能量积分逐档对照（beta=1）")
print("     n   Omega_n    能量积分      DHN 解析     相对差")
for ni, om, e, Mi, d in k1[:8]:
    print(f"     {ni:2d}  {om:.6f}  {e:.6f}  {Mi:.6f}  {d:.2e}")
print("     ...（共 25 档）")
for ni, om, e, Mi, d in k1[-3:]:
    print(f"     {ni:2d}  {om:.6f}  {e:.6f}  {Mi:.6f}  {d:.2e}")
print(f"     最大相对差 {d_k1:.2e}（阈 5e-3）-> {'通过' if ok_L1 else '判否'}")
rows.append(("L1", "DHN 25 档对经典能量积分", f"最大相对差 {d_k1:.2e}", ok_L1))

print("[L2] 最低档即场量子")
print(f"     M_1 = 16 sin(1/16) = {M_1:.6f} m，对 m 的相对差 {d_L2:.2e}")
print(f"     -> {'通过' if ok_L2 else '判否'}")
rows.append(("L2", "M_1 与场量子质量 m 等值（首阶）", f"{M_1:.6f} m，相对差 {d_L2:.2e}", ok_L2))

print("[L3] 端点")
print(f"     n_max = floor(8 pi) = {nmax1}，M_{nmax1} = {M_last:.6f} m（对 2M_K=16 相对差 {d_L3:.2e}）")
print(f"     -> {'通过' if ok_L3 else '判否'}")
rows.append(("L3", "端点 n_max=25 且 M_last -> 2M_K", f"n_max={nmax1}，M_last={M_last:.6f}", ok_L3))

print("[L4] beta 稳健性（M_1/m 偏离 1；判据限首阶稳定域 beta^2<=3）")
for b2, nm_, M0, d in l4:
    print(f"     beta^2={b2:.1f}  n_max={nm_:2d}  M_1={M0:.6f} m  偏离 {d:.2e}")
print("     修正阶 gamma=beta^2/(1-beta^2/8pi)：")
for b2, M0 in l4_fix:
    print(f"       beta^2={b2:.1f}  E_1={M0:.6f} m  偏离 {abs(M0-1.0):.2e}")
print(f"     -> {'通过' if ok_L4 else '判否'}")
rows.append(("L4", "M_1/m 对 beta 稳健（稳定域 beta^2<=3）", f"稳定域内最大偏离 {max(d for b2,_,_,d in l4 if b2<=3.0):.2e}，beta^2=5 档 {l4[-1][3]:.2e}", ok_L4))

print("[L5] 低档近整数性（M_n/m 对 n）")
for ni, Mi, d in l5:
    print(f"     n={ni}  M_n={Mi:.6f} m  偏离整数 {d:.2%}")
print(f"     -> {'通过' if ok_L5 else '判否'}（阈 2%）")
rows.append(("L5", "低档 M_n/m 近整数", f"n<=5 最大偏离 {max(d for *_, d in l5):.2%}", ok_L5))

print("[L6] 三类对象分工（读数）")
for name, ratio, mev in l6:
    print(f"     {name:<18} {ratio:>8.5f} m = {mev:>9.5f} MeV")
print(f"     M_K / M_1 = {M_K_OVER_ME / M_1:.5f}；M_K / m = {M_K_OVER_ME:.5f}")

print("-" * 96)
print(f"判据 {sum(1 for *_, ok in rows if ok)}/{len(rows)}")
print()
print("谱表（beta=1，前 8 档与末 3 档，单位 m_e）：")
for ni, Mi in list(zip(n1, M1))[:8]:
    print(f"     n={ni:2d}  M_n={Mi:8.5f} m_e = {Mi*ME_MEV:8.5f} MeV")
print("     ...")
for ni, Mi in list(zip(n1, M1))[-3:]:
    print(f"     n={ni:2d}  M_n={Mi:8.5f} m_e = {Mi*ME_MEV:8.5f} MeV")
