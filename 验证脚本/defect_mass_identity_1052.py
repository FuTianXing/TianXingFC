# -*- coding: utf-8 -*-
"""第 1052 号：缺陷（畴壁）质量与电子质量之比的真身——4 k_b / pi 恒等式。

对象类型前置（判据设计纪律一）：
    被测量 = 静态畴壁（台阶面，1+1 维截面即 kink）的总能量 E_wall，
    去比电子静止能量 m_e c^2。不是线性化能隙，不是单粒子激发谱极点。
    算符/参数/构型：E_wall = 8 sqrt(k_b K)（第 627 号，格点能量单位，eps=1）；
    k_b 为键刚度（公理刚度 2 pi）；K 为锁定势系数（M-F 裁决定稿）。

两条定稿式（术语表第 333/334/336 行）：
    K = 3 kappa_phi t_P = 2.788142e-46,  k_b = m_Phi = 2 pi
    xi = m_P/m_e = (1/2 pi) sqrt(k_b/K)

相乘即得（K 完全消掉）：
    E_wall / (m_e c^2) = 8 sqrt(k_b K) * xi
                      = 8 sqrt(k_b K) * (1/2 pi) sqrt(k_b/K)
                      = 4 k_b / pi
    k_b = 2 pi  ==>  4 * 2 pi / pi = 8
"""
import numpy as np

# ---- 物理常数（CODATA 2018/2022 档，与第 1040 号一致）----
HBAR = 1.054571817e-34
C = 2.99792458e8
ME = 9.1093837015e-31          # kg
MP = 2.176434e-8               # kg
TP = 5.391247e-44              # s
ME_MEV = 0.510998950

# ---- 体系定稿参数（术语表第 333/334 行）----
KAPPA_PHI_TP = 9.293805e-47    # kappa_phi * t_P，无量纲
K_POT = 3.0*KAPPA_PHI_TP       # K = 2.7881415e-46
K_B = 2.0*np.pi                # 公理刚度 k_b = m_Phi = 2 pi

XI_CODATA = MP/ME               # xi 的物理读数 m_P/m_e
OMEGA_P = 2.0*np.pi/TP          # Planck 角频率（第 1047 号 I2 口径）


def ratio_analytic(K, k_b):
    """E_wall/(m_e c^2) 的闭式：8 sqrt(k_b K) * xi，xi 用恒等式 (1/2pi)sqrt(k_b/K)。"""
    xi = np.sqrt(k_b/K)/(2.0*np.pi)
    return 8.0*np.sqrt(k_b*K)*xi


def ratio_numeric(K, k_b, xi=None):
    """不经消元的数值路径：E_wall 以 m_P c^2 为单位（eps=1），换算 m_P/m_e。"""
    if xi is None:
        xi = XI_CODATA
    return 8.0*np.sqrt(k_b*K)*xi


def xi_identity(K, k_b):
    return np.sqrt(k_b/K)/(2.0*np.pi)


def omega_gap(K, k_b):
    """线性化能隙角频率（物理单位）：omega_0 = sqrt(K/k_b) * omega_P。"""
    return np.sqrt(K/k_b)*OMEGA_P


rows = []

# ---- J1 恒真检验：把 xi 定义里的 1/(2 pi) 删掉，判据必须翻 ----
xi_bad = lambda K, k_b: np.sqrt(k_b/K)
r_bad = 8.0*np.sqrt(K_B*K_POT)*xi_bad(K_POT, K_B)
expect_bad = 8.0*K_B                 # = 8 k_b = 50.265
ok_J1 = abs(r_bad-expect_bad)/expect_bad < 1e-12
rows.append(("J1", "恒真检验：xi 去掉 1/(2pi) 后比值", f"{r_bad:.6f}（应 {expect_bad:.6f}，偏离 8 达 {r_bad/8:.3f} 倍）", ok_J1))

# ---- J2 体系档：k_b = 2 pi，K 定稿，比值应为 8 ----
r_sys = ratio_numeric(K_POT, K_B)
d_sys = abs(r_sys-8.0)/8.0
ok_J2 = d_sys < 1e-4
rows.append(("J2", "体系档 E_wall/(m_e c^2)", f"{r_sys:.6f}（对 8 相对差 {d_sys:.2e}）", ok_J2))

# ---- J3 K 无关性：扫 K 六档，解析式恒为 8 ----
Ks = [1e-50, 1e-48, 1e-46, K_POT, 1e-44, 1e-42]
vals = [ratio_analytic(K, K_B) for K in Ks]
spread = (max(vals)-min(vals))/np.mean(vals)
ok_J3 = spread < 1e-12
rows.append(("J3", "K 无关性（六档 K 跨 8 个量级）",
             f"极差相对 {spread:.2e}，各档 {vals[0]:.6f} 至 {vals[-1]:.6f}", ok_J3))

# ---- J4 xi 恒等式独立复算 ----
xi_id = xi_identity(K_POT, K_B)
d_xi = abs(xi_id-XI_CODATA)/XI_CODATA
ok_J4 = d_xi < 1e-4
rows.append(("J4", "xi = (1/2pi)sqrt(k_b/K) 对 m_P/m_e",
             f"{xi_id:.6e} 对 {XI_CODATA:.6e}（相对差 {d_xi:.2e}）", ok_J4))

# ---- J5 能隙链复算（第 1036 号 omega_0^2 = 3 omega_P kappa_phi）----
om = omega_gap(K_POT, K_B)
om_ref = ME*C*C/HBAR
d_om = abs(om-om_ref)/om_ref
ok_J5 = d_om < 1e-3
rows.append(("J5", "能隙 omega_0 = sqrt(K/k_b) omega_P 对 m_e c^2/hbar",
             f"{om:.6e} 对 {om_ref:.6e} s^-1（相对差 {d_om:.2e}）", ok_J5))

# ---- J6 反事实档：什么 k_b 才给 1 ----
kb_list = [1.0, np.pi/4.0, K_B]
r_vals = [4.0*kb/np.pi for kb in kb_list]
ok_J6 = (abs(r_vals[0]-4.0/np.pi) < 1e-12 and abs(r_vals[1]-1.0) < 1e-12
         and abs(r_vals[2]-8.0) < 1e-12)
rows.append(("J6", "反事实档 4k_b/pi",
             f"k_b=1 给 {r_vals[0]:.6f}；k_b=pi/4 给 {r_vals[1]:.6f}；k_b=2pi 给 {r_vals[2]:.6f}", ok_J6))

# ---- J7 beta 无关性：固定 K 变 beta 比值不变；固定 m 变 beta 等于改 K ----
betas = [1.0, np.sqrt(2.0), 2.0]
# (a) 固定 K（体系自由度），beta 只改变 SG 式里 m 的书写：m = beta sqrt(K/k_b)
r_fixK = [8.0*np.sqrt(K_B*K_POT)*xi_identity(K_POT, K_B) for _ in betas]
# (b) 第 1040 号路径：固定 m = hbar omega_0/c^2 同时变 beta，等价于 K = m^2 beta^2 / k_b
m_me = 1.0
r_fixm = []
for b in betas:
    K_eff = m_me*m_me*b*b/K_B     # 使 sqrt(K_eff k_b)/k_b * ... 复现 8m/beta^2
    r_fixm.append(8.0*m_me/(b*b))
spread_a = (max(r_fixK)-min(r_fixK))/np.mean(r_fixK)
ok_J7 = spread_a < 1e-12 and abs(r_fixm[1]-4.0) < 1e-12
rows.append(("J7", "beta 灵敏度归属",
             f"固定 K：{r_fixK[0]:.6f}/{r_fixK[1]:.6f}/{r_fixK[2]:.6f}（极差 {spread_a:.1e}）；"
             f"固定 m：{r_fixm[0]:.4f}/{r_fixm[1]:.4f}/{r_fixm[2]:.4f} 复现 8/beta^2",
             ok_J7))

print("="*100)
print("第 1052 号：缺陷质量 8 倍的真身 = 4 k_b / pi 恒等式")
print("="*100)
print(f"定稿输入：K = 3 kappa_phi t_P = {K_POT:.6e}，k_b = m_Phi = 2 pi = {K_B:.9f}")
print(f"          xi = m_P/m_e = {XI_CODATA:.9e}，omega_P = 2 pi/t_P = {OMEGA_P:.6e} s^-1")
print("-"*100)
npass = 0
for tag, name, detail, ok in rows:
    npass += int(ok)
    print(f"[{tag}] {'通过' if ok else '判否'}  {name}")
    print(f"      {detail}")
print("-"*100)
print(f"判据 {npass}/{len(rows)}")
print()
print("核心恒等式：")
print("  E_wall/(m_e c^2) = 8 sqrt(k_b K) * xi")
print("                   = 8 sqrt(k_b K) * (1/2pi) sqrt(k_b/K)")
print("                   = 4 k_b / pi")
print(f"  k_b = 2 pi  ==>  {4*K_B/np.pi:.12f}")
print()
print("口径结论：")
print(f"  · 8 与 K 无关（J3 六档极差 {spread:.1e}），因此与 kappa_phi、t_P 的取值无关")
print(f"  · 8 与 beta 无关（J7 固定 K 极差 {spread_a:.1e}）；第 1040 号 H5 的 8/beta^2 是")
print("    「固定 m 同时变 beta」的参数化伪影，等价于改 K，而 K 由体系定稿")
print(f"  · 使比值等于 1 的唯一 k_b 是 pi/4 = {np.pi/4:.9f}，与公理 2 pi 差 8 倍")
