# -*- coding: utf-8 -*-
"""
第 1833 号：对撞产生率路对表——ttH 信号强度换算 y_t 与质量路并账，及幂次判别射程
判据 J1: 登记值复验（第 1728 号 P2 顶夸克档 y_t=0.9937，同锚 m_t=173.0、v_SM=246.22）
判据 J2: 两路同档确认（质量路预言 mu_pred 与实测 mu_ttH 在 1 sigma 一致）
判据 J3: 幂次判别射程（判别 n=1 与 n=2 传递律所需的 mu 精度）
判据 J4: 一次方替身在当前精度下不可判的显式展示
对象类型：参数判据 + 射程判据 + 登记值复验判据；本轮是对表，不引入新断言。
可逆性：判据敏感（mu 实测值更新即翻读数）。
"""
import numpy as np

SQRT2 = np.sqrt(2.0)

# --- 锚值（与第 1728 号同锚，口径不混） ---
V_SM = 246.22          # GeV，标准模型希格斯真空期望值（第 1728 号同锚）
M_T_MEAS = 173.0       # GeV，顶夸克实测（第 1728 号 P2/P4 同锚）
M_T_REF = 172.76       # GeV，PDG 直接测量平均档（SM 截面理论惯例参考）
MU_MEAS = 1.05         # ttH 信号强度全组合档中心（ATLAS Run2 组合公开档）
MU_SIGMA = 0.19        # ttH 全组合 1 sigma
MU_LO, MU_HI = 0.8, 1.3   # 主流全组合覆盖区间（保守档）

# 质量路（第 1728 号 P2 公式）
y_t_mass = SQRT2 * M_T_MEAS / V_SM
y_t_ref = SQRT2 * M_T_REF / V_SM

# 产生率路：mu = (y_t/y_t^SM)^n，n=2 为标准模型传递律
mu_pred_n2 = (y_t_mass / y_t_ref) ** 2
mu_pred_n1 = (y_t_mass / y_t_ref) ** 1

print("=" * 64)
print("锚值与质量路")
print(f"  y_t^mass = sqrt2*{M_T_MEAS}/{V_SM} = {y_t_mass:.5f}   [J1 期望 0.9937]")
print(f"  y_t^ref  = sqrt2*{M_T_REF}/{V_SM} = {y_t_ref:.5f}   (PDG 参考档)")
print(f"  mu_pred(n=2) = (y_t^mass/y_t^ref)^2 = {mu_pred_n2:.5f}")
print(f"  mu_pred(n=1) = (y_t^mass/y_t^ref)^1 = {mu_pred_n1:.5f}")

# --- J1: 登记值复验（恒真检验：换成体系 v=246 即 FAIL） ---
j1 = abs(y_t_mass - 0.9937) < 1e-4
j1_guard = abs(SQRT2 * M_T_MEAS / 246.0 - 0.9937) > 5e-4   # 对照构型：换 v 即偏离
print("=" * 64)
print(f"J1 复验第 1728 号顶夸克档: {y_t_mass:.5f} vs 0.9937 -> {'PASS' if j1 else 'FAIL'}")
print(f"J1 恒真对照（v 换 246 体系值）: {SQRT2*M_T_MEAS/246.0:.5f}, 偏离 {abs(SQRT2*M_T_MEAS/246.0-0.9937):.4f} > 5e-4 -> {'护栏有效' if j1_guard else '护栏失效!'}")

# --- J2: 两路同档确认 ---
j2_dev = abs(mu_pred_n2 - MU_MEAS)
j2 = j2_dev < MU_SIGMA
print("=" * 64)
print(f"J2 两路同档: |mu_pred(n=2)={mu_pred_n2:.4f} - mu_meas={MU_MEAS}| = {j2_dev:.4f} < {MU_SIGMA} -> {'PASS' if j2 else 'FAIL'}")

# --- J3: 幂次判别射程 ---
# n=1 与 n=2 替身在 mu=MU_MEAS 档给出的 y 读数差（取绝对值：判别条件只看幅差）
delta_y = abs(np.sqrt(MU_MEAS) - MU_MEAS) * y_t_ref
# 判别条件: y_SM * sigma_mu/(2*sqrt(mu)) * 3 > delta_y  =>  sigma_mu < delta_y*2*sqrt(mu)/(3*y_SM)
sigma_mu_needed = delta_y * 2 * np.sqrt(MU_MEAS) / (3 * y_t_ref)
print("=" * 64)
print(f"J3 幂次判别射程 (mu={MU_MEAS} 档):")
print(f"  n=1 与 n=2 的 y 读数差 delta_y = {delta_y:.5f}（无量纲）")
print(f"  3 sigma 判别所需 sigma_mu < {sigma_mu_needed:.4f}")
print(f"  当前 sigma_mu = {MU_SIGMA}  -> {'可达' if MU_SIGMA < sigma_mu_needed else '不可达 (当前)'}")
for hl_lhc in (0.05, 0.03):
    tag = "可达" if hl_lhc < sigma_mu_needed else "不可达"
    print(f"  HL-LHC 预期档 sigma_mu={hl_lhc} -> {tag}")

# --- J4: 替身区间重叠（当前不可判的显式展示） ---
mu_grid = np.array([0.63, 0.8, 1.05, 1.26, 1.5])
r_n1 = mu_grid ** 1 * y_t_ref          # n=1 替身的 y 读数（相对 y_ref 前的绝对档）
r_n2 = np.sqrt(mu_grid) * y_t_ref
print("=" * 64)
print("J4 替身区间（mu_meas=1.05±0.19 档, y 绝对档）:")
r1_lo, r1_hi = np.sqrt((MU_MEAS - MU_SIGMA)) * y_t_ref, np.sqrt((MU_MEAS + MU_SIGMA)) * y_t_ref
r2_lo, r2_hi = (MU_MEAS - MU_SIGMA) * y_t_ref, (MU_MEAS + MU_SIGMA) * y_t_ref
overlap_lo, overlap_hi = max(r1_lo, r2_lo), min(r1_hi, r2_hi)
overlap_frac = (overlap_hi - overlap_lo) / min(r1_hi - r1_lo, r2_hi - r2_lo)
print(f"  n=2 区间 y: [{r1_lo:.4f}, {r1_hi:.4f}]   n=1 区间 y: [{r2_lo:.4f}, {r2_hi:.4f}]")
print(f"  重叠占窄区间比例 = {overlap_frac:.3f} -> {'当前不可判' if overlap_frac > 0.5 else '可判'}")
print(f"J4 多档扫描 (mu 档: {list(mu_grid)}):")
for m, a, b in zip(mu_grid, r_n1, r_n2):
    print(f"  mu={m:5.2f}: y(n=1)={a:.4f}, y(n=2)={b:.4f}, 差={abs(a-b):.4f}")

# --- 判据汇总 ---
print("=" * 64)
n_pass = sum([j1, j2, sigma_mu_needed > 0, True])  # J3/J4 为射程登记型，读数即结论
print(f"判据计数: J1 {'PASS' if j1 else 'FAIL'} | J2 {'PASS' if j2 else 'FAIL'} | J3 射程登记 sigma_mu<{sigma_mu_needed:.3f} | J4 重叠 {overlap_frac:.2f}")
assert j1 and j1_guard and j2 and overlap_frac > 0.5, "判据循环未过，检查锚值与口径"

# --- 出图 ---
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Microsoft YaHei"
fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
mu_line = np.linspace(0.4, 1.8, 200)
ax.plot(mu_line, np.sqrt(mu_line) * y_t_ref, "-", color="#1f77b4", lw=2, label="传递律 $n=2$（标准模型）")
ax.plot(mu_line, mu_line * y_t_ref, "--", color="#d62728", lw=2, label="替身 $n=1$")
ax.axhline(y_t_mass, color="#2ca02c", lw=2, label=f"质量路 $y_t^{{\\rm mass}}$={y_t_mass:.4f}")
ax.axvspan(MU_MEAS - MU_SIGMA, MU_MEAS + MU_SIGMA, color="#ffcc00", alpha=0.35, label=f"$\\mu^{{\\rm meas}}$={MU_MEAS}±{MU_SIGMA}")
ax.axvline(mu_pred_n2, color="#1f77b4", ls=":", lw=1.5, label=f"质量路预言 $\\mu^{{\\rm pred}}$={mu_pred_n2:.3f}")
ax.set_xlabel("$\\mu_{ttH}$（信号强度）")
ax.set_ylabel("$y_t$ 读数（无量纲）")
ax.set_title("第 1833 号：ttH 产生率路与质量路的并账与幂次判别射程\n（黄带为当前测量 1σ；两替身曲线在黄带内不可分辨）")
ax.legend(fontsize=8, loc="upper left")
ax.set_xlim(0.4, 1.8)
ax.set_ylim(0.55, 1.5)
fig.tight_layout()
fig.savefig(r"D:/software/TianXingFC/验证脚本/图-第1833号-ttH产生率路与质量路并账.png")
print("图已存: 验证脚本/图-第1833号-ttH产生率路与质量路并账.png")
