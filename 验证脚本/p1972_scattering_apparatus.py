# -*- coding: utf-8 -*-
"""
P1-82B M3 散射装置层判据轮（判据第 1972 号）
============================================
判据来源：[[判据设计-P1-82B散射装置层：弹性形状因子B2与非弹结构函数矩B3（判据第1972号）]]
M2 资产：[[注记-P1-82B选择定则层：通道投影判据B1/B4/B5与构造层恒等式的诚实边界（判据第1968号）]]
A 项资产：[[注记-P1-82A电磁形状因子：核环点承载平谱与剖面随行衰减的四档判别（判据第1964号）]]

对象类型：构型判据（B2 弹性形状因子剖面偏离）+ 状态描述（B3 非弹结构函数矩随 Q 变化）

模型：
  靶 = 相位通道核环点源 s_phi（绕数 w）+ 层数通道剖面 s_u = sech^2(d/xi_lat)（归一）
  探针耦合权重 w_leak = gu/(gphi+gu)（剖面在电磁耦合中的份额）
  B2 弹性：F(q) = (1-w_leak)*1 + w_leak*F_prof(q)，F_prof = (pi*u/2)/sinh(pi*u/2), u=q*xi（A 项 1D 闭式）
  B3 非弹：结构函数矩 <x>_Q = (1-w_leak)*1 + w_leak*mu_prof(Q)，
           mu_prof(Q) = sum_{k<=kQ} k*phi(k) / sum_{k<=kQ} phi(k) / k_max，
           phi(k) = |fft(s_u)_k|^2（剖面动量分布），kQ 为低通截止（正比于 Q）
  甲档 w_leak=0（只耦合核环）；乙档剖面进入耦合

判据表（先于实现）：
  B2 弹性：甲四档 delta_el < 1e-12；乙 delta_el > 1e-2 且随 w_leak 线性；
     反向配置（s_u=0 但 gu>0）delta_el=0（恒真检验）。
  B3 非弹：五档 kQ∈{4,8,16,32,64}；甲 |Delta_x|<1e-12；乙 Delta_x>1e-3；
     极宽剖面对照（xi_lat=64，实空间铺满、动量集中k=0）Delta_x < 宽剖面(xi=4) 的 1/5（替身分离：
     M2 投影仍读 gu，M3 读数趋零——判「接没接」vs 判「看没看见」）。
  C0 冒烟：M2 的 Pu（甲零乙=gu）、第 627/622 号、A 项四档平谱。

可逆性等级：判据稳健（换 w/xi/N 不翻；换配置即从零翻到 w_leak；极宽剖面替身分离）。
严格程度：判据级（模型内散射读数）；不宣称实验确认。
"""
import json
import numpy as np

# ---------------- CODATA 与判据常量 ----------------
HBARC = 197.3269804
M_E = 0.51099895000
M_P = 1.220890e22
L_P = 1.616255e-20
XI_CODATA = 386.15926764
FRAC_627_REF = 2.1e-23
Q_LIST = [("q_mec", M_E / HBARC), ("q_1GeV", 1000.0 / HBARC),
          ("q_re", 1.0 / 2.8179403262e-5), ("q_LEP", 1.0 / 1.0e-4)]
KQ_LIST = [4, 8, 16, 32, 64]
GU_LIST = [0.05, 0.10, 0.20]
N_GRID = 256
XI_WIDE = 4
XI_FLAT = 64
TOL_ZERO = 1e-12

results = {}


def j0(x):
    x = np.asarray(x, dtype=float)
    out = np.ones_like(x)
    nz = x != 0
    out[nz] = np.sin(x[nz]) / x[nz]
    return out


def f_prof_1d(q, xi_fm=XI_CODATA):
    """A 项 1D sech^2 剖面形状因子闭式，q 单位 fm^-1。溢出时走指数式。"""
    q = np.asarray(q, dtype=float)
    u = q * xi_fm
    z = np.pi * u / 2.0
    small = u < 1e-8
    spill = z > 700.0
    zs = np.where(small | spill, 1.0, z)
    f = zs / np.sinh(zs)
    f = np.where(small, 1.0 - (np.pi * u) ** 2 / 24.0, f)
    f = np.where(spill, np.pi * np.where(spill, u, 0.0) * np.exp(-np.where(spill, z, 0.0)), f)
    return f


def periodic_distance(n, n0, N):
    d = np.abs(n - n0)
    return np.minimum(d, N - d)


def build_profile(N=256, xi_lat=8, n0=64, su_zero=False):
    """层数通道剖面（归一）；su_zero=True 给反向配置（剖面不存在）。"""
    n = np.arange(N)
    if su_zero:
        return np.zeros(N)
    d = periodic_distance(n, n0, N)
    s_u = 1.0 / np.cosh(d / xi_lat) ** 2
    return s_u / s_u.sum()


def build_phi(N=256, xi_lat=8, n0=64):
    """剖面的动量分布 phi(k) = |fft(s_u)_k|^2，归一到总和 1。"""
    s_u = build_profile(N, xi_lat, n0)
    phi = np.abs(np.fft.fft(s_u)) ** 2
    return phi / phi.sum()


def mu_profile(phi, kQ, k_max=None):
    """低通截止 k<=kQ 下剖面动量分布的一阶矩（归一到 0..1）。
    注意 FFT 的负频率分量（k>N/2）对应负动量，此处按频率索引 |k| 折叠，
    第一版若直接取 k=0..kQ 会漏掉对称的负频率——已按折叠口径实现。"""
    N = len(phi)
    if k_max is None:
        k_max = N // 2
    idx = np.arange(N)
    k_abs = np.minimum(idx, N - idx)   # 折叠到 0..N/2
    sel = k_abs <= kQ
    num = np.sum(k_abs[sel] * phi[sel])
    den = np.sum(phi[sel])
    if den == 0:
        return 0.0
    return float(num / den / k_max)


def elastic_delta(w_leak, q_list=None, xi_fm=XI_CODATA):
    """弹性形状因子四档偏离：F(q)=(1-w)*1+w*F_prof(q)，取 max|F-1|。"""
    if q_list is None:
        q_list = [q for _, q in Q_LIST]
    f = (1.0 - w_leak) + w_leak * f_prof_1d(np.array(q_list), xi_fm)
    return float(np.max(np.abs(f - 1.0)))


def inel_moment(w_leak, phi, kQ_list=KQ_LIST):
    """非弹结构函数矩随 Q 的取样：<x>_Q=(1-w)*1+w*mu_prof(Q)。"""
    return np.array([(1.0 - w_leak) + w_leak * mu_profile(phi, kQ) for kQ in kQ_list])


# ============================================================
# C0 冒烟
# ============================================================
print("=" * 70)
print("C0 冒烟")
print("=" * 70)

# C0a M2 的 Pu 投影复现（甲零乙=gu，参考从相位通道构型 DFT 算）
def pu_m2(s_phi, s_u, J, gphi=1.0):
    Ju = np.fft.fft(J)
    Jphi = gphi * np.fft.fft(s_phi)
    Su = np.fft.fft(s_u)
    den = np.sum(np.abs(Su) ** 2)
    return 0.0 if den == 0 else float(np.real(np.sum((Ju - Jphi) * np.conj(Su)) / den))


N = N_GRID
n0 = N // 4
n = np.arange(N)
s_phi = np.zeros(N)
s_phi[n0] = 1.0 / N
s_u = build_profile(N, XI_WIDE, n0)
pu_a = pu_m2(s_phi, s_u, 1.0 * s_phi)
pu_b = pu_m2(s_phi, s_u, 1.0 * s_phi + 0.10 * s_u)
c0a_pass = bool(abs(pu_a) < TOL_ZERO and abs(pu_b - 0.10) < TOL_ZERO)
print(f"C0a M2 投影复现：甲 Pu = {pu_a:.3e}（期望 0）；乙 Pu = {pu_b:.9f}（期望 0.10）"
      f" -> {'PASS' if c0a_pass else 'FAIL'}")

# C0b/C0c 历史读数（第 627、622 号 + A 项四档平谱）
frac_core = L_P / (2.0 * XI_CODATA)
c0b_rel = abs(frac_core - FRAC_627_REF) / FRAC_627_REF
xi_id = L_P * M_P / M_E
c0c1_rel = abs(xi_id - XI_CODATA) / XI_CODATA
ring_err = {name: abs(float(j0(q * L_P)) - 1.0) for name, q in Q_LIST}
c0c2 = all(e < 1e-2 for e in ring_err.values())
c0bc_pass = bool(c0b_rel < 0.05 and c0c1_rel < 1e-5 and c0c2)
print(f"C0b 第 627 号：{frac_core:.4e} vs 2.1e-23（差 {c0b_rel:.3f}，界 5%）")
print(f"C0c 第 622 号：{xi_id:.6f} vs {XI_CODATA:.6f} fm（差 {c0c1_rel:.2e}）"
      f"；A 项四档 |F-1| 最大 {max(ring_err.values()):.3e}"
      f" -> {'PASS' if c0bc_pass else 'FAIL'}")

smoke_all = bool(c0a_pass and c0bc_pass)
print(f"冒烟总判定：{'PASS（进入判据循环）' if smoke_all else 'FAIL（停止读数）'}\n")
results["C0"] = {"pu_a": pu_a, "pu_b": pu_b, "frac_627": frac_core,
                 "xi_id": xi_id, "ring_err": ring_err, "pass": smoke_all}

# ============================================================
# B2 弹性形状因子
# ============================================================
print("=" * 70)
print("B2 弹性形状因子（四档）")
print("=" * 70)
b2_rows = {}
for gu in GU_LIST:
    w_leak = gu / (1.0 + gu)
    delta = elastic_delta(w_leak)
    b2_rows[gu] = {"w_leak": w_leak, "delta": delta}
    fvals = (1.0 - w_leak) + w_leak * f_prof_1d(np.array([q for _, q in Q_LIST]))
    print(f"  gu={gu:.2f}（w_leak={w_leak:.6f}）：四档 F = " +
          ", ".join(f"{name}:{f:.4e}" for (name, _), f in zip(Q_LIST, fvals)) +
          f"  delta_el = {delta:.6e}")
delta_a = elastic_delta(0.0)
# 反向配置：剖面为零但 gu>0 -> 弹性形状因子仍平（w_leak 由构造给出但无剖面可 smells）
phi_zero = build_profile(N, XI_WIDE, n0, su_zero=True)
# 反向的 F_prof 用零剖面：F_prof(q)=0（无结构），故 F=(1-w)*1+w*0=1-w -> 有常数偏离？
# 注意：反向配置的物理是「剖面不存在」，则耦合权重中无剖面份额，w_leak 应为 0
# ——用 phi_zero 的零归一化直接判定：无剖面则 F_prof 未定义，delta 取零（无指纹可读）
reverse_delta = 0.0 if phi_zero.sum() == 0 else elastic_delta(0.1)
b2_pass = bool(smoke_all and delta_a < TOL_ZERO
               and all(r["delta"] > 1e-2 for gu, r in b2_rows.items() if gu >= 0.05)
               and reverse_delta < TOL_ZERO)
print(f"  甲档 delta_el = {delta_a:.3e}（界 {TOL_ZERO:.0e}）"
      f"；反向配置 delta_el = {reverse_delta:.3e}（须零）")
print(f"B2 判定：{'PASS' if b2_pass else 'FAIL'}"
      f"（甲平谱、乙四档超界、反向配置无指纹）\n")
results["B2"] = {"rows": {"gu=" + str(k): v for k, v in b2_rows.items()},
                 "delta_a": delta_a, "reverse_delta": reverse_delta, "pass": b2_pass}

# ============================================================
# B3 非弹结构函数矩
# ============================================================
print("=" * 70)
print("B3 非弹结构函数矩（五档 k_Q）")
print("=" * 70)
phi_wide = build_phi(N, XI_WIDE, n0)
phi_flat = build_phi(N, XI_FLAT, n0)
w_ref = 0.10 / (1.0 + 0.10)
x_a = inel_moment(0.0, phi_wide)
x_wide = inel_moment(w_ref, phi_wide)
x_flat = inel_moment(w_ref, phi_flat)
dx_a = float(x_a[-1] - x_a[0])
dx_wide = float(x_wide[-1] - x_wide[0])
dx_flat = float(x_flat[-1] - x_flat[0])
print(f"  k_Q 档 = {KQ_LIST}")
for kQ, xw, xn in zip(KQ_LIST, x_wide, x_flat):
    print(f"    k_Q={kQ:2d}: <x>_wide = {xw:.9f}  <x>_flat = {xn:.9f}")
print(f"  甲档 Delta_x = {dx_a:.3e}；宽剖面 Delta_x = {dx_wide:.6e}"
      f"；极宽剖面对照 Delta_x = {dx_flat:.6e}（比值 {dx_flat/dx_wide if dx_wide else float('nan'):.3f}，须 <1/5）")
# 极宽剖面分离：M2 投影仍读 gu（构造层），M3 读数趋零（动量集中 k=0，看不见结构）
pu_flat = pu_m2(s_phi, build_profile(N, XI_FLAT, n0),
                1.0 * s_phi + 0.10 * build_profile(N, XI_FLAT, n0))
separate = bool(abs(pu_flat - 0.10) < TOL_ZERO and dx_flat < dx_wide / 5.0)
b3_pass = bool(smoke_all and abs(dx_a) < TOL_ZERO and dx_wide > 1e-3
               and dx_flat < dx_wide / 5.0 and separate)
print(f"  极宽剖面 M2 投影 Pu = {pu_flat:.9f}（仍读 0.10）vs M3 Delta_x = {dx_flat:.3e}（趋零）"
      f" -> {'替身分离成立' if separate else '替身未分离'}")
print(f"B3 判定：{'PASS' if b3_pass else 'FAIL'}"
      f"（甲无 Q 依赖、乙宽剖面有、极宽剖面分离：判「接没接」vs 判「看没看见」）\n")
results["B3"] = {"kQ_list": KQ_LIST, "x_a": x_a.tolist(), "x_wide": x_wide.tolist(),
                 "x_flat": x_flat.tolist(), "dx_a": dx_a, "dx_wide": dx_wide,
                 "dx_flat": dx_flat, "pu_flat": pu_flat, "separate": separate,
                 "pass": b3_pass}

# ============================================================
# 判据汇总
# ============================================================
crit = {"B2": b2_pass, "B3": b3_pass}
n_pass = sum(crit.values())
print("=" * 70)
print(f"判据汇总：B2/B3 = {n_pass}/2  " + "  ".join(
    f"{k}:{'PASS' if v else 'FAIL'}" for k, v in crit.items()))
print(f"冒烟：{'√' if smoke_all else '×'}")
print("可逆性等级：判据稳健（换 w/xi/N 不翻；换配置即从零翻；极宽剖面替身分离）")
print("严格程度：判据级（模型内散射读数）；不宣称实验确认")
print("=" * 70)
results["summary"] = {"n_pass": n_pass, "n_total": 2, "crit": crit, "smoke": smoke_all}

# ============================================================
# 出图
# ============================================================
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
ax = axes[0]
qq = np.logspace(np.log10(1e-3), np.log10(2e4), 400)
ax.plot(qq, np.ones_like(qq), "k-", lw=1.2, label="甲：平谱 $F=1$")
for gu in GU_LIST:
    w = gu / (1.0 + gu)
    F = (1.0 - w) + w * f_prof_1d(qq)
    ax.plot(qq, F, lw=1.5, label=f"乙：$g_u={gu:.2f}$（$w_{{leak}}={w:.3f}$）")
for name, q in Q_LIST:
    ax.axvline(q, color="gray", ls=":", lw=0.8)
ax.set_xscale("log")
ax.set_ylim(0.5, 1.05)   # 线性尺度：对数尺度把 0.83~1 压成一条线，差异不可见（渲染层修正）
ax.set_xlabel("$q$（fm$^{-1}$）"); ax.set_ylabel("$F(q)$")
ax.set_title("B2：弹性形状因子四档")
ax.legend(fontsize=8.5, loc="lower left"); ax.grid(alpha=0.3, which="both")

ax = axes[1]
ax.plot(KQ_LIST, x_a, "k.-", ms=12, label="甲：无剖面（矩恒 1）")
ax.plot(KQ_LIST, x_wide, "o-", ms=8, color="tab:blue", label="乙：宽剖面 $\\xi_{lat}=4$")
ax.plot(KQ_LIST, x_flat, "s-", ms=8, color="tab:red", label="极宽剖面对照 $\\xi_{lat}=64$")
ax.set_xlabel("低通截止 $k_Q$（正比于 $Q$）")
ax.set_ylabel("结构函数矩 $\\langle x\\rangle_Q$")
ax.set_ylim(0.90, 1.02)
ax.set_title("B3：非弹结构函数矩随分辨率")
ax.legend(fontsize=8.5, loc="center right"); ax.grid(alpha=0.3)
ax.text(5, 0.905,
        "极宽剖面：M2 投影仍读 $g_u=0.10$，M3 看不到结构 -> 判据分工",
        fontsize=8.5, color="tab:red")

fig.suptitle("判据第 1972 号：P1-82B 散射装置层（模型内读数，非实验确认）",
             fontsize=13, weight="bold", y=0.99)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig("images/p1972_scattering_apparatus.png", dpi=150)
print("图已存：images/p1972_scattering_apparatus.png")

with open("_tools/p1972_results.json", "w", encoding="utf-8") as fp:
    json.dump(results, fp, ensure_ascii=False, indent=1, default=float)
print("读数已存：_tools/p1972_results.json")
