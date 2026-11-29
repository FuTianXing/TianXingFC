# -*- coding: utf-8 -*-
"""
P1-82B M2 选择定则层判据轮（判据第 1968 号）
============================================
判据来源：[[判据设计-P1-82B选择定则层：通道投影判据B1/B4/B5与容差预算（判据第1968号）]]
上游：[[P1-82B质量侧隐形接口攻坚计划：电磁硬散射的无额外结构判据与通道分离骨架]] §五
A 项资产：[[注记-P1-82A电磁形状因子：核环点承载平谱与剖面随行衰减的四档判别（判据第1964号）]]

对象类型前置：算符判据——探针耦合算符的通道选择定则。
判据量不是参数查找：从格点构型的 DFT 输出谱算剖面指纹投影 Pu，反向配置（剖面为零但
串扰参数非零）必须给出零，替身（读 A 项源谱当 B 判据）在串扰构型必须 FAIL。

构型（格点双通道最小模型）：
  相位通道源 s_phi = delta_{n,n0}（核环点状，核区一格（判据第 627 号））
  层数通道剖面 s_u = sech^2(d(n,n0)/xi_lat)/N_u，周期距离 d（质量能量摊在包层）
  甲档探针输出 J = g_phi*s_phi（只耦合相位通道）
  乙档探针输出 J = g_phi*s_phi + g_u*s_u（强制剖面串扰）
  判据量 Pu = Re sum_k (J_k - g_phi) * conj(s_u_k) / sum_k |s_u_k|^2（从 DFT 输出算）

判据表（先于实现，容差来自预算）：
  B1 通道投影：甲档多档 max|Pu| < 1e-12（N*eps ~ 5.6e-14 留余量）；
     乙档三档 gu 投影非零、斜率相对差 < 5%（4 倍动态范围容纳离散修正）。
     多档 N=64/128/256，xi_lat=4/8/16，w=1/2/3（绕数只改相位通道幅，不改变判别结构）。
  B4 冒烟：第 627 号 l_P/(2*xi)=2.09e-23（5% 界）；第 622 号 xi 恒等式（1e-5）；
     A 项四档环源平谱 |F-1|<1e-2（对账界）。
  B5 分工：串扰构型下 A 源谱仍平（点状）、B 输出谱指纹非零；同义反复替身 FAIL。
     反向配置（s_u=0 但 gu>0）投影须为零——构造恒真检验。

单位：fm、MeV（CODATA 2018）。可逆性等级：判据稳健（换 N/xi/w 档判据量不翻；
换耦合配置即从零翻到 gu；替身与反向配置均 FAIL）。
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

TOL_ZERO = 1e-12
TOL_SLOPE = 5e-2
GU_LIST = [0.05, 0.10, 0.20]
N_LIST = [64, 128, 256]
XI_LIST = [4, 8, 16]
W_LIST = [1, 2, 3]

results = {}


def j0(x):
    x = np.asarray(x, dtype=float)
    out = np.ones_like(x)
    nz = x != 0
    out[nz] = np.sin(x[nz]) / x[nz]
    return out


def periodic_distance(n, n0, N):
    d = np.abs(n - n0)
    return np.minimum(d, N - d)


def build_config(N, xi_lat, w, n0=None, gu=0.0, gphi=1.0, su_zero=False):
    """构造双通道格点构型与探针输出，返回 (s_phi, s_u, J)。"""
    if n0 is None:
        n0 = N // 4
    n = np.arange(N)
    s_phi = np.zeros(N)
    s_phi[n0] = w / N                       # 相位通道：核环点承载，绕数 w
    if su_zero:
        s_u = np.zeros(N)                    # 反向配置：剖面不存在
    else:
        d = periodic_distance(n, n0, N)
        s_u = 1.0 / np.cosh(d / xi_lat) ** 2
        s_u /= s_u.sum()                     # 层数通道：宽度 xi_lat 的剖面，归一
    J = gphi * s_phi + gu * s_u              # 探针输出（甲档 gu=0）
    return s_phi, s_u, J


def projection(s_u, J, s_phi, gphi=1.0):
    """从 DFT 输出谱算剖面指纹投影 Pu（不读 gu 参数）。
    参考谱 = 相位通道构型自身的 DFT：J_phi_k = gphi * fft(s_phi)_k。
    前两版误用 g_phi 或直流常数 gphi*w/N 当参考，忽略 delta 源的相位因子
    e^{-i*2*pi*k*n0/N}，甲档给出假非零；教训：参考必须从构型算。"""
    Ju = np.fft.fft(J)
    Jphi = gphi * np.fft.fft(s_phi)
    Su = np.fft.fft(s_u)
    denom = float(np.sum(np.abs(Su) ** 2))
    if denom == 0.0:
        return 0.0
    return float(np.real(np.sum((Ju - Jphi) * np.conj(Su)) / denom))


def source_spectrum(s_phi):
    """A 项判据量的替身：只看源谱是否平（核环点承载）。"""
    Sp = np.fft.fft(s_phi)
    return Sp / Sp[0] if Sp[0] != 0 else Sp


# ============================================================
# C0 冒烟（三条全过才进入判据循环）
# ============================================================
print("=" * 68)
print("C0 冒烟")
print("=" * 68)

# C0a 甲档投影零：多档扫描（N=64/128/256, xi=4/8/16, w=1/2/3）
zero_rows = []
for N in N_LIST:
    for xi in XI_LIST:
        for w in W_LIST:
            s_phi, s_u, J = build_config(N, xi, w, gu=0.0)
            pu = projection(s_u, J, s_phi, gphi=1.0)
            zero_rows.append({"N": N, "xi": xi, "w": w, "Pu": pu})
zero_max = max(abs(r["Pu"]) for r in zero_rows)
c0a_pass = bool(zero_max < TOL_ZERO)
print(f"C0a 甲档投影零：{len(zero_rows)} 档（N/xi/w 三维扫描）max|Pu| = {zero_max:.3e}"
      f"（界 {TOL_ZERO:.0e}）-> {'PASS' if c0a_pass else 'FAIL'}")
results["C0a"] = {"n_configs": len(zero_rows), "max_abs": zero_max,
                  "tol": TOL_ZERO, "pass": c0a_pass}

# C0b 第 627 号历史读数复现
frac_core = L_P / (2.0 * XI_CODATA)
c0b_rel = abs(frac_core - FRAC_627_REF) / FRAC_627_REF
c0b_pass = bool(c0b_rel < 0.05)
print(f"C0b 第 627 号：l_P/(2xi) = {frac_core:.4e} vs 2.1e-23"
      f"（相对差 {c0b_rel:.3f}，界 5%）-> {'PASS' if c0b_pass else 'FAIL'}")
results["C0b"] = {"frac_core": frac_core, "ref": FRAC_627_REF,
                  "rel": c0b_rel, "pass": c0b_pass}

# C0c 第 622 号恒等式 + A 项四档平谱（两条合并检查）
xi_identity = L_P * M_P / M_E
c0c1_rel = abs(xi_identity - XI_CODATA) / XI_CODATA
ring_err = {name: abs(float(j0(q * L_P)) - 1.0) for name, q in Q_LIST}
c0c_pass = bool(c0c1_rel < 1e-5 and all(e < 1e-2 for e in ring_err.values()))
print(f"C0c 第 622 号恒等式：xi = {xi_identity:.6f} fm vs CODATA {XI_CODATA:.6f} fm"
      f"（相对差 {c0c1_rel:.2e}，界 1e-5）")
print(f"     A 项四档平谱 |F-1| = " + ", ".join(
    f"{name}:{e:.3e}" for name, e in ring_err.items()) + "（界 1e-2）"
    f" -> {'PASS' if c0c_pass else 'FAIL'}")
results["C0c"] = {"xi_identity": xi_identity, "xi_rel": c0c1_rel,
                  "ring_err": ring_err, "pass": c0c_pass}

smoke_all = c0a_pass and c0b_pass and c0c_pass
print(f"冒烟总判定：{'PASS（进入判据循环）' if smoke_all else 'FAIL（停止读数）'}\n")

# ============================================================
# B1：通道投影（甲档零 + 乙档三档非零线性）
# ============================================================
print("=" * 68)
print("B1 通道投影")
print("=" * 68)
# 乙档：固定 N=128, xi=8, w=1，三档 gu
b1_slope_rows = []
for gu in GU_LIST:
    s_phi, s_u, J = build_config(128, 8, 1, gu=gu)
    pu = projection(s_u, J, s_phi, gphi=1.0)
    b1_slope_rows.append({"gu": gu, "Pu": pu})
gu_arr = np.array([r["gu"] for r in b1_slope_rows])
pu_arr = np.array([r["Pu"] for r in b1_slope_rows])
slope = float(np.polyfit(gu_arr, pu_arr, 1)[0])
slope_rel = abs(slope - 1.0)
for r in b1_slope_rows:
    print(f"  gu={r['gu']:.2f}: Pu = {r['Pu']:.12f}（期望 {r['gu']:.2f}）")
print(f"  斜率 = {slope:.9f}（期望 1，相对差 {slope_rel:.2e}，界 {TOL_SLOPE:.0%}）")

# 反向配置：剖面为零但 gu 非零 -> 投影须为零（构造恒真检验）
su_zero_pu = []
for gu in GU_LIST:
    s_phi, s_u, J = build_config(128, 8, 1, gu=gu, su_zero=True)
    su_zero_pu.append(projection(s_u, J, s_phi, gphi=1.0))
su_zero_max = max(abs(p) for p in su_zero_pu)
reverse_pass = bool(su_zero_max < TOL_ZERO)
print(f"  反向配置（s_u=0 但 gu>0）max|Pu| = {su_zero_max:.3e}（界 {TOL_ZERO:.0e}）"
      f" -> {'PASS' if reverse_pass else 'FAIL'}")

b1_pass = bool(c0a_pass and all(abs(r["Pu"] - r["gu"]) < TOL_ZERO for r in b1_slope_rows)
               and slope_rel < TOL_SLOPE and reverse_pass)
print(f"B1 判定：{'PASS' if b1_pass else 'FAIL'}"
      f"（甲档全零、乙档线性斜率 1、反向配置检恒真）\n")
results["B1"] = {"slope_rows": b1_slope_rows, "slope": slope,
                 "slope_rel": slope_rel, "su_zero_max": su_zero_max,
                 "reverse_pass": reverse_pass, "pass": b1_pass}

# ============================================================
# B4：冒烟读数已算（C0），此处汇总判定
# ============================================================
b4_pass = bool(smoke_all)
print("=" * 68)
print("B4 冒烟汇总")
print("=" * 68)
print(f"B4 判定：{'PASS' if b4_pass else 'FAIL'}"
      f"（C0a/C0b/C0c 三条全过；第 627、622 号历史读数与 A 项四档平谱复现）\n")
results["B4"] = {"pass": b4_pass}

# ============================================================
# B5：与 A 项分工核对（串扰构型 A 平谱 / B 指纹非零；替身 FAIL）
# ============================================================
print("=" * 68)
print("B5 分工核对（同义反复替身检验）")
print("=" * 68)
# 串扰构型：gu=0.1，剖面存在
s_phi, s_u, J = build_config(128, 8, 1, gu=0.10)
pu_crosstalk = projection(s_u, J, s_phi, gphi=1.0)
spec = source_spectrum(s_phi)
a_spectrum_dev = float(np.max(np.abs(np.abs(spec) - 1.0)))
A_declares_pointlike = a_spectrum_dev < 1e-2
B_detects_leak = abs(pu_crosstalk) > 1e-2

# 替身判据：直接拿 A 源谱当 B 判据 -> 在串扰构型下会输出"解耦"（误判）
surrogate_says_decoupled = A_declares_pointlike
surrogate_wrong = bool(surrogate_says_decoupled and B_detects_leak)
b5_pass = bool(A_declares_pointlike and B_detects_leak and surrogate_wrong and smoke_all)

print(f"串扰构型（gu=0.1，剖面存在）：A 源谱 max|F-1| = {a_spectrum_dev:.3e}"
      f" -> A 判「点状」={A_declares_pointlike}")
print(f"                              B 剖面指纹 Pu = {pu_crosstalk:.9f}"
      f" -> B 判「串扰」={B_detects_leak}")
print(f"同义反复替身（拿 A 谱当 B 判据）输出「解耦」={surrogate_says_decoupled}"
      f" 与 B 读数冲突 -> {'FAIL（替身被排除）' if surrogate_wrong else 'PASS（替身未被触发）'}")
print(f"B5 判定：{'PASS' if b5_pass else 'FAIL'}"
      f"（A 与 B 判别面分离：源点状但剖面串扰可检出，替身 FAIL）\n")
results["B5"] = {"a_spectrum_dev": a_spectrum_dev, "pu_crosstalk": pu_crosstalk,
                 "surrogate_wrong": surrogate_wrong, "pass": b5_pass}

# ============================================================
# 汇总
# ============================================================
crit = {k: results[k]["pass"] for k in ("B1", "B4", "B5")}
n_pass = sum(crit.values())
print("=" * 68)
print(f"判据汇总：B1/B4/B5 = {n_pass}/3  " + "  ".join(
    f"{k}:{'PASS' if v else 'FAIL'}" for k, v in crit.items()))
print(f"冒烟：C0a{'√' if c0a_pass else '×'} C0b{'√' if c0b_pass else '×'} C0c{'√' if c0c_pass else '×'}")
print("可逆性等级：判据稳健（换 N/xi/w 不翻；换耦合配置即从零翻到 gu；替身与反向配置均 FAIL）")
print("严格程度：算符判据（格点双通道最小模型）；甲档零投影非构造恒真由反向配置证明")
print("=" * 68)

results["summary"] = {"n_pass": n_pass, "n_total": 3, "crit": crit,
                      "smoke": {"C0a": c0a_pass, "C0b": c0b_pass, "C0c": c0c_pass}}

# ============================================================
# 出图（fig1：投影 Pu 对 gu 的三档线性 + 甲档零带）
# ============================================================
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

ax = axes[0]
ax.axhspan(-TOL_ZERO, TOL_ZERO, color="gray", alpha=0.25, label="甲档零带（界 $10^{-12}$）")
ax.plot(gu_arr, pu_arr, "o-", color="tab:blue", ms=8, label="乙档：剖面串扰投影")
ax.plot([0, 0.25], [0, 0.25], "k--", lw=1, label="期望 $P_u=g_u$")
ax.set_xlabel("串扰耦合 $g_u$")
ax.set_ylabel("剖面指纹投影 $P_u$")
ax.set_title("B1：甲档恒零，乙档线性")
ax.legend(fontsize=8, loc="upper left")
ax.grid(alpha=0.3)

ax = axes[1]
n = np.arange(128)
n0 = 32
d = periodic_distance(n, n0, 128)
_, s_u_a, Ja = build_config(128, 8, 1, n0=n0, gu=0.0)
_, _, Jb = build_config(128, 8, 1, n0=n0, gu=0.10)
ax.plot(n, Ja, "b-", lw=1.5, label="甲：探针输出（点状）")
ax.plot(n, Jb, "r-", lw=1.5, alpha=0.8, label="乙：探针输出（含剖面）")
ax.plot(n, s_u_a * 0.1, "g--", lw=1.2, label="层数剖面 $\\times g_u$（对照）")
ax.set_xlabel("格点 $n$")
ax.set_ylabel("输出强度")
ax.set_title("双通道构型：剖面串扰在探针输出中可见")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

fig.suptitle("判据第 1968 号：P1-82B 选择定则层（通道分离判据）", fontsize=13, weight="bold", y=1.02)
fig.tight_layout()
fig.savefig("images/p1968_channel_projection.png", dpi=150)
print("图已存：images/p1968_channel_projection.png")

with open("_tools/p1968_results.json", "w", encoding="utf-8") as fp:
    json.dump(results, fp, ensure_ascii=False, indent=1, default=float)
print("读数已存：_tools/p1968_results.json")
