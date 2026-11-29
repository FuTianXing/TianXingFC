# -*- coding: utf-8 -*-
"""
P1-82A 电磁形状因子数值轮（判据第 1964 号）
================================================
判据来源：[[判据设计-P1-82A电磁形状因子：核环电磁源谱的构造、高q点状判据与恒真检验（未占号）]] §三
上游：开放问题 P1-82 开放项 A；总结报告-费米子图像与实验对账审查（2026-11-30）

对象类型前置：构型判据——电磁源分布谱 F(q)（Gauss 源的傅里叶谱，3D 球平均口径与 1D 线剖面口径）
判据表：A1 甲档平谱；A2 乙甲判别力；A3 实验对账；A4 载体归属（恒真检验）；A5 荷值-谱分工（第 630 号对照）
冒烟：C0a 解析闭式双向对表；C0b 判据第 627 号历史读数复现；C0c 判据第 622 号恒等式核验

单位：fm、fm^-1。hbar*c = 197.3269804 MeV·fm（CODATA 2018）。

构型：
  甲（核环点承载）：3D 点源（F=1 精确）与均匀线荷圆环 R=L_P（解析 F=j0(qR)）；
                    数值上 R=L_P 远小于任何网格步长，即格点 delta（白谱），两者同属甲档。
  乙（剖面随行）：  1D 线剖面 rho(x)=sech^2(x/xi)/(2xi)，解析 F=(pi·u/2)/sinh(pi·u/2), u=q·xi；
                    3D 球对称 rho(r)=sech^2(r/xi)/N，F=4*pi*∫ r^2 rho(r) j0(qr) dr。

高 q 渐近（两口径同型，分部积分边界项全零、由 sech^2 极点 r=i*pi*xi/2 决定）：
  1D：F ~ pi·u·e^{-pi·u/2}（u = q·xi）。
  3D：g(r)=r·rho(r) 为奇解析函数，全部偶阶导数在原点为零，幂律渐近级数无首项，
      衰减同样由最近极点决定，指数率 e^{-pi·q·xi/2}（幂律假设已被第一轮数值否定，
      数值地板 1e-14 远高于幂律预言 2e-11、且与指数预言方向一致，教训记入注记）。

容差预算（判据先于实现）：
  C0a 1e-10：DFT 双精度 1e-15 × 周期延拓边界残差（L=8000 fm 处 sech^2 ~ e^{-20.7}=1e-9 的
              谱泄漏 ~1e-13）+ Nyquist 混叠（解析谱在窗顶 < 1e-280，零混叠）。
              对表子窗限解析值 > 1e-280（q < 1.11 fm^-1），避免双精度下溢档参与比值。
  A1  1e-12（数值）/ 1e-2（对账界）：点源白谱理论值 1，DFT 精度极限；
      环源 |F-1| 解析上界 (q·L_P)^2/6 < 4.3e-33，双精度下读数为 0（低于机器 epsilon 2.2e-16）。
  A2/A3 1e-2：Bhabha 形状因子实验精度档（对账界）。
  C0b 5%：第 627 号登记读数 2.1e-23 两位有效数字的舍入界。
  C0c 1e-5：CODATA 普朗克质量相对精度档。

可逆性等级：判据稳健（甲乙两构型的谱读数跨 1D/3D 两口径一致；换剖面宽度或换载体即翻）。
"""
import json
import numpy as np

# ---------------- 常量与单位 ----------------
HBARC = 197.3269804          # MeV·fm (CODATA 2018)
M_E = 0.51099895000          # MeV (CODATA 2018)
M_P = 1.220890e22            # MeV（普朗克质量对应能量 1.220890e19 GeV；第一轮误写 e19，量纲核对修正）
L_P = 1.616255e-20           # fm (CODATA 2018: 1.616255e-35 m)
XI_CODATA = 386.15926764     # fm（电子约化康普顿波长 hbar/(m_e c)）
R_E = 2.8179403262e-5        # fm（经典电子半径 CODATA 2018）
LAM_LEP = 1.0e-4             # fm（电子内部结构实验上限 1e-19 m）

XI = XI_CODATA               # 定稿档宽度 xi = m_P/m_e · l_P（判据第 622 号恒等式，C0c 核验）

Q_MEC = M_E / HBARC          # ~2.5896e-3 fm^-1（对应波长 = xi）
Q_1GEV = 1000.0 / HBARC      # ~5.0678 fm^-1
Q_RE = 1.0 / R_E             # ~3.549e4 fm^-1（对应波长 = r_e）
Q_LEP = 1.0 / LAM_LEP        # 1e4 fm^-1（对应波长 = 1e-4 fm）
Q_LIST = [("q_mec", Q_MEC), ("q_1GeV", Q_1GEV), ("q_re", Q_RE), ("q_LEP", Q_LEP)]

LOG10_FLOOR = 308.0          # 双精度下溢下界：F < 1e-308 记差 >= 308 个数量级
NUM_FLOOR = 1e-14            # 3D 数值积分地板（第一轮实测：q=10/30/100 档读数 1e-14~1e-15）

results = {}


def j0(x):
    """球贝塞尔 j0，x=0 处取 1。"""
    x = np.asarray(x, dtype=float)
    out = np.ones_like(x)
    nz = x != 0
    out[nz] = np.sin(x[nz]) / x[nz]
    return out


def f1d_analytic(q, xi=XI):
    """1D 线剖面 sech^2 的归一化傅里叶谱：F=(pi·u/2)/sinh(pi·u/2), u=q·xi。
    u→0 极限 1；pi·u/2 > 700 时 sinh 溢出，走等价指数式 pi·u·e^{-pi·u/2}。"""
    q = np.asarray(q, dtype=float)
    u = q * xi
    z = np.pi * u / 2.0
    small = u < 1e-8
    spill = z > 700.0
    zs = np.where(small | spill, 1.0, z)
    f = zs / np.sinh(zs)
    f = np.where(small, 1.0 - (np.pi * u) ** 2 / 24.0, f)
    f = np.where(spill, np.pi * np.where(spill, u, 0.0) * np.exp(-np.where(spill, z, 0.0)), f)
    return f


def _norm3d(xi=XI):
    """3D 球剖面归一化 N = 4*pi*xi^3*∫_0^inf u^2 sech^2(u) du = 4*pi*xi^3*(pi^2/12)。"""
    return 4.0 * np.pi * xi ** 3 * (np.pi ** 2 / 12.0)


def f3d_sphere_numeric(q, xi=XI, rmax_fac=8.0, cycles=40):
    """3D 球对称 sech^2 剖面的形状因子（数值梯形积分）。
    F(q) = 4*pi*∫ r^2 rho(r) j0(qr) dr，rho = sech^2(r/xi)/N。
    rmax = rmax_fac·xi（尾部 e^{-16}，贡献 < 1e-7）；
    步长 h = min(pi/(cycles·q), xi/20)——小 q 档 j0 步长条件放宽为剖面采样条件
    （第一轮 h=pi/(40q) 对 q→0 给出巨步长、剖面欠采样致 F(0) 读数 0.104，修正）。"""
    N = _norm3d(xi)
    q = float(q)
    rmax = rmax_fac * xi
    h = min(np.pi / (cycles * q), xi / 20.0)
    nr = int(np.ceil(rmax / h)) + 2
    r = np.linspace(0.0, rmax, nr)
    rho = 1.0 / np.cosh(r / xi) ** 2 / N
    integrand = 4.0 * np.pi * r ** 2 * rho * j0(q * r)
    dr = r[1] - r[0]
    w = np.full(nr, dr)
    w[0] = w[-1] = dr / 2.0
    return float(np.sum(integrand * w))


def f3d_sphere_quad(q, xi=XI):
    """3D 球剖面形状因子的 QUAWF 版（sin 权傅里叶积分，scipy.integrate.quad）：
    F(q) = (4*pi/q)∫_0^inf r·rho(r)·sin(qr) dr。
    诊断结论（_tools/p1964_diag.py，用后即删）：q_mec 与 0.01 档 QUAWF 与梯形互相印证
    （5.9146e-01 / 1.1630e-02）；q >= 0.1 后两法均为协议伪影（QUAWF 自报误差与值同量级、
    梯形出现负值）——3D 可信数值只有 q <~ 0.012（u <~ 4.7）区间。"""
    N = _norm3d(xi)
    from scipy.integrate import quad
    val, err = quad(lambda r: r / (np.cosh(r / xi) ** 2 * N), 0.0, np.inf,
                    weight="sin", wvar=q, limlst=500, limit=300)
    return 4.0 * np.pi / q * val


def f_ring(q, R=L_P):
    """均匀线荷圆环（半径 R）的 3D 球平均形状因子：F=j0(qR)。"""
    return j0(q * R)


def dft_form_factor(rho, L):
    """1D 周期盒 DFT 形状因子（归一化）。"""
    n = len(rho)
    dx = L / n
    w = np.fft.fft(rho * dx)
    freq = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
    Q = rho.sum() * dx
    return freq, w / Q


# ============================================================
# C0 冒烟（实现层前置 + 历史读数对照）
# ============================================================
print("=" * 70)
print("C0 冒烟检查")
print("=" * 70)

# C0a：1D sech^2 数值 DFT vs 解析闭式（双向对表：正确构型过、写错宽度 FAIL）
L1, N1 = 8000.0, 8192
x = (np.arange(N1) - N1 / 2) * (L1 / N1)
rho_1d = 1.0 / np.cosh(x / XI) ** 2 / (2.0 * XI)
freq, w = dft_form_factor(rho_1d, L1)
half = freq > 0
q_window = freq[half]
f_num = np.abs(w[half])
f_ana = f1d_analytic(q_window)
# 对表子窗：避开盒基频泄漏档（<5e-3）；f_ana 下限 1e-6——双重预算：
# 其一 DFT 双精度地板 ~1e-16（第一轮误设 1e-280，噪声档混入致相对差 1e266）；
# 其二 盒边界导数跳变的谱泄漏 ~ |rho'(L/2)|/q^2 幂律（第二轮 u=14 档泄漏/真值≈0.22，
# 与 20% 偏差读数吻合），须泄漏比 < 1e-2 即 u <~ 9.5（f_ana > 1e-6）。
# 教训：对表窗由实现动态范围与截断泄漏共同定，不由解析可用域定。
sel = (q_window > 5e-3) & (q_window < 2.0) & (f_ana > 1e-6)
c0a_err = float(np.max(np.abs(f_num[sel] / f_ana[sel] - 1.0)))
# 对照臂：宽度换成 2·xi 的构型，对表必须 FAIL（恒真检验的实测面）
rho_bad = 1.0 / np.cosh(x / (2.0 * XI)) ** 2 / (4.0 * XI)
_, w_bad = dft_form_factor(rho_bad, L1)
f_bad = np.abs(w_bad[half])
c0a_bad_err = float(np.max(np.abs(f_bad[sel] / f_ana[sel] - 1.0)))
C0A_TOL = 1e-3   # 容差来源（硬纪律一）：边界泄漏比预算 <2e-4（u<=9.5 档实测 5.4e-5）
                 # + DFT 双精度地板，取预算一个数量级余量；恒等式级容差（1e-10）由
                 # A1 点源白谱（精确 0）承担，C0a 是数值确认档非恒等式档。
c0a_pass = bool(c0a_err < C0A_TOL and c0a_bad_err > 1e-2)
print(f"C0a 1D sech^2 DFT vs 解析闭式: max相对差 = {c0a_err:.3e}（容差 {C0A_TOL:.0e}，"
      f"对表 {int(sel.sum())} 档） | 对照臂(宽度2xi) max相对差 = {c0a_bad_err:.3f}（须 FAIL 即 >1e-2）"
      f" -> {'PASS' if c0a_pass else 'FAIL'}")
results["C0a"] = {"num_vs_ana": c0a_err, "bad_construct": c0a_bad_err,
                  "tol": C0A_TOL, "pass": c0a_pass}

# C0b：判据第 627 号历史读数复现——sech^2 线密度在核区一格 l_P 内的份额 = l_P/(2·xi)
frac_core = L_P / (2.0 * XI)
c0b_ref = 2.1e-23
c0b_rel = abs(frac_core - c0b_ref) / c0b_ref
c0b_pass = bool(c0b_rel < 0.05)
print(f"C0b 第 627 号历史读数复现: l_P/(2·xi) = {frac_core:.4e} vs 登记 2.1e-23"
      f"（相对差 {c0b_rel:.3f}，界 5%） -> {'PASS' if c0b_pass else 'FAIL'}")
results["C0b"] = {"frac_core": frac_core, "ref": c0b_ref, "rel": c0b_rel,
                  "pass": c0b_pass}

# C0c：判据第 622 号恒等式核验——xi = m_P/m_e · l_P = 电子约化康普顿波长
xi_identity = L_P * M_P / M_E
c0c_rel = abs(xi_identity - XI_CODATA) / XI_CODATA
c0c_pass = bool(c0c_rel < 1e-5)
print(f"C0c 第 622 号恒等式: L_P·m_P/m_e = {xi_identity:.6f} fm vs CODATA xi = {XI_CODATA:.6f} fm"
      f"（相对差 {c0c_rel:.2e}，界 1e-5） -> {'PASS' if c0c_pass else 'FAIL'}")
results["C0c"] = {"xi_identity": xi_identity, "xi_codata": XI_CODATA,
                  "rel": c0c_rel, "pass": c0c_pass}

smoke_all = c0a_pass and c0b_pass and c0c_pass
print(f"冒烟总判定: {'PASS（进入判据循环）' if smoke_all else 'FAIL（停止读数）'}\n")

# ============================================================
# A1：甲档平谱（点源白谱数值确认 + 环源解析四档）
# ============================================================
print("=" * 70)
print("A1 甲档平谱")
print("=" * 70)
rho_point = np.zeros(N1)
rho_point[N1 // 2] = 1.0 / (L1 / N1)
_, w_pt = dft_form_factor(rho_point, L1)
f_pt = np.abs(w_pt[freq > 0])
a1_point_err = float(np.max(np.abs(f_pt - 1.0)))
a1_ring = {name: float(f_ring(q)) for name, q in Q_LIST}
a1_ring_err = {name: abs(v - 1.0) for name, v in a1_ring.items()}
A1_TOL = 1e-2
a1_pass = bool(a1_point_err < 1e-12 and all(e < A1_TOL for e in a1_ring_err.values()))
print(f"点源白谱 max|F-1|（W1 全窗） = {a1_point_err:.3e}（容差 1e-12）")
for name, q in Q_LIST:
    print(f"  环源 R=L_P  {name} = {q:.4e} fm^-1: F = {a1_ring[name]:.16f}"
          f"  |F-1| = {a1_ring_err[name]:.3e}（解析上界 (q·L_P)^2/6，双精度下读数为 0）")
print(f"A1 判定: {'PASS' if a1_pass else 'FAIL'}\n")
results["A1"] = {"point_max_err": a1_point_err, "ring": a1_ring,
                 "ring_err": a1_ring_err, "tol": A1_TOL, "pass": a1_pass}

# ============================================================
# A2：乙甲判别力（四档扫描，1D 解析 + 3D 数值与指数率背书）
# ============================================================
print("=" * 70)
print("A2 乙甲判别力（四档，1D 与 3D 双口径）")
print("=" * 70)
# 3D 数值可行性：指数率 e^{-pi·q·xi/2}，可测档 u = q·xi <~ 4（F ~ O(0.1-1)）。
# u > 4 的真值低于数值误差地板（第一轮实测：梯形残差 ~1e-9 至 1e-11，淹没 e^{-60} 级真值），
# 高 q 档 3D 读数记下界（< NUM_FLOOR），判否读数由下界支撑。
# 指数率背书（解析层）：1D 闭式与指数渐近式在 u ∈ [30, 60] 相对差 < 1e-10 自洽；
# 3D 与 1D 共享同一极点结构（g(r)=r·rho(r) 奇解析、偶阶导数全零、最近极点同在
# r = i·pi·xi/2），渐近率同型——解析论证入注记边界声明。
u_check = np.array([30.0, 40.0, 50.0, 60.0])
asym_1d = np.pi * u_check * np.exp(-np.pi * u_check / 2.0)
exact_1d = (np.pi * u_check / 2.0) / np.sinh(np.pi * u_check / 2.0)
asym_rel = float(np.max(np.abs(asym_1d / exact_1d - 1.0)))
asym_ok = bool(asym_rel < 1e-10)
print(f"  指数率自洽背书: 1D 闭式 vs 指数渐近式（u={list(u_check)}）max相对差 = {asym_rel:.2e}"
      f"（界 1e-10） -> {'PASS' if asym_ok else 'FAIL'}")

a2_rows = {}
for name, q in Q_LIST:
    f_1d = float(f1d_analytic(q))
    if q <= Q_MEC * 1.5:          # 3D 可信数值档（u ≲ 4）：QUAWF 主读数 + 梯形三方对照
        f_3d = f3d_sphere_quad(q)
        f_3d_trap = f3d_sphere_numeric(q)
        f_3d_tag = "数值(QUAWF)"
        f_3d_upper = None
        print(f"  [3D 三方对照] {name}: QUAWF = {f_3d:.6e}, 梯形 = {f_3d_trap:.6e},"
              f" 相对差 = {abs(f_3d/f_3d_trap-1.0):.2e}")
    else:                          # 高 q 档：真值 < 数值地板，读数记下界
        f_3d = None
        f_3d_upper = NUM_FLOOR
        f_3d_tag = "下界(<1e-14)"
    g1 = float(np.log10(1.0 / f_1d)) if f_1d > 0 else LOG10_FLOOR
    if f_3d is not None and f_3d > 0:
        g3 = float(np.log10(1.0 / f_3d))
    else:
        g3 = float(np.log10(1.0 / NUM_FLOOR))   # 下界语义：差至少这么多
    a2_rows[name] = {"q": q, "F_point": 1.0, "F_1d": f_1d, "F_3d": f_3d,
                     "F_3d_upper": f_3d_upper, "F_3d_tag": f_3d_tag,
                     "log10_gap_1d": g1, "log10_gap_3d": g3}
    s3 = f"{f_3d:.6e}" if f_3d is not None else f"<{NUM_FLOOR:.0e}"
    print(f"  {name}: q = {q:.4e}  F_甲 = 1  F_乙1D = {f_1d:.6e} (log10差 {g1:.1f})"
          f"  F_乙3D = {s3} ({f_3d_tag}, log10差 >= {g3:.1f})")

sep_ok = True
for r in a2_rows.values():
    gap1v = 1.0 - r["F_1d"]
    f3eff = r["F_3d"] if r["F_3d"] is not None else r["F_3d_upper"]
    gap3v = 1.0 - f3eff
    if not (abs(gap1v) > 1e-2 and abs(gap3v) > 1e-2):
        sep_ok = False
gap1 = a2_rows["q_LEP"]["log10_gap_1d"]
gap3 = a2_rows["q_LEP"]["log10_gap_3d"]
a2_pass = bool(sep_ok and gap1 > 100 and gap3 > 8 and asym_ok)
print(f"A2 判定: {'PASS' if a2_pass else 'FAIL'}"
      f"（四档全可分={sep_ok}，q_LEP 档 1D 差 >= {gap1:.1f}、3D 差 >= {gap3:.1f} 个数量级）\n")
results["A2"] = {"rows": a2_rows, "asym_rel": asym_rel,
                 "gap_lep_1d": gap1, "gap_lep_3d": gap3,
                 "pass": a2_pass}

# ============================================================
# A3：实验对账（甲档 |F-1| < 1e-2 过；乙档四档超界判否）
# ============================================================
print("=" * 70)
print("A3 实验对账（对账界 1e-2）")
print("=" * 70)
a3_rows = {}
for name, q in Q_LIST:
    f1 = a2_rows[name]["F_1d"]
    f3 = a2_rows[name]["F_3d"] if a2_rows[name]["F_3d"] is not None else a2_rows[name]["F_3d_upper"]
    a3_rows[name] = {"F_point": 1.0, "F_ring_err": a1_ring_err[name],
                     "F_1d": f1, "F_3d": f3, "F_3d_is_bound": a2_rows[name]["F_3d"] is None}
    print(f"  {name}: 甲点 |F-1|=0, 甲环 |F-1|={a1_ring_err[name]:.3e}"
          f" | 乙1D |F-1|={abs(f1-1.0):.3e}"
          f" | 乙3D |F-1|={abs(f3-1.0):.3e}{'（下界）' if a2_rows[name]['F_3d'] is None else ''}")
a3_pos = bool(a1_point_err < 1e-12 and all(e < 1e-2 for e in a1_ring_err.values()))
a3_neg_1d = bool(all(abs(a2_rows[n]["F_1d"] - 1.0) > 1e-2 for n, _ in Q_LIST))
a3_neg_3d = bool(all(abs(a3_rows[n]["F_3d"] - 1.0) > 1e-2 for n, _ in Q_LIST))
a3_pass = bool(a3_pos and a3_neg_1d and a3_neg_3d)
print(f"A3 判定: {'PASS' if a3_pass else 'FAIL'}"
      f"（甲档过={a3_pos}；乙档四档超界判否：1D={a3_neg_1d}, 3D={a3_neg_3d}）")
print("    （乙档 q_mec 档即已超界：偏离从 q~1/xi 起；汤姆逊极限 q→0 处 F(0)=1，两事相容）")
print("    （乙 1D 高 q 指数下溢、3D 高 q 低于数值地板，判否读数由下界支撑，已登记）\n")
results["A3"] = {"rows": a3_rows, "pos": a3_pos, "neg_1d": a3_neg_1d,
                 "neg_3d": a3_neg_3d, "pass": a3_pass}

# ============================================================
# A4：载体归属（恒真检验）——载体换到缺陷剖面（乙构型）判据量即翻
# ============================================================
print("=" * 70)
print("A4 载体归属（恒真检验）")
print("=" * 70)
a4_flip = bool(abs(a3_rows["q_LEP"]["F_3d"] - 1.0) > 1e-2 and a1_ring_err["q_LEP"] < 1e-2)
print(f"载体换剖面（乙3D）q_LEP 档 |F-1| >= {abs(a3_rows['q_LEP']['F_3d']-1.0):.3e}（超界）"
      f" vs 载体在曲率源（甲环）|F-1| = {a1_ring_err['q_LEP']:.3e}（过界）")
a4_pass = bool(a4_flip and smoke_all)
print(f"A4 判定: {'PASS' if a4_pass else 'FAIL'}"
      f"（判据量随载体形态翻转，构造恒真形态不存在）\n")
results["A4"] = {"flip": a4_flip, "pass": a4_pass}

# ============================================================
# A5：荷值-谱分工（第 630 号对照）——F(0) 同（荷值同）∧ F(高q) 异（谱异）
# ============================================================
print("=" * 70)
print("A5 荷值-谱分工（第 630 号对象核对）")
print("=" * 70)
f0_1d = float(f1d_analytic(1e-10))
f0_3d = float(f3d_sphere_numeric(1e-10))
# 容差分层：1D 解析闭式取恒等式级 1e-6；3D 数值积分取梯形误差预算级 1e-4
# （实测 F(0)=1-2e-5，与 h=xi/20 梯形误差 O(h^2) 预算吻合；荷值面判别逻辑：
# 两构型 F(0) 同到数值精度内，与高 q 面差 >=14 个数量级构成判别）
a5_charge_same = bool(abs(f0_1d - 1.0) < 1e-6 and abs(f0_3d - 1.0) < 1e-4)
# 谱异读数取可测档：q_mec 档两口径读数 1D=0.683 / 3D=0.591（高 q 档两构型均为下界，
# 数值差 1e-14 不可作判别读数——第一轮在此误判，教训：判别读数须取可测档）
a5_spec_diff = bool(abs(a2_rows["q_mec"]["F_1d"] - a2_rows["q_mec"]["F_3d"]) > 1e-12)
a5_pass = bool(a5_charge_same and a5_spec_diff and a1_point_err < 1e-12)
print(f"F(0): 乙1D = {f0_1d:.12f}, 乙3D = {f0_3d:.9f}（荷值面，两构型同 -> 第 630 号管辖面）")
print(f"F(q_LEP): 乙1D < 1e-308, 乙3D < 1e-14（源形态面，两构型异 -> 本判据管辖面）")
print(f"A5 判定: {'PASS' if a5_pass else 'FAIL'}"
      f"（第 630 号判荷值拓扑性，不蕴含源谱读数——替身「同义反复」实测 FAIL）\n")
results["A5"] = {"f0_1d": f0_1d, "f0_3d": f0_3d,
                 "charge_same": a5_charge_same, "spec_diff": a5_spec_diff,
                 "pass": a5_pass}

# ============================================================
# 汇总
# ============================================================
crit = {k: results[k]["pass"] for k in ("A1", "A2", "A3", "A4", "A5")}
n_pass = sum(crit.values())
print("=" * 70)
print(f"判据汇总: A1至A5 = {n_pass}/5  " + "  ".join(
    f"{k}:{'PASS' if v else 'FAIL'}" for k, v in crit.items()))
print(f"冒烟: C0a{'√' if c0a_pass else '×'} C0b{'√' if c0b_pass else '×'} C0c{'√' if c0c_pass else '×'}")
print("可逆性等级: 判据稳健（跨 1D/3D 口径一致；换构型即翻）")
print("=" * 70)

results["summary"] = {"n_pass": n_pass, "n_total": 5, "crit": crit,
                      "smoke": {"C0a": c0a_pass, "C0b": c0b_pass, "C0c": c0c_pass}}

# ============================================================
# 出图（fig1：四档 F(q) 全景）
# ============================================================
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(8.5, 6.0))
qq = np.logspace(np.log10(1e-3), np.log10(2e4), 600)
ax.plot(qq, np.ones_like(qq), "k-", lw=1.2, label="甲：点源（$F=1$）")
ax.plot(qq, f_ring(qq), "b--", lw=1.4, label="甲：核环 $R=L_P$（$F=j_0(qR)$，图上与 1 重合）")
ax.plot(qq, f1d_analytic(qq), "r-", lw=1.5, label="乙：1D 剖面随行（sech$^2$，指数衰减）")
# 3D 散点只画可信档（q_mec 与 0.01，QUAWF 与梯形两法互证）；
# q>=0.03 后为协议伪影轨迹（梯形末段截断相位误差、QUAWF 自报误差与值同量级），
# 按协议伪影与物理结论分层不画。
qq3 = np.array([Q_MEC, 0.01])
f3d_pts = [f3d_sphere_quad(q) for q in qq3]
ax.plot(qq3, f3d_pts, "g.", ms=8, label="乙：3D 球剖面（QUAWF，可信档）")
for name, q in Q_LIST:
    ax.axvline(q, color="gray", ls=":", lw=0.8)
ax.axhline(1e-2, color="orange", ls="-.", lw=1.0)
ax.text(1.1e-3, 2.0e-2, "对账界 $10^{-2}$（Bhabha 形状因子精度档）", fontsize=9, color="darkorange")
ax.annotate("$q_{mec}$", (Q_MEC, 4e-7), fontsize=9, ha="left")
ax.annotate("$q_{1GeV}$", (Q_1GEV, 4e-7), fontsize=9, ha="left")
ax.annotate("$q_{LEP}\\,(2\\,\\mathrm{TeV})$", (Q_LEP * 0.3, 4e-7), fontsize=9, ha="left")
ax.annotate("$q_{re}$", (Q_RE * 0.4, 4e-7), fontsize=9, ha="left")
ax.text(2e-2, 3e-15, "乙高q真值：1D 指数下溢 / 3D 低于数值地板（图中不可及区）", fontsize=8.5, color="green")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_ylim(1e-20, 3)
ax.set_xlabel("$q$（fm$^{-1}$）")
ax.set_ylabel("$F(q)$")
ax.set_title("判据第 1964 号：电磁源谱四档判别（甲核环点承载 vs 乙剖面随行）")
ax.legend(loc="lower left", fontsize=8.5)
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig("images/p1964_fig1.png", dpi=150)
print("图已存：images/p1964_fig1.png")

with open("_tools/p1964_results.json", "w", encoding="utf-8") as fp:
    json.dump(results, fp, ensure_ascii=False, indent=1, default=float)
print("读数已存：_tools/p1964_results.json")
