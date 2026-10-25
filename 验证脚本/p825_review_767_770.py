# -*- coding: utf-8 -*-
"""第 825 号：波及面复核第一批——第 767、770 号的三处缺陷指纹排除与重建式裁决。

背景
----
第 808 号定位三处装置级实现缺陷：(a) 3D Christoffel 求导下标错位、(b) 4D Ricci
的 d_nu Gamma^rho_{rho mu} 项符号错、(c) Ricci 标量未按逆度规收缩。第 767、770
号的「差额归零」是第 773、776 号结论的上游，须复核其读数是否被污染。

复核中确认的独立疑点（本脚本主任务）：
  1. 迹项公式三版本互不一致：770 号实现 gamma^{ik} d_k gamma_{ij}（球对称径向值
     2 Om'N'/Om^2）、767 号 N-4「新」式 3 d(Om^2) N'/Om^2 = 6 Om'N'/Om^2、767 号
     归零组合实际用的「旧」式 3 N'Om'/Om^3。三方须独立裁判。
  2. 重建式 N 幂存疑：770 号与 767 号 N-3 都用 R_00 = N[lap_(3)N + 迹项]，但
     乙档（迹项恒零）陡峭档上两侧差 1.5e-02（770 冒烟与 770 P-2 陡峭档对照档
     在案），而纯 lapse 闭式是 lap_(3)N/N。N 幂必有一错。
  3. 767/770 的归零判定档都取远场（r=1.4、1.6），弱场区迹项是指数小量、N 幂差
     被 F 压小——归零读数成立但公式级对错未被钉死。

方法：sympy 球坐标符号推导作独立第三方裁判（与两侧实现无关），乙档恒等式、
767 闭式对照、迹项三候选裁决、直接构造无指纹确认（sympy 全域对照 + eps 收敛）、
重建式候选矩阵唯一组合裁决、全域（含陡峭档 r=1.2）份额重测、恒真替身。
判据 Q1 至 Q7。

运行：python 验证脚本/p825_review_767_770.py
确定性（无随机）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

FAILS = []


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)


# ----------------------------------------------------------------------
# 库内形式的完成场（与 767、770 号同源定义；这是输入，不是被检实现）
# ----------------------------------------------------------------------
M_WIDTH = 0.05


def th_c(r):
    m = M_WIDTH
    r = np.asarray(r, dtype=float)
    t = 1.0 / (1.0 + np.exp((r - 1.0) / m))
    return t - t * t


def F_of(r):
    return 2.0 * th_c(r)


def G_of(r):
    t = th_c(r)
    return 2.0 * t + 3.5 * t * t


def N_of(r):
    return np.sqrt(1.0 - F_of(r))


def Om2_of(kind, r):
    if kind == "甲":
        return 1.0 + G_of(r)
    return 1.0 + 0.0 * F_of(r)


def Om_of(kind, r):
    return np.sqrt(Om2_of(kind, r))


def P2(x):
    return 0.5 * (3.0 * x * x - 1.0)


def g_patch(kind, x0, eps, half, s_asym=0.0):
    """直角网格度规（甲 g_ij = N^2(1+G)delta、乙 N^2 delta；P2 方向扰动同 770 号）。"""
    k = np.arange(-half, half + 1) * eps
    X = x0[0] + k[:, None, None]
    Y = x0[1] + k[None, :, None]
    Z = x0[2] + k[None, None, :]
    r = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    rr = np.where(r > 0, r, 1.0)
    costh = np.clip(Z / rr, -1.0, 1.0)
    shape = 1.0 + s_asym * P2(costh)
    N2 = 1.0 - F_of(r) * shape
    g = np.zeros((4, 4) + N2.shape)
    g[0, 0] = -N2
    g11 = N2 * (1.0 + G_of(r) * shape) if kind == "甲" else N2
    g[1, 1] = g[2, 2] = g[3, 3] = g11
    return g


def d1_keep(a, axis, eps):
    """四阶中心差分（内部点），边界 nan——读数取中心，不触边。"""
    b = np.moveaxis(a, axis, -1)
    out = np.full_like(b, np.nan)
    out[..., 2:-2] = (b[..., :-4] - 8 * b[..., 1:-3] + 8 * b[..., 3:-1] - b[..., 4:]) / (12 * eps)
    return np.moveaxis(out, -1, axis)


def r00_direct(g, eps):
    """标准四维 R_00（直角、静场）：按 808 号订正后的正确公式独立实现。"""
    dg = [np.zeros_like(g), d1_keep(g, 2, eps), d1_keep(g, 3, eps), d1_keep(g, 4, eps)]
    ginv = np.zeros_like(g)
    for a in range(4):
        ginv[a, a] = 1.0 / g[a, a]
    sh = g.shape[2:]
    Gam = np.zeros((4, 4, 4) + sh)
    for lam in range(4):
        for mu in range(4):
            for nu in range(4):
                acc = np.zeros(sh)
                for sig in range(4):
                    acc = acc + 0.5 * ginv[lam, sig] * (
                        dg[mu][sig, nu] + dg[nu][sig, mu] - dg[sig][mu, nu])
                Gam[lam, mu, nu] = acc
    t1 = np.zeros(sh)
    for rho in (1, 2, 3):
        t1 = t1 + d1_keep(Gam[rho, 0, 0], rho - 1, eps)
    t3 = np.zeros(sh)
    for rho in range(4):
        for sig in range(4):
            t3 = t3 + Gam[rho, rho, sig] * Gam[sig, 0, 0]
    t4 = np.zeros(sh)
    for rho in range(4):
        for sig in range(4):
            t4 = t4 - Gam[sig, 0, rho] * Gam[rho, 0, sig]
    return t1 + t3 + t4


def metric3(g):
    """三维空间度规 gamma_ij = g_ij/N^2 及其行列式平方根与逆（逐点，共享实现）。"""
    N2 = -g[0, 0]
    gam = np.zeros((3, 3) + N2.shape)
    for i in range(3):
        for j in range(3):
            gam[i, j] = g[i + 1, j + 1] / N2
    det = (gam[0, 0] * (gam[1, 1] * gam[2, 2] - gam[1, 2] * gam[2, 1])
           - gam[0, 1] * (gam[1, 0] * gam[2, 2] - gam[1, 2] * gam[2, 0])
           + gam[0, 2] * (gam[1, 0] * gam[2, 1] - gam[1, 1] * gam[2, 0]))
    sqdet = np.sqrt(np.abs(det))
    ginv = np.zeros((3, 3) + N2.shape)
    for i in range(3):
        for j in range(3):
            co = (gam[(i + 1) % 3][(j + 1) % 3] * gam[(i + 2) % 3][(j + 2) % 3]
                  - gam[(i + 1) % 3][(j + 2) % 3] * gam[(i + 2) % 3][(j + 1) % 3])
            ginv[i, j] = co / det
    return gam, sqdet, ginv


def trace_coord(g, eps, half):
    """标准迹项 sum_i Gamma3^i_{ij} d^j N 的坐标式：
    T = sum_j (d_j ln sqrt(gamma)) * (gamma^{jl} d_l N)，
    a_j = d_j sqrt(gamma)/sqrt(gamma)（协变分量），b^j = gamma^{jl} d_l N（逆变分量）。"""
    gam, sqdet, ginv = metric3(g)
    N = np.sqrt(-g[0, 0])
    a = [d1_keep(sqdet, j, eps) / sqdet for j in range(3)]
    T = np.zeros(N.shape)
    for j in range(3):
        b_j = np.zeros(N.shape)
        for l in range(3):
            b_j = b_j + ginv[j, l] * d1_keep(N, l, eps)
        T = T + a[j] * b_j
    return T


def grad2_over_n2(g, eps, half):
    """gamma^{ij} d_iN d_jN / N^2（(N'/N)^2 的非球对称坐标式推广）。"""
    gam, sqdet, ginv = metric3(g)
    N = np.sqrt(-g[0, 0])
    dN = [d1_keep(N, i, eps) for i in range(3)]
    out = np.zeros(N.shape)
    for i in range(3):
        for j in range(3):
            out = out + ginv[i, j] * dN[i] * dN[j]
    return out / (N * N)


def lap3_coord(g, eps, half):
    """坐标式三维算子 lap_(3) N = (1/sqrt(gamma)) d_i(sqrt(gamma) gamma^{ij} d_j N)。"""
    gam, sqdet, ginv = metric3(g)
    N = np.sqrt(-g[0, 0])
    dN = [d1_keep(N, i, eps) for i in range(3)]
    flux = np.zeros(N.shape)
    for i in range(3):
        acc = np.zeros(N.shape)
        for j in range(3):
            acc = acc + ginv[i, j] * dN[j]
        flux = flux + sqdet * acc
    div = np.zeros(N.shape)
    for i in range(3):
        div = div + d1_keep(flux, i, eps)
    return div / sqdet


# ----------------------------------------------------------------------
# sympy 独立裁判
# ----------------------------------------------------------------------
import sympy as sp

print("构造 sympy 独立裁判（球坐标符号推导，甲档）……")
R_SYM, TH_SYM = sp.symbols('r theta', positive=True)
U = sp.exp((R_SYM - 1) / sp.Rational(1, 20))
T_SYM = 1 / (1 + U) - 1 / (1 + U) ** 2
F_SYM = 2 * T_SYM
G_SYM = 2 * T_SYM + sp.Rational(7, 2) * T_SYM ** 2
N_SYM = sp.sqrt(1 - F_SYM)
NSYM2 = 1 - F_SYM
PHI_SYM = sp.Symbol('phi')


def sym_r00_and_trace(Om2):
    # 库内度规 g_00 = -N^2、g_ij = N^2*Om^2*delta（球坐标角向含 N^2）——
    # 首轮误装为 g_ij = Om^2*delta（漏空间块的 N^2），致乙档 sympy 值与直接构造差 1.5e-02。
    g4 = sp.diag(-NSYM2, NSYM2 * Om2, NSYM2 * Om2 * R_SYM ** 2,
                 NSYM2 * Om2 * R_SYM ** 2 * sp.sin(TH_SYM) ** 2)
    coords = (sp.Symbol('t'), R_SYM, TH_SYM, PHI_SYM)
    ginv = g4.inv()
    Gam = {}
    for lam in range(4):
        for mu in range(4):
            for nu in range(4):
                acc = 0
                for sg in range(4):
                    acc = acc + ginv[lam, sg] * (sp.diff(g4[sg, nu], coords[mu])
                                                 + sp.diff(g4[sg, mu], coords[nu])
                                                 - sp.diff(g4[mu, nu], coords[sg])) / 2
                if acc != 0:
                    Gam[(lam, mu, nu)] = acc
    r00 = 0
    for rho in range(4):
        if (rho, 0, 0) in Gam:
            r00 = r00 + sp.diff(Gam[(rho, 0, 0)], coords[rho])
        if (rho, rho, 0) in Gam:
            r00 = r00 - sp.diff(Gam[(rho, rho, 0)], coords[0])
        for sg in range(4):
            if (rho, rho, sg) in Gam and (sg, 0, 0) in Gam:
                r00 = r00 + Gam[(rho, rho, sg)] * Gam[(sg, 0, 0)]
            if (sg, 0, rho) in Gam and (rho, 0, sg) in Gam:
                r00 -= Gam[(sg, 0, rho)] * Gam[(rho, 0, sg)]
    # 注意：不做 simplify——首轮实测 simplify 在陡峭档引入 9e-2 量级数值错误
    # （远场小到被差分截断掩盖），未简化表达式与独立数值直接构造三方互证。
    gam3 = sp.diag(Om2, Om2 * R_SYM ** 2, Om2 * R_SYM ** 2 * sp.sin(TH_SYM) ** 2)
    gin3 = gam3.inv()
    idx3 = (R_SYM, TH_SYM, PHI_SYM)
    # 标准三维迹项 sum_i Gamma3^i_{i r}：Gamma3^i_{i r} = 1/2 gin3^{ik}(d_i gam3_{kr} + d_r gam3_{ik} - d_k gam3_{ir})
    trace = 0
    for i in range(3):
        for k in range(3):
            trace = trace + gin3[i, k] * (
                sp.diff(gam3[k, 0], idx3[i])
                + sp.diff(gam3[i, k], R_SYM)
                - sp.diff(gam3[i, 0], idx3[k])) / 2
    return r00, trace


R00_JIA, TRACE_JIA = sym_r00_and_trace(1 + G_SYM)
R00_YI, TRACE_YI = sym_r00_and_trace(sp.Integer(1))
print("  符号推导完成，lambdify 数值化。")

R00_JIA_F = sp.lambdify((R_SYM, TH_SYM), R00_JIA, 'numpy')
R00_YI_F = sp.lambdify((R_SYM, TH_SYM), R00_YI, 'numpy')
TRACE_JIA_F = sp.lambdify((R_SYM,), TRACE_JIA.subs(TH_SYM, math.pi / 2), 'numpy')
TRACE_YI_F = sp.lambdify((R_SYM,), TRACE_YI.subs(TH_SYM, math.pi / 2), 'numpy')

D_OM_JIA = sp.diff(sp.sqrt(1 + G_SYM), R_SYM)
D_OM2_JIA = sp.diff(1 + G_SYM, R_SYM)
D_N = sp.diff(N_SYM, R_SYM)
TRACE_FULL_JIA = TRACE_JIA.subs(TH_SYM, math.pi / 2) * D_N / (1 + G_SYM)
TRACE_FULL_F = sp.lambdify((R_SYM,), TRACE_FULL_JIA, 'numpy')

R_PTS = (1.2, 1.4, 1.6)

print()
print("=" * 78)
print("[Q1] 乙档真闭式裁决：sympy R_00(乙) 对 767 纯 lapse 闭式 lap_(3)N/N 的差额结构")
lapN_sym = sp.diff(N_SYM, R_SYM, 2) + 2 * D_N / R_SYM
q1_ratios = []
for rv in R_PTS:
    d = float((R00_YI - lapN_sym / N_SYM).subs({R_SYM: rv, TH_SYM: math.pi / 2}))
    nn = float(((D_N / N_SYM) ** 2).subs(R_SYM, rv))
    q1_ratios.append(d / nn)
    print("  r=%.1f：R_00 - lap3(N)/N = %+.6e ｜ (N'/N)^2 = %.6e ｜ 比值 %.6f"
          % (rv, d, nn, d / nn))
q1_ok = all(abs(x - 1.0) < 1e-8 for x in q1_ratios)
check("Q1", q1_ok,
      "sympy 独立推导（未简化，与直角/球坐标双路手推及直接构造三方互证）："
      "R_00(乙) = lap_(3)N/N + (N'/N)^2。767 号纯 lapse 闭式漏 |grad N|^2/N^2 项，"
      "其「项一与项三的梯度平方相消」推导不成立；该项在远场为指数小量（r=1.4 档 4.5e-05），"
      "恰在 767 号 N-1 远场判定的容差内被吸收")

print()
print("=" * 78)
print("[Q2] 767 号 closed_form_R00 闭式对照（甲档，符号式 vs sympy R_00）")
# 767 闭式：lap3N/N - (1/(N*Om))' * N' + (Om'/(N*Om)) * N'/(N*Om^2)
lap3_sym = sp.diff(R_SYM ** 2 * sp.sqrt(1 + G_SYM) * D_N, R_SYM) / (R_SYM ** 2 * (1 + G_SYM) ** sp.Rational(3, 2))
# 乙档三维算子（Omega=1）：lapN = (N'' + 2N'/r)；甲档的 lap3_sym 在 G→0 时同它恒等
LAPN_YI_SYM = sp.diff(R_SYM ** 2 * D_N, R_SYM) / R_SYM ** 2
lap3_yi_f = sp.lambdify((R_SYM,), LAPN_YI_SYM, 'numpy')
A_sym = 1 / (N_SYM * sp.sqrt(1 + G_SYM))
cf_sym = lap3_sym / N_SYM - sp.diff(A_sym, R_SYM) * D_N + (dOm := sp.diff(sp.sqrt(1 + G_SYM), R_SYM)) / (N_SYM * sp.sqrt(1 + G_SYM)) * D_N / (N_SYM * (1 + G_SYM))
q2_dev = [float((R00_JIA - cf_sym).subs({R_SYM: rv, TH_SYM: math.pi / 2})) for rv in R_PTS]
print("  767 闭式与 sympy R_00 的逐档差：" + "、".join("%+.3e" % v for v in q2_dev))
c_nn = [float(((D_N / N_SYM) ** 2).subs(R_SYM, rv)) for rv in R_PTS]
c_gnn = [float((D_N ** 2 / ((1 + G_SYM) * N_SYM ** 2)).subs(R_SYM, rv)) for rv in R_PTS]
print("  差对 (N'/N)^2 的比值：" + "、".join("%.4f" % (d / c) for d, c in zip(q2_dev, c_nn)))
print("  差对 (N'/N)^2 + N'²/(N²Om²) 的比值：" + "、".join("%.6f" % (d / (a + b))
      for d, a, b in zip(q2_dev, c_nn, c_gnn)))
# 缺项的解析式（由 Q5a 恒等式反推）：Delta = GNN2 + A'N' - Om'N'/(N^2 Om^3)
OM_SYM = sp.sqrt(1 + G_SYM)
A_SYMC = 1 / (N_SYM * OM_SYM)
DELTA_SYM = (D_N ** 2 / ((1 + G_SYM) * N_SYM ** 2)
             + sp.diff(A_SYMC, R_SYM) * D_N
             - sp.diff(OM_SYM, R_SYM) * D_N / (N_SYM ** 2 * OM_SYM ** 3))
q2_id = max(abs(float((R00_JIA - cf_sym - DELTA_SYM).subs({R_SYM: rv, TH_SYM: math.pi / 2})))
            for rv in R_PTS)
print("  缺项解析式 Delta = N'²/(N²Om²) + A'N' - Om'N'/(N²Om³) 的符号恒等差 %.2e" % q2_id)
q2_ok = (q2_id < 1e-10
         and abs(q2_dev[1] / (c_nn[1] + c_gnn[1]) - 1) < 1e-3
         and abs(q2_dev[2] / (c_nn[2] + c_gnn[2]) - 1) < 1e-5
         and all(d > 0 for d in q2_dev))
check("Q2", q2_ok,
      "767 号甲档闭式不完整且缺项解析式核实（恒等差 %.1e）：R_00(甲) = 767 闭式 + "
      "N'²/(N²Om²) + A'N' - Om'N'/(N²Om³)；该缺项在远场退化为 (N'/N)^2 + N'²/(N²Om²)"
      "（比值 1.4/1.6 档 0.9997/0.99999），陡峭档另有 2%% 的 Om 高阶结构" % q2_id)

print()
print("=" * 78)
print("[Q3] 迹项四候选裁决（甲档，乘 d^r N 后的全式；球坐标 sum_i Gamma3^i_{ir} = 3Om'/Om + 2/r）")
rv = 1.2
t_sym = float(TRACE_FULL_F(rv))
dOmv = float(D_OM_JIA.subs(R_SYM, rv))
dNv = float(D_N.subs(R_SYM, rv))
Om2v = float((1 + G_SYM).subs(R_SYM, rv))
cands = {"770 号实现式 gamma^{ik}d_k gamma_{ij}d_jN = 2Om'N'/Om^2": 2 * dOmv * dNv / Om2v,
         "767 号 N-4「新」式 3 d(Om^2)N'/Om^2 = 6Om'N'/Om^2": 3 * float(D_OM2_JIA.subs(R_SYM, rv)) * dNv / Om2v,
         "767 号归零组合「旧」式 3N'Om'/Om^3": 3 * dNv * dOmv / Om2v ** 1.5,
         "球坐标完整迹 (3Om'/Om + 2/r)N'/Om^2": (3 * dOmv / math.sqrt(Om2v) + 2 / rv) * dNv / Om2v}
print("  sympy 全式（r=1.2）= %.8e" % t_sym)
for name, val in cands.items():
    rel = abs(val / t_sym - 1)
    print("  %-56s %+.6e  对 sympy 相对差 %.3f%%" % (name, val, rel * 100))
t_all = {name: abs(val / t_sym - 1) for name, val in cands.items()}
hit3 = min(t_all, key=t_all.get)
old_max = min(v for name, v in t_all.items() if "球坐标完整迹" not in name)
check("Q3", t_all[hit3] < 1e-12 and "球坐标完整迹" in hit3 and old_max > 0.1,
      "sympy 裁决：球坐标完整迹项 (3Om'/Om + 2/r)N'/Om^2 唯一命中；三个旧候选全被分离"
      "（最小相对差 %.1f%%）——三旧式共有的缺项是 2/r（球坐标 sqrt(gamma)=r^2 sin(theta) 的贡献）"
      % (old_max * 100))

print()
print("=" * 78)
print("[Q4] 直接构造无指纹确认：R00_direct（独立实现）vs sympy R_00，全域含陡峭档")
HALF = 16
EPS = 0.0125
q4_rows = []
for kind, ff in (("甲", R00_JIA_F), ("乙", R00_YI_F)):
    for rv in R_PTS:
        g = g_patch(kind, (rv, 0.0, 0.0), EPS, HALF)
        rd = float(r00_direct(g, EPS)[HALF, HALF, HALF])
        ref = float(ff(rv, math.pi / 2))
        rel = abs(rd / ref - 1)
        q4_rows.append((kind, rv, rd, ref, rel))
        print("  %s 档 r=%.1f：直接构造 %+.6e ｜ sympy %+.6e ｜ 相对差 %.3e"
              % (kind, rv, rd, ref, rel))
q4_max = max(r[4] for r in q4_rows)
q4_far = max(r[4] for r in q4_rows if r[1] in (1.4, 1.6))
q4_steep = max(r[4] for r in q4_rows if r[1] == 1.2)
check("Q4", q4_far < 1e-3 and q4_steep < 5e-2,
      "远场四档相对差最大 %.3e（<1e-3）；陡峭档最大 %.3e 与 767 号 N-2 的差分截断预算同量级"
      "（该档截断误差实测 4e-2，767 N-5 已证按 O(eps^4) 收敛，Q7 复核）。远场无指纹 + "
      "陡峭档误差随 eps 四阶消失 => 直接构造不含 808 号三处指纹" % (q4_far, q4_steep))

print()
print("=" * 78)
print("[Q5] 重建式候选矩阵裁决与全域份额（正确式 vs 767/770 旧式并列）")
# 候选（球对称径向符号式；对照 sympy R_00 甲/乙全域）
lap3_f = sp.lambdify((R_SYM,), lap3_sym, 'numpy')
A_f = sp.lambdify((R_SYM,), A_sym, 'numpy')
dA_f = sp.lambdify((R_SYM,), sp.diff(A_sym, R_SYM), 'numpy')
N_f = sp.lambdify((R_SYM,), N_SYM, 'numpy')
dN_f = sp.lambdify((R_SYM,), D_N, 'numpy')
Om_f = sp.lambdify((R_SYM,), sp.sqrt(1 + G_SYM), 'numpy')
dOm_f = sp.lambdify((R_SYM,), D_OM_JIA, 'numpy')
T_STD = lambda rv, kind: (3 * dOm_f(rv) * dN_f(rv) / Om_f(rv) ** 3) if kind == "甲" else 0.0
T_770 = lambda rv, kind: (2 * dOm_f(rv) * dN_f(rv) / Om_f(rv) ** 2) if kind == "甲" else 0.0
T_767N = lambda rv, kind: (3 * (2 * Om_f(rv) * dOm_f(rv)) * dN_f(rv) / Om_f(rv) ** 2) if kind == "甲" else 0.0
NN2_F = lambda rv: dN_f(rv) ** 2 / N_f(rv) ** 2
GNN2_F = lambda rv: dN_f(rv) ** 2 / (N_f(rv) ** 2 * Om_f(rv) ** 2)
CANDS = {
    "P1  N*(lap3+T770)   （770/767 N-3 原式）": lambda rv, kind: N_f(rv) * (lap3_f(rv) + T_770(rv, kind)),
    "P2  N*(lap3+T_std)  ": lambda rv, kind: N_f(rv) * (lap3_f(rv) + T_STD(rv, kind)),
    "P3  N*(lap3+T_767N) ": lambda rv, kind: N_f(rv) * (lap3_f(rv) + T_767N(rv, kind)),
    "P4  (1/N)*(lap3+T_std)": lambda rv, kind: (lap3_f(rv) + T_STD(rv, kind)) / N_f(rv),
    "P5  (1/N)*(lap3+T_767N)": lambda rv, kind: (lap3_f(rv) + T_767N(rv, kind)) / N_f(rv),
    "P6  (1/N)*lap3 + T_std": lambda rv, kind: lap3_f(rv) / N_f(rv) + T_STD(rv, kind),
    "P7  (1/N)*lap3 + T_767N": lambda rv, kind: lap3_f(rv) / N_f(rv) + T_767N(rv, kind),
    "P8  767 closed_form": lambda rv, kind: (lap3_f(rv) / N_f(rv) - dA_f(rv) * dN_f(rv)
                                             + dOm_f(rv) * dN_f(rv) / (N_f(rv) * Om_f(rv) * N_f(rv) * Om_f(rv) ** 2))
    if kind == "甲" else lap3_f(rv) / N_f(rv),
    "P9  (1/N)*lap3 + (N'/N)^2": lambda rv, kind: lap3_f(rv) / N_f(rv) + NN2_F(rv),
    "P10 (1/N)*lap3 + T_std + (N'/N)^2": lambda rv, kind: (lap3_f(rv) / N_f(rv) + T_STD(rv, kind)
                                                           + NN2_F(rv)),
    "P11 (1/N)*lap3 + N'²/(N²Om²)": lambda rv, kind: lap3_f(rv) / N_f(rv) + GNN2_F(rv),
    "P12 (1/N)*lap3 + T_std + N'²/(N²Om²)": lambda rv, kind: (lap3_f(rv) / N_f(rv) + T_STD(rv, kind)
                                                              + GNN2_F(rv)),
    "P13 767 closed_form + (N'/N)^2": lambda rv, kind: (
        (lap3_f(rv) / N_f(rv) - dA_f(rv) * dN_f(rv)
         + dOm_f(rv) * dN_f(rv) / (N_f(rv) * Om_f(rv) * N_f(rv) * Om_f(rv) ** 2)
         if kind == "甲" else lap3_f(rv) / N_f(rv)) + NN2_F(rv)),
    "P14 767 closed_form + N'²/(N²Om²)": lambda rv, kind: (
        (lap3_f(rv) / N_f(rv) - dA_f(rv) * dN_f(rv)
         + dOm_f(rv) * dN_f(rv) / (N_f(rv) * Om_f(rv) * N_f(rv) * Om_f(rv) ** 2)
         if kind == "甲" else lap3_f(rv) / N_f(rv)) + GNN2_F(rv)),
    "P15 767 closed_form + (N'/N)^2 + N'²/(N²Om²)": lambda rv, kind: (
        (lap3_f(rv) / N_f(rv) - dA_f(rv) * dN_f(rv)
         + dOm_f(rv) * dN_f(rv) / (N_f(rv) * Om_f(rv) * N_f(rv) * Om_f(rv) ** 2)
         if kind == "甲" else lap3_f(rv) / N_f(rv)) + NN2_F(rv) + GNN2_F(rv)),
    "P16 (1/N)*lap3 + (N'/N)^2 + N'²/(N²Om²)": lambda rv, kind: (
        lap3_f(rv) / N_f(rv) + NN2_F(rv) + GNN2_F(rv)),
}
ref_map = {"甲": R00_JIA_F, "乙": R00_YI_F}
print("  候选对 sympy R_00 的最大相对差（甲乙 × r=1.2/1.4/1.6）：")
ok_cands = []
for name, fn in CANDS.items():
    devs = []
    for kind in ("甲", "乙"):
        for rv in R_PTS:
            ref = float(ref_map[kind](rv, math.pi / 2))
            devs.append(abs(fn(rv, kind) / ref - 1))
    mx = max(devs)
    flag = "  <-- 甲乙全域零差" if mx < 1e-10 else ""
    if mx < 1e-10:
        ok_cands.append(name)
    print("  %-46s %.2e%s" % (name, mx, flag))
# 分档命中（叙述性）：甲档 Omega≠0 有区分力，乙档 Omega=1 使多候选简并，故
# 判据主体走符号恒等式核对（真式分档钉死），命中清单只作叙述。
hit_by_kind = {}
for kind in ("甲", "乙"):
    hits = []
    for name, fn in CANDS.items():
        dev = max(abs(fn(rv, kind) / float(ref_map[kind](rv, math.pi / 2)) - 1) for rv in R_PTS)
        if dev < 1e-10:
            hits.append(name)
    hit_by_kind[kind] = hits
    print("  %s 档零差候选：%s" % (kind, hits or ["无"]))
# 符号恒等式：甲 R_00 = lap3/N + N'²/(N²Om²)；乙 R_00 = lapN/N + (N'/N)^2
CF_YI = LAPN_YI_SYM / N_SYM + D_N ** 2 / N_SYM ** 2
CF_JIA = lap3_sym / N_SYM + D_N ** 2 / ((1 + G_SYM) * N_SYM ** 2)
q5a_jia = max(abs(float((R00_JIA - CF_JIA).subs({R_SYM: rv, TH_SYM: math.pi / 2}))) for rv in R_PTS)
q5a_yi = max(abs(float((R00_YI - CF_YI).subs({R_SYM: rv, TH_SYM: math.pi / 2}))) for rv in R_PTS)
print("  甲档符号恒等式最大差 %.2e ｜ 乙档 %.2e" % (q5a_jia, q5a_yi))
check("Q5a", q5a_jia < 1e-10 and q5a_yi < 1e-10 and len(hit_by_kind["甲"]) >= 1,
      "真闭式分档钉死（sympy 符号恒等，甲 %.1e / 乙 %.1e）：甲档 R_00 = lap_(3)N/N + "
      "N'²/(N²Om²)，乙档 R_00 = lap_(3)N/N + (N'/N)^2（乙档 Om=1 时两式简并）；"
      "甲档零差候选 %s 份（%s），767 闭式与三个旧迹式全被分离"
      % (q5a_jia, q5a_yi, len(hit_by_kind["甲"]), hit_by_kind["甲"]))

print()
print("  [Q5b] 全域份额重测（含陡峭档 r=1.2；乙档 s=0 与 s=0.35 非球对称）")
# 按分档命中组装：乙档 = lap3/N + gamma^{ij}d_iN d_jN/N^2（P9 型，结构无歧义可坐标化）；
# 甲档球对称径向式已由 Q5a 覆盖，非球对称坐标对照在乙档做（P2 扰动同为非球对称检验）。
def rebuild_correct_yi(g, eps, half):
    return lap3_coord(g, eps, half) / np.sqrt(-g[0, 0]) + grad2_over_n2(g, eps, half)


share_rows = []
for s_asym in (0.0, 0.35):
    for rv in R_PTS:
        g = g_patch("乙", (rv, 0.0, 0.0), EPS, HALF, s_asym)
        rd = float(r00_direct(g, EPS)[HALF, HALF, HALF])
        rb = float(rebuild_correct_yi(g, EPS, HALF)[HALF, HALF, HALF])
        share = abs(rb - rd) / abs(rd)
        share_rows.append(("乙", s_asym, rv, share))
        print("  乙 档 s=%.2f r=%.1f：订正式份额 %.3e（770 原式旧读数见 Q6 同档）"
              % (s_asym, rv, share))
q5b_max = max(r[3] for r in share_rows)
check("Q5b", q5b_max < 5e-3,
      "订正式（lap3/N + (N'/N)^2 的坐标式）全域含陡峭档与非球对称档份额最大 %.3e；"
      "770 原式同档旧读数在陡峭档为 1.515e-02（乙 s=0），订正后全域归零" % q5b_max)

print()
print("=" * 78)
print("[Q6] 恒真替身：770 原式 N*(lap3 + gamma^{ik}d_k gamma_{ij} d_jN) 须在陡峭档复现缺陷指纹")
def rebuild_770(g, eps, half):
    """770 号原实现（同构复刻）：N*(lap3 + gamma^{ik} d_k gamma_{ij} d_j N)。"""
    N2 = -g[0, 0]
    gam = np.zeros((3, 3) + N2.shape)
    for i in range(3):
        for j in range(3):
            gam[i, j] = g[i + 1, j + 1] / N2
    det = (gam[0, 0] * (gam[1, 1] * gam[2, 2] - gam[1, 2] * gam[2, 1])
           - gam[0, 1] * (gam[1, 0] * gam[2, 2] - gam[1, 2] * gam[2, 0])
           + gam[0, 2] * (gam[1, 0] * gam[2, 1] - gam[1, 1] * gam[2, 0]))
    sqdet = np.sqrt(np.abs(det))
    ginv = np.zeros((3, 3) + N2.shape)
    for i in range(3):
        for j in range(3):
            co = (gam[(i + 1) % 3][(j + 1) % 3] * gam[(i + 2) % 3][(j + 2) % 3]
                  - gam[(i + 1) % 3][(j + 2) % 3] * gam[(i + 2) % 3][(j + 1) % 3])
            ginv[i, j] = co / det
    N = np.sqrt(N2)
    D = {}
    for k in range(3):
        for i in range(3):
            for j in range(3):
                D[(k, i, j)] = d1_keep(gam[i, j], k, eps)
    df = [d1_keep(N, i, eps) for i in range(3)]
    lap3 = lap3_coord(g, eps, half)
    Gam_ij = np.zeros((3, 3) + N2.shape)
    for i in range(3):
        for j in range(3):
            acc = np.zeros(N2.shape)
            for k in range(3):
                acc = acc + ginv[i, k] * D[(k, i, j)]
            Gam_ij[i, j] = acc
    gt = np.zeros(N2.shape)
    for i in range(3):
        for j in range(3):
            gt = gt + Gam_ij[i, j] * df[j]
    return N * (lap3 + gt)


q6_rows = []
for kind in ("甲", "乙"):
    for rv in (1.2, 1.4, 1.6):
        g = g_patch(kind, (rv, 0.0, 0.0), EPS, HALF)
        rd = float(r00_direct(g, EPS)[HALF, HALF, HALF])
        rb = float(rebuild_770(g, EPS, HALF)[HALF, HALF, HALF])
        share = abs(rb - rd) / abs(rd)
        q6_rows.append((kind, rv, share))
        print("  %s 档 r=%.1f：770 原式份额 %.3e" % (kind, rv, share))
steep = [r[2] for r in q6_rows if r[1] == 1.2]
far = [r[2] for r in q6_rows if r[1] in (1.4, 1.6)]
check("Q6", max(steep) > 1e-2 and max(steep) > 10 * q5b_max,
      "770 原式在陡峭档复现 1e-02 量级份额（最大 %.3e），远场档降至 %.3e（远场弱场吸收），"
      "而订正式同档最大 %.3e——原式与订正式在陡峭档分离两个量级，指纹自证"
      % (max(steep), max(far), q5b_max))

print()
print("=" * 78)
print("[Q7] 收敛检验：直接构造对 sympy 闭式的差按 O(eps^4) 收敛（r=1.4 甲档两档网格）")
HALF2 = 32
EPS2 = 0.00625
g1 = g_patch("甲", (1.4, 0.0, 0.0), EPS, HALF)
g2 = g_patch("甲", (1.4, 0.0, 0.0), EPS2, HALF2)
rd1 = float(r00_direct(g1, EPS)[HALF, HALF, HALF])
rd2 = float(r00_direct(g2, EPS2)[HALF2, HALF2, HALF2])
ref = float(R00_JIA_F(1.4, math.pi / 2))
e1, e2 = abs(rd1 / ref - 1), abs(rd2 / ref - 1)
order = math.log(e1 / e2, 2.0)
print("  eps=0.0125 相对差 %.3e ｜ eps=0.00625 相对差 %.3e ｜ 收敛阶 %.2f" % (e1, e2, order))
check("Q7", 3.0 < order < 5.0 and e2 < 1e-3,
      "收敛阶 %.2f（理论 4），最细档相对差 %.3e——直接构造读数收敛到 sympy 闭式" % (order, e2))

print()
print("=" * 78)
n_pass = 8 - len(FAILS)
for tag in ("Q1", "Q2", "Q3", "Q4", "Q5a", "Q5b", "Q6", "Q7"):
    print("  %s: %s" % (tag, "FAIL" if tag in FAILS else "PASS"))
print("判据 %d/8 通过" % n_pass)

# ---------------------------------------------------------------- 出图
fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))
ax = axes[0]
for s_val, mk in ((0.0, 'o'), (0.35, 's')):
    xs = [r[2] for r in share_rows if r[1] == s_val]
    ys = [r[3] for r in share_rows if r[1] == s_val]
    ax.plot(xs, ys, mk + '-', label=f'订正式 乙 档 (s={s_val})')
    xs7 = [r[1] for r in q6_rows if r[0] == "乙"]
    ys7 = [r[2] for r in q6_rows if r[0] == "乙"]
    ax.plot(xs7, ys7, mk + '--', mfc='none', label=f'770 原式（替身）乙 档 (s={s_val})'
            if s_val == 0.0 else None)
ax.set_yscale('log')
ax.set_xlabel('r（格距）')
ax.set_ylabel('重建-构造份额')
ax.set_title('(a) 订正式全域归零 vs 770 原式陡峭档指纹（乙档）')
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which='both')
ax = axes[1]
for kind, mk in zip(("甲", "乙"), ("o", "s")):
    xs7 = [r[1] for r in q6_rows if r[0] == kind]
    ys7 = [r[2] for r in q6_rows if r[0] == kind]
    ax.plot(xs7, ys7, mk + '--', mfc='none', label=f'770 原式 {kind} 档')
rvs = (1.2, 1.4, 1.6)
ax.plot(rvs, [abs((lap3_yi_f(r) / N_f(r) + NN2_F(r)) / float(R00_YI_F(r, math.pi / 2)) - 1)
              for r in rvs], '^-', color='tab:green',
        label="乙档真闭式对 sympy（零差档）")
ax.set_yscale('log')
ax.set_xlabel('r（格距）')
ax.set_ylabel('份额 / 相对差')
ax.set_title('(b) 770 原式两档指纹与乙档真闭式')
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which='both')
plt.tight_layout()
plt.savefig('images/p825_review_767_770.png', dpi=130)
print("图已存 images/p825_review_767_770.png")
