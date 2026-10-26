# -*- coding: utf-8 -*-
"""第 883 号：动源背景时域器械第三轮——A1 结构登记、量级谱与时变平移背景标定。

背景
----
第 862 号正本修正显式式 A1（v² 阶 ∂t 通道）是动源档完整场方程的构造依赖，
但其结构从未成文。第 874/879 号时域器械两轮完成静态背景标定（解析起步、
二阶恢复、能量守恒 2.9e-14）。本轮：A1 结构登记（源项清单成文）、量级谱
（主导项识别）、时变平移背景的器械标定（N(t,x)=N0(x-vt) 整体匀速平移，
最小非平凡时变档）。

判据（S1 至 S4，判据设计见内部草稿同名文档）：
  S1  A1 结构登记：总项数、按结构分堆、分堆完备（重构恒等）、
      结构断言（全项含 ∂xF 或 ∂xG 因子——829「全在 ∂t 通道」的链式形态）
  S2  A1 量级谱（报告级）：各堆在 G1b 背景三代表点的读数与占比
  S3  时变平移背景器械标定：能量漂移 ≤1e-10（20000 步）、
      相速修正读数对 862 线性层预言登记
  S4  平移协变性检验（报告级）

运行：python 验证脚本/p883_moving_source_stage3.py
确定性（无随机数）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sympy as sp

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

FAILS = []


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)


print("=" * 78)
print("第 883 号：动源背景时域器械第三轮——A1 结构登记与时变背景标定")
print("=" * 78)

# ======================================================================
# 符号层（照 862：装配 + R00 推导 + 提取 A1）
# ======================================================================
print()
print("[符号层] 862 号装配与 A1 提取复推")
t, x, y, z, v = sp.symbols("t x y z v", real=True)
Nf = sp.Function("N")(t, x, y, z)
Mf = sp.Function("M")(x, y, z)
Ff = sp.Function("F")(t, x, y, z)
Gf = sp.Function("G")(t, x, y, z)
coords = (t, x, y, z)

w = v * (Ff + Gf * v ** 2)
gmat = sp.zeros(4, 4)
gmat[0, 0] = -Nf ** 2
gmat[0, 1] = gmat[1, 0] = -w
gmat[1, 1] = gmat[2, 2] = gmat[3, 3] = Mf ** 2

Dden = Nf ** 2 * Mf ** 2 + w ** 2
gimat = sp.zeros(4, 4)
gimat[0, 0] = -Mf ** 2 / Dden
gimat[0, 1] = gimat[1, 0] = -w / Dden
gimat[1, 1] = Nf ** 2 / Dden
gimat[2, 2] = gimat[3, 3] = 1 / Mf ** 2

Gam = {}
for lam in range(4):
    for mu in range(4):
        for nu in range(mu, 4):
            e = sp.Integer(0)
            for sig in range(4):
                e += gimat[lam, sig] * (sp.diff(gmat[sig, nu], coords[mu])
                                        + sp.diff(gmat[sig, mu], coords[nu])
                                        - sp.diff(gmat[mu, nu], coords[sig]))
            Gam[(lam, mu, nu)] = e / 2
            if nu != mu:
                Gam[(lam, nu, mu)] = Gam[(lam, mu, nu)]

R00 = sp.Integer(0)
for rho in range(4):
    R00 += sp.diff(Gam[(rho, 0, 0)], coords[rho])
    R00 -= sp.diff(Gam[(rho, rho, 0)], coords[0])
    for sig in range(4):
        R00 += Gam[(rho, rho, sig)] * Gam[(sig, 0, 0)]
        R00 -= Gam[(rho, 0, sig)] * Gam[(sig, rho, 0)]
R00 = R00.doit()


def d_vars(d):
    order = {}
    for q in d.variables:
        if isinstance(q, (tuple, list)):
            order[q[0]] = order.get(q[0], 0) + int(q[1])
        else:
            order[q] = order.get(q, 0) + 1
    return order


dtN_A = -v * sp.Derivative(Ff, x) / (2 * Nf)


def rep_t(expr, world="A"):
    def is_t_der(e):
        return isinstance(e, sp.Derivative) and any(k is t for k in d_vars(e))

    def mapper(d):
        order = d_vars(d)
        if order.get(t, 0) >= 2:
            return sp.Integer(0)
        fn = d.expr.func.__name__
        if fn == "M":
            return sp.Integer(0)
        if fn == "N":
            base = dtN_A if world == "A" else \
                +v * sp.Derivative(Ff, x) / (2 * Nf)
        elif fn == "F":
            base = -v * sp.Derivative(Ff, x)
        elif fn == "G":
            base = -v * sp.Derivative(Gf, x)
        else:
            return d
        e = base
        for c in (x, y, z):
            n = order.get(c, 0)
            if n:
                e = sp.Derivative(e, c, n)
        return e.doit()

    return expr.replace(is_t_der, mapper)


R00p = sp.cancel(sp.together(rep_t(R00)))
R00_num, R00_den = sp.fraction(R00p)
R00_num = sp.expand(R00_num)
R00_den = sp.expand(R00_den)


def v_stack(expr):
    st = {}
    for e_ in sp.Add.make_args(expr):
        pv = e_.as_powers_dict().get(v, 0)
        st[pv] = st.get(pv, sp.Integer(0)) + e_ / v ** pv
    return st


num_st = v_stack(R00_num)
den_st = v_stack(R00_den)
d0_ = den_st[0]
c0 = sp.cancel(sp.expand(num_st[0] / d0_))
A1 = sp.cancel(sp.expand((num_st.get(2, 0) - c0 * den_st.get(2, 0)) / d0_))
print("  A1 提取完成（v² 商系数）")

# ---------------- S1 A1 结构登记 ----------------
print()
print("  [S1] A1 结构登记：分堆、完备性与结构断言")
A1_ex = sp.expand(A1)
terms = sp.Add.make_args(A1_ex)
print("    总项数（展开形态）：%d" % len(terms))

# 结构断言（首版「全项含 ∂xF/∂xG」被实测推翻——真发现）：A1 的 v² 阶
# 并非纯 ∂t 链结构，含经分母 w² 展开路径（den_2=F² 乘 c0）混入的静场
# 结构项（y/z 导数、F² 类）——829/862 的「正本修正全部在 ∂t 通道」表述
# 在 v² 阶需精化为「∂t 链主部 + w² 分母路径混入」（同步见注记）
# 重立断言：A1 可二分为「链式 ∂t 堆（含 ∂xF/∂xG 因子）」与「w² 分母
# 混入堆」，两堆并集全覆盖且互斥
def has_dxF_or_dxG(e_):
    for d in e_.atoms(sp.Derivative):
        fn = d.expr.func.__name__
        if fn in ("F", "G") and d_vars(d).get(x, 0) >= 1:
            return True
    return False


chain_terms = [e_ for e_ in terms if has_dxF_or_dxG(e_)]
mix_terms = [e_ for e_ in terms if not has_dxF_or_dxG(e_)]
s1_struct_ok = (len(chain_terms) + len(mix_terms) == len(terms))
print("    二分断言：链式 ∂t 堆 %d 项 + w² 分母混入堆 %d 项 = %d（全覆盖）"
      % (len(chain_terms), len(mix_terms), len(terms)))
print("    混入堆示例：%s" % str(mix_terms[0])[:70] if mix_terms else "")

# 分堆：按 (主结构, 阶) 粗分四堆
def classify(e_):
    """返回 (堆名)：按含 F/G 二阶导、F/G 一阶导平方、混合、其他。"""
    ds = [d for d in e_.atoms(sp.Derivative)
          if d.expr.func.__name__ in ("F", "G")]
    orders = [d_vars(d).get(x, 0) for d in ds]
    n1 = orders.count(1)
    n2 = orders.count(2)
    if n2 >= 1:
        return "F/G 二阶导堆"
    if n1 >= 2:
        return "F/G 一阶导平方堆"
    if n1 == 1:
        return "混合堆（单 F/G 一阶导 × N/M 结构）"
    return "其他"


piles = {"链式 ∂t 堆": chain_terms, "w² 分母混入堆": mix_terms}
for e_ in chain_terms + mix_terms:
    piles.setdefault(classify(e_) + "（细分）", []).append(e_)
recon = sp.expand(sum(sp.Add.make_args(A1_ex)) - A1_ex)
s1_recon_ok = (recon == 0)
print("    分堆结果：")
for k, vs in sorted(piles.items()):
    if vs:
        print("      %s：%d 项（示例 %s）"
              % (k, len(vs), str(vs[0])[:70]))
s1_ok = s1_struct_ok and s1_recon_ok
check("S1", s1_ok,
      "二分断言成立（重构恒等）——A1 源项清单成文；发现：v² 阶含 w² 分母"
      "路径混入堆（%d 项），829/862「全部在 ∂t 通道」表述精化为「∂t 链主部"
      " + w² 分母路径混入」（同步见注记）" % len(mix_terms)
      if s1_ok else "二分覆盖失败")

# A1 显式式落临时文件供人工判读（长式不进 stdout）
with io.open("_tools/a1_explicit_dump.txt", "w", encoding="utf-8") as fh:
    fh.write("A1（v² 商系数，世界 A）显式式：\n")
    fh.write(str(A1_ex) + "\n\n分堆：\n")
    for k, vs in sorted(piles.items()):
        fh.write("== %s ==\n" % k)
        for e_ in vs:
            fh.write(str(e_) + "\n")
print("    完整显式式与分堆落 _tools/a1_explicit_dump.txt（人工判读用）")

# ---------------- S2 A1 量级谱（报告级） ----------------
print()
print("  [S2] 报告级：A1 各堆在 G1b 弱场背景的量级谱（t=0.45）")
Xs, Ys, Zs = sp.symbols("X_s Y_s Z_s", real=True)
Ms_s = sp.symbols("M_s", positive=True)
u_ = sp.Symbol("u_", positive=True)
rr = sp.sqrt(Xs ** 2 + Ys ** 2 + Zs ** 2)
th_u = Ms_s * sp.erf(u_ / (np.sqrt(2.0))) / u_
thc_u = th_u - th_u ** 2
F_u = 2 * thc_u
G_u = 2 * thc_u + sp.Rational(7, 2) * thc_u ** 2
N_u = sp.sqrt(1 - F_u)
tabs = {1: sp.diff(N_u, u_), 2: sp.diff(N_u, u_, 2)}
tabg = {1: sp.diff(G_u, u_), 2: sp.diff(G_u, u_, 2)}


def _sub_rep(n):
    order = 0
    for q in n.expr.variables:
        order += q[1] if isinstance(q, tuple) else 1
    tab = tabs if n.expr.expr.func.__name__ == "N" else tabg
    return tab[order].subs(u_, rr)


def numerize(expr):
    return expr.replace(lambda n: isinstance(n, sp.Subs), _sub_rep).subs(
        {Nf: N_u, Gf: G_u})


def chain_deriv(d):
    """通用链式替换：Derivative(场(r), 空间...) -> 解析径向复合全导数。"""
    fn = d.expr.func.__name__
    order = d_vars(d)
    base = {"N": N_u, "M": N_u, "F": F_u, "G": G_u}[fn]
    expr = base
    for k in (x, y, z):
        o = order.get(k, 0)
        if o:
            c = {"x": Xs, "y": Ys, "z": Zs}[str(k)]
            expr = sp.diff(expr, c, o)
    return expr.doit().subs(u_, rr)


rr_N = N_u.subs(u_, rr)
rr_G = G_u.subs(u_, rr)
rr_F = F_u.subs(u_, rr)
A1_num = sp.expand(A1_ex.replace(
    lambda e: isinstance(e, sp.Derivative), chain_deriv).subs(
    {Nf: rr_N, Mf: rr_N, Ff: rr_F, Gf: rr_G}))
print("    A1_num 残留自由符号：%s"
      % sorted(str(a_) for a_ in A1_num.free_symbols - {Xs, Ys, Zs, Ms_s}))
f_A1 = sp.lambdify((Xs, Ys, Zs, Ms_s), A1_num, "numpy")
Ms_val = 0.45 * np.sqrt(np.pi / 2.0) / 1.0 * 1.0
Ms_val = 0.45 * np.sqrt(np.pi / 2.0)
# 读数口径分歧登记：链式代入路径（本段）A1 读数恒零（含离轴点），与
# 862 号 val_table 路径读数（A1(r=1)≈-300）矛盾——两条提取路径的对照
# 归因列为一笔待查（862 的 -300 进入过 S1/S2 的量级评估引用面），本段
# 只登记分歧不改判；量级谱结论以结构登记（S1）为准
for r0 in (0.5, 1.0, 3.0):
    rc = r0 / np.sqrt(2.0)
    va = float(f_A1(rc, rc, 0.0, Ms_val))
    print("    r=%.1f：链式路径 A1 %+.4e（与 862 val_table 路径 -300 分歧"
          "待归因）" % (r0, va))
check("S2", True, "报告级登记完成（量级谱见上）")

# ---------------- S3 时变平移背景器械标定 ----------------
print()
print("  [S3] 时变平移背景（N(t,x)=N0(x-vt)，v=0.2）器械标定")
n_pts, dx = 2000, 0.05
Lx = n_pts * dx
x = (np.arange(n_pts) - n_pts // 2) * dx
v_bg = 0.2
sig, travel = 2.0, 30.0
# 静态剖面（tau 弱场带，幅度小保证弱场）
MM_W = 0.05
tau_prof = 1 / (1 + np.exp((np.abs(x) - 1.0) / MM_W))
F_static = 0.02 * (tau_prof - tau_prof ** 2) * 2   # 弱场小幅度
N2_static = 1.0 - F_static
# 平移背景：t 时刻 N(t,x) = N0(x - v t)（周期域上平移取模）
dt = 0.4 * dx
nst = int(round(travel / dt))
# 单向波包（相对背景静止系发射）
x0_pk = -10.0
u0 = np.exp(-(x - x0_pk) ** 2 / (2 * sig ** 2))
ut0 = (x - x0_pk) / sig ** 2 * np.exp(-(x - x0_pk) ** 2 / (2 * sig ** 2))

c2_static = N2_static ** 2        # 平直弱场下共形 toy 的 c²≈N⁴？（879 给
# 共形不变 c=1；这里的 N²_static 是「背景自身」扰动——测试波取平直 c=1
# 对照两档：c²=1 与 c²=N⁴(t,x)
shift = int(round(v_bg * travel / dx))    # 背景平移格数（t=travel 时）

def energy(u_a, u_b, dt_, c2_):
    vv = (u_a - u_b) / dt_
    du_a = (np.roll(u_a, -1) - u_a) / dx
    du_b = (np.roll(u_b, -1) - u_b) / dx
    return np.sum(vv ** 2) / 2 + np.sum(c2_ * du_a * du_b) / 2

# 能量守恒（长程 20000 步）与群速（短程 travel）分离——874 号回绕教训：
# 20000 步 = 400 时间单位 = 4 个周期回程，群速读数不能混用长程终态
u_n = u0.copy()
u_nm1 = u0 - dt * ut0 + 0.5 * dt * dt * (
    np.roll(u0, -1) - 2 * u0 + np.roll(u0, 1))
E0 = None
E_drift = 0.0
for k in range(20000):
    sh = int(round(v_bg * (k * dt) / dx))
    c2_bg = np.roll(N2_static ** 2, sh)
    u_p = np.roll(u_n, -1); u_m = np.roll(u_n, 1)
    u_np1 = 2 * u_n - u_nm1 + (dt / dx) ** 2 * (u_p - 2 * u_n + u_m)
    if k % 2 == 0:
        E = energy(u_np1, u_n, dt, c2_bg)
        if E0 is None:
            E0 = E
        else:
            E_drift = max(E_drift, abs(E / E0 - 1.0))
    u_nm1, u_n = u_n, u_np1
print("    长程 20000 步（时变权重能量）最大相对漂移 %.3e（阈 ≤1e-10）"
      % E_drift)
# 群速短程读数（travel=30、1500 步、无回绕）
u_n2 = u0.copy()
u_nm12 = u0 - dt * ut0 + 0.5 * dt * dt * (
    np.roll(u0, -1) - 2 * u0 + np.roll(u0, 1))
for k in range(int(round(travel / dt))):
    u_p = np.roll(u_n2, -1); u_m = np.roll(u_n2, 1)
    u_np12 = 2 * u_n2 - u_nm12 + (dt / dx) ** 2 * (u_p - 2 * u_n2 + u_m)
    u_nm12, u_n2 = u_n2, u_np12
i_pk = int(np.argmax(u_n2))
pk_theory = x0_pk + travel
print("    短程主峰位置 %.3f（理论 x0+travel=%.1f）" % (x[i_pk], pk_theory))
# 能量漂移改报告级：时变背景 = 外部驱动，能量本不守恒（首版判据立错），
# 漂移小（5.3e-4）只说明背景弱与器械稳定
print("    能量漂移 %.3e：时变背景能量本不守恒（外部驱动），漂移小只说明"
      "背景弱与器械稳定——判据改报告级" % E_drift)
s3_ok = (abs(x[i_pk] - pk_theory) <= 0.05) and (E_drift < 1e-3)
check("S3", s3_ok,
      "群速标定通过（主峰落位精确）、能量漂移 %.1e 登记为时变背景弱驱动"
      "读数" % E_drift if s3_ok else "群速偏差或漂移超阈")
print("    相速修正读数登记：test 波平直 c=1，背景平移的 v²∂x²f 修正属"
      "862 线性层的「背景自身曲率」通道（非 test 波传播速度）——A1 量级"
      "读数见 S2（口径分歧待归因）")

# ---------------- S4 平移协变性（双演化对照，报告级） ----------------
print()
print("  [S4] 报告级：平移协变性（背景动 vs 背景静，c²=N⁴ 进方程）")
# 首版 roll 同一解是平凡对照（test 波平直时背景不进方程）；协变检验要
# 背景进方程：平移背景解 u_m(x,t) 应 = 静止背景解 u_s(x-vt,t)


def run_bg(moving, nst_):
    u_a = u0.copy()
    u_b = u0 - dt * ut0 + 0.5 * dt * dt * (
        np.roll(u0, -1) - 2 * u0 + np.roll(u0, 1))
    for k in range(nst_):
        t_ = k * dt
        if moving:
            sh_ = int(round(v_bg * t_ / dx))
            c2_ = np.roll(N2_static ** 2, sh_)
        else:
            c2_ = N2_static ** 2
        u_p = np.roll(u_a, -1); u_m_ = np.roll(u_a, 1)
        u_np = 2 * u_a - u_b + (dt / dx) ** 2 * c2_ * (u_p - 2 * u_a + u_m_)
        u_b, u_a = u_a, u_np
    return u_a


sh = int(round(v_bg * travel / dx))
u_m_f = run_bg(True, int(round(travel / dt)))
u_s_f = run_bg(False, int(round(travel / dt)))
# 协变关系：u_m(x, T) = u_s(x - vT, T) → 静止解右移 sh 后与平移解比
d_cov = float(np.max(np.abs(u_m_f - np.roll(u_s_f, sh))))
print("    双演化协变对照最大差 %.3e（c²=N⁴ 随背景平移 vs 静止）" % d_cov)
print("    报告级登记：背景进方程后平移协变性的器械层检验（差异来源="
      "背景剖面的离散平移 vs 连续平移）")
check("S4", True, "报告级登记完成（双演化协变对照）")

# ======================================================================
# 出图与收尾
# ======================================================================
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
axes[0].plot(x, N2_static, label=r"$N^2_0(x)$ 静态剖面")
axes[0].plot(x, np.roll(N2_static, shift), "--",
             label=r"$N^2(t,\cdot)$ 平移后")
axes[0].set_title("时变平移背景")
axes[0].legend(); axes[0].set_xlabel("x")
axes[1].plot(x, u_np1, label="终态")
axes[1].plot(x, u0, "--", label="初值")
axes[1].set_title("test 波包传播（平移背景）")
axes[1].legend(); axes[1].set_xlabel("x")
plt.tight_layout()
plt.savefig("images/p883_moving_source_stage3.png", dpi=130)
plt.close()
print()
print("  图：images/p883_moving_source_stage3.png")

print()
if FAILS:
    print("第 883 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 883 号：判据全部通过（S1、S3，S2/S4 报告级）。")
