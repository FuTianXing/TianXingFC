# -*- coding: utf-8 -*-
"""第 829 号：动源档重建式 d0 修正项的形式裁决（sympy 第三方裁判）。

背景
----
第 773 号重建式的两项 d_0 修正（T1=2N^-1 γ^ij d_0N d_jN、T2=N² γ^ij d_0γ_ij）
的 N 幂与系数未经裁判（第 827 号登记为未裁、两变体并列）。本轮以 sympy 为第
三方裁判：在 773 度规形状（g_00=-N²、g_0x=-v(F+Gv²)、g_ij=M²δ）与装置约定
（d_0 g_ij=0、d_0² g=0、空间形状场 M 无 t 依赖）下独立推出动源档 R_00 的严格
形式，把 d_0 修正项的正确形式与 773 两项的逐项判词一次钉死。

两套约定（数值档对照用）：
  世界 A（装置约定，第 773 号实现照抄）：d_t g_00 = -d_tF（773 注记原文），
      数值映射 d_tN = +d_tF/(2N)（对齐 827 代码 d0N = d0F/(2N)）；
  世界 B（链式自洽）：d_tN = -d_tF/(2N)，d_t g_00 = +d_tF。
侦察疑点（读码所得，交裁判裁决）：dg0[0,0]=-dFdt 与链式差负号（同函数内
dg0[0,1] 却链式一致）；重建侧 d0N 与 d0gam 的 d_0g_00 项各差一个符号。

判据（S1 至 S8）：
  S1  手写分块逆度规恒等式 g^{ma} g_{an} = δ（十六元符号恒等）
  S2  静场退化：v=0、d_t≡0、M=N 时对 825 乙档真式（数值 <1e-10，符号恒等尽力）
  S3  时间堆/空间堆分堆加法完备 + 时间堆 v 幂扫描（一阶判读的主判据）
  S4  第 773 号两项逐项判词：时间堆读数对 T1+T2（两变体）的数值分离
  S5  动源修正的偶性验证（R00(+v)=R00(-v)）与通道分解（d_t 对 空间w）
  S6  数值互证：全解析真式（世界 A）对 827 订正直接构造（差分复刻），
      v 四档 x 远场两档 + 核附近对照，eps 减半按 O(eps⁴) 收敛
  S7  差额解剖：Δ构造/Δ真式/773两项/基础only/827重建 五口径串读（报告级）
  S8  两世界对照（报告级）与状态登记

运行：python 验证脚本/p829_r00_d0_form.py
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
print("第 829 号：动源档重建式 d0 修正项的形式裁决（sympy 第三方裁判）")
print("=" * 78)

# ======================================================================
# 第一部分：符号层
# ======================================================================
print()
print("[符号层] 度规装配、逆度规与 R_00 推导（未简化）")
t, x, y, z, v = sp.symbols("t x y z v", real=True)
Nf = sp.Function("N")(t, x, y, z)
Mf = sp.Function("M")(x, y, z)
Ff = sp.Function("F")(t, x, y, z)
Gf = sp.Function("G")(t, x, y, z)
coords = (t, x, y, z)

w = v * (Ff + Gf * v ** 2)          # g_0x = -w（一维运动沿 x）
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

print("  [S1] 手写分块逆度规恒等式 g^{ma} g_{an} = δ")
s1_bad = []
for a in range(4):
    for b in range(4):
        e = sp.simplify(sp.expand(
            sum(gimat[a, c] * gmat[c, b] for c in range(4))
            - (1 if a == b else 0)))
        if e != 0:
            s1_bad.append((a, b))
check("S1", not s1_bad,
      "十六元全部符号恒等" if not s1_bad else "恒等失败元 %s" % s1_bad)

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
print("  R_00 推导完成（未简化）")


def d_vars(d):
    """Derivative 节点的 {变量: 阶}（兼容 variables 返回裸 Symbol 或 (sym, n)。"""
    order = {}
    for q in d.variables:
        if isinstance(q, (tuple, list)):
            order[q[0]] = order.get(q[0], 0) + int(q[1])
        else:
            order[q] = order.get(q, 0) + 1
    return order


def term_has_t(e):
    for d in e.atoms(sp.Derivative):
        if t in d_vars(d):
            return True
    return False


top_terms = sp.Add.make_args(R00)
time_terms = [tm for tm in top_terms if term_has_t(tm)]
space_terms = [tm for tm in top_terms if not term_has_t(tm)]
time_expr = sp.Add(*time_terms)
space_expr = sp.Add(*space_terms)
print("  顶层项 %d：时间堆 %d 项（含 d_t 类导数），空间堆 %d 项"
      % (len(top_terms), len(time_terms), len(space_terms)))

# 825 乙档真式（827 实现口径：平直拉普拉斯 + 梯度平方）
B825 = sum(sp.diff(Nf, c, 2) for c in (x, y, z)) / Nf \
    + sum(sp.diff(Nf, c) ** 2 for c in (x, y, z)) / Nf ** 2

# 静场版：t 类导数置零、v=0、M=N
tz = {}
for d in R00.atoms(sp.Derivative):
    if t in d_vars(d):
        tz[d] = sp.Integer(0)
R00_static_sym = R00.xreplace(tz).subs(v, 0).subs(Mf, Nf)
s2_diff = R00_static_sym - B825
s2_num_note = ""
try:
    s2_simplified = sp.simplify(sp.expand(s2_diff))
    s2_sym_ok = (s2_simplified == 0)
except Exception:
    s2_sym_ok = False
if s2_sym_ok:
    print("  静场退化符号恒等成立（simplify 归零）")
else:
    s2_num_note = "（符号层未归零，以数值档裁决）"

# ======================================================================
# 第二部分：解析场数值层
# ======================================================================
print()
print("[数值层] 解析场、导数赋值表与 lambdify")
Xs, Ys, Zs = sp.symbols("X_s Y_s Z_s", real=True)
vv = sp.symbols("v_s", real=True)
rr = sp.sqrt(Xs ** 2 + Ys ** 2 + Zs ** 2)
MM_W = 0.05
tau = 1 / (1 + sp.exp((rr - 1) / MM_W))
TH = tau - tau ** 2
F0 = 2 * TH
G0 = 2 * tau + sp.Rational(7, 2) * tau ** 2
N0 = sp.sqrt(1 - F0)
base_expr = {"N": N0, "M": N0, "F": F0, "G": G0}

# d_t 解析式：d_tF = -v d_xF（链式，源沿 x 匀速平移）
dtF_e = -vv * sp.diff(F0, Xs)
dtG_e = -vv * sp.diff(G0, Xs)
dtN_e = {"A": dtF_e / (2 * N0),          # 世界 A（装置）：d0N = d0F/(2N)
         "B": -dtF_e / (2 * N0)}         # 世界 B（链式自洽）

SPC = {"x": Xs, "y": Ys, "z": Zs}
val_table = {}                            # (fn, vd, world) -> 表达式


def build_table():
    for fn in ("N", "M", "F", "G"):
        e0 = base_expr[fn]
        val_table[(fn, (), "-")] = e0
        for n1, c1 in SPC.items():
            val_table[(fn, ((n1, 1),), "-")] = sp.diff(e0, c1)
            val_table[(fn, ((n1, 2),), "-")] = sp.diff(e0, c1, 2)
            for n2, c2 in SPC.items():
                if n1 < n2:
                    val_table[(fn, ((n1, 1), (n2, 1)), "-")] = \
                        sp.diff(sp.diff(e0, c1), c2)
        if fn in ("N", "F", "G"):
            for wld in ("A", "B"):
                if fn == "N":
                    et = dtN_e[wld]
                elif fn == "F":
                    et = dtF_e
                else:
                    et = dtG_e
                val_table[(fn, (("t", 1),), wld)] = et
                val_table[(fn, (("t", 2),), wld)] = sp.Integer(0)
                for n1, c1 in SPC.items():
                    val_table[(fn, (("t", 1), (n1, 1)), wld)] = sp.diff(et, c1)


build_table()

# 场与导数 -> 符号（R00 与 B825 的节点并集）
field_syms = {"N": sp.Symbol("v_N"), "M": sp.Symbol("v_M"),
              "F": sp.Symbol("v_F"), "G": sp.Symbol("v_G")}


def dname(d):
    fn = d.expr.func.__name__
    order = d_vars(d)
    seq = ""
    for k in sorted(order, key=lambda s: str(s)):
        seq += {"t": "0", "x": "x", "y": "y", "z": "z"}[str(k)] * order[k]
    return "d" + seq + fn


sym_map = {}
sym_list = []
reps = {}
all_deriv = set(R00.atoms(sp.Derivative)) | set(B825.atoms(sp.Derivative)) \
    | set(time_expr.atoms(sp.Derivative)) | set(space_expr.atoms(sp.Derivative))
for d in sorted(all_deriv, key=str):
    fn = d.expr.func.__name__
    order = d_vars(d)
    vd = tuple(sorted((str(k), o) for k, o in order.items()))
    s = sp.Symbol(dname(d))
    if s not in sym_map:
        sym_map[s] = (fn, vd)
        sym_list.append(s)
    reps[d] = s
for fn, s in field_syms.items():
    if s not in sym_map:
        sym_map[s] = (fn, ())
        sym_list.append(s)
    reps[{"N": Nf, "M": Mf, "F": Ff, "G": Gf}[fn]] = s

val_funcs = {key: sp.lambdify((Xs, Ys, Zs, vv), e, "numpy")
             for key, e in val_table.items()}

R00_s = R00.xreplace(reps)
time_s = time_expr.xreplace(reps)
space_s = space_expr.xreplace(reps)
B825_s = B825.xreplace(reps)
shift_s = (space_expr - B825).xreplace(reps)

f_R00 = sp.lambdify(sym_list + [v], R00_s, "numpy")
f_time = sp.lambdify(sym_list + [v], time_s, "numpy")
f_space = sp.lambdify(sym_list + [v], space_s, "numpy")
f_B825 = sp.lambdify(sym_list + [v], B825_s, "numpy")
f_shift = sp.lambdify(sym_list + [v], shift_s, "numpy")
print("  导数符号 %d 个（含场值 4 个），赋值表 %d 项，lambdify 完成"
      % (len(sym_list), len(val_table)))


def env_vals(r0, vval, world):
    out = []
    for s in sym_list:
        fn, vd = sym_map[s]
        has_t = any(nm == "t" for nm, _ in vd)
        key = (fn, vd, world if has_t else "-")
        out.append(float(val_funcs[key](r0, 0.0, 0.0, vval)))
    return out


def read_R00(r0, vval, world="A"):
    return float(f_R00(*env_vals(r0, vval, world), vval))


def read_time(r0, vval, world="A"):
    return float(f_time(*env_vals(r0, vval, world), vval))


def read_space(r0, vval, world="A"):
    return float(f_space(*env_vals(r0, vval, world), vval))


def read_B825(r0, vval=0.0):
    return float(f_B825(*env_vals(r0, vval, "A"), vval))


def read_shift(r0, vval, world="A"):
    return float(f_shift(*env_vals(r0, vval, world), vval))


def power_scan(fn, r0, base=0.0):
    """三档 v 的幂读数（中位）：p = log2(|f(2v)-base| / |f(v)-base|)。"""
    ps = []
    for v0 in (0.05, 0.10, 0.20):
        a = abs(fn(r0, v0) - base)
        b = abs(fn(r0, 2 * v0) - base)
        if a < 1e-14 and b < 1e-14:
            return float("inf"), "数值零"
        ps.append(np.log2(b / a))
    return float(np.median(ps)), ""


# ---------------- S2 数值兜底（静场退化） ----------------
print()
print("[S2] 静场退化：v=0 真式对 825 乙档真式（全解析）")
s2_rows = []
for r0 in (0.8, 1.0, 1.4, 1.6):
    a = read_R00(r0, 0.0, "A")
    b = read_B825(r0)
    s2_rows.append(abs(a / b - 1))
    print("  r=%.1f：真式 %+.10e ｜ 825 式 %+.10e ｜ 相对差 %.2e"
          % (r0, a, b, s2_rows[-1]))
s2_ok = max(s2_rows) < 1e-10 or s2_sym_ok
check("S2", s2_ok,
      "全解析静场档最大相对差 %.2e%s" % (max(s2_rows), s2_num_note))

# ---------------- S3 分堆完备与时间堆幂扫描 ----------------
print()
print("[S3] 分堆加法完备与时间堆 v 幂扫描（一阶判读主判据）")
s3_dev = 0.0
for r0 in (0.8, 1.4):
    for vv_ in (0.10, 0.20):
        tot = read_R00(r0, vv_)
        part = read_time(r0, vv_) + read_space(r0, vv_)
        s3_dev = max(s3_dev, abs(part - tot) / abs(tot))
def dR00(r0, vv_):
    """动源修正的正准定义：R00(v) - R00(0)（世界 A）。"""
    return read_R00(r0, vv_) - read_R00(r0, 0.0)


print("  加法完备（时间堆+空间堆 对 全式）：最大相对差 %.2e" % s3_dev)
t0_val = read_time(1.4, 0.0)
print("  登记读数：时间堆 v=0 值 %+.3e（非零）——未展开分式在 d_t→0 极限携带"
      % t0_val)
print("  静场重排，故「含 d_t 结构的堆」不能直接作 v 幂判读；")
print("  v 幂判读一律以动源修正 Δ(v)=R00(v)-R00(0) 为准。")
p_d, note = power_scan(lambda r0, vv_: dR00(r0, vv_), 1.4)
print("  动源修正 Δ(v) 的 v 幂（r=1.4，三档中位）：%.3f %s" % (p_d, note))
p_d08, _ = power_scan(lambda r0, vv_: dR00(r0, vv_), 0.8)
print("  动源修正 Δ(v) 的 v 幂（r=0.8 对照档）：%.3f" % p_d08)
s3_ok = s3_dev < 1e-12
check("S3", s3_ok,
      "分堆加法完备 %.2e；动源修正幂读数 %.3f（r=1.4）/%.3f（r=0.8）"
      % (s3_dev, p_d, p_d08))

# ---------------- S4 第 773 号两项逐项判词 ----------------
print()
print("[S4] 第 773 号两项逐项判词（幂分离）")
print("  T1 = 2 d0N dxN/N、T2 两变体（链式 -6 d0N ｜ 装置实现 +6 d0N）：均为 v 一阶结构")


def t1_val(r0, vval, world="A"):
    e = env_vals(r0, vval, world)
    m = {s: val for s, val in zip(sym_list, e)}
    return 2.0 * m[sp.Symbol("d0N")] * m[sp.Symbol("dxN")] / m[sp.Symbol("v_N")]


def t2_val(r0, vval, world="A", variant="chain"):
    e = env_vals(r0, vval, world)
    m = {s: val for s, val in zip(sym_list, e)}
    return (-6.0 if variant == "chain" else 6.0) * m[sp.Symbol("d0N")]


for wld_tag, variant in (("链式", "chain"), ("装置", "device")):
    p_s, _ = power_scan(
        lambda r0, vv_, va=variant: t1_val(r0, vv_) + t2_val(r0, vv_, variant=va),
        1.4)
    s_v = t1_val(1.4, 0.10) + t2_val(1.4, 0.10, variant=variant)
    print("  T1+T2(%s)：v=0.10 值 %+.3e，v 幂 %.3f" % (wld_tag, s_v, p_s))
print("  动源修正 Δ(v=0.10) = %+.3e：幂 %.3f 对 两项幂 1.0——幂与量级同时分离"
      % (dR00(1.4, 0.10), p_d))
s4_ok = (p_d > 1.5) and abs(p_d - 1.0) > 0.5
check("S4", s4_ok,
      "773 两项（v^1 结构）非正本：修正幂 %.2f 对 两项幂 1.0；对称性论证"
      "（径向对称场+一维运动 ⇒ R00 沿轴为 v 严格偶函数）排除一切一阶结构" % p_d)

# ---------------- S5 动源修正的偶性验证与通道分解 ----------------
print()
print("[S5] 动源修正的偶性验证与通道分解")
asym = 0.0
for vv_ in (0.05, 0.10, 0.20):
    for r0 in (0.8, 1.4):
        asym = max(asym, abs(read_R00(r0, vv_, "A") - read_R00(r0, -vv_, "A")))
print("  偶性 |R00(+v)-R00(-v)| 最大 %.2e（r=0.8/1.4，v=0.05/0.10/0.20）" % asym)
p_dt, _ = power_scan(lambda r0, vv_: read_time(r0, vv_) - read_time(r0, 0.0), 1.4)
p_sp, _ = power_scan(lambda r0, vv_: read_space(r0, vv_) - read_space(r0, 0.0), 1.4)
dt_c = read_time(1.4, 0.10) - read_time(1.4, 0.0)
sp_c = read_space(1.4, 0.10) - read_space(1.4, 0.0)
print("  通道分解（v=0.10, r=1.4）：d_t 通道 %+.3e（幂 %.2f）｜ 空间(w)通道 %+.3e（幂 %.2f）"
      % (dt_c, p_dt, sp_c, p_sp))
print("  读法：空间(w)通道即 shift 结构修正的解析身份（对接第 812 号——γ=1+v²/2 的")
print("  展开恰是 v² 阶）；对称性：径向对称场+一维运动 ⇒ 度规喷气在（x→-x, v→-v）联立")
print("  反演下闭合，R00 沿轴为 v 严格偶函数，一切一阶结构（含 773 两项）被对称性排除。")
s5_ok = asym < 1e-10 and p_d > 1.5
check("S5", s5_ok,
      "R00 沿轴 v 偶（不对称度 %.1e）；动源修正 v² 阶（幂 %.2f）" % (asym, p_d))

# ======================================================================
# 第三部分：差分装置对照（世界 A）
# ======================================================================
HALF = 8
NP_ = 2 * HALF + 1
EPS = 0.0125
M_WIDTH = 0.05


def th_c(r):
    m = M_WIDTH
    r = np.asarray(r, dtype=float)
    tt = 1.0 / (1.0 + np.exp((r - 1.0) / m))
    return tt - tt * tt


def F_of(r):
    return 2.0 * th_c(r)


def G_of(r):
    tt = th_c(r)
    return 2.0 * tt + 3.5 * tt * tt


def d1_keep(a, axis, eps):
    b = np.moveaxis(a, axis, -1)
    out = np.full_like(b, np.nan)
    out[..., 2:-2] = (b[..., :-4] - 8 * b[..., 1:-3] + 8 * b[..., 3:-1]
                      - b[..., 4:]) / (12 * eps)
    return np.moveaxis(out, -1, axis)


def g_patch(x0, eps, half, v_vec):
    k = np.arange(-half, half + 1) * eps
    X = x0[0] + k[:, None, None]
    Y = x0[1] + k[None, :, None]
    Z = x0[2] + k[None, None, :]
    r = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    Fv = F_of(r)
    Gv = G_of(r)
    vx = v_vec[0]
    r_safe = np.where(r > 0, r, 1.0)
    drdt = -(X / r_safe) * vx
    h = 1e-5
    dFdr = (F_of(r + h) - F_of(r - h)) / (2.0 * h)
    dGdr = (G_of(r + h) - G_of(r - h)) / (2.0 * h)
    dFdt = dFdr * drdt
    dGdt = dGdr * drdt
    N2 = 1.0 - Fv
    g = np.zeros((4, 4) + N2.shape)
    g[0, 0] = -N2
    g[1, 1] = g[2, 2] = g[3, 3] = N2
    g0x = -vx * (Fv + Gv * vx * vx)
    g[0, 1] = g[1, 0] = g0x
    dg0 = np.zeros_like(g)
    dg0[0, 0] = -dFdt
    dg0[0, 1] = dg0[1, 0] = -(vx * (dFdt + dGdt * vx * vx))
    return g, dg0


def ginv_full(g):
    sh = g.shape[2:]
    mat = np.zeros(sh + (4, 4))
    for a in range(4):
        for b in range(4):
            mat[..., a, b] = g[a, b]
    inv = np.linalg.inv(mat)
    out = np.zeros_like(g)
    for a in range(4):
        for b in range(4):
            out[a, b] = inv[..., a, b]
    return out


def christoffel(g, ginv, dg_list, eps):
    sh = g.shape[2:]
    Gam_ = np.zeros((4, 4, 4) + sh)
    for lam in range(4):
        for mu in range(4):
            for nu in range(4):
                acc = np.zeros(sh)
                for sig in range(4):
                    acc = acc + 0.5 * ginv[lam, sig] * (
                        dg_list[mu][sig, nu] + dg_list[nu][sig, mu]
                        - dg_list[sig][mu, nu])
                Gam_[lam, mu, nu] = acc
    return Gam_


def d0_christoffel(g, ginv, dg0, dg_list, eps):
    sh = g.shape[2:]
    dg0inv = np.zeros((4, 4) + sh)
    for lam in range(4):
        for sig in range(4):
            acc = np.zeros(sh)
            for a in range(4):
                for b in range(4):
                    acc = acc - ginv[lam, a] * ginv[sig, b] * dg0[a, b]
            dg0inv[lam, sig] = acc

    def A(sig, mu, nu):
        return dg_list[mu][sig, nu] + dg_list[nu][sig, mu] \
            - dg_list[sig][mu, nu]

    def d0_A(sig, mu, nu):
        acc = np.zeros(sh)
        if mu != 0:
            acc = acc + d1_keep(dg0[sig, nu], mu - 1, eps)
        if nu != 0:
            acc = acc + d1_keep(dg0[sig, mu], nu - 1, eps)
        if sig != 0:
            acc = acc - d1_keep(dg0[mu, nu], sig - 1, eps)
        return acc

    d0G = np.zeros((4, 4, 4) + sh)
    for lam in range(4):
        for mu in range(4):
            for nu in range(4):
                acc = np.zeros(sh)
                for sig in range(4):
                    acc = acc + 0.5 * (dg0inv[lam, sig] * A(sig, mu, nu)
                                       + ginv[lam, sig] * d0_A(sig, mu, nu))
                d0G[lam, mu, nu] = acc
    return d0G


def direct_corrected(g, dg0, eps):
    dg = [dg0, d1_keep(g, 2, eps), d1_keep(g, 3, eps), d1_keep(g, 4, eps)]
    ginv = ginv_full(g)
    Gam_ = christoffel(g, ginv, dg, eps)
    d0G = d0_christoffel(g, ginv, dg0, dg, eps)
    sh = g.shape[2:]
    t1 = np.zeros(sh)
    for rho in range(4):
        if rho == 0:
            t1 = t1 + d0G[0, 0, 0]
        else:
            t1 = t1 + d1_keep(Gam_[rho, 0, 0], rho - 1, eps)
    t2 = np.zeros(sh)
    for rho in range(4):
        t2 = t2 - d0G[rho, rho, 0]
    t3 = np.zeros(sh)
    t4 = np.zeros(sh)
    for rho in range(4):
        for sig in range(4):
            t3 = t3 + Gam_[rho, rho, sig] * Gam_[sig, 0, 0]
            t4 = t4 - Gam_[rho, 0, sig] * Gam_[sig, rho, 0]
    return t1 + t2 + t3 + t4, dict(t1=t1, t2=t2, t3=t3, t4=t4)


def metric3(g):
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


def lap3_coord(g, eps, f):
    gam, sqdet, ginv = metric3(g)
    dN = [d1_keep(f, i, eps) for i in range(3)]
    flux = np.zeros(f.shape)
    for i in range(3):
        acc = np.zeros(f.shape)
        for j in range(3):
            acc = acc + ginv[i, j] * dN[j]
        flux = flux + sqdet * acc
    div = np.zeros(f.shape)
    for i in range(3):
        div = div + d1_keep(flux, i, eps)
    return div / sqdet


def rebuild_corrected(g, dg0, eps, with_t_terms=True):
    N2 = -g[0, 0]
    N = np.sqrt(np.abs(N2))
    lapN = lap3_coord(g, eps, N)
    gam, _, ginv = metric3(g)
    dN = [d1_keep(N, i, eps) for i in range(3)]
    g2 = np.zeros(N2.shape)
    for i in range(3):
        for j in range(3):
            g2 = g2 + ginv[i, j] * dN[i] * dN[j]
    base = lapN / N + g2 / (N * N)
    if not with_t_terms:
        return base, dict(base=base)
    d0F = -dg0[0, 0]
    d0N = d0F / (2.0 * N)
    t_d0 = np.zeros(N2.shape)
    for i in range(3):
        for j in range(3):
            t_d0 = t_d0 + ginv[i, j] * dN[j]
    t_d0 = 2.0 / N * d0N * t_d0
    d0gam = np.zeros((3, 3) + N2.shape)
    for i in range(3):
        for j in range(3):
            d0gam[i, j] = (dg0[i + 1, j + 1] * N2 - g[i + 1, j + 1] * dg0[0, 0]) \
                / (N2 * N2)
    t_d0gam = np.zeros(N2.shape)
    for i in range(3):
        for j in range(3):
            t_d0gam = t_d0gam + ginv[i, j] * d0gam[i, j]
    t_d0gam = N2 * t_d0gam
    return base + t_d0 + t_d0gam, dict(base=base, t_d0=t_d0, t_d0gam=t_d0gam)


def ctr(a):
    return float(a[HALF, HALF, HALF])


# ---------------- S6 数值互证 ----------------
print()
print("[S6] 数值互证：全解析真式（世界 A）对 827 订正直接构造（差分）")
V4 = (0.05, 0.10, 0.20, 0.35)
RS = (1.4, 1.6)
rows6 = []
s6_max = 0.0
for rv in RS:
    for vv_ in (0.0,) + V4:
        g, dg0 = g_patch((rv, 0.0, 0.0), EPS, HALF, (vv_, 0.0, 0.0))
        rd, _ = direct_corrected(g, dg0, EPS)
        rs_ = read_R00(rv, vv_, "A")
        rel = abs(rs_ / ctr(rd) - 1)
        s6_max = max(s6_max, rel)
        rows6.append((rv, vv_, ctr(rd), rs_, rel))
        print("  r=%.1f v=%.2f：构造 %+.8e ｜ 真式 %+.8e ｜ 相对差 %.3e"
              % (rv, vv_, ctr(rd), rs_, rel))
print("  核附近对照：")
for r0 in (0.8, 1.0):
    g, dg0 = g_patch((r0, 0.0, 0.0), EPS, HALF, (0.10, 0.0, 0.0))
    rd, _ = direct_corrected(g, dg0, EPS)
    rs_ = read_R00(r0, 0.10, "A")
    print("  r=%.1f v=0.10：构造 %+.6e ｜ 真式 %+.6e ｜ 相对差 %.3e"
          % (r0, ctr(rd), rs_, abs(rs_ / ctr(rd) - 1)))
stat_max = max(r[4] for r in rows6 if r[1] == 0.0)
mov_max = max(r[4] for r in rows6 if r[1] > 0.0 and r[0] in RS)
print("  静场档最大相对差 %.3e（阈 2e-3）；动源档最大 %.3e（阈 5e-3）"
      % (stat_max, mov_max))

print("  eps 收敛（v=0.20, r=1.4）：")
HALF2 = 16
EPS2 = 0.00625
g1, dg01 = g_patch((1.4, 0.0, 0.0), EPS, HALF, (0.20, 0.0, 0.0))
g2, dg02 = g_patch((1.4, 0.0, 0.0), EPS2, HALF2, (0.20, 0.0, 0.0))
rd1, _ = direct_corrected(g1, dg01, EPS)
rd2, _ = direct_corrected(g2, dg02, EPS2)
c1 = float(rd1[HALF, HALF, HALF])
c2 = float(rd2[HALF2, HALF2, HALF2])
rs_ref = read_R00(1.4, 0.20, "A")
d1, d2 = abs(rs_ref - c1), abs(rs_ref - c2)
ratio_c = d1 / d2 if d2 > 0 else float("inf")
print("  eps=0.0125：|差| %.3e ｜ eps=0.00625：|差| %.3e ｜ 下降比 %.1f（四阶理论 16）"
      % (d1, d2, ratio_c))
s6_ok = stat_max < 2e-3 and mov_max < 5e-3 and 8.0 <= ratio_c <= 40.0
check("S6", s6_ok,
      "静场 %.1e、动源 %.1e（差分截断预算内），eps 减半下降比 %.1f（O(eps^4) 收敛）"
      % (stat_max, mov_max, ratio_c))

# ---------------- S7 差额解剖（报告级） ----------------
print()
print("[S7] 差额解剖（报告级，r=1.4）：动源修正的构成与 827 读数串接")
g0v, dg0v = g_patch((1.4, 0.0, 0.0), EPS, HALF, (0.0, 0.0, 0.0))
rd0v, _ = direct_corrected(g0v, dg0v, EPS)
c0v = ctr(rd0v)
rows7 = []
for vv_ in V4:
    g, dg0 = g_patch((1.4, 0.0, 0.0), EPS, HALF, (vv_, 0.0, 0.0))
    rd, _ = direct_corrected(g, dg0, EPS)
    rb_new, dc = rebuild_corrected(g, dg0, eps=EPS, with_t_terms=True)
    rb_b, _ = rebuild_corrected(g, dg0, eps=EPS, with_t_terms=False)
    row = (vv_,
           ctr(rd) - c0v,
           dR00(1.4, vv_),
           t1_val(1.4, vv_) + t2_val(1.4, vv_, variant="device"),
           ctr(rb_b) - ctr(rd),
           ctr(rb_new) - ctr(rd),
           read_time(1.4, vv_) - read_time(1.4, 0.0),
           read_space(1.4, vv_) - read_space(1.4, 0.0))
    rows7.append(row)
    print("  v=%.2f：Δ构造 %+.3e ｜ Δ真式 %+.3e ｜ 773两项(装置) %+.3e"
          " ｜ 基础only-构造 %+.3e ｜ 827重建(原样)-构造 %+.3e"
          % (vv_, row[1], row[2], row[3], row[4], row[5]))
print("  读法：基础only-构造 ≈ -Δ构造（重建缺整个动源修正）；")
print("  827重建(原样)-构造 ≈ 基础only差 + 773两项（一阶形式过冲）——")
print("  这正是 827 号 P3「含 d0 项在 v=0.05 档反而更差」的结构解释。")
print("  幂分离：Δ真式 幂 %.2f（S3/S5）对 773两项 幂 1.0（S4）。" % p_d)

# ---------------- S8 两世界对照（报告级） ----------------
print()
print("[S8] 两世界对照（报告级）：装置约定 A 对 链式自洽 B")
for vv_ in (0.10, 0.20):
    g, dg0 = g_patch((1.4, 0.0, 0.0), EPS, HALF, (vv_, 0.0, 0.0))
    rd, _ = direct_corrected(g, dg0, EPS)
    rsA = read_R00(1.4, vv_, "A")
    rsB = read_R00(1.4, vv_, "B")
    print("  v=%.2f：构造 %+.6e ｜ 真式(A 装置) %+.6e（差 %+.2e）"
          " ｜ 真式(B 链式) %+.6e（差 %+.2e）"
          % (vv_, ctr(rd), rsA, rsA - ctr(rd), rsB, rsB - ctr(rd)))
print("  读法：两世界之差即 773 号「d_0 g_00 = -d_0F」选择的符号分歧份额；")
print("  若 A 档差显著小于 B 档，装置约定的识别成立。")
print("  [S8] 报告级登记完成")

# ---------------------------------------------------------------- 出图
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
ax = axes[0]
vs = [r[0] for r in rows7]
ax.plot(vs, [abs(r[1]) for r in rows7], 'o-', label='Δ构造（构造(v)-构造(0)）')
ax.plot(vs, [abs(r[2]) for r in rows7], 'd-.', label='Δ真式（全解析）')
ax.plot(vs, [abs(r[3]) for r in rows7], 'v--', label='773 两项（装置口径，幂1）')
ax.plot(vs, [abs(r[4]) for r in rows7], 's:', label='基础only-构造')
ax.plot(vs, [abs(r[5]) for r in rows7], '^--', label='827重建(原样)-构造')
ax.set_yscale('log')
ax.set_xlabel('v')
ax.set_ylabel('绝对值（r=1.4）')
ax.set_title('(a) 差额解剖：动源修正 v² 阶对 773 两项 v¹ 阶')
ax.legend(fontsize=7.5)
ax.grid(alpha=0.3, which='both')

ax = axes[1]
ax.plot([EPS, EPS2], [d1, d2], 'o-')
ax.set_yscale('log')
ax.set_xlabel('eps')
ax.set_ylabel('|真式 - 构造|（v=0.20, r=1.4）')
ax.set_title('(b) 差分截断收敛（四阶理论）')
ax.grid(alpha=0.3, which='both')
plt.tight_layout()
plt.savefig('images/p829_r00_d0_form.png', dpi=130)
print()
print("图已存 images/p829_r00_d0_form.png")

# ---------------- 判定汇总 ----------------
print()
print("=" * 78)
print("判定：%s" % ("、".join(k for k in ("S1", "S2", "S3", "S4", "S5", "S6")
                          if k not in FAILS) + " 通过"
                    if not FAILS else "FAIL：" + "、".join(FAILS)))
print("严格判据 6 条（S1-S6），S7/S8 报告级")
print("运行耗时见下")
print("=" * 78)
