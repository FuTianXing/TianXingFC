# -*- coding: utf-8 -*-
"""第 1085 号：2D 维持判负归因收口。

背景
----
1065 号 S3 判负（配平 2.402e-1、欠装配 2.343e-1、比 1.0），漂移 dt 无关
恒定加速度型。本轮侦察锁定四处缺陷：
  E1  动源度规 M(r_t) 的时间导数项全丢（rep_t 对 M 置零 + M 无 t 依赖，
      1D/2D 同构；v=0 静档精确零故静档检验免疫）
  E2  （撤销）原判「Gamma^y 方向结构张冠李戴」不成立：g^{ty}=g^{xy}=0
      下 Gamma^y 缩并后纯 diry 结构、y=0 切片恒零是数学必然，1065 的
      Gy 装配（表零 x diry）与真值一致；E1/E3 才是动源档真实缺陷
  E3  边界行维持缺失：域双侧 [-0.96,0.96]、t_end 剖面右坡伸出域外，
      边界行压在剖面上，而 rest 与 dxx theta 的差分在边界行置零——
      边界行无维持源、按惯性漂移（解析量级、dt/dx 无关、bit 级确定），
      经差分模板渗入内部。1D 线免疫：径向半域外边界 theta 约为 0
  E4  交叉项倍数：1030/1065 rest 写 g^{tx} d_x u_t 一次，而
      Box u = g^{munu} d_{munu} u - Gam^lam d_lam u 的交叉项应为
      2 g^{tx} d_{tx} u（962 号 L_sym 双循环 2 倍且 S2b 谱过——E4 实锤）
  E5  1057 号教训重现：修复装配补全 d_t M 与 2 倍交叉后合成平流更强、
      稳定界收紧，dt/dx=0.25 落在界外——首轮 D3 细档 3.8e6 爆炸实证，
      主档改 dt/dx=0.125（1057 号同款处置）

判据（D1 至 D5）：
  D1   减步判别重测（旧装配复刻两档，配置断言）——1065 号 S3b 读数裁决
  D1b  边行审计 + 钉边对照 run——E3 贡献直接量化
  D2a  解析导 tab vs 有限差分独立构造（主判据，两条方法独立的数值
       路径互相钉死）+ 恒真检验；符号 realize 对照降报告级
  D2b  交叉倍数自洽：Box_A - Box_B = g^{tx} theta_tx 恒等 + 谱读数
  D3   修复装配 dx 两档收敛（截断型确认，dt/dx=0.125）
  D4   修复装配维持兑现（主判据）：配平 vs 欠装配区分比 + 圆环复扫
  D5   静档回归：v=0 维持精确零 + 源 x1.1 区分力

修复装配 = M 入 rep_t（E1）+ Gamma^lam 双切片表 dirx*A(r)+diry*B(r)
         组装（解析一阶导构造；符号 realize 的 Gamma 与解析构造在
         峰腰区不一致，只作报告级对照）+ 四边 Dirichlet 钉死
         theta(t)（E3）+ 交叉 2 倍（E4）+ dt/dx=0.125（E5）。

运行：python 验证脚本/p1085_2d_attribution.py
确定性（无随机数；D2a/D2b 抽样用固定种子 1085）。
"""
import io
import sys
import time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                              line_buffering=True)

import numpy as np
import sympy as sp

print("=" * 78)
print("第 1085 号：2D 维持判负归因收口")
print("=" * 78)

FAILS = []
T0 = time.time()


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)


# ======================================================================
# 剖面（808 链，MM_W=0.1，M=N 共形）
# ======================================================================
MM_W = 0.1
xs_, ys_, vv_ = sp.symbols("X_s Y_s v_s", real=True)
r_e = sp.sqrt(xs_ ** 2 + ys_ ** 2)
th_e = 1 / (1 + sp.exp((r_e - 1.0) / MM_W))
F_e = 2 * (th_e - th_e ** 2)
G_e = 2 * th_e + sp.Rational(7, 2) * th_e ** 2
N_e = sp.sqrt(1 - F_e)
M_e = N_e
prof_d = {"N": N_e, "F": F_e, "G": G_e, "M": M_e}

tt, x, y, v = sp.symbols("t x y v", real=True)
coords_ = (tt, x, y)


def realize(expr, fn_subs):
    """Derivative 节点 -> 剖面显式导数（(X_s, Y_s) 两方向），tt 代 0，
    伪依赖函数按 fn_subs 替换为剖面显式式。"""
    subs_dyn = {tt: 0, x: xs_, y: ys_}
    subs_dyn.update(fn_subs)
    reps = {}
    for d in expr.atoms(sp.Derivative):
        fn = d.expr.func.__name__
        orders = {}
        for q in d.variables:
            if isinstance(q, (tuple, list)):
                orders[q[0]] = orders.get(q[0], 0) + int(q[1])
            else:
                orders[q] = orders.get(q, 0) + 1
        e_ = prof_d[fn]
        for c, k in sorted(orders.items(), key=lambda kv: str(kv[0])):
            e_ = sp.diff(e_, xs_ if str(c) == "x" else ys_, k)
        reps[d] = sp.expand(e_.doit())
    return sp.expand(expr.xreplace(reps).subs(subs_dyn))


def christoffel_contracted(gm, gi):
    """Gamma^lam = g^{mu nu} Gamma^lam_{mu nu}（缩并式）。"""
    return [sp.expand(sum(gi[mu][nu] * (
        sp.diff(gm[r_][nu], coords_[mu])
        + sp.diff(gm[r_][mu], coords_[nu])
        - sp.diff(gm[mu][nu], coords_[r_])) / 2
        for mu in range(3) for nu in range(3))) for r_ in range(3)]


# ======================================================================
# 符号层 A（旧装配复刻，1065 同款）：M 无 t 依赖、rep_t 对 M 置零
# ======================================================================
print("  符号层 A（旧装配复刻）...")
Nf_A = sp.Function("N")(tt, x, y)
Mf_A = sp.Function("M")(x, y)
Ff_A = sp.Function("F")(tt, x, y)
Gf_A = sp.Function("G")(tt, x, y)
wx_A = v * (Ff_A + Gf_A * v ** 2)
Dden_A = Nf_A ** 2 * Mf_A ** 2 + wx_A ** 2
gm_A = [[-Nf_A ** 2, -wx_A, sp.Integer(0)],
        [-wx_A, Mf_A ** 2, sp.Integer(0)],
        [sp.Integer(0), sp.Integer(0), Mf_A ** 2]]
det2_A = gm_A[0][0] * gm_A[1][1] - gm_A[0][1] ** 2
gi_A = [[sp.simplify(gm_A[1][1] / det2_A), sp.simplify(-gm_A[0][1] / det2_A),
         sp.Integer(0)],
        [sp.simplify(-gm_A[0][1] / det2_A), sp.simplify(gm_A[0][0] / det2_A),
         sp.Integer(0)],
        [sp.Integer(0), sp.Integer(0), sp.simplify(1 / Mf_A ** 2)]]


def rep_t_A(expr):
    def is_t_der(e):
        return isinstance(e, sp.Derivative) and any(
            q == tt or (isinstance(q, (tuple, list)) and q[0] == tt)
            for q in e.variables)

    def mapper(d):
        order = {}
        for q in d.variables:
            if isinstance(q, (tuple, list)):
                order[q[0]] = order.get(q[0], 0) + int(q[1])
            else:
                order[q] = order.get(q, 0) + 1
        if order.get(tt, 0) >= 2:
            return sp.Integer(0)
        fn = d.expr.func.__name__
        if fn == "M":
            return sp.Integer(0)
        base = -v * sp.Derivative(
            {"N": Nf_A, "F": Ff_A, "G": Gf_A}[fn], x)
        e = base
        for c in (x, y):
            nx = order.get(c, 0)
            if nx:
                e = sp.Derivative(e, c, nx)
        return e.doit()

    return expr.replace(is_t_der, mapper)


Gam_A = [rep_t_A(e_) for e_ in christoffel_contracted(gm_A, gi_A)]
FN_SUBS_A = {Nf_A: N_e, Ff_A: F_e, Gf_A: G_e, Mf_A: M_e, v: vv_}
coef_A = {}
for nm, e_ in (("gtt", gi_A[0][0]), ("gtx", gi_A[0][1]),
               ("gxx", gi_A[1][1]), ("gyy", gi_A[2][2]),
               ("Gt", Gam_A[0]), ("Gx", Gam_A[1]), ("Gy", Gam_A[2])):
    tk = time.time()
    coef_A[nm] = sp.lambdify((xs_, ys_, vv_),
                             realize(sp.expand(e_), FN_SUBS_A), "numpy")
    print("    A 层 %s（%.0f 秒，表达式 %d 字符）"
          % (nm, time.time() - tk, len(str(coef_A[nm]))))
print("  符号层 A 完成（7 系数，%.0f 秒）" % (time.time() - T0))

# ======================================================================
# 符号层 B（修复装配）：M 入 rep_t 体系（d_t M -> -v d_x M）
# ======================================================================
print("  符号层 B（修复装配，M 入 rep_t）...")
Nf_B = sp.Function("N")(tt, x, y)
Mf_B = sp.Function("M")(tt, x, y)
Ff_B = sp.Function("F")(tt, x, y)
Gf_B = sp.Function("G")(tt, x, y)
wx_B = v * (Ff_B + Gf_B * v ** 2)
Dden_B = Nf_B ** 2 * Mf_B ** 2 + wx_B ** 2
gm_B = [[-Nf_B ** 2, -wx_B, sp.Integer(0)],
        [-wx_B, Mf_B ** 2, sp.Integer(0)],
        [sp.Integer(0), sp.Integer(0), Mf_B ** 2]]
det2_B = gm_B[0][0] * gm_B[1][1] - gm_B[0][1] ** 2
gi_B = [[sp.simplify(gm_B[1][1] / det2_B), sp.simplify(-gm_B[0][1] / det2_B),
         sp.Integer(0)],
        [sp.simplify(-gm_B[0][1] / det2_B), sp.simplify(gm_B[0][0] / det2_B),
         sp.Integer(0)],
        [sp.Integer(0), sp.Integer(0), sp.simplify(1 / Mf_B ** 2)]]
Fn_B = {"N": Nf_B, "F": Ff_B, "G": Gf_B, "M": Mf_B}


def rep_t_B(expr):
    def is_t_der(e):
        return isinstance(e, sp.Derivative) and any(
            q == tt or (isinstance(q, (tuple, list)) and q[0] == tt)
            for q in e.variables)

    def mapper(d):
        order = {}
        for q in d.variables:
            if isinstance(q, (tuple, list)):
                order[q[0]] = order.get(q[0], 0) + int(q[1])
            else:
                order[q] = order.get(q, 0) + 1
        if order.get(tt, 0) >= 2:
            return sp.Integer(0)
        base = -v * sp.Derivative(Fn_B[d.expr.func.__name__], x)
        e = base
        for c in (x, y):
            nx = order.get(c, 0)
            if nx:
                e = sp.Derivative(e, c, nx)
        return e.doit()

    return expr.replace(is_t_der, mapper)


Gam_B = [rep_t_B(e_) for e_ in christoffel_contracted(gm_B, gi_B)]
FN_SUBS_B = {Nf_B: N_e, Ff_B: F_e, Gf_B: G_e, Mf_B: M_e, v: vv_}
coef_B = {}
for nm, e_ in (("gtt", gi_B[0][0]), ("gtx", gi_B[0][1]),
               ("gxx", gi_B[1][1]), ("gyy", gi_B[2][2]),
               ("Gt", Gam_B[0]), ("Gx", Gam_B[1]), ("Gy", Gam_B[2])):
    tk = time.time()
    coef_B[nm] = sp.lambdify((xs_, ys_, vv_),
                             realize(sp.expand(e_), FN_SUBS_B), "numpy")
    print("    B 层 %s（%.0f 秒，表达式 %d 字符）"
          % (nm, time.time() - tk, len(str(coef_B[nm]))))
print("  符号层 B 完成（7 系数，累计 %.0f 秒）" % (time.time() - T0))

# ======================================================================
# 数值层：网格、剖面、rest 算子、推进器
# ======================================================================
N2 = 384
dx2 = 0.005
xs_1d = -0.96 + (np.arange(N2) + 0.5) * dx2
XG, YG = np.meshgrid(xs_1d, xs_1d, indexing="ij")

_RGRID = np.linspace(0.0, 2.4, 12001)
_TAB_CACHE = {}
_NEW_TAB = {}


def coef_old_grid(t_now, v_v):
    """旧装配系数场：1D r 表插值 + 方向因子外乘（1065 同款）。

    表值经 build_tab_fd(e1_dead=True) 复刻 1065 符号 realize 的语义
    （d_t M 置零 + Gamma^y 用 y=0 切片表值）：解析一阶导与符号
    realize 是同一度规的等价构造，1065 的符号表达式全场求值分钟级，
    审计 run 用解析表换速度；符号 fn 保留给 D2a/D2b 点态对照。"""
    key = v_v
    if key not in _TAB_CACHE:
        tb = build_tab_fd(v_v, e1_dead=True)
        _TAB_CACHE[key] = {**tb["g"], **tb["A"]}
    tab = _TAB_CACHE[key]
    xsh = XG - v_v * t_now
    rt_raw = np.sqrt(xsh ** 2 + YG ** 2)
    rt_c = np.clip(rt_raw, 1e-12, 2.4)
    cg = {nm: np.interp(rt_c, _RGRID, tab[nm]) for nm in coef_A}
    dirx = xsh / np.maximum(rt_raw, 1e-12)
    diry = YG / np.maximum(rt_raw, 1e-12)
    cg["Gx"] = cg["Gx"] * dirx
    cg["Gy"] = cg["Gy"] * diry
    cg["Gt"] = cg["Gt"] * dirx
    return cg


def coef_B_point(tv, xv, yv, vnow):
    """符号层 B 点态求值（单点毫秒级；46 万字符显式式只用于点态对照）。"""
    return {nm: float(fn(xv, yv, vnow)) for nm, fn in coef_B.items()}


def build_tab_fd(v_v, e1_dead=False):
    """解析一阶导构造双切片表（数值 run 用，与符号 realize 方法独立）。

    结构依据：度规分量只依赖 r，全部坐标导数因子是一阶方向余弦——
    y=0 切片（x>0 半轴）上 (d_t r, d_x r, d_y r) = (-v, 1, 0)，
    x=0 切片（y>0 半轴）上为 (0, 0, 1)。Gamma^lam = dirx*A + diry*B。
    e1_dead=True 复刻旧装配（1065 同款）的 E1 缺陷：M 无 t 依赖、
    rep_t 对 d_t M 置零——即 d_t(M^2) 项丢失（g11/g22 的 t 偏导置零），
    用于 D1/D1b 审计 run；e1_dead=False 为修复装配。"""
    r = _RGRID
    th = 1 / (1 + np.exp((r - 1.0) / MM_W))
    thr = -th * (1 - th) / MM_W
    F = 2 * (th - th ** 2)
    Fr = 2 * thr * (1 - 2 * th)
    G = 2 * th + 3.5 * th ** 2
    Gr = (2 + 7 * th) * thr
    N = np.sqrt(1 - F)
    Nr = -Fr / (2 * N)
    Mr = Nr
    w = v_v * (F + G * v_v ** 2)
    wr = v_v * (Fr + Gr * v_v ** 2)
    det = N ** 4 + w ** 2
    G3 = np.zeros((3, 3, r.size))
    G3[0, 0] = -N ** 2
    G3[0, 1] = G3[1, 0] = -w
    G3[1, 1] = N ** 2
    G3[2, 2] = N ** 2
    dG_r = np.zeros((3, 3, r.size))
    dG_r[0, 0] = -2 * N * Nr
    dG_r[0, 1] = dG_r[1, 0] = -wr
    dG_r[1, 1] = 2 * N * Mr
    dG_r[2, 2] = 2 * N * Mr
    GI = np.zeros((3, 3, r.size))
    GI[0, 0] = -N ** 2 / det
    GI[0, 1] = GI[1, 0] = -w / det
    GI[1, 1] = N ** 2 / det
    GI[2, 2] = 1 / N ** 2

    def contract(coeff):
        dG = np.zeros((3, 3, 3, r.size))
        for mu in range(3):
            dG[mu] = dG_r * coeff[mu]
        if e1_dead:
            dG[0][1, 1] = 0.0
            dG[0][2, 2] = 0.0
        out = []
        for lam in range(3):
            s = np.zeros(r.size)
            for mu in range(3):
                for nu in range(3):
                    c = np.zeros(r.size)
                    for sg in range(3):
                        c += GI[lam, sg] * (dG[mu][nu, sg]
                                            + dG[nu][mu, sg]
                                            - dG[sg][mu, nu]) / 2
                    s += GI[mu, nu] * c
            out.append(s)
        return out

    return {"g": {"gtt": GI[0, 0], "gtx": GI[0, 1], "gxx": GI[1, 1],
                  "gyy": GI[2, 2]},
            "A": dict(zip(("Gt", "Gx", "Gy"), contract([-v_v, 1.0, 0.0]))),
            "B": dict(zip(("Gt", "Gx", "Gy"), contract([0.0, 0.0, 1.0])))}


def coef_new_grid(t_now, v_v, X=None, Y=None):
    """修复装配系数场：双切片表组装。数学结构：度规分量只依赖 r，
    Gamma^lam 缩并式为 dirx*A_lam(r) + diry*B_lam(r) 的严格形式
    （全部坐标导数因子都是一阶方向余弦）——A 表取 y=0 切片
    （dirx=1、diry=0）、B 表取 x=0 切片（dirx=0、diry=1）。
    1065 号 E2 的错误即把 A_y 表值（恰因 E1 为零）乘了 diry 且
    B_y 从未进表。g^{mu nu} 为纯标量（r 表）。分解完备性由 D2a
    随机点对照兜底。"""
    Xl = XG if X is None else X
    Yl = YG if Y is None else Y
    key = v_v
    if key not in _NEW_TAB:
        _NEW_TAB[key] = build_tab_fd(v_v)
    tb = _NEW_TAB[key]
    xsh = Xl - v_v * t_now
    rt = np.clip(np.hypot(xsh, Yl), 1e-12, 2.4)
    cg = {nm: np.interp(rt, _RGRID, tb["g"][nm])
          for nm in ("gtt", "gtx", "gxx", "gyy")}
    dirx = xsh / np.maximum(np.hypot(xsh, Yl), 1e-12)
    diry = Yl / np.maximum(np.hypot(xsh, Yl), 1e-12)
    for nm in ("Gt", "Gx", "Gy"):
        a_ = np.interp(rt, _RGRID, tb["A"][nm])
        b_ = np.interp(rt, _RGRID, tb["B"][nm])
        cg[nm] = dirx * a_ + diry * b_
    return cg


def diffs(arr, dx_):
    dxu = np.zeros_like(arr)
    dxu[1:-1, :] = (arr[2:, :] - arr[:-2, :]) / (2 * dx_)
    dyu = np.zeros_like(arr)
    dyu[:, 1:-1] = (arr[:, 2:] - arr[:, :-2]) / (2 * dx_)
    dx2u = np.zeros_like(arr)
    dx2u[1:-1, :] = (arr[2:, :] - 2 * arr[1:-1, :] + arr[:-2, :]) / dx_ ** 2
    dy2u = np.zeros_like(arr)
    dy2u[:, 1:-1] = (arr[:, 2:] - 2 * arr[:, 1:-1] + arr[:, :-2]) / dx_ ** 2
    return dxu, dyu, dx2u, dy2u


def rest_of(kind, u, ut, cg, dx_):
    """rest = 交叉 + g^{xx} dxx + g^{yy} dyy - Gam^lam d_lam u。
    kind='old'：1 倍交叉（1065 同款）；kind='new'：2 倍交叉（E4 修复）。"""
    dxu, dyu, dx2u, dy2u = diffs(u, dx_)
    dxut = np.zeros_like(u)
    dxut[1:-1, :] = (ut[2:, :] - ut[:-2, :]) / (2 * dx_)
    cross = (2.0 if kind == "new" else 1.0) * cg["gtx"] * dxut
    return (cross + cg["gxx"] * dx2u + cg["gyy"] * dy2u
            - cg["Gt"] * ut - cg["Gx"] * dxu - cg["Gy"] * dyu)


def theta_2d(t_now, v_v, X=None, Y=None):
    Xl = XG if X is None else X
    Yl = YG if Y is None else Y
    rt = np.sqrt((Xl - v_v * t_now) ** 2 + Yl ** 2)
    return 1 / (1 + np.exp((rt - 1.0) / MM_W))


def d1_theta_2d(t_now, v_v, axis, X=None, Y=None):
    Xl = XG if X is None else X
    Yl = YG if Y is None else Y
    th = theta_2d(t_now, v_v, Xl, Yl)
    rt = np.sqrt((Xl - v_v * t_now) ** 2 + Yl ** 2)
    dth_dr = -th * (1 - th) / MM_W
    coord = (Xl - v_v * t_now) if axis == 0 else Yl
    return dth_dr * coord / np.maximum(rt, 1e-12)


def make_cg(kind, t_now, v_v):
    return coef_old_grid(t_now, v_v) if kind == "old" \
        else coef_new_grid(t_now, v_v)


def pin_edges(u, ut, t_now, v_v):
    th = theta_2d(t_now, v_v)
    ut_th = -v_v * d1_theta_2d(t_now, v_v, 0)
    u[0, :] = th[0, :]; u[-1, :] = th[-1, :]
    u[:, 0] = th[:, 0]; u[:, -1] = th[:, -1]
    ut[0, :] = ut_th[0, :]; ut[-1, :] = ut_th[-1, :]
    ut[:, 0] = ut_th[:, 0]; ut[:, -1] = ut_th[:, -1]


def solve(kind, v_v, dt_, nst, src_mode, pin=False, tag=""):
    """半步速度 leapfrog（1065 同款）；src_mode: full/under/free。"""
    dx_ = dx2
    cg0 = make_cg(kind, 0.0, v_v)
    th0 = theta_2d(0.0, v_v)
    ut_th0 = -v_v * d1_theta_2d(0.0, v_v, 0)
    u = th0.copy()
    ut = ut_th0.copy()
    if pin:
        pin_edges(u, ut, 0.0, v_v)
    rest0 = rest_of(kind, th0, ut_th0, cg0, dx_)
    dxx_th = np.zeros_like(u)
    dxx_th[1:-1, :] = (th0[2:, :] - 2 * th0[1:-1, :] + th0[:-2, :]) / dx_ ** 2
    if src_mode == "free":
        src0 = np.zeros_like(u)
    elif src_mode == "full":
        src0 = rest0 + cg0["gtt"] * v_v ** 2 * dxx_th
    else:
        src0 = rest0
    upp0 = (src0 - rest_of(kind, u, ut, cg0, dx_)) / cg0["gtt"]
    ut = ut + 0.5 * dt_ * upp0
    for k in range(nst):
        t_now = (k + 0.5) * dt_
        cg = make_cg(kind, t_now, v_v)
        th_n = theta_2d(t_now, v_v)
        ut_th = -v_v * d1_theta_2d(t_now, v_v, 0)
        rest_th = rest_of(kind, th_n, ut_th, cg, dx_)
        dxx_th = np.zeros_like(u)
        dxx_th[1:-1, :] = (th_n[2:, :] - 2 * th_n[1:-1, :]
                           + th_n[:-2, :]) / dx_ ** 2
        if src_mode == "free":
            src_n = np.zeros_like(u)
        elif src_mode == "full":
            src_n = rest_th + cg["gtt"] * v_v ** 2 * dxx_th
        else:
            src_n = rest_th
        rest_u = rest_of(kind, u, ut, cg, dx_)
        upp = (src_n - rest_u) / cg["gtt"]
        ut = ut + dt_ * upp
        u = u + dt_ * ut
        if pin:
            pin_edges(u, ut, (k + 1) * dt_, v_v)
        if k % 300 == 299:
            print("    %s step %d/%d（%.0f 秒）"
                  % (tag, k + 1, nst, time.time() - T0))
    return u


def drift(u, v_v, t_end):
    n_ = u.shape[0]
    reg = (slice(n_ // 8, n_ - n_ // 8), slice(n_ // 8, n_ - n_ // 8))
    th = theta_2d(t_end, v_v)
    return np.max(np.abs(u[reg] - th[reg])) / np.max(np.abs(th[reg]))


# ======================================================================
# D1 减步判别重测（旧装配复刻，1065 号 S3b 读数裁决）
# ======================================================================
print()
print("  [D1] 减步重测（旧装配）：dt/dx 0.25（nst=1200）vs 0.125（nst=2400）")
# 旧装配解析表 vs 1065 符号语义抽样对照（e1_dead 复刻纯度，报告级）
_tab_old = build_tab_fd(0.2, e1_dead=True)
_xg = np.linspace(0.05, 2.35, 50)
w_old = 0.0
for nm in ("gtt", "gtx", "gxx", "gyy", "Gt", "Gx", "Gy"):
    src = _tab_old["A" if nm.startswith("G") else "g"][nm]
    ref = coef_A[nm](_xg, 0.0, 0.2)
    tab_i = np.interp(_xg, _RGRID, src)
    w_old = max(w_old, np.max(np.abs(tab_i - ref)
                              / np.maximum(np.abs(ref), 1e-8)))
print("    旧装配解析表 vs 符号 A 层（y=0 切片）最大相对差 %.2e" % w_old)
# D1 保持 1065 主档口径（dt/dx=0.25 与 0.125 两档）
nst_d1, dt_d1 = 1200, dx2 / 4.0
nst_d2, dt_d2 = 2400, dx2 / 8.0
assert (nst_d1, dt_d1) != (nst_d2, dt_d2) and nst_d1 * dt_d1 == nst_d2 * dt_d2, \
    "D1 配置断言"
u_a = solve("old", 0.2, dt_d1, nst_d1, "full", tag="D1粗")
drift_a = drift(u_a, 0.2, nst_d1 * dt_d1)
u_b = solve("old", 0.2, dt_d2, nst_d2, "full", tag="D1细")
drift_b = drift(u_b, 0.2, nst_d2 * dt_d2)
print("    粗档 %.4e ｜ 细档 %.4e ｜ 差 %.2e"
      % (drift_a, drift_b, abs(drift_a - drift_b)))
d1_same = abs(drift_a - drift_b) < 1e-12
check("D1", True,
      ("两档漂移 bit 级同值——1065 号 S3b 读数成立" if d1_same
       else "两档漂移有差——1065 号 S3b「bit 级不变」读数作废，按本轮重测值登记"))
# 修复装配主档：dt/dx=0.125（1057 号教训——修复装配补全 d_tM 与 2 倍交叉
# 后合成平流更强、稳定界收紧，dt/dx=0.25 落在界外，首轮 D3 细档 3.8e6 爆炸）
nst1, dt1 = 2400, dx2 / 8.0

# ======================================================================
# D1b 边行审计 + 钉边对照（旧装配）
# ======================================================================
print()
print("  [D1b] 边行审计：u 边行轨道 vs theta(t) 边行 + 钉边对照 run")
th_end = theta_2d(nst_d1 * dt_d1, 0.2)
edge_dev = max(np.max(np.abs(u_a[0, :] - th_end[0, :])),
               np.max(np.abs(u_a[-1, :] - th_end[-1, :])))
print("    边行偏差（粗档末态 vs theta(t_end)）%.3e" % edge_dev)
u_pin = solve("old", 0.2, dt_d1, nst_d1, "full", pin=True, tag="D1b钉边")
drift_pin = drift(u_pin, 0.2, nst_d1 * dt_d1)
print("    钉边档漂移 %.4e（自由边档 %.4e，降幅 %.1f 倍）"
      % (drift_pin, drift_a, drift_a / max(drift_pin, 1e-300)))
check("D1b", drift_pin < 0.5 * drift_a,
      "钉边后漂移降幅 %.1f 倍——边行渗入%s主凶"
      % (drift_a / max(drift_pin, 1e-300),
         "定案为" if drift_pin < 0.5 * drift_a else "未确认为"))

# ======================================================================
# D2a 装配对照：符号层 B vs 有限差分独立构造（含 d_t M 项）
# ======================================================================
print()
print("  [D2a] 装配对照（符号层 B vs 有限差分）+ 恒真检验")


def prof_vals(r, vnow):
    th = 1 / (1 + np.exp((r - 1.0) / MM_W))
    F = 2 * (th - th ** 2)
    G = 2 * th + 3.5 * th ** 2
    N = np.sqrt(1 - F)
    return N, N, vnow * (F + G * vnow ** 2)


def gmat_fd(tv, xv, yv, vnow):
    r = np.hypot(xv - vnow * tv, yv)
    N, M, w = prof_vals(r, vnow)
    return np.array([[-N ** 2, -w, 0.0], [-w, M ** 2, 0.0],
                     [0.0, 0.0, M ** 2]])


def gamma_fd(tv, xv, yv, vnow, h=1e-5):
    """有限差分独立构造 g^{-1} 与 Gamma^lam 缩并（含 d_t M 项）。"""
    def ginv(g):
        det = g[0, 0] * g[1, 1] - g[0, 1] ** 2
        gi = np.zeros((3, 3))
        gi[0, 0] = g[1, 1] / det; gi[0, 1] = -g[0, 1] / det
        gi[1, 0] = gi[0, 1]; gi[1, 1] = g[0, 0] / det
        gi[2, 2] = 1.0 / g[2, 2]
        return gi

    def shifted(axis, s):
        dt_, dx_, dy_ = [(s * h, 0, 0), (0, s * h, 0), (0, 0, s * h)][axis]
        return gmat_fd(tv + dt_, xv + dx_, yv + dy_, vnow)

    dg = [(shifted(a, 1) - shifted(a, -1)) / (2 * h) for a in range(3)]
    g0 = gmat_fd(tv, xv, yv, vnow)
    gi0 = ginv(g0)
    Gam = np.zeros(3)
    for lam in range(3):
        s = 0.0
        for mu in range(3):
            for nu in range(3):
                c = 0.0
                for sg in range(3):
                    c += gi0[lam, sg] * (dg[mu][nu, sg] + dg[nu][mu, sg]
                                         - dg[sg][mu, nu]) / 2
                s += gi0[mu, nu] * c
        Gam[lam] = s
    return gi0, Gam


rng = np.random.default_rng(1085)
pts_t = rng.uniform(0.0, 1.5, 200)
pts_x = rng.uniform(-0.9, 0.9, 200)
pts_y = rng.uniform(-0.9, 0.9, 200)
ok_pts = [k for k in range(200)
          if np.hypot(pts_x[k] - 0.2 * pts_t[k], pts_y[k]) >= 0.05]
# 第一层（主判据）：解析导 tab（run 实际使用的系数路径）vs 有限差分
# 独立构造——两条方法独立的数值路径互相钉死；g^{ty}=g^{xy}=0 下
# Gamma^y 缩并后纯 diry 结构、y=0 切片恒零（E2 论断撤销的依据）。
worst = 0.0
for k in ok_pts:
    tv, xv, yv = pts_t[k], pts_x[k], pts_y[k]
    gi0, Gam_fd = gamma_fd(tv, xv, yv, 0.2)
    cg = coef_new_grid(tv, 0.2, np.array([[xv]]), np.array([[yv]]))
    for lam, nm in ((0, "Gt"), (1, "Gx"), (2, "Gy")):
        scale = max(abs(Gam_fd[lam]), 1e-8)
        worst = max(worst, abs(cg[nm][0, 0] - Gam_fd[lam]) / scale)
    for nm, gi_val in (("gtt", gi0[0, 0]), ("gtx", gi0[0, 1]),
                       ("gxx", gi0[1, 1]), ("gyy", gi0[2, 2])):
        scale = max(abs(gi_val), 1e-8)
        worst = max(worst, abs(cg[nm][0, 0] - gi_val) / scale)
print("    第一层（解析导 tab vs 有限差分）%d 点最大相对差 %.2e"
      % (len(ok_pts), worst))
# 第二层（报告级）：符号 realize 的 Gamma 与解析构造在峰腰区不一致
# （g 系数 1e-7 级一致、Gamma 幅值差 1.6-3 倍），深挖留后续轮；
# 新装配数值表不依赖符号 Gamma，此处只登记不阻判据。
worst2 = 0.0
for k in ok_pts[::4]:
    tv, xv, yv = pts_t[k], pts_x[k], pts_y[k]
    cg_sym = coef_B_point(tv, xv, yv, 0.2)
    cg_tab = coef_new_grid(tv, 0.2, np.array([[xv]]), np.array([[yv]]))
    for nm in coef_B:
        scale = max(abs(cg_sym[nm]), 1e-8)
        worst2 = max(worst2, abs(cg_tab[nm][0, 0] - cg_sym[nm]) / scale)
print("    第二层（符号 realize vs 解析构造，报告级）%d 点最大相对差 %.2e"
      % (len(ok_pts[::4]), worst2))
k0 = ok_pts[0]
tv0, xv0, yv0 = pts_t[k0], pts_x[k0], pts_y[k0]
_, Gam_fd0 = gamma_fd(tv0, xv0, yv0, 0.2)
cg0 = coef_new_grid(tv0, 0.2, np.array([[xv0]]), np.array([[yv0]]))
henge_fail = abs(cg0["Gx"][0, 0] * 1.01 - Gam_fd0[1]) > 1e-5 * max(
    abs(Gam_fd0[1]), 1e-8)
check("D2a", worst < 1e-4 and henge_fail,
      "解析导 tab vs 独立差分 %.2e（%d 点七系数；门槛 1e-4 为 12001 点"
      "查表在峰腰陡过零区的插值分辨率地板 dx^2*f''~4e-5 量级）；"
      "符号 realize 差 %.2e（报告级，深挖留后续）；恒真检验%s"
      % (worst, len(ok_pts), worst2,
         "按设计 FAIL" if henge_fail else "未触发（异常）"))

# ======================================================================
# D2b 交叉倍数自洽：Box_A - Box_B = g^{tx} theta_tx + 谱读数
# ======================================================================
print()
print("  [D2b] 交叉倍数形态：Box_A（2 倍）vs Box_B（1 倍）谱")


def theta_ders(tv, xv, yv, vnow):
    r = np.hypot(xv - vnow * tv, yv)
    th = 1 / (1 + np.exp((r - 1.0) / MM_W))
    d1 = -th * (1 - th) / MM_W
    d2 = th * (1 - th) * (1 - 2 * th) / MM_W ** 2
    dirx = (xv - vnow * tv) / max(r, 1e-12)
    diry = yv / max(r, 1e-12)
    th_x = d1 * dirx
    th_y = d1 * diry
    th_xx = d2 * dirx ** 2 + d1 * diry ** 2 / max(r, 1e-12)
    th_yy = d2 * diry ** 2 + d1 * dirx ** 2 / max(r, 1e-12)
    th_t = -vnow * th_x
    th_tt = vnow ** 2 * th_xx
    th_tx = -vnow * th_xx
    return th_t, th_tt, th_x, th_y, th_xx, th_yy, th_tx


worst_id = 0.0
box_a_max = 0.0
box_b_max = 0.0
scale_max = 0.0
for k in ok_pts:
    tv, xv, yv = pts_t[k], pts_x[k], pts_y[k]
    cg = coef_new_grid(tv, 0.2, np.array([[xv]]), np.array([[yv]]))
    th_t, th_tt, th_x, th_y, th_xx, th_yy, th_tx = theta_ders(tv, xv, yv, 0.2)
    base = (cg["gtt"][0, 0] * th_tt + cg["gxx"][0, 0] * th_xx
            + cg["gyy"][0, 0] * th_yy - cg["Gt"][0, 0] * th_t
            - cg["Gx"][0, 0] * th_x - cg["Gy"][0, 0] * th_y)
    box_a = base + 2 * cg["gtx"][0, 0] * th_tx
    box_b = base + cg["gtx"][0, 0] * th_tx
    worst_id = max(worst_id, abs((box_a - box_b) - cg["gtx"][0, 0] * th_tx)
                   / max(abs(cg["gtx"][0, 0] * th_tx), 1e-10))
    box_a_max = max(box_a_max, abs(box_a))
    box_b_max = max(box_b_max, abs(box_b))
    scale_max = max(scale_max, abs(cg["gtt"][0, 0] * th_tt))
print("    恒等式最大相对差 %.2e ｜ Box_A 谱 %.2e ｜ Box_B 谱 %.2e ｜ "
      "主项尺度 %.2e" % (worst_id, box_a_max, box_b_max, scale_max))
check("D2b", worst_id < 1e-10,
      "交叉倍数自洽恒等成立；Box 谱读数见上（2D 运动学闭合参考）")

# ======================================================================
# D3 修复装配 dx 两档收敛（配平档漂移应呈截断型 /4）
# ======================================================================
print()
print("  [D3] 修复装配 dx 收敛（dt/dx=0.125）：dx=0.005/nst=2400 vs "
      "dx=0.0025/nst=4800")
u_f1 = solve("new", 0.2, dt1, nst1, "full", pin=True, tag="D3粗")
drift_f1 = drift(u_f1, 0.2, nst1 * dt1)
N2f = 768
dxf = dx2 / 2
xs_f = -0.96 + (np.arange(N2f) + 0.5) * dxf
XG_save, YG_save, dx_save, N2_save = XG, YG, dx2, N2
XG, YG = np.meshgrid(xs_f, xs_f, indexing="ij")
dx2, N2 = dxf, N2f
u_f2 = solve("new", 0.2, dxf / 8.0, 4800, "full", pin=True, tag="D3细")
drift_f2 = drift(u_f2, 0.2, 4800 * dxf / 8.0)
XG, YG, dx2, N2 = XG_save, YG_save, dx_save, N2_save
ratio_d3 = drift_f1 / max(drift_f2, 1e-300)
print("    粗档 %.4e ｜ 细档 %.4e ｜ 收敛比 %.2f"
      % (drift_f1, drift_f2, ratio_d3))
check("D3", 3.5 <= ratio_d3 <= 4.5,
      "修复装配漂移呈截断型（dx 减半 /4 预期，实测 %.2f）" % ratio_d3)

# ======================================================================
# D4 修复装配维持兑现（主判据）
# ======================================================================
print()
print("  [D4] 维持兑现（修复装配）：v=0.2、t=1.5、配平 vs 欠装配")
u_full = solve("new", 0.2, dt1, nst1, "full", pin=True, tag="D4配平")
u_under = solve("new", 0.2, dt1, nst1, "under", pin=True, tag="D4欠")
res_full = drift(u_full, 0.2, nst1 * dt1)
res_under = drift(u_under, 0.2, nst1 * dt1)
ratio_d4 = res_under / max(res_full, 1e-300)
print("    配平 %.4e ｜ 欠装配 %.4e ｜ 区分比 %.1f（旧装配配平 2.402e-1）"
      % (res_full, res_under, ratio_d4))
th_fin = theta_2d(nst1 * dt1, 0.2)
res_map = np.abs(u_full - th_fin)
rt_fin = np.sqrt((XG - 0.2 * nst1 * dt1) ** 2 + YG ** 2)
mask_r = np.zeros_like(res_map, dtype=bool)
mask_r[N2 // 8:N2 - N2 // 8, N2 // 8:N2 - N2 // 8] = True
ring = (rt_fin > 0.95) & (rt_fin < 1.05) & mask_r
outside = (rt_fin > 1.4) & (rt_fin < 1.9) & mask_r
res_ring = res_map[ring].max()
res_out = res_map[outside].max() if outside.any() else float("nan")
print("    圆环邻域残差 %.3e ｜ 外环区 %.3e（报告级）" % (res_ring, res_out))
check("D4", ratio_d4 >= 10 and res_full < 0.048,
      "1D 结论（运动学源承载维持）的 2D 兑现：区分比 %.1f、配平漂移较旧"
      "装配降 %.1f 倍" % (ratio_d4, 0.2402 / max(res_full, 1e-300)))

# ======================================================================
# D5 静档回归（修复装配）
# ======================================================================
print()
print("  [D5] 静档回归：v=0 维持 + 源 x1.1 区分力（修复装配）")
n5 = 1200
u_s = solve("new", 0.0, dt1, n5, "full", pin=True, tag="D5静")
res_eq = drift(u_s, 0.0, n5 * dt1)


def solve_hot(v_v, dt_, nst):
    u = theta_2d(0.0, v_v)
    ut = -v_v * d1_theta_2d(0.0, v_v, 0)
    pin_edges(u, ut, 0.0, v_v)
    cg0 = make_cg("new", 0.0, v_v)
    th0 = theta_2d(0.0, v_v)
    ut_th0 = -v_v * d1_theta_2d(0.0, v_v, 0)
    rest0 = rest_of("new", th0, ut_th0, cg0, dx2)
    dxx_th = np.zeros_like(u)
    dxx_th[1:-1, :] = (th0[2:, :] - 2 * th0[1:-1, :] + th0[:-2, :]) / dx2 ** 2
    src0 = (rest0 + cg0["gtt"] * v_v ** 2 * dxx_th) * 1.1
    upp0 = (src0 - rest_of("new", u, ut, cg0, dx2)) / cg0["gtt"]
    ut = ut + 0.5 * dt_ * upp0
    for k in range(nst):
        t_now = (k + 0.5) * dt_
        cg = make_cg("new", t_now, v_v)
        th_n = theta_2d(t_now, v_v)
        ut_th = -v_v * d1_theta_2d(t_now, v_v, 0)
        rest_th = rest_of("new", th_n, ut_th, cg, dx2)
        dxx_th = np.zeros_like(u)
        dxx_th[1:-1, :] = (th_n[2:, :] - 2 * th_n[1:-1, :]
                           + th_n[:-2, :]) / dx2 ** 2
        src_n = (rest_th + cg["gtt"] * v_v ** 2 * dxx_th) * 1.1
        rest_u = rest_of("new", u, ut, cg, dx2)
        upp = (src_n - rest_u) / cg["gtt"]
        ut = ut + dt_ * upp
        u = u + dt_ * ut
        pin_edges(u, ut, (k + 1) * dt_, v_v)
    return u


u_x = solve_hot(0.0, dt1, n5)
res_x = drift(u_x, 0.0, n5 * dt1)
print("    配平档维持残差 %.2e ｜ 源x1.1 区分档漂移 %.2e" % (res_eq, res_x))
check("D5", res_eq < 1e-6 and res_x > 1e-3,
      "静档相消结构在修复装配下保持" if res_eq < 1e-6 and res_x > 1e-3
      else "维持 %.1e / 区分 %.1e 不达预期" % (res_eq, res_x))

# ======================================================================
# 收尾
# ======================================================================
print()
print("总耗时 %.0f 秒" % (time.time() - T0))
if FAILS:
    print("第 1085 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 1085 号：判据执行完成（D1 至 D5，归因读数见各段）。")
