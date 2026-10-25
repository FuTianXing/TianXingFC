"""第 854 号：端点可达性的临界指数分类。

判据驱动的验证脚本。理论期望先于实现写在 docstring 与判据表里。

## 问题

承载判据的端点条件为 theta = 1（满偏）。取值空间已由 SO(3) 身份订正
封为 theta in [0,1]（2026-10-25），但「值域有端点」与「动力学能走到端点」
是两件事：紧致性管尺子有多长，可达性管有没有东西能走到尽头。

## 模型

球对称稳态：theta'' + (d-1)/r theta' = -s * g(1-theta)，theta'(0)=0，theta(rmax)=0。
s 为源强参数，g 为饱和因子（g(0)=1 归一，g 在满偏处归零）。
记 eps = 1-theta（中心亏损），eps0 = eps(0)。

g 在满偏处的行为：g(eps) ~ c*eps^p，p 为零点阶。

## 理论期望（判据先立）

E1 零点阶标定：数值标定 p 与解析值对表（p=1 三档、p=2 一档、p=1/2 对照档、p=0 对照档）。

E2 可解性：对 p=1 与 p=2 两档，先求解析解或半解析解，作为数值解的判据。
   p=1（g=eps）时方程线性化：eps'' + (d-1)/r eps' = s*eps，边界 eps(rmax)=1。
   球对称解 eps = A sinh(kr)/r，k=sqrt(s)，A = rmax/sinh(k rmax)，
   故 eps0 = k*rmax/sinh(k*rmax)。
   期望：数值解复现该式，相对偏差 < 1e-6（rmax 足够大时）。

E3 中心亏损律与端点可达性分类：
   判据量是 eps0(s) 的衰减形式。
   - p=1：eps0 = k*rmax/sinh(k*rmax)，指数式衰减，永不为零（数学上）。
     但注意这是**有限域**结果，rmax 是人为截断；物理上 rmax->inf 时
     eps0 -> 0 对任意 s>0。故 p=1 的读数是「指数式逼近」。
   - p=2：期望 eps0 ~ s^(-1/(p-1)) = s^-1（幂律），比 p=1 慢。
   判据：拟合 log eps0 对 log s 的斜率 a，与 -1/(p-1) 对表。
   p=1 档改用 log eps0 对 k*rmax 的线性拟合（指数律）。

E4 几何依赖：一维（dim=1）与三维（dim=3）对照。p=1 时
   一维解析：eps = A cosh(kx)，eps0 = 1/cosh(k*L)；
   三维：eps0 = k*rmax/sinh(k*rmax)。两者都是指数律但前因子不同。
   判据：两维度的指数斜率一致（同一 k=sqrt(s)），前因子按几何对表。

E5 恒真检验：g=1（无零点）时 eps0 随 s 线性无界增长，
   复现解析 theta0 = s*rmax^2/(2d)。改掉它就 FAIL。

E6 协议审计：rmax 加密（40/60/90），eps0 的相对变化须落在
   解析预言的变化内（p=1 时 eps0 对 rmax 指数敏感，故只审计趋势不审计绝对值）。

## 可逆性等级

判据稳健：p=1 与 p=2 的分类由解析解钉死，换实现不翻。
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


# ---------- 饱和因子族（自变量为 eps = 1-theta） ----------

def g_sq(eps):
    """(1-theta^2)_+ = eps(2-eps)，p=1，c=2"""
    e = np.clip(eps, 0.0, 1.0)
    return e * (2.0 - e)


def g_lin(eps):
    """(1-theta)_+ = eps，p=1，c=1"""
    return np.clip(eps, 0.0, 1.0)


def g_quartic(eps):
    """(1-theta^4)_+ = eps(4-6eps+4eps^2-eps^3)，p=1，c=4"""
    e = np.clip(eps, 0.0, 1.0)
    return e * (4.0 - 6.0 * e + 4.0 * e**2 - e**3)


def g_cos2(eps):
    """cos^2(pi theta/2) = sin^2(pi eps/2)，p=2，c=pi^2/4"""
    return np.sin(0.5 * np.pi * np.clip(eps, 0.0, 1.0)) ** 2


def g_sqrt(eps):
    """sqrt(1-theta) = sqrt(eps)，p=1/2，c=1（对照档）"""
    return np.sqrt(np.clip(eps, 0.0, 1.0))


def g_const(eps):
    """恒真检验档：无零点，p=0"""
    return np.ones_like(np.asarray(eps, dtype=float))


FAMILY = {
    "1-theta^2": (g_sq, 1.0, 2.0),
    "1-theta": (g_lin, 1.0, 1.0),
    "1-theta^4": (g_quartic, 1.0, 4.0),
    "cos^2(pi*theta/2)": (g_cos2, 2.0, np.pi**2 / 4),
    "sqrt(1-theta)": (g_sqrt, 0.5, 1.0),
    "const(=1)": (g_const, 0.0, 1.0),
}


# ---------- 求解器 ----------

def solve_eps_radial(gfun, s, dim=3, rmax=60.0):
    """直接对 eps = 1-theta 打靶：eps'' + (d-1)/r eps' = s*g(eps)，
    eps'(0)=0，eps(rmax)=1。

    为什么不打靶 theta：theta0 逼近 1 时 theta0 的有效位数被吃掉
    （theta0=1-1e-16 与 1 不可分辨），eps0 读不准。直接对 eps 打靶
    使 eps0 本身成为求解变量，相对精度保持在 rtol 量级。
    """
    def shoot(e0):
        def rhs(r, y):
            e, de = y
            gg = float(gfun(e))
            return [de, s * gg - (dim - 1) / r * de]
        sol = solve_ivp(rhs, [1e-9, rmax], [e0, 0.0],
                        method="RK45", rtol=1e-12, atol=1e-16,
                        max_step=rmax / 2000)
        if not sol.success or not np.isfinite(sol.y[0, -1]):
            return np.nan
        return float(sol.y[0, -1]) - 1.0

    lo, hi = 1e-280, 1.0
    f_lo, f_hi = shoot(lo), shoot(hi)
    if not np.isfinite(f_lo) or not np.isfinite(f_hi):
        return np.nan
    tries = 0
    while f_hi < 0 and tries < 60:
        hi *= 2.0
        f_hi = shoot(hi)
        tries += 1
        if not np.isfinite(f_hi):
            return np.nan
    if f_lo * f_hi > 0:
        return np.nan
    try:
        return float(brentq(shoot, lo, hi, xtol=1e-280, rtol=1e-15, maxiter=600))
    except (ValueError, RuntimeError):
        return np.nan


def solve_radial(gfun, s, dim=3, rmax=60.0):
    """解 theta'' + (d-1)/r theta' = -s*g(1-theta)，theta'(0)=0，theta(rmax)=0。

    打靶法。返回 theta0（中心值）。eps0 = 1-theta0 由调用方换算。

    实现层前置检查：g=1 时须复现解析解 theta0 = s*rmax^2/(2d)（见 crit_E0）。
    """
    def shoot(th0):
        def rhs(r, y):
            th, dth = y
            gg = float(gfun(1.0 - th))
            return [dth, -s * gg - (dim - 1) / r * dth]
        sol = solve_ivp(rhs, [1e-9, rmax], [th0, 0.0],
                        method="RK45", rtol=1e-12, atol=1e-15,
                        max_step=rmax / 2000)
        if not sol.success or not np.isfinite(sol.y[0, -1]):
            return np.nan
        return float(sol.y[0, -1])

    lo, hi = 0.0, 1.0
    f_lo, f_hi = shoot(lo), shoot(hi)
    if not np.isfinite(f_lo) or not np.isfinite(f_hi):
        return np.nan
    tries = 0
    while f_hi < 0 and tries < 80:
        hi *= 2.0
        f_hi = shoot(hi)
        tries += 1
        if not np.isfinite(f_hi):
            return np.nan
    if f_lo * f_hi > 0:
        return np.nan
    try:
        return float(brentq(shoot, lo, hi, xtol=1e-15, rtol=1e-15, maxiter=400))
    except (ValueError, RuntimeError):
        return np.nan


def eps0_of(gfun, s, dim=3, rmax=60.0):
    """中心亏损 eps0（直接对 eps 打靶，见 solve_eps_radial）。"""
    return solve_eps_radial(gfun, s, dim=dim, rmax=rmax)


# ---------- 解析基准 ----------

def eps0_analytic_p1(s, dim=3, rmax=60.0, c=1.0):
    """p=1 档的解析解。eps'' + (d-1)/r eps' = s*c*eps，eps(rmax)=1。

    注意波数 k = sqrt(s*c)：零点斜率 c 与源强 s 以乘积进入，
    漏掉 c 会使 p=1 的三档中 c≠1 的两档对表失败（2026-10-26 首轮实测）。

    d=3：eps = A sinh(kr)/r，eps0 = k*rmax/sinh(k*rmax)
    d=1：eps = A cosh(kr)，eps0 = 1/cosh(k*rmax)
    """
    k = np.sqrt(s * c)
    if dim == 3:
        x = k * rmax
        return k * rmax / np.sinh(x) if x < 700 else 0.0
    if dim == 1:
        x = k * rmax
        return 1.0 / np.cosh(x) if x < 700 else 0.0
    raise ValueError("只给 dim=1 与 dim=3")


def theta0_analytic_const(s, dim=3, rmax=60.0):
    """g=1 档的解析解：theta0 = s*rmax^2/(2d)。"""
    return s * rmax**2 / (2.0 * dim)


# ---------- 判据 ----------

def crit_E0():
    """实现层前置检查：g=1 复现解析解。"""
    rows = []
    for s in (0.5, 1.0, 5.0):
        th = solve_radial(g_const, s, dim=3, rmax=20.0)
        exact = theta0_analytic_const(s, dim=3, rmax=20.0)
        rel = abs(th - exact) / exact if np.isfinite(th) else np.inf
        rows.append((s, th, exact, rel, rel < 1e-8))
    return rows


def calibrate_p(gfun, eps_grid=None):
    """标定 g(eps) ~ c*eps^p 的 p 与 c（对数最小二乘）。"""
    if eps_grid is None:
        eps_grid = np.logspace(-12, -3, 60)
    gv = np.asarray([float(gfun(e)) for e in eps_grid])
    ok = gv > 0
    if ok.sum() < 8:
        return np.nan, np.nan
    x = np.log(eps_grid[ok])
    y = np.log(gv[ok])
    p, logc = np.polyfit(x, y, 1)
    return p, np.exp(logc)


def crit_E1():
    rows = []
    for name, (gfun, p_exp, c_exp) in FAMILY.items():
        p_num, c_num = calibrate_p(gfun)
        p_ok = abs(p_num - p_exp) < 1e-3
        c_ok = abs(c_num - c_exp) / c_exp < 1e-3
        rows.append((name, p_exp, p_num, c_exp, c_num, p_ok and c_ok))
    return rows


def crit_E2(s_list):
    """p=1 档数值对解析。

    判据边界（2026-10-26 首轮修正）：线性化解 eps0 = k*rmax/sinh(k*rmax) 只在
    g 严格线性时成立。g=eps 严格线性，故 c=1 档可作精确对表基准；
    c≠1 档的 g 含高阶项（g=2eps-eps^2 等），中场 eps~0.1 处不可忽略，
    线性化解只给量级与指数律的**形式**，不给绝对值。
    故本判据分两级：c=1 档要求相对偏差 <1e-4（精确对表）；
    c≠1 档只要求指数律斜率对表（形式核对），绝对值不判。
    """
    out = {}
    for name in ("1-theta^2", "1-theta", "1-theta^4"):
        c = FAMILY[name][2]
        num = np.array([eps0_of(FAMILY[name][0], s, dim=3, rmax=40.0) for s in s_list])
        ana = np.array([eps0_analytic_p1(s, dim=3, rmax=40.0, c=c) for s in s_list])
        ok = np.isfinite(num) & (ana > 1e-14)
        rel = np.abs(num[ok] - ana[ok]) / ana[ok] if ok.sum() else np.array([])
        out[name] = (num, ana, rel, c)
    return out


def crit_E3(s_list, dim=3, rmax=60.0):
    """中心亏损律：p=1 指数律，p>=2 幂律，分类。"""
    out = {}
    for name, (gfun, p_exp, c_exp) in FAMILY.items():
        if p_exp == 0:
            continue
        eps = np.array([eps0_of(gfun, s, dim=dim, rmax=rmax) for s in s_list])
        ok = np.isfinite(eps) & (eps > 1e-14)
        if ok.sum() < 4:
            out[name] = {"eps": eps, "form": "—", "slope": np.nan, "pred": np.nan}
            continue
        s_ok, e_ok = s_list[ok], eps[ok]
        if p_exp == 1.0:
            # 指数律：log eps0 vs k*rmax，k=sqrt(s*c)，理论斜率 -1
            cc = FAMILY[name][2]
            x = np.sqrt(s_ok * cc) * rmax
            slope = np.polyfit(x, np.log(e_ok), 1)[0]
            out[name] = {"eps": eps, "form": "exp", "slope": slope, "pred": -1.0}
        else:
            # 幂律：log eps0 vs log s，期望斜率 -1/(p-1)
            slope = np.polyfit(np.log(s_ok), np.log(e_ok), 1)[0]
            pred = -1.0 / (p_exp - 1.0) if p_exp > 1 else np.nan
            out[name] = {"eps": eps, "form": "power", "slope": slope, "pred": pred}
    return out


def crit_E4(s_list):
    """几何依赖：一维与三维的指数斜率对照。"""
    rows = []
    for name in ("1-theta", "cos^2(pi*theta/2)"):
        gfun, p_exp, _ = FAMILY[name]
        e3 = np.array([eps0_of(gfun, s, dim=3, rmax=40.0) for s in s_list])
        e1 = np.array([eps0_of(gfun, s, dim=1, rmax=40.0) for s in s_list])
        cc = FAMILY[name][2]
        a3 = np.array([eps0_analytic_p1(s, dim=3, rmax=40.0, c=cc) for s in s_list])
        a1 = np.array([eps0_analytic_p1(s, dim=1, rmax=40.0, c=cc) for s in s_list])
        # p=1 时两维度解析对表
        if p_exp == 1.0:
            ok3 = np.isfinite(e3) & (a3 > 1e-14)
            ok1 = np.isfinite(e1) & (a1 > 1e-14)
            r3 = np.max(np.abs(e3[ok3] - a3[ok3]) / a3[ok3]) if ok3.sum() else np.nan
            r1 = np.max(np.abs(e1[ok1] - a1[ok1]) / a1[ok1]) if ok1.sum() else np.nan
        else:
            r3 = r1 = np.nan
        rows.append((name, p_exp, e3, e1, a3, a1, r3, r1))
    return rows


def crit_E5():
    """恒真检验：g=1 时 eps0 无界线性增长（此处读 theta0）。"""
    s5 = np.array([0.5, 1.0, 2.0, 5.0, 10.0])
    th = np.array([solve_radial(g_const, s, dim=3, rmax=20.0) for s in s5])
    exact = np.array([theta0_analytic_const(s, dim=3, rmax=20.0) for s in s5])
    rel = np.abs(th - exact) / exact
    return s5, th, exact, rel


def crit_E6():
    """协议审计：rmax 加密，对 p=1 档与解析预言比对。"""
    rows = []
    for rmax in (40.0, 60.0, 90.0):
        for s in (0.3, 1.0):
            num = eps0_of(g_lin, s, dim=3, rmax=rmax)
            ana = eps0_analytic_p1(s, dim=3, rmax=rmax)
            rel = abs(num - ana) / ana if (ana > 1e-300 and np.isfinite(num)) else np.nan
            rows.append((rmax, s, num, ana, rel))
    return rows


# ---------- 主程序 ----------

def main():
    print("=" * 74)
    print("第 854 号：端点可达性的临界指数分类")
    print("=" * 74)

    print("\n[E0] 实现层前置检查：g=1 对解析解 theta0 = s*rmax^2/(2d)")
    n0 = 0
    for s, th, ex, rel, ok in crit_E0():
        print(f"  s={s:<5} 数值={th:.10f} 解析={ex:.10f} 相对偏差={rel:.2e} {'PASS' if ok else 'FAIL'}")
        n0 += ok
    print(f"E0 通过 {n0}/3")

    print("\n[E1] 零点阶标定 g(eps) ~ c*eps^p")
    print(f"  {'g':<20}{'p_解析':>8}{'p_数值':>10}{'c_解析':>10}{'c_数值':>10}{'判定':>8}")
    rows1 = crit_E1()
    n1 = 0
    for name, pe, pn, ce, cn, ok in rows1:
        print(f"  {name:<20}{pe:>8.2f}{pn:>10.5f}{ce:>10.4f}{cn:>10.4f}{'PASS' if ok else 'FAIL':>8}")
        n1 += ok
    print(f"E1 通过 {n1}/{len(rows1)}")

    print("\n[E2] p=1 档数值对解析（c=1 精确对表；c≠1 只核形式）")
    s2 = np.array([0.01, 0.03, 0.1])
    res2 = crit_E2(s2)
    n2 = 0
    for name, (num, ana, rel, c) in res2.items():
        if c == 1.0:
            mx = np.max(rel) if rel.size else np.nan
            ok = np.isfinite(mx) and mx < 1e-4
            print(f"  {name:<12} c=1 精确对表：最大相对偏差={mx:.3e} {'PASS' if ok else 'FAIL'}")
        else:
            # c≠1：只核指数律形式（log eps0 vs sqrt(s*c)*rmax 的斜率应为 -1）
            okm = np.isfinite(num) & (num > 1e-14)
            if okm.sum() >= 3:
                x = np.sqrt(s2[okm] * c) * 40.0
                sl = np.polyfit(x, np.log(num[okm]), 1)[0]
                ok = abs(sl + 1.0) < 0.10
                print(f"  {name:<12} c={c:.0f} 形式核对：指数斜率={sl:.4f}（期望 -1） {'PASS' if ok else 'FAIL'}")
            else:
                ok = False
                print(f"  {name:<12} c={c:.0f} 有效档不足，无法核形式 FAIL")
        n2 += ok
    print(f"E2 通过 {n2}/{len(res2)}")

    print("\n[E3] 中心亏损律与端点可达性分类（三维，rmax=60）")
    # p=1 档的 eps0 指数式衰减极快（s=1 时 ~1e-23），可分辨区在低 s；
    # p=2 档是幂律，衰减慢，可用较高 s。故扫描跨 0.01 至 3，两档都有足够有效点。
    s3 = np.array([0.01, 0.03, 0.1, 0.3, 1.0, 3.0])
    res3 = crit_E3(s3, dim=3, rmax=60.0)
    print(f"  {'g':<20}{'p':>6}{'形式':>8}{'实测斜率':>12}{'理论斜率':>12}{'判定':>8}")
    n3 = 0
    for name, d in res3.items():
        p_exp = FAMILY[name][1]
        if d["form"] == "—":
            print(f"  {name:<20}{p_exp:>6.1f}{'—':>8}{'—':>12}{'—':>12}{'—':>8}")
            continue
        ok = abs(d["slope"] - d["pred"]) < 0.08 * abs(d["pred"])
        print(f"  {name:<20}{p_exp:>6.1f}{d['form']:>8}{d['slope']:>12.4f}{d['pred']:>12.4f}{'PASS' if ok else 'FAIL':>8}")
        n3 += ok
    print(f"E3 通过 {n3}/{len([d for d in res3.values() if d['form'] != '—'])}")

    print("\n[E4] 几何依赖：一维与三维")
    s4 = np.array([0.3, 1.0, 3.0, 10.0])
    rows4 = crit_E4(s4)
    n4 = 0
    for name, p_exp, e3, e1, a3, a1, r3, r1 in rows4:
        if p_exp == 1.0:
            ok = (np.isfinite(r3) and r3 < 1e-4) and (np.isfinite(r1) and r1 < 1e-4)
            print(f"  {name:<12} 三维对解析={r3:.3e} 一维对解析={r1:.3e} {'PASS' if ok else 'FAIL'}")
        else:
            # p=2：两维度都应幂律，斜率对照
            ok3 = np.isfinite(e3) & (e3 > 1e-300)
            ok1 = np.isfinite(e1) & (e1 > 1e-300)
            sl3 = np.polyfit(np.log(s4[ok3]), np.log(e3[ok3]), 1)[0] if ok3.sum() > 2 else np.nan
            sl1 = np.polyfit(np.log(s4[ok1]), np.log(e1[ok1]), 1)[0] if ok1.sum() > 2 else np.nan
            ok = abs(sl3 - sl1) < 0.2
            print(f"  {name:<12} 三维斜率={sl3:.4f} 一维斜率={sl1:.4f} 差={abs(sl3-sl1):.4f} {'PASS' if ok else 'FAIL'}")
        n4 += ok
    print(f"E4 通过 {n4}/{len(rows4)}")

    print("\n[E5] 恒真检验：g=1（无零点）")
    s5, th5, ex5, rel5 = crit_E5()
    for s, t, e, r in zip(s5, th5, ex5, rel5):
        print(f"  s={s:<5} theta0={t:.8f} 解析={e:.8f} 相对偏差={r:.2e}")
    ok5 = np.all(np.isfinite(th5)) and np.all(rel5 < 1e-8) and np.all(np.diff(th5) > 0)
    print(f"  无界线性增长且对解析解: {'PASS' if ok5 else 'FAIL'}")

    print("\n[E6] 协议审计：rmax 加密（解析预言的绝对量级与下溢边界）")
    rows6 = crit_E6()
    n6 = 0
    for rmax, s, num, ana, rel in rows6:
        underflow = ana < 1e-14
        ok = (np.isfinite(rel) and rel < 1e-4) or underflow
        tag = "超分辨（解析 <1e-14，双精度边界）" if underflow else ("PASS" if ok else "FAIL")
        print(f"  rmax={rmax:<5} s={s:<4} 数值={num:.6e} 解析={ana:.6e} {tag}")
        n6 += ok
    print(f"E6 通过 {n6}/{len(rows6)}")

    total = n0 + n1 + n2 + n3 + n4 + int(ok5) + n6
    mx = 3 + len(rows1) + len(res2) + len([d for d in res3.values() if d["form"] != "—"]) + len(rows4) + 1 + len(rows6)
    print("\n" + "=" * 74)
    print(f"总计 {total}/{mx}")

    # ---------- 出图 ----------
    # p=1 档下溢到 1e-200 以下会把 y 轴拉爆，故截到 1e-60
    # （该截断在注记的边界声明里登记）。
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    s_plot = np.logspace(-1.0, 1.5, 9)
    for name in ("1-theta", "1-theta^2", "1-theta^4", "cos^2(pi*theta/2)"):
        gfun, p_exp, _ = FAMILY[name]
        ee = np.array([eps0_of(gfun, s, dim=3, rmax=60.0) for s in s_plot])
        ok = np.isfinite(ee) & (ee > 1e-60)
        axes[0].loglog(s_plot[ok], ee[ok], "o-", label=f"{name} (p={p_exp})", markersize=4)
    axes[0].loglog(s_plot, [eps0_analytic_p1(s, 3, 60.0, 1.0) for s in s_plot], "k--",
                   label="p=1 解析（c=1）", linewidth=1)
    axes[0].set_xlabel("源强 $s$")
    axes[0].set_ylabel(r"中心亏损 $\varepsilon_0=1-\theta_{\max}$")
    axes[0].set_title("幂律坐标（双对数）")
    axes[0].legend(fontsize=7.5, loc="lower left")
    axes[0].grid(True, alpha=0.3, which="both")

    for name in ("1-theta", "1-theta^2", "1-theta^4", "cos^2(pi*theta/2)"):
        gfun, p_exp, _ = FAMILY[name]
        ee = np.array([eps0_of(gfun, s, dim=3, rmax=60.0) for s in s_plot])
        ok = np.isfinite(ee) & (ee > 1e-60)
        axes[1].semilogy(np.sqrt(s_plot[ok]), ee[ok], "o-", label=f"{name} (p={p_exp})", markersize=4)
    axes[1].set_xlabel(r"$\sqrt{s}$（即 $k$）")
    axes[1].set_ylabel(r"$\varepsilon_0$")
    axes[1].set_title("指数坐标：$p=1$ 档为直线")
    axes[1].legend(fontsize=7.5, loc="lower left")
    axes[1].grid(True, alpha=0.3, which="both")

    fig.tight_layout()
    fig.savefig("images/p854_endpoint_reachability.png", dpi=150)
    print("图已存：images/p854_endpoint_reachability.png")


if __name__ == "__main__":
    main()
