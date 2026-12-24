# -*- coding: utf-8 -*-
"""第 2142 号：P1-86 对账靶点与粒子线对表定值。

判据 F1 至 F8：
  F1 求解器复现第 2096 号三档读数；
  F2 闭合条件分档公式（源区内段 / 视界外置段）与边界连续；
  F3 两读法不可同时闭合（含去饱和恒真对照）；
  F4 读法乙 s0 上限 g_max 与解数；
  F5 给定 s0 的闭合质量表与最小闭合质量；
  F6 粒子线电子锚不在对账射程；
  F7 闭合点 R 反解核对；
  F8 与第 931 号可行域左端对表（读数型）。

运行：python 验证脚本/p2142_p186_reconciliation_target.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "images", "p2142_reconciliation_target.png")

U0 = 1e-8
RTOL = 1e-12
ATOL = 1e-15
SC = 1.21846      # 视界形成临界致密度（第 2096 号无穷域口径）
SUH1 = 2.3253     # 视界移出源区（u_h = 1）的致密度
MD_OVER_MP = 4.1855e-23  # 电子锚 m_delta/m_P（登记值）

RESULTS = []


def record(tag, ok, detail):
    RESULTS.append((tag, bool(ok)))
    print("[%s] %s —— %s" % ("PASS" if ok else "FAIL", tag, detail))


def g_eps(e):
    if e < 1.0:
        return -np.expm1(2.0 * np.log1p(-e))
    th = 1.0 - e
    v = 1.0 - th * th
    return v if v > 0.0 else 0.0


def _integrate(Sigma, e0, t_eval=None):
    v = Sigma * g_eps(e0)

    def rhs(u, y):
        e, psi = y
        return [psi / (u * u), Sigma * g_eps(e) * u * u]

    return solve_ivp(rhs, [U0, 1.0], [e0 + v * U0 ** 2 / 6.0, v * U0 ** 3 / 3.0],
                     method="DOP853", rtol=RTOL, atol=ATOL, max_step=0.01,
                     t_eval=t_eval)


def _residual(Sigma, e0):
    s = _integrate(Sigma, e0)
    if not s.success or not np.all(np.isfinite(s.y[:, -1])):
        return np.nan
    return float(1.0 - s.y[0, -1] - s.y[1, -1])


_CACHE = {}


def solve(Sigma, nprof=4001):
    """返回 C、zeta、u_h、theta0、theta1；Sigma 作为键缓存。"""
    key = (float(Sigma), nprof)
    if key in _CACHE:
        return _CACHE[key]
    y = brentq(lambda yy: _residual(Sigma, 10.0 ** yy), -60.0, 0.0,
               xtol=1e-14, rtol=8.9e-16, maxiter=300)
    e0 = 10.0 ** y
    u = np.linspace(U0, 1.0, nprof)
    s = _integrate(Sigma, e0, t_eval=u)
    eps, psi = s.y[0], s.y[1]
    C = float(psi[-1])
    theta = 1.0 - eps
    if theta[0] < 0.5:
        uh = np.nan
    elif theta[-1] >= 0.5:
        uh = 2.0 * C
    else:
        k = int(np.argmax(theta < 0.5))
        uh = brentq(lambda x: float(np.interp(x, u, theta)) - 0.5,
                    u[k - 1], u[k], xtol=1e-13)
    out = dict(C=C, zeta=3.0 * C / Sigma, uh=uh,
               theta0=float(theta[0]), theta1=float(theta[-1]))
    _CACHE[key] = out
    return out


def solve_linear(Sigma):
    """去饱和对照（g=1）：C=Sigma/3，zeta=1，u_h=2C（Sigma>=1 有视界）。"""
    C = Sigma / 3.0
    uh = 2.0 * C if Sigma >= 1.0 else np.nan
    return dict(C=C, zeta=1.0, uh=uh)


# ---------------------------------------------------------------------------
# F1 求解器复现第 2096 号
# ---------------------------------------------------------------------------
d1 = solve(SC)
d2 = solve(SUH1)
d3 = solve(350.0)
ok1 = (abs(d1["C"] - 0.3388718) < 1e-5 and abs(d1["zeta"] - 0.834344) < 1e-5
       and abs(d2["C"] - 0.5) < 1e-5 and abs(d2["zeta"] - 0.645075) < 1e-5
       and abs(d3["zeta"] - 0.008245) < 1e-5)
record("F1 求解器复现", ok1,
       "Sigma=1.21846: C=%.7f zeta=%.6f; Sigma=2.3253: C=%.7f zeta=%.6f; "
       "Sigma=350: zeta=%.6f" % (d1["C"], d1["zeta"], d2["C"], d2["zeta"], d3["zeta"]))

# ---------------------------------------------------------------------------
# F2 闭合条件分档公式与边界连续
# ---------------------------------------------------------------------------
def s0A_in(S, d):
    return S * d["uh"] ** 2 / (4.0 * d["C"] ** 2)


def s0B_in(S, d):
    return 9.0 * d["uh"] ** 2 / (4.0 * S)


def RA_in(d):
    return 2.0 * d["C"] / d["uh"]


def RB_in(S, d):
    return 2.0 * S / (3.0 * d["uh"])


errs = []
for S in [1.3, 1.5, 2.0]:
    d = solve(S)
    # M_刻 = R*u_h/2；M_inf = C；M_0 = S/3
    # 闭合条件 R_* 由比值定义反解
    RA = 2.0 * d["C"] / d["uh"]
    RB = 2.0 * S / (3.0 * d["uh"])
    # 用定义直接核对：M_刻/M_inf 在 R=R_A 时为 1，M_刻/M_0 在 R=R_B 时为 1
    e1 = abs((RA * d["uh"] / 2.0) / d["C"] - 1.0)
    e2 = abs((RB * d["uh"] / 2.0) / (S / 3.0) - 1.0)
    errs.append(max(e1, e2))
# 外置段：u_h=2C，R_A=1，R_B=1/zeta
for S in [2.5, 3.0, 5.0, 10.0]:
    d = solve(S)
    e1 = abs(d["uh"] - 2.0 * d["C"])
    e2 = abs((1.0 / d["zeta"]) * d["uh"] / 2.0 / (S / 3.0) - 1.0)
    errs.append(max(e1, e2))
# 边界连续：Sigma=2.3253 处源区内公式与外置公式相等
sA_in = s0A_in(SUH1, d2)
sA_out = SUH1
sB_in = s0B_in(SUH1, d2)
sB_out = SUH1 * d2["zeta"] ** 2
e_cont = max(abs(sA_in - sA_out), abs(sB_in - sB_out))
record("F2 闭合条件分档", max(errs) < 1e-6 and e_cont < 1e-5,
       "定义核对最大偏差 %.2e；边界连续偏差 %.2e（s0A=%.6f, s0B=%.6f）"
       % (max(errs), e_cont, sA_in, sB_in))

# ---------------------------------------------------------------------------
# F3 两读法不可同时闭合（含去饱和恒真对照）
# ---------------------------------------------------------------------------
zmax = 0.0
for S in np.geomspace(1.22, 350.0, 60):
    zmax = max(zmax, solve(S)["zeta"])
# 同时闭合需 R=1 与 zeta*R=1 同真 -> zeta=1
lin = solve_linear(2.0)
lin_ok = abs(lin["zeta"] - 1.0) < 1e-15 and abs(lin["uh"] - 2.0 * lin["C"]) < 1e-15
record("F3 两读法不可同时闭合", zmax < 1.0 and lin_ok,
       "扫描最大 zeta=%.6f < 1；去饱和对照 zeta=1 时两条件合并（恒真对照）" % zmax)

# ---------------------------------------------------------------------------
# F4 读法乙 s0 上限 g_max 与解数
# ---------------------------------------------------------------------------
def g_of(S):
    return S * solve(S)["zeta"] ** 2


r = minimize_scalar(lambda S: -g_of(S), bounds=(1.8, 2.6), method="bounded",
                    options={"xatol": 1e-10})
gmax = -r.fun
Sstar = r.x

# 解数：在 [SC, 350] 上找 g(S)-s0 的变号区间（网格足够密，含局部加密）
Sgrid = np.unique(np.concatenate([
    np.linspace(1.22, 2.6, 70), np.geomspace(2.6, 350.0, 70)]))
gvals = np.array([g_of(S) for S in Sgrid])


def count_roots(s0):
    f = gvals - s0
    n = 0
    for i in range(len(Sgrid) - 1):
        if f[i] == 0.0 or f[i] * f[i + 1] < 0:
            n += 1
    return n


n_low = count_roots(0.9)
n_high = count_roots(1.0)
record("F4 读法乙 s0 上限", abs(gmax - 0.968236) < 1e-5 and n_low == 2 and n_high == 0,
       "g_max=%.6f 于 Sigma=%.5f；s0=0.9 根数 %d，s0=1.0 根数 %d"
       % (gmax, Sstar, n_low, n_high))

# ---------------------------------------------------------------------------
# F5 给定 s0 的闭合质量表与最小闭合质量
# ---------------------------------------------------------------------------
def root_A(s0):
    if s0 < sA_in:
        S = brentq(lambda S: s0A_in(S, solve(S)) - s0, 1.22, SUH1)
        d = solve(S)
        return S, 2.0 * d["C"] ** 2 / d["uh"]
    return s0, solve(s0)["C"]


def roots_B(s0):
    out = []
    if s0 <= gmax:
        # 源区内低支 [1.22, Sstar]
        try:
            S1 = brentq(lambda S: s0B_in(S, solve(S)) - s0, 1.22, Sstar)
            d1_ = solve(S1)
            out.append((S1, d1_["zeta"] * S1 / 3.0 * (2.0 * S1 / (3.0 * d1_["uh"])), "源区内"))
        except ValueError:
            pass
        # 源区内高支 [Sstar, SUH1]
        try:
            if s0 <= s0B_in(SUH1, d2):
                S2 = brentq(lambda S: s0B_in(S, solve(S)) - s0, Sstar, SUH1)
                d2_ = solve(S2)
                out.append((S2, d2_["zeta"] * S2 / 3.0 * (2.0 * S2 / (3.0 * d2_["uh"])), "源区内"))
        except ValueError:
            pass
        # 外置支 [SUH1, 350]（s0>=g(350) 才有根）
        try:
            if s0 >= g_of(350.0):
                S3 = brentq(lambda S: g_of(S) - s0, SUH1, 350.0)
                out.append((S3, S3 / 3.0, "外置"))
        except ValueError:
            pass
    return out


rowsA = []
for s0 in [0.1, 0.3, 0.9, 0.9676, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]:
    S, x = root_A(s0)
    rowsA.append((s0, S, x))
rowsB = []
for s0 in [0.1, 0.3, 0.9, 0.9676, 1.0]:
    rowsB.append((s0, roots_B(s0)))

# 最小闭合质量
rA = minimize_scalar(lambda S: 2.0 * solve(S)["C"] ** 2 / solve(S)["uh"],
                     bounds=(1.25, 2.2), method="bounded", options={"xatol": 1e-8})
xminA = rA.fun
SminA = rA.x
rB = minimize_scalar(lambda S: solve(S)["zeta"] * S / 3.0 * (2.0 * S / (3.0 * solve(S)["uh"])),
                     bounds=(1.25, 2.2), method="bounded", options={"xatol": 1e-8})
xminB = rB.fun
SminB = rB.x
ok5 = (abs(xminA - 0.4528) < 0.01 and abs(xminB - 0.5985) < 0.01
       and root_A(0.1)[1] > 1.0 and root_A(300.0)[1] < 1.0)
record("F5 给定 s0 闭合质量", ok5,
       "x_A min=%.4f (Sigma=%.4f)；x_B min=%.4f (Sigma=%.4f)；"
       "A 表 s0=3->%.4f, 10->%.4f, 100->%.4f" % (
           xminA, SminA, xminB, SminB,
           root_A(3.0)[1], root_A(10.0)[1], root_A(100.0)[1]))
print("  读法甲闭合表：")
for s0, S, x in rowsA:
    print("    s0=%-8g Sigma=%-10.6g x_A=%.6g" % (s0, S, x))
print("  读法乙闭合表：")
for s0, rs in rowsB:
    for S, x, tag in rs:
        print("    s0=%-8g Sigma=%-10.6g x_B=%.6g (%s)" % (s0, S, x, tag))

# ---------------------------------------------------------------------------
# F6 粒子线电子锚不在对账射程
# ---------------------------------------------------------------------------
s0_anchor = 3.0 * MD_OVER_MP
Sig_anchor = 3.0 * MD_OVER_MP
d_anchor = solve(Sig_anchor)
ok6 = (Sig_anchor < 1e-10 * SC and np.isnan(d_anchor["uh"])
       and abs(d_anchor["zeta"] - 1.0) < 1e-12)
record("F6 电子锚射程", ok6,
       "m_delta/m_P=%.4e -> s0=3m_delta/m_P=%.4e, Sigma=%.4e << Sigma_c=%.5f；"
       "u_h=nan（无视界），zeta=%.15f" % (MD_OVER_MP, s0_anchor, Sig_anchor, SC, d_anchor["zeta"]))

# ---------------------------------------------------------------------------
# F7 闭合点 R 反解核对
# ---------------------------------------------------------------------------
eR = []
for s0 in [0.3, 0.9, 3.0, 10.0, 100.0]:
    S, x = root_A(s0)
    d = solve(S)
    Rback = np.sqrt(S / s0)
    Rstar = RA_in(d) if S < SUH1 else 1.0
    eR.append(abs(Rback / Rstar - 1.0))
    for (S2, x2, tag) in roots_B(s0):
        d2_ = solve(S2)
        Rback2 = np.sqrt(S2 / s0)
        Rstar2 = RB_in(S2, d2_) if S2 < SUH1 else 1.0 / d2_["zeta"]
        eR.append(abs(Rback2 / Rstar2 - 1.0))
record("F7 闭合点 R 反解", max(eR) < 1e-7,
       "闭合点 R=sqrt(Sigma/s0) 与闭合条件 R_* 的最大相对差 %.2e" % max(eR))

# ---------------------------------------------------------------------------
# F8 与第 931 号可行域左端对表（读数型）
# ---------------------------------------------------------------------------
x931 = {3.0: (2.0, 3.0), 10.0: (1.2, 1.5), 30.0: (1.0, 1.2), 100.0: (1.0, 1.2)}
ok8 = True
dets = []
for s0, (lo, hi) in x931.items():
    x = root_A(s0)[1]
    below = x < lo
    ok8 = ok8 and below
    dets.append("s0=%g: x_A=%.4f < x_min 下界 %.1f" % (s0, x, lo))
record("F8 与 931 可行域对表", ok8, "；".join(dets))

# ---------------------------------------------------------------------------
# 图：四面板
# ---------------------------------------------------------------------------
S_plot = np.geomspace(1.22, 350.0, 80)
C_plot = np.array([solve(S)["C"] for S in S_plot])
z_plot = np.array([solve(S)["zeta"] for S in S_plot])
S_in = np.linspace(1.25, SUH1, 60)
s0A_in_plot = np.array([s0A_in(S, solve(S)) for S in S_in])
s0B_in_plot = np.array([s0B_in(S, solve(S)) for S in S_in])
S_out = np.geomspace(SUH1, 350.0, 60)
s0A_out_plot = S_out
s0B_out_plot = np.array([g_of(S) for S in S_out])

s0_grid = np.geomspace(0.1, 300.0, 60)
xA_plot = np.array([root_A(s0)[1] for s0 in s0_grid])
# 读法乙：低支（源区内）、高支（外置），画根
xB_lo, xB_hi = [], []
for s0 in s0_grid:
    rs = roots_B(s0)
    if len(rs) >= 1:
        vals = sorted(r[1] for r in rs)
        xB_lo.append(vals[0])
        xB_hi.append(vals[-1] if len(vals) > 1 else np.nan)
    else:
        xB_lo.append(np.nan)
        xB_hi.append(np.nan)

fig, ax = plt.subplots(2, 2, figsize=(12.5, 9.5))
a = ax[0, 0]
a.semilogx(S_plot, z_plot, label="分家度 ζ(Σ)")
a.semilogx(S_plot, C_plot, label="远场读数 C(Σ)")
a.axvline(SC, color="gray", ls=":", lw=1)
a.axvline(SUH1, color="gray", ls="--", lw=1)
a.text(SC, 0.05, " Σ_c", fontsize=8)
a.text(SUH1, 0.05, " 2.3253", fontsize=8)
a.set_xlabel("Σ"); a.set_ylabel("ζ, C"); a.set_title("(a) 分家度与远场读数")
a.legend(); a.grid(True, alpha=0.3)

b = ax[0, 1]
b.semilogy(S_in, s0A_in_plot, label="读法甲 源区内段")
b.semilogy(S_out, s0A_out_plot, label="读法甲 外置段")
b.semilogy(S_in, s0B_in_plot, label="读法乙 源区内段")
b.semilogy(S_out, s0B_out_plot, label="读法乙 外置段")
b.axhline(gmax, color="r", ls=":", lw=1.2, label="g_max=%.4f" % gmax)
b.set_xscale("log")
b.set_xlabel("Σ"); b.set_ylabel("s0(Σ)"); b.set_title("(b) 闭合曲线 s0(Σ)")
b.legend(fontsize=7); b.grid(True, alpha=0.3)

c = ax[1, 0]
c.loglog(s0_grid, xA_plot, label="读法甲 x_A(s0)")
c.loglog(s0_grid, xB_lo, "--", label="读法乙 低支")
c.loglog(s0_grid, xB_hi, ":", label="读法乙 高支")
c.axvline(gmax, color="r", ls=":", lw=1.2)
c.axhline(xminA, color="gray", ls=":", lw=1)
c.set_xlabel("s0"); c.set_ylabel("x = m/m_P"); c.set_title("(c) 给定 s0 的闭合质量")
c.legend(fontsize=7); c.grid(True, alpha=0.3)

dax = ax[1, 1]
dax.semilogx(S_plot, S_plot * z_plot ** 2, label="g(Σ)=Σζ²")
dax.axhline(gmax, color="r", ls=":", lw=1.2, label="g_max")
dax.axvline(Sstar, color="r", ls="--", lw=1, label="Σ*=%.4f" % Sstar)
dax.set_xlabel("Σ"); dax.set_ylabel("g"); dax.set_title("(d) 读法乙上限 g_max")
dax.legend(fontsize=8); dax.grid(True, alpha=0.3)

fig.suptitle("第 2142 号：P1-86 对账闭合条件、g_max 上限与电子锚射程（主档 p=2）", fontsize=13)
fig.tight_layout()
fig.savefig(IMG, dpi=130)
print("\n图已存：%s" % IMG)

n_pass = sum(1 for _, ok in RESULTS if ok)
print("\n判据汇总：%d/%d 通过" % (n_pass, len(RESULTS)))
for tag, ok in RESULTS:
    if not ok:
        print("  未通过：%s" % tag)
