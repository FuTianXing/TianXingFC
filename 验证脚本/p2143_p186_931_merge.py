# -*- coding: utf-8 -*-
"""第 2143 号：P1-86 闭合条件与第 931 号可行域并表收口。

判据 G1 至 G6：
  G1 复现第 931 号四档 x_min 区间（s0=3,10,30,100）；
  G2 x_min(s0) 随 s0 单调降、逼近 1 不可达；
  G3 读法甲闭合点 x_A(s0) 全部落在可行域左端之外；
  G4 读法乙源区内支 x_B 全部落在可行域左端之外；
  G5 读法乙外置大支与 x_min 交叉唯一，给出临界 s0*；
  G6 阈值敏感性（0.99 -> 0.95 时 x_min 减小）。

运行：python 验证脚本/p2143_p186_931_merge.py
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
IMG = os.path.join(ROOT, "images", "p2143_p186_931_merge.png")

U0 = 1e-8
RTOL = 1e-12
ATOL = 1e-15
SC = 1.21846
SUH1 = 2.3253
SHI = 350.0
THRESH = 0.99
GMAX = 0.968236
S0_STAR_BRACKET = (0.3, 0.4)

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


_SOLVE = {}


def solve(Sigma, nprof=4001):
    key = float(Sigma)
    if key in _SOLVE:
        return _SOLVE[key]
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
    out = dict(C=C, zeta=3.0 * C / Sigma, uh=uh, u=u, theta=theta)
    _SOLVE[key] = out
    return out


def theta_at(Sigma, uq):
    d = solve(Sigma)
    if uq <= 1.0:
        return float(np.interp(uq, d["u"], d["theta"]))
    return d["C"] / uq


def h_of(Sigma):
    d = solve(Sigma)
    return Sigma * d["uh"] ** 2 if np.isfinite(d["uh"]) else np.nan


_H350 = SHI * solve(SHI)["uh"] ** 2


def theta_lP(s0, x, thresh=THRESH):
    """比例源区档：检验点 u=l_P/R_S=F/(2x)，返回 theta(l_P) 与诊断。"""
    rhs = 4.0 * s0 * x * x
    if rhs > _H350:
        if 1.0 / x <= 0.7:
            return 1.0, "解析可行"
        return np.nan, "解析不可判"
    try:
        S = brentq(lambda S_: h_of(S_) - rhs, 1.25, SHI, xtol=1e-10, maxiter=80)
    except ValueError:
        return np.nan, "求根失败"
    u_lP = solve(S)["uh"] / (2.0 * x)
    return theta_at(S, u_lP), "数值"


def x_min(s0, thresh=THRESH):
    """最小 x>=1 使 theta(l_P)>=thresh。
    利用 Sigma*u^2 = s0 与 x = F(Sigma)/(2u)（u=l_P/R_S）把两重求根化为一维：
    解 theta(sqrt(s0/Sigma)) = thresh，再 x = F(Sigma)/(2u)。"""
    key = (round(float(s0), 6), round(float(thresh), 6))
    if key in _XMIN:
        return _XMIN[key]
    lo = max(SC + 1e-6, float(s0))   # u<=1
    hi = SHI

    def f(S):
        u = np.sqrt(s0 / S)
        return theta_at(S, u) - thresh

    f_lo, f_hi = f(lo), f(hi)
    if not (np.isfinite(f_lo) and np.isfinite(f_hi)):
        out = (np.nan, "NaN")
    elif f_lo >= 0:
        d = solve(lo)
        out = (d["uh"] / 2.0 if np.isfinite(d["uh"]) else np.nan, "边界")
    elif f_hi < 0:
        out = (np.nan, "超数值域")
    else:
        S = brentq(f, lo, hi, xtol=1e-8, maxiter=80)
        u = np.sqrt(s0 / S)
        out = (solve(S)["uh"] / (2.0 * u), "数值根")
    _XMIN[key] = out
    return out


_XMIN = {}


def root_A(s0):
    if s0 < SUH1:
        S = brentq(lambda S_: S_ * solve(S_)["uh"] ** 2 / (4.0 * solve(S_)["C"] ** 2) - s0,
                   1.22, SUH1)
        d = solve(S)
        return S, 2.0 * d["C"] ** 2 / d["uh"]
    return s0, solve(s0)["C"]


def roots_B(s0):
    out = []
    if s0 <= 0.967612:
        try:
            S1 = brentq(lambda S_: 9.0 * solve(S_)["uh"] ** 2 / (4.0 * S_) - s0,
                        1.23, SUH1)
            d1 = solve(S1)
            out.append((S1, d1["zeta"] * S1 / 3.0 * (2.0 * S1 / (3.0 * d1["uh"])), "源区内"))
        except ValueError:
            pass
        if s0 < 0.967612:
            try:
                S3 = brentq(lambda S_: S_ * solve(S_)["zeta"] ** 2 - s0, SUH1, 350.0)
                out.append((S3, S3 / 3.0, "外置"))
            except ValueError:
                pass
        else:
            out.append((SUH1, SUH1 / 3.0, "外置"))
    return out


def xB_out(s0):
    for S, x, tag in roots_B(s0):
        if tag == "外置":
            return x
    return np.nan


# ---------------------------------------------------------------------------
# G1 复现 931 号四档 x_min 区间
# ---------------------------------------------------------------------------
X931 = {3.0: (2.0, 3.0), 10.0: (1.2, 1.5), 30.0: (1.0, 1.25), 100.0: (1.0, 1.2)}
ok1 = True
dets = []
for s0, (lo, hi) in X931.items():
    xm, tag = x_min(s0)
    inside = (lo < xm < hi)
    ok1 = ok1 and inside
    dets.append("s0=%g: x_min=%.4f ∈(%g,%g)?%s" % (s0, xm, lo, hi, "是" if inside else "否"))
record("G1 复现 931 号 x_min 区间", ok1, "；".join(dets))

# ---------------------------------------------------------------------------
# G2 x_min(s0) 单调降、逼近 1
# ---------------------------------------------------------------------------
S0_GRID = [0.1, 0.3, 0.5, 0.8, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
xm_vals = []
for s0 in S0_GRID:
    xm_vals.append(x_min(s0)[0])
mono = all(xm_vals[i] > xm_vals[i + 1] for i in range(len(xm_vals) - 1))
ok2 = mono and xm_vals[-1] > 1.0
record("G2 x_min 单调降", ok2,
       "x_min(0.1)=%.3f → x_min(300)=%.4f；单调降=%s；>1=%s"
       % (xm_vals[0], xm_vals[-1], mono, xm_vals[-1] > 1.0))

# ---------------------------------------------------------------------------
# G3 读法甲闭合点全部在可行域左端之外
# ---------------------------------------------------------------------------
rowsA = []
ok3 = True
for s0 in S0_GRID:
    xm, _ = x_min(s0)
    xA = root_A(s0)[1]
    rowsA.append((s0, xA, xm, xA / xm))
    ok3 = ok3 and (xA < xm)
record("G3 读法甲在可行域外", ok3,
       "最大比值 x_A/x_min=%.3f（s0=%g）；s0=3: x_A=%.4f < x_min=%.4f"
       % (max(r[3] for r in rowsA), max(rowsA, key=lambda r: r[3])[0],
          root_A(3.0)[1], x_min(3.0)[0]))

# ---------------------------------------------------------------------------
# G4 读法乙源区内支全部在可行域外
# ---------------------------------------------------------------------------
S0_B = [0.1, 0.3, 0.5, 0.8, 0.9, 0.9676]
rowsB = []
ok4 = True
for s0 in S0_B:
    xm, _ = x_min(s0)
    rs = roots_B(s0)
    xin = [r[1] for r in rs if r[2] == "源区内"][0]
    xout = [r[1] for r in rs if r[2] == "外置"][0]
    rowsB.append((s0, xin, xout, xm))
    ok4 = ok4 and (xin < xm)
record("G4 读法乙源区内支在可行域外", ok4,
       "s0=0.1: x_B内=%.4f < x_min=%.4f；s0=0.9: x_B内=%.4f < x_min=%.4f"
       % (rowsB[0][1], rowsB[0][3], rowsB[-2][1], rowsB[-2][3]))

# ---------------------------------------------------------------------------
# G5 读法乙外置大支与 x_min 交叉唯一，给出临界 s0*
# ---------------------------------------------------------------------------
diff_vals = [xB_out(s0) - x_min(s0)[0] for s0 in S0_B]
n_sign = sum(1 for i in range(len(diff_vals) - 1)
             if diff_vals[i] * diff_vals[i + 1] < 0)
s0_star = brentq(lambda s: xB_out(s) - x_min(s)[0],
                 S0_STAR_BRACKET[0], S0_STAR_BRACKET[1], xtol=1e-6, maxiter=60)
ok5 = (n_sign == 1 and diff_vals[0] > 0 and diff_vals[-1] < 0)
record("G5 读法乙外置支交叉", ok5,
       "s0=0.1: x_B外=%.3f > x_min=%.3f；s0=0.9676: x_B外=%.3f < x_min=%.3f；"
       "唯一交叉 s0*=%.6f" % (rowsB[0][2], rowsB[0][3], rowsB[-1][2], rowsB[-1][3], s0_star))

# ---------------------------------------------------------------------------
# G6 阈值敏感性（0.99 -> 0.95 时 x_min 减小）
# ---------------------------------------------------------------------------
xm99 = x_min(3.0, 0.99)[0]
xm95 = x_min(3.0, 0.95)[0]
ok6 = xm95 < xm99
record("G6 阈值敏感性", ok6,
       "s0=3：阈值 0.99 给 x_min=%.4f；阈值 0.95 给 x_min=%.4f（减小=%s）"
       % (xm99, xm95, xm95 < xm99))

# ---------------------------------------------------------------------------
# G7 读法乙上限订正：源区内段 s0B=9u_h^2/(4S) 单调升到 0.967612（S=2.3253）；
#    外置段 S*zeta^2 单调降；S*zeta^2 在源区内段的虚拟峰 0.968236 不是上限
# ---------------------------------------------------------------------------
S_in = np.linspace(1.25, SUH1, 12)
s0B_in_vals = np.array([9.0 * solve(S)["uh"] ** 2 / (4.0 * S) for S in S_in])
S_out = np.geomspace(SUH1, 350.0, 12)
s0B_out_vals = np.array([S * solve(S)["zeta"] ** 2 for S in S_out])
cap_in = 9.0 * solve(SUH1)["uh"] ** 2 / (4.0 * SUH1)
cap_out = SUH1 * solve(SUH1)["zeta"] ** 2
mono_in = bool(np.all(np.diff(s0B_in_vals) > -1e-9))
mono_out = bool(np.all(np.diff(s0B_out_vals) < 1e-9))
r_virt = minimize_scalar(lambda S: -(S * solve(S)["zeta"] ** 2),
                         bounds=(1.8, SUH1), method="bounded", options={"xatol": 1e-10})
g_virt = -r_virt.fun
S_virt = r_virt.x
n_9678 = len(roots_B(0.9678))
ok7 = (abs(cap_in - 0.967612) < 1e-5 and abs(cap_out - 0.967612) < 1e-5
       and mono_in and mono_out and n_9678 == 0
       and abs(g_virt - 0.968236) < 1e-5 and S_virt < SUH1)
record("G7 读法乙上限订正", ok7,
       "源区内段 9u_h^2/(4S) 最大 %.6f（S=2.3253，单调升=%s）；外置段 S*zeta^2 最大 %.6f（单调降=%s）；"
       "S*zeta^2 源区内虚拟峰 %.6f 于 S=%.5f；s0=0.9678 根数=%d"
       % (cap_in, mono_in, cap_out, mono_out, g_virt, S_virt, n_9678))

# 输出并表表
print("\n并表：s0, x_A, x_min, x_A/x_min")
for s0, xA, xm, r in rowsA:
    print("  s0=%-6g x_A=%.4f x_min=%.4f x_A/x_min=%.3f" % (s0, xA, xm, r))
print("\n读法乙并表：s0, x_B源区内, x_B外置, x_min")
for s0, xin, xout, xm in rowsB:
    print("  s0=%-6g x_B内=%.4f x_B外=%.4f x_min=%.4f" % (s0, xin, xout, xm))

# ---------------------------------------------------------------------------
# 图
# ---------------------------------------------------------------------------
s0_plot = np.geomspace(0.1, 300.0, 16)
xm_plot = np.array([x_min(s0)[0] for s0 in s0_plot])
xA_plot = np.array([root_A(s0)[1] for s0 in s0_plot])
s0_b = np.geomspace(0.1, 0.9676, 16)
xb_in = []
xb_out = []
for s0 in s0_b:
    rs = roots_B(s0)
    xb_in.append([r[1] for r in rs if r[2] == "源区内"][0])
    xb_out.append([r[1] for r in rs if r[2] == "外置"][0])

fig, ax = plt.subplots(2, 2, figsize=(12.5, 9.5))
a = ax[0, 0]
a.loglog(s0_plot, xm_plot, "k-", lw=2, label="931 可行域左端 x_min(s0)")
a.loglog(s0_plot, xA_plot, "C0-", label="读法甲 x_A(s0)")
a.loglog(s0_b, xb_in, "C2--", label="读法乙 源区内支")
a.loglog(s0_b, xb_out, "C3:", label="读法乙 外置支")
a.axvline(s0_star, color="r", ls=":", lw=1)
a.set_xlabel("s0"); a.set_ylabel("x = m/m_P"); a.set_title("(a) 闭合点与 931 可行域并表")
a.legend(fontsize=7); a.grid(True, alpha=0.3)

b = ax[0, 1]
b.semilogx(s0_plot, xA_plot / xm_plot, "C0-", label="读法甲 x_A/x_min")
b.semilogx(s0_b, np.array(xb_in) / np.array([x_min(s0)[0] for s0 in s0_b]), "C2--",
           label="读法乙源区内支")
b.semilogx(s0_b, np.array(xb_out) / np.array([x_min(s0)[0] for s0 in s0_b]), "C3:",
           label="读法乙外置支")
b.axhline(1.0, color="r", ls=":", lw=1.2, label="可行域边界（比值 1）")
b.axvline(s0_star, color="r", ls=":", lw=1)
b.set_xlabel("s0"); b.set_ylabel("x / x_min"); b.set_title("(b) 相对可行域左端的位置")
b.legend(fontsize=7); b.grid(True, alpha=0.3)

c = ax[1, 0]
for sig in [1.5, 3.0, 10.0, 50.0]:
    d = solve(sig)
    c.semilogx(d["u"], d["theta"], label="Σ=%g" % sig)
c.axhline(0.99, color="r", ls=":", lw=1.2, label="阈值 0.99")
c.set_xlabel("u = r/R"); c.set_ylabel("θ(u)"); c.set_title("(c) θ(u) 剖面与阈值（x_min 由 θ(√(s0/Σ))=0.99 定）")
c.legend(fontsize=8); c.grid(True, alpha=0.3)

dax = ax[1, 1]
dax.semilogx(S_in, s0B_in_vals, "C2-", label="源区内段 9u_h²/(4Σ)")
dax.semilogx(S_out, s0B_out_vals, "C3--", label="外置段 Σζ²")
dax.axhline(0.967612, color="r", ls="-", lw=1.2, label="读法乙上限 0.967612")
dax.axhline(0.968236, color="r", ls=":", lw=1.2, label="Σζ² 源区内虚拟峰 0.968236")
dax.axvline(SUH1, color="gray", ls=":", lw=1)
dax.set_xlabel("Σ"); dax.set_ylabel("s0"); dax.set_title("(d) 读法乙上限订正")
dax.legend(fontsize=7); dax.grid(True, alpha=0.3)

fig.suptitle("第 2143 号：P1-86 闭合条件与 931 可行域并表（主档 p=2）", fontsize=13)
fig.tight_layout()
fig.savefig(IMG, dpi=130)
print("\n图已存：%s" % IMG)

n_pass = sum(1 for _, ok in RESULTS if ok)
print("\n判据汇总：%d/%d 通过" % (n_pass, len(RESULTS)))
for tag, ok in RESULTS:
    if not ok:
        print("  未通过：%s" % tag)
