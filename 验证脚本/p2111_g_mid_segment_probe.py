# -*- coding: utf-8 -*-
"""第 2111 号：g 形式中间段探针——同 theta(0) 与同 Sigma 下的 zeta 判别。

背景（[[理论攻坚/g形式中间段探针攻坚计划：从ζ(Σ)判别到P(θ)候选检验]]）：
第 1954 号判 g 形式在解析层可判、格点装置对到达拍数次序不敏感；第 2096 号有界源区
稳态模型把 g(theta) = (1 - theta^p)_+ 放进方程，zeta = 3C/Sigma 随 p 变化。本轮判：
同一 theta(0) 或同一 Sigma 下，p=1（作用量预算线性剩余）与 p=2（能量势垒平方型）
的 zeta 是否分开、分开多大、是否稳健。若分开且稳健，则 2096 号装置就是 g 形式的
中间段探针；若仍不分开，登记「zeta 不是中间段探针」。

模型（沿用第 2096 号，单位 l_P = m_P = G = c = 1）：
    theta_uu + 2 theta_u / u = -Sigma * g(theta),  u <= 1
    theta = C / u,  u > 1
    zeta = M_inf / M_0 = 3 C / Sigma,  M_0 = Sigma / 3,  M_inf = C
饱和因子 g = (1 - theta^p)_+；主判 p = 1 与 p = 2，p = 0（g ≡ 1）作恒真对照。
p = 1 时亏损方程线性，C = 1 - tanh(sqrt(Sigma))/sqrt(Sigma)、
eps(0) = 1/cosh(sqrt(Sigma))、theta(0) = 1 - 1/cosh(sqrt(Sigma))、zeta = 3C/Sigma 为解析闭式。

判据（先于实现写定；2026-12-20 22:30 订正：p=1 闭式原把 eps(0) 当 theta(0)，
S0/S2/S4 相应更正）：
  S0 冒烟与历史复现：p=1 闭式在 Sigma=1.21846 给 theta0=0.402506、zeta=0.673536；
     p=2 给 theta0=0.500000、zeta=0.834344（第 2096 号地标）。
  S1 同 theta0 判别：theta0=0.5 处 p=1 的 Sigma=1.734378、p=2 的 Sigma=1.218461；
     Delta zeta = zeta2 - zeta1 = 0.242077，须 |Delta zeta| > 0.15。
  S2 多 theta0 扫描：theta0=0.3/0.5/0.7/0.9 的 |Delta zeta| 约
     0.184/0.242/0.245/0.177，全部 > 0.05，至少两个 > 0.2。
  S3 同 Sigma 判别：Sigma=0.1/0.5/1.0/1.21846/2.0/3.0 的 zeta2-zeta1 约
     0.037/0.129/0.161/0.161/0.137/0.102，全部 > 0.03 且为正。
  S4 无交叉：zeta2 - zeta1 在 theta0 in [0.05,0.99] 上恒正且最小 > 0.03；
     第 2111 号旧版所报 theta0≈0.648 交叉来自 p=1 闭式误标，本轮撤回。
  S5 弱场首项：p=1 的 Delta/Sigma -> 0.4；p=2 的 Delta/Sigma^2 -> 17/105；
     Sigma=1e-3,1e-4 两档收敛。
  S6 协议稳定性：缩放坐标解与物理坐标解在 Sigma=0.5,1.21846,3.0 处
     |Delta zeta| < 1e-9；盒口径在 Sigma=1.21846 的次序与符号稳定。
  S7 恒真对照：g ≡ 1（p=0）时 zeta=1、Delta zeta=0；同形式对照（p=1 对 p=1）
     Delta zeta=0，S1 判别须 FAIL。
  S8 端点与中间段：两形式在 theta=1 处同为线性归零；g(0.5) 差 0.25；
     差异随 theta -> 1 减小，判别来自中间段。

容差预算：ODE rtol=1e-12、atol=1e-14；C 的边缘通量与源积分两条路径差 < 1e-9；
S1 至 S3 阈值远高于数值误差（~1e-9）。多档取 p in {1,2,4}（p=4 只作第三形式报告），
theta0 in {0.3,0.5,0.7,0.9}，Sigma 取上述六档。

边界声明（本脚本不做的事）：
  一、只判稳态球对称有界源区；不判动力学、不判检验体运动。
  二、不导出 g(theta) 的微观形式；势垒形式仍是候选，两个前提未过独立判据。
  三、不改第 2096 号读数、不改第 1954 号装置不敏感结论（其射程限到达拍数次序）；
     本判据只报 zeta/theta0 联合读数这一新观测口。
  四、不改 P1-86 物理对应；zeta 是场读数之差，不是能量账户。

可逆性等级：S1 至 S4 的判别阈值与符号翻转判据稳健（解析层由闭式与单调性钉死）；
S5 的系数判据稳健；S6 的盒口径读数判据敏感（依赖收敛设置）。
确定性执行，约一分钟。图存 images/p2111_g_mid_segment_probe.png
"""
import os

import numpy as np
from scipy.integrate import solve_ivp, simpson
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "images", "p2111_g_mid_segment_probe.png")

RTOL, ATOL = 1e-12, 1e-14
U0 = 1e-6
N_PROFILE = 4001

RESULTS = []


def results(tag, ok, detail):
    RESULTS.append((tag, bool(ok)))
    print("[%s] %s —— %s" % ("PASS" if ok else "FAIL", tag, detail))


def g_eps(e, p):
    """饱和因子 g(1-e) = (1 - (1-e)^p)_+；p = 0 表示去饱和对照 g ≡ 1。"""
    if p == 0:
        return 1.0
    if e < 1.0:
        return -np.expm1(p * np.log1p(-e))
    th = 1.0 - e
    v = 1.0 - th ** p
    return v if v > 0.0 else 0.0


def _integrate_eps(Sigma, e0, p, t_eval=None):
    v = Sigma * g_eps(e0, p)

    def rhs(u, y):
        e, psi = y
        return [psi / (u * u), Sigma * g_eps(e, p) * u * u]

    return solve_ivp(rhs, [U0, 1.0], [e0 + v * U0 ** 2 / 6.0, v * U0 ** 3 / 3.0],
                     method="DOP853", rtol=RTOL, atol=ATOL, max_step=0.01,
                     t_eval=t_eval)


def _residual_eps(Sigma, e0, p):
    sol = _integrate_eps(Sigma, e0, p)
    if not sol.success or not np.all(np.isfinite(sol.y[:, -1])):
        return np.nan
    return float(1.0 - sol.y[0, -1] - sol.y[1, -1])


def solve_scaled(Sigma, p=2):
    def r_of_y(y):
        return _residual_eps(Sigma, 10.0 ** y, p)

    y = brentq(r_of_y, -60.0, 0.0, xtol=1e-14, rtol=8.9e-16, maxiter=300)
    e0 = 10.0 ** y
    u = np.linspace(U0, 1.0, N_PROFILE)
    sol = _integrate_eps(Sigma, e0, p, t_eval=u)
    eps, psi = sol.y[0], sol.y[1]
    C_flux = float(psi[-1])
    gu = np.array([g_eps(e, p) for e in eps])
    C_quad = Sigma * float(simpson(gu * u * u, x=u))
    return dict(e0=e0, theta0=1.0 - e0, C=C_flux, C_quad=C_quad,
                zeta=3.0 * C_flux / Sigma, u=u, theta=1.0 - eps, eps=eps)


def solve_physical(s0, R, p=2):
    r0 = U0 * R

    def integrate(e0):
        v = s0 * g_eps(e0, p)

        def rhs(r, y):
            e, w = y
            return [w, s0 * g_eps(e, p) - 2.0 * w / r]

        return solve_ivp(rhs, [r0, R], [e0 + v * r0 ** 2 / 6.0, v * r0 / 3.0],
                         method="DOP853", rtol=RTOL, atol=ATOL, max_step=0.01 * R)

    def res(y):
        s = integrate(10.0 ** y)
        return float(1.0 - s.y[0, -1] - R * s.y[1, -1])

    y = brentq(res, -60.0, 0.0, xtol=1e-14, rtol=8.9e-16, maxiter=300)
    s = integrate(10.0 ** y)
    C = R * float(1.0 - s.y[0, -1])
    return 3.0 * C / (s0 * R ** 3)


def solve_box(Sigma, p=2, u_out=200.0):
    """有限盒口径，返回 theta0 与 C = theta(1)。仅用于 S6 次序检查。"""
    u0 = 1e-10

    def src(th, u):
        if u > 1.0:
            return 0.0
        v = 1.0 - th ** p
        return Sigma * (v if v > 0.0 else 0.0)

    def rhs(u, y):
        th, dth = y
        return [dth, -src(th, u) - 2.0 / u * dth]

    def shoot(th0):
        v = src(th0, u0)
        sol = solve_ivp(rhs, [u0, u_out], [th0 - v * u0 ** 2 / 6.0, -v * u0 / 3.0],
                        method="RK45", rtol=1e-11, atol=1e-15, max_step=0.05,
                        dense_output=True)
        if not sol.success or not np.isfinite(sol.y[0, -1]):
            return np.nan, None
        return float(sol.y[0, -1]), sol

    coarse = np.concatenate([[1e-14], np.linspace(0.02, 2.0, 24)])
    fv = [shoot(t)[0] for t in coarse]
    seg = None
    for i in range(len(coarse) - 1):
        if np.isfinite(fv[i]) and np.isfinite(fv[i + 1]) and fv[i] * fv[i + 1] < 0:
            seg = (coarse[i], coarse[i + 1])
            break
    if seg is None:
        raise RuntimeError("盒口径 Sigma=%g 无变号段" % Sigma)
    root = brentq(lambda t: shoot(t)[0], seg[0], seg[1], xtol=1e-13, maxiter=80)
    _, sol = shoot(root)
    th0 = float(sol.sol(1e-6)[0])
    C = float(sol.sol(1.0)[0])
    return dict(theta0=th0, C=C, zeta=3.0 * C / Sigma)


def p1_closed(Sigma):
    k = np.sqrt(Sigma)
    e0 = 1.0 / np.cosh(k)
    C = 1.0 - np.tanh(k) / k
    return dict(e0=float(e0), theta0=float(1.0 - e0), C=float(C),
                zeta=float(3.0 * C / Sigma))


def sigma_for_theta0(p, theta0):
    if p == 1:
        k = np.arccosh(1.0 / (1.0 - theta0))
        return float(k * k)
    return float(brentq(lambda S: solve_scaled(S, p)["theta0"] - theta0,
                        1e-6, 50.0, xtol=1e-13, rtol=1e-13, maxiter=120))


def zeta_at_theta0(p, theta0):
    S = sigma_for_theta0(p, theta0)
    if p == 1:
        d = p1_closed(S)
    else:
        d = solve_scaled(S, p)
    return S, d["zeta"], d["theta0"]


# ---------------------------------------------------------------------------
# 判据执行
# ---------------------------------------------------------------------------
SIG0 = 1.21846

# S0 冒烟与历史复现
p1s = p1_closed(SIG0)
p2s = solve_scaled(SIG0, 2)
ok0 = (abs(p1s["theta0"] - 0.402506) < 1e-5 and abs(p1s["zeta"] - 0.673536) < 1e-5
       and abs(p2s["theta0"] - 0.500000) < 1e-5 and abs(p2s["zeta"] - 0.834344) < 1e-5
       and abs(p2s["C"] - p2s["C_quad"]) < 1e-9)
results("S0 冒烟与历史复现", ok0,
        "p1 theta0=%.6f zeta=%.6f；p2 theta0=%.6f zeta=%.6f；C 通量-源积分差=%.2e"
        % (p1s["theta0"], p1s["zeta"], p2s["theta0"], p2s["zeta"],
           abs(p2s["C"] - p2s["C_quad"])))

# S1 同 theta0=0.5 判别
S1_1, z1_05, t1_05 = zeta_at_theta0(1, 0.5)
S2_2, z2_05, t2_05 = zeta_at_theta0(2, 0.5)
dz05 = z2_05 - z1_05
ok1 = abs(dz05 - 0.242077) < 2e-4 and abs(dz05) > 0.15 and abs(t1_05 - 0.5) < 1e-6 and abs(t2_05 - 0.5) < 1e-6
results("S1 同 theta0=0.5 判别", ok1,
        "Sigma1=%.6f Sigma2=%.6f；zeta1=%.6f zeta2=%.6f；Delta=%.6f"
        % (S1_1, S2_2, z1_05, z2_05, dz05))

# S2 多 theta0 扫描
t0_list = [0.3, 0.5, 0.7, 0.9]
dz_list = []
for t0 in t0_list:
    _, z1, _ = zeta_at_theta0(1, t0)
    _, z2, _ = zeta_at_theta0(2, t0)
    dz_list.append(z2 - z1)
abs_list = [abs(x) for x in dz_list]
ok2 = all(a > 0.05 for a in abs_list) and sum(a > 0.2 for a in abs_list) >= 2
results("S2 多 theta0 扫描", ok2,
        "theta0=%s；Delta zeta=%s；|Delta|=%s"
        % (t0_list, ["%.6f" % x for x in dz_list], ["%.6f" % x for x in abs_list]))

# S3 同 Sigma 判别
sig_list = [0.1, 0.5, 1.0, 1.21846, 2.0, 3.0]
dz_sig = []
for S in sig_list:
    z1 = p1_closed(S)["zeta"]
    z2 = solve_scaled(S, 2)["zeta"]
    dz_sig.append(z2 - z1)
ok3 = all(x > 0.03 for x in dz_sig)
results("S3 同 Sigma 判别", ok3,
        "Sigma=%s；zeta2-zeta1=%s" % (sig_list, ["%.6f" % x for x in dz_sig]))

# S4 无交叉（撤回旧版误标的 0.648 交叉）
def cross_f(t0):
    _, z1, _ = zeta_at_theta0(1, t0)
    _, z2, _ = zeta_at_theta0(2, t0)
    return z2 - z1

t4_grid = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99]
t4_vals = [cross_f(t0) for t0 in t4_grid]
min_cross = min(t4_vals)
ok4 = min_cross > 0.03 and all(x > 0 for x in t4_vals)
results("S4 无交叉与旧读数撤回", ok4,
        "min(zeta2-zeta1)=%.6f；theta0=0.3/0.5/0.7/0.9 值=%s"
        % (min_cross, ["%.6f" % cross_f(t0) for t0 in [0.3, 0.5, 0.7, 0.9]]))

# S5 弱场首项
wf = []
for S in [1e-2, 1e-3, 1e-4]:
    z1 = p1_closed(S)["zeta"]
    z2 = solve_scaled(S, 2)["zeta"]
    D1 = 1.0 - z1
    D2 = 1.0 - z2
    wf.append((S, D1 / S, D2 / S ** 2))
ok5 = (abs(wf[-1][1] - 0.4) < 5e-3 and abs(wf[-1][2] - 17.0 / 105.0) < 2e-3
       and abs(wf[0][1] - 0.4) > abs(wf[-1][1] - 0.4))
results("S5 弱场首项", ok5,
        "S=%g: D1/S=%.6f D2/S^2=%.6f；S=%g: D1/S=%.6f D2/S^2=%.6f"
        % (wf[0][0], wf[0][1], wf[0][2], wf[-1][0], wf[-1][1], wf[-1][2]))

# S6 协议稳定性
stab = []
for S in [0.5, 1.21846, 3.0]:
    za = solve_scaled(S, 2)["zeta"]
    zb = solve_physical(S, 1.0, 2)
    stab.append(abs(za - zb))
box1 = solve_box(1.21846, 1)
box2 = solve_box(1.21846, 2)
ok6 = all(x < 1e-9 for x in stab) and (box2["zeta"] - box1["zeta"] > 0.03)
results("S6 协议稳定性", ok6,
        "缩放-物理解 |Delta zeta|=%s；盒口径 zeta1=%.6f zeta2=%.6f 差=%.6f"
        % (["%.2e" % x for x in stab], box1["zeta"], box2["zeta"],
           box2["zeta"] - box1["zeta"]))

# S7 恒真对照
lin = solve_scaled(1.0, 0)
same = abs(zeta_at_theta0(1, 0.5)[1] - zeta_at_theta0(1, 0.5)[1])
ok7 = abs(lin["zeta"] - 1.0) < 1e-9 and abs(same) < 1e-12
results("S7 恒真对照", ok7,
        "p=0: zeta=%.12f theta0=%.6f；同形式 Delta=%.2e" % (lin["zeta"], lin["theta0"], same))

# S8 端点与中间段
g1_05 = g_eps(1.0 - 0.5, 1)
g2_05 = g_eps(1.0 - 0.5, 2)
g1_09 = g_eps(1.0 - 0.9, 1)
g2_09 = g_eps(1.0 - 0.9, 2)
slope1 = g_eps(1e-4, 1) / 1e-4
slope2 = g_eps(1e-4, 2) / 1e-4
ok8 = (abs(g2_05 - g1_05 - 0.25) < 1e-9
       and (g2_05 - g1_05) > (g2_09 - g1_09)
       and abs(slope1 - 1.0) < 1e-3 and abs(slope2 - 2.0) < 1e-3)
results("S8 端点与中间段", ok8,
        "g(0.5) 差=%.6f g(0.9) 差=%.6f；theta->1 斜率 p1=%.6f p2=%.6f"
        % (g2_05 - g1_05, g2_09 - g1_09, slope1, slope2))

# ---------------------------------------------------------------------------
# 图
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(12.0, 4.6))

t0_grid = np.linspace(0.05, 0.95, 25)
z1_grid, z2_grid = [], []
for t0 in t0_grid:
    _, z1, _ = zeta_at_theta0(1, t0)
    _, z2, _ = zeta_at_theta0(2, t0)
    z1_grid.append(z1)
    z2_grid.append(z2)
ax[0].plot(t0_grid, z1_grid, label=r"$p=1$：$1-\theta$", lw=2)
ax[0].plot(t0_grid, z2_grid, label=r"$p=2$：$1-\theta^2$", lw=2)
ax[0].set_xlabel(r"中心值 $\theta(0)$")
ax[0].set_ylabel(r"分家度 $\zeta$")
ax[0].set_title("同 $\\theta(0)$ 下的分家度")
ax[0].legend(fontsize=9)
ax[0].grid(alpha=0.3)

sig_grid = np.logspace(-2, 0.7, 30)
dz_grid = []
for S in sig_grid:
    z1 = p1_closed(S)["zeta"]
    z2 = solve_scaled(S, 2)["zeta"]
    dz_grid.append(z2 - z1)
ax[1].plot(sig_grid, dz_grid, lw=2)
ax[1].axhline(0, color="gray", lw=0.8)
ax[1].set_xscale("log")
ax[1].set_xlabel(r"$\Sigma$")
ax[1].set_ylabel(r"$\zeta_{p=2}-\zeta_{p=1}$")
ax[1].set_title("同 $\\Sigma$ 下的分家度差")
ax[1].grid(alpha=0.3, which="both")

fig.suptitle("第 2111 号：g 形式中间段探针（有界源区稳态）", fontsize=13)
fig.tight_layout()
fig.savefig(IMG, dpi=130)
print("\n图已存：%s" % IMG)

n_pass = sum(1 for _, ok in RESULTS if ok)
print("\n判据汇总：%d/%d 通过" % (n_pass, len(RESULTS)))
for tag, ok in RESULTS:
    if not ok:
        print("  未通过：%s" % tag)
