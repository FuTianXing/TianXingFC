# -*- coding: utf-8 -*-
"""第 2096 号：SEP 强场侧两读数分家度、远场封顶律与满量程锚的质量角色核对。

背景（[[理论攻坚/SEP强场侧攻坚计划：饱和区两读数分家度、远场封顶律与满量程锚的质量角色核对]]）：
SEP 弱场侧已判「自引力不引入新换算因子」（第 562、565 号）。强场侧两项接口由
2026-10-16 S3 登记后未动：其一，记录饱和区中质量恒等式与写入幅度是否仍取同一份 E；
其二，饱和终态有无引力自能的独立登记通道。

模型（沿用第 910 号有界源区球对称稳态装置，单位 l_P = m_P = G = c = 1）：
缩放坐标 u = r/R，源区 u <= 1：
    theta_uu + 2 theta_u / u = -Sigma * g(theta),      Sigma = s0 R^2
源区外真空解 theta = C / u。饱和因子 g = (1 - theta^p)_+，主档 p = 2，对照 p = 1、4。

两个读数：
    裸质量（质量恒等式读数） M0    = Sigma / 3          （线性情形与远场重合）
    远场质量（引力读数）     M_inf = C = Sigma * ∫_0^1 g(theta) u^2 du
    分家度 zeta = M_inf / M0 = 3 C / Sigma，亏损 Delta = 1 - zeta

三套求解器：
  甲（无穷域）：以亏损 eps = 1 - theta 为状态量，源区边缘精确匹配 theta(1) = Phi(1)，
      即 theta(1) + theta_u(1) = 0。打靶参数取 eps(0)，在对数坐标下求根，故中心亏损
      低于双精度分辨率时仍可解（p = 4、Sigma = 350 档的中心亏损约 1e-16）。
  乙（物理坐标）：同甲的匹配条件，换 r 坐标与 (eps, d_eps/dr) 状态，独立代码路径。
  丙（有限盒）：复刻第 910 号，u_out = 200 上 theta(u_out) = 0，仅用于 E0 同口径复现。
第 965 号量得盒伪影约 0.0011；甲与丙之差即该伪影的旁证。

判据（先于实现写定，见计划第四节）：
  E0 冒烟与历史复现：丙（盒口径）复现第 910 号读数
       Sigma=10.8: u_h=1.5450, theta(0)=0.97874；Sigma_crit=1.2223；Sigma=350: u_h=1.9133；
       另复现第 965 号 W1 的中心亏损（Sigma=328.08 约 1.5e-11）
       容差：u_h 绝对 2e-3、theta(0) 绝对 2e-4、Sigma_crit 绝对 1e-3、中心亏损因子 1.3
       （登记值保留四至五位，容差取其舍入量级）
  E1 两读数分家：zeta < 1（Sigma >= 0.1 各档）且随 Sigma 单调不增
       恒真检验：g ≡ 1 时须得 zeta ≡ 1，E1 判 FAIL
  E2 弱场首项：p=2 时 Delta/Sigma^2 -> 17/105；p=4 时 Delta/Sigma^4 -> 857/31185；
       p=1 时 Delta/Sigma -> 2/5。最小档相对偏差 < 1e-2，且偏差随 Sigma 减半而减小
  E3 远场封顶律：1 - C ≈ (p Sigma)^(-1/2)
       Sigma∈[100,350] 局部对数斜率落在 [-0.56, -0.44]；
       (1-C)(p Sigma)^(1/2) 单调趋近 1，末档偏差 < 5%
  E4 标度律实现检查：物理坐标求解器乙，同 Sigma 三组 (s0, R) 的 zeta 极差 < 1e-9，
       且与求解器甲之差 < 1e-9
  解析闭式核对：p = 1 时亏损方程线性，C = 1 - tanh(sqrt(Sigma))/sqrt(Sigma)、
       中心亏损 = 1/cosh(sqrt(Sigma)) 精确成立，数值须逐位复现（|C - 闭式| < 1e-10）
  E5 形式稳健性：p∈{1,2,4} 定性三条（分家、单调、封顶 C(350) > 0.9）全保持；
       首项阶数奇偶分界（p=1 一阶，p=2、4 分别二、四阶）
  E6 满量程锚的质量角色（满量程点取 x = 1：几何半 R·u_h = 2，写入半探点 u = l_P/R = u_h/2）：
       (A) G_A = theta(u_h/2)，扫描域上的上确界复现 [0.98, 0.99]
       (B) 几何半用裸质量即要求 zeta = 1：Sigma >= Sigma_crit 上 max zeta < 1 - 1e-3，无解
       (C) 写入半用裸质量：l_P 处的记录对裸质量之比就是 zeta = 3C/Sigma，
           1 - sup zeta > 10 * (1 - sup G_A)；另报裸质量为 1 的满量程点（Sigma = 3）处读数。
           （2026-12-13 评审修订：旧定义 theta(Sigma/3) 的探点没有来历，改为读数比）
  E7 地标分家度登记（报告级）：zeta(Sigma_crit) ∈ (0.5, 0.95)；另报 zeta(u_h=1)、zeta(350)
  E8 锚缺口的解析渐近常数（判据轮中补立，先立期望后实现）：
       边缘层亏损剖面 eps ≈ sinh(k u)/(k u cosh k)，k = (p Sigma)^(1/2)；
       写入半探的是视界半径之半 u_h/2 = C，层内深度 k(1 - C) → 1，故
       (1 - G_A) C (p Sigma)^(1/2) → e^(-1)
       p = 1 时 1 - G_A = sinh(kC)/(kC cosh k) 精确成立，须逐位复现（< 1e-9）；
       p = 2、4 末档 |Q/e^(-1) - 1| < 3%，且末档比首档更靠近 e^(-1)

容差预算：ODE 相对容差 1e-12、绝对 1e-14；C 的两条独立路径（边缘通量与源积分）
之差须 < 1e-9，作实现层交叉核对。E2 的最小档取 Delta 不少于 1e-6，使求解误差
（约 1e-12）不进入有效位。E3 的斜率区间由次阶修正量级定。E8 的 3% 取 E3 末档偏差
（p=4 为 1.4%）的两倍：两处偏离同源于 g 的非线性对边缘层剖面的修正，E8 不多出放大环节。

边界声明（本脚本不做的事）：
  一、只判稳态球对称有界源区，不判检验体在强场中的运动。
  二、不判 g 的形式来源；凡依赖 p 的数值标判据敏感。
  三、「远场读数 = 引力质量、裸读数 = 惯性质量」是物理对应假设层，脚本只给模型内两个
     读数不相等这一事实。
  四、不改第 965 号全域定案，不调 R_S 与 s0 的数值。

可逆性等级：E1、E5 的定性部分判据稳健；E2 的系数、E3 的常数、E7 的地标读数判据敏感
（依赖 p 的取值）；E8 的常数 e^(-1) 与 1/2 幂不依赖 p 的取值（只以 (p Sigma)^(1/2) 为尺度）。确定性执行，约一分钟。图存 images/p2096_sep_strongfield_split.png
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
IMG = os.path.join(ROOT, "images", "p2096_sep_strongfield_split.png")

RTOL, ATOL = 1e-12, 1e-14
U0 = 1e-6
N_PROFILE = 4001

RESULTS = []


def results(tag, ok, detail):
    RESULTS.append((tag, bool(ok)))
    print("[%s] %s —— %s" % ("PASS" if ok else "FAIL", tag, detail))


def g_eps(e, p):
    """饱和因子 g(1-e) = (1 - (1-e)^p)_+；p = 0 表示去饱和对照 g ≡ 1。
    0 <= e < 1 一律走 expm1/log1p 稳定式：直接写 1 - (1-e)^p 的相消误差会积成约 4e-10
    的远场强度地板（加密容差不收敛），p = 1 的解析闭式核对据此定位。"""
    if p == 0:
        return 1.0
    if e < 1.0:
        return -np.expm1(p * np.log1p(-e))
    th = 1.0 - e
    v = 1.0 - th ** p
    return v if v > 0.0 else 0.0


# ---------------------------------------------------------------------------
# 求解器甲：缩放坐标，无穷域，状态 (eps, Psi)，Psi = u^2 eps_u
# ---------------------------------------------------------------------------
def _integrate_eps(Sigma, e0, p, t_eval=None):
    v = Sigma * g_eps(e0, p)

    def rhs(u, y):
        e, psi = y
        return [psi / (u * u), Sigma * g_eps(e, p) * u * u]

    return solve_ivp(rhs, [U0, 1.0], [e0 + v * U0 ** 2 / 6.0, v * U0 ** 3 / 3.0],
                     method="DOP853", rtol=RTOL, atol=ATOL, max_step=0.01,
                     t_eval=t_eval)


def _residual_eps(Sigma, e0, p):
    """残差 theta(1) - Phi(1) = (1 - eps(1)) - Psi(1)，随 e0 单调减。"""
    sol = _integrate_eps(Sigma, e0, p)
    if not sol.success or not np.all(np.isfinite(sol.y[:, -1])):
        return np.nan
    return float(1.0 - sol.y[0, -1] - sol.y[1, -1])


def solve_scaled(Sigma, p=2):
    """返回 dict：e0=1-theta(0)、C（边缘通量）、C_quad（源积分）、theta(0)、剖面。"""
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
    return dict(e0=e0, theta0=1.0 - e0, C=C_flux, C_quad=C_quad, u=u,
                theta=1.0 - eps, eps=eps)


# ---------------------------------------------------------------------------
# 求解器甲′：线性对照专用的 theta 形式（p = 0），走同一后处理
# ---------------------------------------------------------------------------
def solve_linear(Sigma):
    def rhs(u, y):
        th, phi = y
        return [-phi / (u * u), Sigma * u * u]

    sol = solve_ivp(rhs, [U0, 1.0], [Sigma / 2.0 - Sigma * U0 ** 2 / 6.0, Sigma * U0 ** 3 / 3.0],
                     method="DOP853", rtol=RTOL, atol=ATOL, max_step=0.01)
    return dict(e0=1.0 - Sigma / 2.0, theta0=float(sol.y[0, 0] + Sigma * U0 ** 2 / 6.0),
                C=float(sol.y[1, -1]), C_quad=np.nan)


# ---------------------------------------------------------------------------
# 求解器乙：物理坐标，状态 (eps, d_eps/dr)，独立代码路径（E4 用）
# ---------------------------------------------------------------------------
def solve_physical(s0, R, p=2):
    r0 = U0 * R

    def integrate(e0, t_eval=None):
        v = s0 * g_eps(e0, p)

        def rhs(r, y):
            e, w = y
            return [w, s0 * g_eps(e, p) - 2.0 * w / r]

        return solve_ivp(rhs, [r0, R], [e0 + v * r0 ** 2 / 6.0, v * r0 / 3.0],
                         method="DOP853", rtol=RTOL, atol=ATOL, max_step=0.01 * R,
                         t_eval=t_eval)

    def res(y):
        s = integrate(10.0 ** y)
        return float(1.0 - s.y[0, -1] - R * s.y[1, -1])

    y = brentq(res, -60.0, 0.0, xtol=1e-14, rtol=8.9e-16, maxiter=300)
    s = integrate(10.0 ** y)
    C = R * float(1.0 - s.y[0, -1])
    return 3.0 * C / (s0 * R ** 3)


# ---------------------------------------------------------------------------
# 求解器丙：有限盒，复刻第 910 号（RK45，u_out = 200，theta(u_out) = 0）
# ---------------------------------------------------------------------------
def solve_box(Sigma, p=2, u_out=200.0):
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
    f = lambda u: float(sol.sol(u)[0]) - 0.5
    if th0 < 0.5:
        uh = np.nan
    else:
        grid = np.linspace(1e-6, u_out, 20001)
        vals = np.array([f(g_) for g_ in grid])
        k = int(np.max(np.nonzero(vals > 0)[0]))
        uh = brentq(f, grid[k], grid[k + 1], xtol=1e-12)
    return dict(theta0=th0, uh=uh)


def horizon(d):
    """最外层 theta = 1/2 的位置；剖面全程低于 1/2 时返回 nan。"""
    th, u = d["theta"], d["u"]
    if th[0] < 0.5:
        return np.nan
    if th[-1] >= 0.5:
        return 2.0 * d["C"]
    k = int(np.argmax(th < 0.5))
    return brentq(lambda x: float(np.interp(x, u, th)) - 0.5, u[k - 1], u[k], xtol=1e-13)


def zeta_of(d, Sigma):
    return 3.0 * d["C"] / Sigma


def theta_at(Sigma, p, uq):
    """剖面在源区内一点 uq 的取值，精确到求解器容差：把 uq 并入 t_eval 重积分，
    避开等距网格线性插值的 O(h^2) 误差（Sigma=350 档约 1e-7，已进入 E8 的末位）。"""
    d = get(Sigma, p)
    te = np.sort(np.append(d["u"], float(uq)))
    sol = _integrate_eps(Sigma, d["e0"], p, t_eval=te)
    return 1.0 - float(sol.y[0, int(np.searchsorted(te, float(uq)))])


def gap_A(S, p):
    """写入半读数 1 - G_A 及远场强度 C；视界外置时 u_h/2 = C 落在源区内的边缘层中。"""
    d = get(S, p)
    return 1.0 - theta_at(S, p, horizon(d) / 2.0), d["C"]


# ---------------------------------------------------------------------------
# 冒烟
# ---------------------------------------------------------------------------
print("== 冒烟：线性闭式与实现层交叉 ==")
lin = solve_linear(2.0)
results("冒烟 线性闭式", abs(lin["theta0"] - 1.0) < 1e-9 and abs(lin["C"] - 2.0 / 3.0) < 1e-9,
        "theta(0)=%.12f（期望 1）C=%.12f（期望 2/3）" % (lin["theta0"], lin["C"]))
sm = solve_scaled(10.8)
Ctiny = solve_scaled(1e-12)["C"]
results("冒烟 去注入极限", abs(Ctiny / 1e-12 - 1.0 / 3.0) < 1e-9,
        "Sigma→0 时 C/(Sigma/3)-1 = %.2e" % (Ctiny / 1e-12 * 3.0 - 1.0))

# ---------------------------------------------------------------------------
# E0 历史读数复现（丙，盒口径）与去伪影读数（甲，无穷域）
# ---------------------------------------------------------------------------
print("\n== E0 历史读数复现（盒口径，第 910、965 号） ==")
b108 = solve_box(10.8)
b350 = solve_box(350.0)
b328 = solve_box(328.08)
Sigma_crit_box = brentq(lambda S: solve_box(S)["theta0"] - 0.5, 1.0, 1.5, xtol=1e-9)
e0_ok = (abs(b108["uh"] - 1.5450) < 2e-3 and abs(b108["theta0"] - 0.97874) < 2e-4
         and abs(Sigma_crit_box - 1.2223) < 1e-3 and abs(b350["uh"] - 1.9133) < 2e-3
         and abs(1.0 - b328["theta0"]) / 1.5e-11 < 1.3)
results("E0 盒口径历史复现", e0_ok,
        "Σ=10.8: u_h=%.4f θ(0)=%.5f；Σ_crit=%.4f；Σ=350: u_h=%.4f；Σ=328.08 中心亏损 %.2e（登记 1.5e-11）"
        % (b108["uh"], b108["theta0"], Sigma_crit_box, b350["uh"], 1.0 - b328["theta0"]))
Sigma_crit = brentq(lambda S: solve_scaled(S)["theta0"] - 0.5, 1.0, 1.5, xtol=1e-12)
i350 = solve_scaled(350.0)
print("  无穷域去伪影读数：Σ=10.8: u_h=%.4f θ(0)=%.6f；Σ_crit=%.5f；Σ=350: u_h=%.5f；"
      "Σ=328.08 中心亏损 %.3e" % (horizon(sm), sm["theta0"], Sigma_crit, horizon(i350),
                             solve_scaled(328.08)["e0"]))

# ---------------------------------------------------------------------------
# 主扫描（p = 2）
# ---------------------------------------------------------------------------
print("\n== 主扫描 p = 2（无穷域） ==")
SIG = np.logspace(-3, np.log10(350.0), 48)
cache = {}


def get(Sigma, p=2):
    key = (round(float(Sigma), 10), p)
    if key not in cache:
        cache[key] = solve_scaled(float(Sigma), p)
    return cache[key]


for S in SIG:
    get(S)
ZETA = np.array([zeta_of(get(S), S) for S in SIG])
CC = np.array([get(S)["C"] for S in SIG])
T0 = np.array([get(S)["theta0"] for S in SIG])
UH = np.array([horizon(get(S)) for S in SIG])
xq = max(abs(get(S)["C"] - get(S)["C_quad"]) / get(S)["C"] for S in SIG)
results("实现层 两路径交叉核对", xq < 1e-9, "max |C_flux - C_quad| / C = %.2e" % xq)
uh_dev = [abs(h - 2 * get(S)["C"]) for S, h in zip(SIG, UH) if np.isfinite(h) and h > 1]
results("实现层 视界外置恒等式 u_h = 2C", max(uh_dev) < 1e-9, "max |u_h - 2C| = %.2e" % max(uh_dev))
th_form = solve_ivp(lambda u, y: [-y[1] / u ** 2, 10.8 * (1.0 - y[0] ** 2) * u * u], [U0, 1.0],
                    [sm["theta0"] - 10.8 * (1 - sm["theta0"] ** 2) * U0 ** 2 / 6.0,
                     10.8 * (1 - sm["theta0"] ** 2) * U0 ** 3 / 3.0],
                    method="DOP853", rtol=RTOL, atol=ATOL, max_step=0.01)
results("实现层 theta 形式与 eps 形式一致", abs(th_form.y[1, -1] - sm["C"]) < 1e-9,
        "Σ=10.8 两形式 C 之差 %.2e" % abs(th_form.y[1, -1] - sm["C"]))

print("Σ          θ(0)        C          ζ          1-ζ        u_h")
for S, t0, c, e, h in zip(SIG, T0, CC, ZETA, UH):
    print("%.4e  %.7f  %.7f  %.6e  %.6e  %.5f" % (S, t0, c, e, 1 - e, h))

# E1 分家
print("\n== E1 两读数分家 ==")
m1 = SIG >= 0.1
mono = np.all(np.diff(ZETA[m1]) <= 1e-12)
results("E1 分家且单调", np.all(ZETA[m1] < 1.0 - 1e-12) and mono,
        "Σ≥0.1 各档 ζ 最大 %.6f（<1），单调不增 %s；Σ_crit 处 ζ=%.4f"
        % (ZETA[m1].max(), mono, zeta_of(get(Sigma_crit), Sigma_crit)))
null_dev = max(abs(3.0 * solve_linear(S)["C"] / S - 1.0) for S in (0.1, 1.0, 10.0))
results("E1 恒真检验（去饱和须 FAIL）", null_dev < 1e-10,
        "g≡1 时 |ζ-1| 最大 %.2e，去饱和后 E1 的「ζ<1」不成立" % null_dev)

# E2 弱场首项
print("\n== E2 弱场首项 ==")
specs = {2: (17.0 / 105.0, 2, (0.01, 0.02, 0.04)),
         4: (857.0 / 31185.0, 4, (0.1, 0.2, 0.4)),
         1: (2.0 / 5.0, 1, (0.01, 0.02, 0.04))}
e2_ok = True
e2_notes = []
for p, (coef, order, Ss) in specs.items():
    devs = []
    for S in Ss:
        devs.append((1.0 - zeta_of(get(S, p), S)) / S ** order / coef - 1.0)
    ok = abs(devs[0]) < 1e-2 and abs(devs[0]) < abs(devs[1]) < abs(devs[2])
    e2_ok = e2_ok and ok
    e2_notes.append("p=%d 相对偏差 %s" % (p, "/".join("%.2e" % x for x in devs)))
results("E2 弱场首项", e2_ok, "；".join(e2_notes))

# E3 远场封顶律
print("\n== E3 远场封顶律 ==")
S3 = np.array([100.0, 140.0, 200.0, 280.0, 350.0])
e3_ok, e3_notes = True, []
for p in (2, 1, 4):
    y1 = np.array([1.0 - get(S, p)["C"] for S in S3])
    slope = np.polyfit(np.log(S3), np.log(y1), 1)[0]
    kvals = y1 * np.sqrt(p * S3)
    mono_k = np.all(np.diff(np.abs(kvals - 1.0)) < 0)
    ok = (-0.56 <= slope <= -0.44) and mono_k and abs(kvals[-1] - 1.0) < 0.05
    if p == 2:
        e3_ok = ok
    e3_notes.append("p=%d 斜率 %.4f、末档 %.4f" % (p, slope, kvals[-1]))
    print("p=%d：(1-C)(pΣ)^{1/2} = %s" % (p, "  ".join("%.4f" % x for x in kvals)))
results("E3 远场封顶律", e3_ok, "；".join(e3_notes) + "（主档 p=2 判定）")
results("E3 恒真检验（去饱和须 FAIL）", solve_linear(350.0)["C"] > 100.0,
        "g≡1 时 C=Σ/3=%.1f 无界增长，封顶律不成立" % solve_linear(350.0)["C"])

# E4 标度律实现检查（物理坐标独立求解器）
print("\n== E4 标度律实现检查 ==")
pairs = [(0.3, 6.0), (1.2, 3.0), (4.8, 1.5)]
e4 = [solve_physical(s0, R) for s0, R in pairs]
scaled = zeta_of(get(10.8), 10.8)
results("E4 标度律", max(e4) - min(e4) < 1e-9 and max(abs(x - scaled) for x in e4) < 1e-9,
        "物理坐标三组 ζ = %s，极差 %.2e；与缩放坐标 ζ=%.9f 之差 %.2e"
        % ("  ".join("%.9f" % x for x in e4), max(e4) - min(e4), scaled,
           max(abs(x - scaled) for x in e4)))

# 解析闭式核对：p = 1 时 g = 1 - theta = eps，亏损方程 eps'' + 2eps'/u = Sigma eps 为线性，
# 正则解 eps = A sinh(k u)/u（k = sqrt(Sigma)），边缘匹配给 A k cosh k = 1，
# 故 C = 1 - tanh(k)/k、中心亏损 = 1/cosh(k) 精确成立。数值须逐位复现。
print("\n== 解析闭式核对（p = 1） ==")
cf_dev, cf_c = 0.0, 0.0
for S in (1.0, 10.0, 100.0, 350.0):
    d = solve_scaled(S, p=1)
    k = np.sqrt(S)
    cf_dev = max(cf_dev, abs(d["C"] - (1.0 - np.tanh(k) / k)))
    cf_c = max(cf_c, abs(d["e0"] - 1.0 / np.cosh(k)))
results("解析闭式 p=1：C = 1 - tanh(k)/k", cf_dev < 1e-10 and cf_c < 1e-12,
        "四档 |C - 闭式| 最大 %.2e；中心亏损 1/cosh(k) 最大偏差 %.2e" % (cf_dev, cf_c))

# E5 形式稳健性
print("\n== E5 形式稳健性 ==")
SIG5 = np.logspace(-1, np.log10(350.0), 30)
e5_ok = True
for p in (1, 2, 4):
    e = np.array([zeta_of(get(S, p), S) for S in SIG5])
    c350 = get(350.0, p)["C"]
    ok = np.all(e < 1.0) and np.all(np.diff(e) <= 1e-12) and c350 > 0.9
    e5_ok = e5_ok and ok
    print("p=%d：ζ(0.1)=%.6f ζ(350)=%.3e C(350)=%.4f 定性三条 %s" % (p, e[0], e[-1], c350, ok))
results("E5 定性三条跨形式保持", e5_ok,
        "p∈{1,2,4} 分家、单调、封顶全保持；首项阶数奇偶分界（p=1 一阶，p=2、4 为二、四阶）")

# E6 满量程锚的质量角色。满量程点取 x = 1：几何半 R·u_h = 2 给 R = 2/u_h，
# 写入半的探点 u = l_P/R = u_h/2；视界外置时 u_h = 2C，探点即 C。
print("\n== E6 满量程锚的质量角色 ==")
S6 = np.concatenate([np.logspace(np.log10(1.3), 1.3, 30), np.linspace(20.0, 350.0, 34)])
GA, ZC = [], []
for S in S6:
    d = get(S)
    h = horizon(d)
    GA.append(float(np.interp(h / 2.0, d["u"], d["theta"])) if h <= 2.0 else 2.0 * d["C"] / h)
    ZC.append(zeta_of(d, S))
GA, ZC = np.array(GA), np.array(ZC)
supA = GA.max()
zeta_crit = zeta_of(get(Sigma_crit), Sigma_crit)
zeta_3 = zeta_of(get(3.0), 3.0)
g328, _ = gap_A(328.08, 2)
print("  与第 965 号对表：Σ=328.08 档 1-G_A = %.5f（该轮由盒口径外推估计约 0.0144）；Σ=350 档 %.5f"
      % (g328, 1.0 - supA))
results("E6(A) 原式上确界复现", 0.98 <= supA <= 0.99,
        "扫描域 Σ≤350 上 sup G_A = %.4f（Σ=%.1f 处）；第 910 号盒口径 0.9875、第 965 号无穷域缺口约 0.0144"
        % (supA, S6[GA.argmax()]))
results("E6(B) 几何半用裸质量无解",
        ZETA[SIG >= Sigma_crit].max() < 1.0 - 1e-3 and zeta_crit < 1.0 - 1e-3,
        "几何半改读裸质量即要求 ζ = 1；ζ 在视界存在域上的上确界在 Σ_crit 处，为 %.4f < 1" % zeta_crit)
results("E6(C) 写入半用裸质量缺口更大", (1.0 - zeta_crit) > 10.0 * (1.0 - supA),
        "写入半改读裸质量后，l_P 处的记录对裸质量之比就是 ζ；上确界 %.4f（Σ_crit 处），"
        "裸质量为 1 的满量程点（Σ=3）处 %.4f；缺口 %.4f 是 (A) 缺口 %.4f 的 %.1f 倍"
        % (zeta_crit, zeta_3, 1 - zeta_crit, 1 - supA, (1 - zeta_crit) / (1 - supA)))

# E7 地标分家度
print("\n== E7 地标分家度 ==")
S_uh1 = brentq(lambda S: horizon(get(S)) - 1.0, 1.3, 4.0, xtol=1e-10)
e_c, e_1, e_350 = (zeta_of(get(Sigma_crit), Sigma_crit), zeta_of(get(S_uh1), S_uh1),
                   zeta_of(get(350.0), 350.0))
results("E7 视界形成处 ζ 落在 (0.5, 0.95)", 0.5 < e_c < 0.95,
        "ζ(Σ_crit=%.5f)=%.4f；ζ(u_h=1, Σ=%.4f)=%.4f；ζ(350)=%.6f；M0/M∞(350)=%.1f"
        % (Sigma_crit, e_c, S_uh1, e_1, e_350, 1.0 / e_350))

# E8 锚缺口的解析渐近常数
print("\n== E8 锚缺口的解析渐近常数 ==")
S8 = (100.0, 140.0, 200.0, 280.0, 350.0)
EINV = float(np.exp(-1.0))
err1 = []
for S in S8:
    k = np.sqrt(S)
    Ck = get(S, 1)["C"]
    closed = 1.0 - np.sinh(k * Ck) / (k * Ck * np.cosh(k))
    err1.append(abs((1.0 - gap_A(S, 1)[0]) - closed))
results("E8(A) p=1 锚缺口闭式", max(err1) < 1e-9,
        "1 - G_A = sinh(kC)/(kC cosh k) —— 五档最大差 %.2e" % max(err1))
Q = {}
for p in (1, 2, 4):
    Q[p] = np.array([(lambda g, C: g * C * np.sqrt(p * S))(*gap_A(S, p)) for S in S8])
    print("p=%d：(1-G_A)·C·(pΣ)^{1/2} = %s   （极限 e^(-1) = %.6f）"
          % (p, "  ".join("%.4f" % q for q in Q[p]), EINV))
end_ok = all(abs(Q[p][-1] / EINV - 1.0) < 0.03 for p in (2, 4))
closer = all(abs(Q[p][-1] - EINV) < abs(Q[p][0] - EINV) for p in (2, 4))
results("E8(B) 常数 e^(-1) 与收拢", end_ok and closer,
        "p=2 末档偏离 %+.2f%%，p=4 末档偏离 %+.2f%%；两档自首档向 e^(-1) 收拢 %s"
        % (100 * (Q[2][-1] / EINV - 1), 100 * (Q[4][-1] / EINV - 1), closer))

# ---------------------------------------------------------------------------
# 图
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(12.5, 9))
a = ax[0, 0]
for p in (1, 2, 4):
    a.loglog(SIG5, [zeta_of(get(S, p), S) for S in SIG5], label="p=%d" % p)
a.loglog(SIG5, 3.0 / SIG5, "k--", lw=1, label="渐近 3/Σ")
a.set_xlabel("Σ = s0 R²"); a.set_ylabel("ζ = M∞ / M0")
a.set_title("(a) 分家度：远场质量对裸质量之比"); a.legend(); a.grid(True, which="both", alpha=0.3)
b = ax[0, 1]
S3p = np.logspace(1.0, np.log10(350.0), 26)
for p in (1, 2, 4):
    b.loglog(S3p, [1.0 - get(S, p)["C"] for S in S3p], "o-", ms=3, label="p=%d" % p)
b.loglog(S3p, (2.0 * S3p) ** -0.5, "k--", lw=1, label="斜率 -1/2 参照")
b.set_xlabel("Σ"); b.set_ylabel("1 - C"); b.set_title("(b) 远场强度封顶：缺口按 Σ^{-1/2}")
b.legend(); b.grid(True, which="both", alpha=0.3)
c = ax[1, 0]
for S in (0.5, Sigma_crit, 3.0, 10.8, 350.0):
    d = get(S)
    c.plot(d["u"], d["theta"], label="Σ=%.4g" % S)
c.axhline(0.5, color="k", ls=":", lw=1); c.axvline(1.0, color="gray", ls=":", lw=1)
c.set_xlabel("u = r / R"); c.set_ylabel("θ"); c.set_ylim(0, 1.02)
c.set_title("(c) 源区剖面与视界线 θ=1/2（灰点线为源区边缘）"); c.legend(); c.grid(True, alpha=0.3)
dax = ax[1, 1]
dax.semilogx(S6, GA, label="(A) x 读作远场质量（第 910 号原式）")
dax.semilogx(S6, ZC, label="(C) 写入半改用裸质量（读数比 3C/Σ）")
S_as = S6[S6 > S_uh1]
dax.semilogx(S_as, [1.0 - EINV / (get(S)["C"] * np.sqrt(2.0 * S)) for S in S_as], "k:", lw=1.4,
             label="(A) 的解析渐近 1 - e^(-1)/(C·√(2Σ))")
dax.set_ylim(0, 1.02)
dax.set_title("(d) 满量程锚两种写法的趋近曲线"); dax.legend(); dax.grid(True, alpha=0.3)
fig.suptitle("第 2096 号：SEP 强场侧两读数分家度与远场封顶律（主档 p=2）", fontsize=13)
fig.tight_layout()
fig.savefig(IMG, dpi=130)
print("\n图已存：%s" % IMG)

# 论文用单图：四个面板各自存盘（一图一读数，不跨节复用），从同一张合成图裁出
fig.canvas.draw()
PANELS = (("zeta_curve", ax[0, 0]), ("cap_law", ax[0, 1]), ("profiles", ax[1, 0]), ("anchor_gap", ax[1, 1]))
for name, pane in PANELS:
    pane.set_title(pane.get_title().split(") ", 1)[-1])  # 单图不带面板字母（合成图已先行存盘）
    box = pane.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
    single = os.path.join(ROOT, "images", "p2096_%s.png" % name)
    fig.savefig(single, dpi=170, bbox_inches=box)
    print("单图已存：%s" % single)

n_pass = sum(1 for _, ok in RESULTS if ok)
print("\n判据汇总：%d/%d 通过" % (n_pass, len(RESULTS)))
for tag, ok in RESULTS:
    if not ok:
        print("  未通过：%s" % tag)
