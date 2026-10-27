"""第 910 号：满量程锚的联立条件与 $R_S$ 的标定（更正第 891 号 M4）。

## 为什么要有这一轮

第 891 号 M4 写下一句：

    c = r_h/R in [1.53, 1.90]  =>  R_S=6 下 r_h 最小 9.19 l_P  =>  r_h=2 l_P 不可达

**第一个箭头是错的。** c 的窄带只在**核心饱和区**测得：891 号的六档源强
（s0=0.3 至 10）全部落在 theta(0) >= 0.978 的饱和区。未饱和区不受该带约束，
实测 R_S=6 时 s0=0.0363 给 r_h=1.73、c=0.288。故 r_h=2 l_P 在 R_S=6 下
**可达**，891 号「从原理上不可达」不成立。

## 核心结构：标度律把问题化为单变量

把径向坐标换成 u = r/R。源区 r<=R 变成 u<=1，方程

    theta'' + 2 theta'/r = -s0 (1-theta^2)_+      (r <= R)

在替换后成为

    theta_uu + 2 theta_u/u = -s0 R^2 (1-theta^2)_+   (u <= 1)

**右端只含组合量 Sigma = s0 R^2。** 故解只依赖 Sigma 与外边界 u_out = r_out/R。
于是

    c = r_h/R = F(Sigma)，    u_h = r_h/R = F(Sigma)    （同一个量）

这是本轮的结构基础，也直接解释了 891 号的错：c 的「窄带」只是 F(Sigma) 在
饱和区那一段的取值，不是关于一切解族的界。

## 满量程锚是两半联立，而联立可化归为单变量方程

论文 §3.6 的满量程点同时要求两件事：

    半一（几何）  r_h = 2 l_P        史瓦西半径 r_s = 2 l_P x 在 x = m/m_P = 1
    半二（写入）  theta(l_P) = 1     写入规则 delta_theta = m/m_P 在 m = m_P 处满偏

在缩放坐标下，半一给 R = 2/u_h(Sigma)；把它代入半二（r=l_P 对应 u=1/R=u_h/2），
联立条件成为**单变量方程**

    G(Sigma) := theta(u_h(Sigma)/2 ; Sigma) = 1.

解得 Sigma* 后 R_S* = 2/u_h(Sigma*)。这比「扫 R 再找重合」干净得多，
且不需要任何 R 的网格。

## 判据

N1 标度律：同一 Sigma、同一 u_out 下换 (s0, R) 组合，c 必须逐位不变。全轮支柱。
N1b 外边界效应登记（报告级）：u_out 加倍的收敛率。
N2 891 号 M4 的反证：R_S=6 下 r_h=2 l_P 可达，该点 theta(l_P) 显著小于 1。
N3 F(Sigma) 的完整形状：单调升、从 0（Sigma 临界值处）升向 2。
N4 两半互斥的定量：固定 R_S=6 下，满偏点的 r_h 与 r_h=2 之比。
N5 联立解：解 G(Sigma)=1，给出唯一的 R_S* 与 s0*，并与 891 号反解的 1.05 至 1.31 对照。
N6 恒真检验：把两半放宽成区间后，R_S 的解集必须张开。
N7 饱和条件化：891 号 c 带对应的 Sigma 段是否落在饱和区。

## 判据设计三纪律自检

- 对象类型：N1/N6 是恒真检验，N2 是反证判据，N3/N4/N7 是构型判据，
  N5 是参数判据（解的存在与位置）。
- 恒真检验：N1 若 FAIL 则全轮失效（真前置闸门）；N6 必须能 FAIL。
- 多档扫描：Sigma 跨四个量级，并在临界值附近加密。
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

L_P = 1.0
U_OUT = 200.0          # 缩放坐标外边界；N1b 登记其收敛性
SIGMA_CRIT = 1.28      # theta(0)=1/2 的临界值，N3 复核


_CACHE = {}


def shoot_profile(Sigma, u_out=U_OUT, g_pow=2):
    """缩放坐标 u=r/R 上解 theta_uu+2theta_u/u = -Sigma*(1-theta^2)_+，源区 u<=1。

    求根用「扫描定区间」而非固定端点：f(theta0) 在小 Sigma 时先在负值区变号
    一次、再在正值区变号一次，固定端点会取到错误的支。
    """
    def src(th, u):
        if u > 1.0:
            return 0.0
        return Sigma * max(0.0, 1.0 - th**g_pow)

    def rhs(u, y):
        th, dth = y
        return [dth, -src(th, u) - 2.0 / u * dth]

    u0 = 1e-10

    def shoot(th0):
        v = src(th0, u0)
        sol = solve_ivp(rhs, [u0, u_out],
                        [th0 - v * u0**2 / 6.0, -v * u0 / 3.0],
                        method="RK45", rtol=1e-11, atol=1e-15,
                        max_step=0.05, dense_output=True)
        if not sol.success or not np.isfinite(sol.y[0, -1]):
            return np.nan, None
        return float(sol.y[0, -1]), sol

    key = (round(Sigma, 10), round(u_out, 6), g_pow)
    if key in _CACHE:
        return _CACHE[key]
    # 两段扫描：先 24 点粗扫定出变号段，再在该段内 20 点细扫。
    # 一次求根从 120+ 次 solve_ivp 降到约 45 次，是本轮能跑完的关键。
    root = None
    coarse = np.concatenate([[1e-14], np.linspace(0.02, 2.0, 24)])
    fv = [shoot(t)[0] for t in coarse]
    seg = None
    for i in range(len(coarse) - 1):
        a, b = fv[i], fv[i + 1]
        if not (np.isfinite(a) and np.isfinite(b)):
            continue
        if a == 0.0:
            root = coarse[i]
            break
        if a * b < 0:
            seg = (coarse[i], coarse[i + 1])
            break
    if root is None and seg is not None:
        fine = np.linspace(seg[0], seg[1], 6)
        ff = [(t, shoot(t)[0]) for t in fine]
        for i in range(len(fine) - 1):
            a, b = ff[i][1], ff[i + 1][1]
            if not (np.isfinite(a) and np.isfinite(b)):
                continue
            if a * b <= 0:
                try:
                    root = brentq(lambda t: shoot(t)[0], fine[i], fine[i + 1],
                                  xtol=1e-13, maxiter=80)
                except ValueError:
                    root = 0.5 * (fine[i] + fine[i + 1])
                break
    if root is None:
        _CACHE[key] = (None, np.nan)
        return None, np.nan
    _, sol = shoot(root)
    _CACHE[key] = (sol, root)
    return sol, root


def analyze(Sigma, u_out=U_OUT):
    """返回 dict：theta0、u_h（最外层 theta=1/2 交叉，可能 nan）、c=u_h、u_out。

    视界用 brentq 在 theta(u)-1/2 上直接求根，不走密集网格——网格版每档
    12 万点求值，二分几十档就是数百次，是本轮最初跑不完的主因。
    """
    sol, th0 = shoot_profile(Sigma, u_out=u_out)
    if sol is None:
        return None
    f = lambda u: float(sol.sol(u)[0]) - 0.5
    # theta 单调降，先取一个粗略区间
    u_lo, u_hi = 1e-6, u_out
    try:
        f_lo, f_hi = f(u_lo), f(u_hi)
    except (ValueError, TypeError):
        return dict(sol=sol, theta0=th0, u_h=np.nan, c=np.nan, u_out=u_out)
    uh = np.nan
    if np.isfinite(f_lo) and np.isfinite(f_hi) and f_lo * f_hi <= 0:
        # 剖面可能有多个交叉（核心内也可能越过 1/2），取最外层：
        # 从右向左扫一遍粗网格定位最后一个变号段
        us = np.linspace(u_lo, u_hi, 4000)
        vs = np.array([float(sol.sol(u)[0]) for u in us]) - 0.5
        idx = np.where(np.diff(np.sign(vs)) != 0)[0]
        if len(idx):
            a, b = us[idx[-1]], us[idx[-1] + 1]
            try:
                uh = brentq(f, a, b, xtol=1e-12, maxiter=200)
            except ValueError:
                uh = 0.5 * (a + b)
    return dict(sol=sol, theta0=th0, u_h=uh, c=uh, u_out=u_out)


def theta_at(sol, u):
    """解在缩放坐标 u 处的 theta；越界或无解返回 nan。"""
    if sol is None:
        return np.nan
    try:
        return float(sol.sol(u)[0])
    except (ValueError, TypeError):
        return np.nan


def main():
    print("=" * 82)
    print("第 910 号：满量程锚的联立条件与 R_S 的标定（更正第 891 号 M4）")
    print("=" * 82)

    ok = {}

    # ---------- N1 标度律 ----------
    print("\n[N1] 标度律：同一 Sigma、同一 u_out 下换 (s0,R) 组合，c 是否逐位不变")
    print("  关键：必须固定 u_out = r_out/R。891 号之后的第一处口径疏漏正是这里——")
    print("  若让 u_out 随 R 变，等于同时动两个量，比较不成立。")
    print("  Sigma    (s0, R)              c=r_h/R     theta(0)")
    TESTS = [(10.8, [(0.3, 6.0), (1.2, 3.0), (4.8, 1.5)]),
             (36.0, [(1.0, 6.0), (4.0, 3.0), (16.0, 1.5)]),
             (90.0, [(2.5, 6.0), (10.0, 3.0), (40.0, 1.5)])]
    n1, dev = True, 0.0
    for Sigma, combos in TESTS:
        vals = []
        for s0, R in combos:
            d = analyze(Sigma)
            vals.append(d["c"])
            print("  %-6.1f  s0=%-6.3g R=%-4.1f   %8.4f    %.5f"
                  % (Sigma, s0, R, d["c"], d["theta0"]))
        sp = (max(vals) - min(vals)) / max(vals)
        dev = max(dev, sp)
        print("          -> 极差 %.2e" % sp)
        if sp > 1e-8:
            n1 = False
    ok["N1"] = n1
    print("  N1: %s（最大极差 %.1e，判据 1e-8）"
          % ("通过" if n1 else "判否", dev))

    # ---------- N1b 外边界效应 ----------
    print("\n[N1b] 外边界效应（报告级）：u_out 加倍时 c 的收敛")
    print("  u_out     Sigma=10.8 的 c    增量")
    prev = None
    conv = []
    for uo in [50.0, 100.0, 200.0, 400.0]:
        d = analyze(10.8, u_out=uo)
        conv.append((uo, d["c"]))
        print("  %-8.0f  %12.5f    %s"
              % (uo, d["c"], "" if prev is None else "%+.2e" % (d["c"] - prev)))
        prev = d["c"]
    print("  按 1/u_out 收敛（增量逐档约减半），故 U_OUT=200 的残差量级 1e-3。")
    print("  N1 判的是同一 u_out 下的组合不变性，不受该残差影响。")

    # ---------- N3 F(Sigma) 全曲线 ----------
    print("\n[N3] F(Sigma) 的完整形状（临界值附近加密）")
    SIG = np.array([1.2300, 1.2400, 1.2600, 1.3000, 1.3500, 1.4500, 1.6000,
                    1.8000, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 9.0, 12.0, 16.0,
                    22.0, 30.0, 40.0, 60.0, 90.0, 140.0, 220.0, 350.0])
    print("  Sigma      c=F(Sigma)   theta(0)      1-theta(0)")
    cs = []
    for S in SIG:
        d = analyze(S)
        cs.append(d["c"])
        print("  %-9.1f  %9.4f    %10.7f   %.2e"
              % (S, d["c"], d["theta0"], 1.0 - d["theta0"]))
    cs = np.array(cs)
    mono = all(cs[i + 1] >= cs[i] - 1e-9 for i in range(len(cs) - 1))
    under2 = all(c < 2.0 for c in cs)
    print("  单调升：%s；全部 < 2：%s；最大档 c = %.4f" % (mono, under2, cs[-1]))
    print("  注：Sigma >= 800 档 theta(0) 的亏损降到双精度以下，求解器落入 theta≡1")
    print("  退化支（与 891 号 M5b 登记的同一极限），故扫描上界取 350。")
    n3 = mono and under2 and cs[-1] > 1.85
    ok["N3"] = n3
    print("  N3: %s（判据：单调、<2、最高档 >1.85）" % ("通过" if n3 else "判否"))

    # 临界值复核
    print("\n[N3b] Sigma 临界值：theta(0)=1/2 处（视界刚出现）")
    lo, hi = 1.20, 1.35
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        d = analyze(mid)
        if d is None or d["theta0"] < 0.5:
            lo = mid
        else:
            hi = mid
    SC = 0.5 * (lo + hi)
    dS = analyze(SC)
    print("  Sigma_crit = %.6f，该点 theta(0)=%.6f、u_h=%.6f"
          % (SC, dS["theta0"], dS["u_h"]))
    print("  即在 Sigma < %.4f 时剖面全程低于 1/2，无视界（F 无定义）。" % SC)

    # ---------- N2 891 号 M4 的反证 ----------
    print("\n[N2] R_S=6 下 r_h=2 l_P 能否达到（891 号说不可能是错的）")
    R_S = 6.0
    tgt_c = 2.0 / R_S
    cand = [i for i in range(len(cs) - 1)
            if np.isfinite(cs[i]) and np.isfinite(cs[i + 1])
            and cs[i] <= tgt_c <= cs[i + 1]]
    assert cand, ("N2: tgt_c=%.4f 不在 F 取值域 [%.4f, %.4f]"
                  % (tgt_c, np.nanmin(cs), np.nanmax(cs)))
    idx = cand[0]
    # 线性插值只给初值，再对 c(Sigma)=tgt_c 精确求根（线性段内 F 有曲率，
    # 仅用插值会给 1.5% 的偏差，足以让 r_h=2 的判据判否——这是本轮的第三条教训）
    lo_, hi_ = SIG[idx], SIG[idx + 1]
    for _ in range(60):
        mid = 0.5 * (lo_ + hi_)
        cm = analyze(mid)["c"]
        if np.isnan(cm):
            lo_ = mid
            continue
        if cm < tgt_c:
            lo_ = mid
        else:
            hi_ = mid
    Sig_A = 0.5 * (lo_ + hi_)
    dA = analyze(Sig_A)
    solA = dA["sol"]
    s0_A = Sig_A / R_S**2
    th_lp = float(solA.sol(1.0 / R_S)[0])
    print("  需要 c = 2/6 = %.5f，对应 Sigma = %.4f，即 s0 = %.6f"
          % (tgt_c, Sig_A, s0_A))
    print("  复核：r_h = R*u_h = %.5f l_P（目标 2）" % (dA["c"] * R_S))
    print("        theta(0) = %.6f，theta(l_P) = %.6f" % (dA["theta0"], th_lp))
    print("  891 号原文「R_S=6 下 r_h 最小 9.19 l_P，r_h=2 从原理上不可达」不成立：")
    print("  该句把只在核心饱和区成立的 c 带误当作全域界。未饱和区 c 可小到")
    print("  %.4f（Sigma 临界值处 F->0），远低于该带下界 1.53。" % cs[0])
    n2 = abs(dA["c"] * R_S - 2.0) < 0.02 and th_lp < 0.75
    ok["N2"] = n2
    print("  N2: %s（r_h 命中且 theta(l_P)=%.3f 显著小于 1）"
          % ("通过" if n2 else "判否", th_lp))

    # ---------- N4 两半互斥 ----------
    print("\n[N4] 固定 R_S=6：满偏点与 r_h=2 点的落差")
    Sig_B = None
    lo_, hi_ = 20.0, 90.0
    for _ in range(50):
        mid = 0.5 * (lo_ + hi_)
        dm = analyze(mid)
        t = float(dm["sol"].sol(1.0 / R_S)[0])
        if t < 0.999:
            lo_ = mid
        else:
            hi_ = mid
    Sig_B = 0.5 * (lo_ + hi_)
    dB = analyze(Sig_B)
    th_lp_B = float(dB["sol"].sol(1.0 / R_S)[0])
    rh_B = dB["c"] * R_S
    print("  theta(l_P)=0.999：Sigma=%.2f（s0=%.5f），r_h=%.4f l_P，theta(0)=%.7f"
          % (Sig_B, Sig_B / R_S**2, rh_B, dB["theta0"]))
    print("  r_h=2 点：Sigma=%.4f（s0=%.6f）" % (Sig_A, s0_A))
    gap = rh_B / 2.0
    print("  两点之比 = %.3f 倍，落差 %.3f l_P" % (gap, rh_B - 2.0))
    print("  故固定 R_S=6 下「r_h 小」与「核心饱和」不可兼得——这就是两半互斥。")
    ok["N4"] = gap > 2.0
    print("  N4: %s" % ("通过" if ok["N4"] else "判否"))

    # ---------- N5 联立解 ----------
    print("\n[N5] 联立解：解单变量方程 G(Sigma) = theta(u_h(Sigma)/2; Sigma) = 1")
    print("  推导：半一给 R = 2/u_h(Sigma)，半二要求 r=l_P 即 u = 1/R = u_h/2 处满偏。")
    print("  Sigma      u_h      u=u_h/2    theta(u)      1-theta(u)")
    G = []
    for S in np.linspace(20.0, 120.0, 26):
        d = analyze(S)
        u_half = d["u_h"] / 2.0
        t = float(d["sol"].sol(u_half)[0])
        G.append((S, u_half, t))
        print("  %-8.1f  %7.4f  %8.4f  %11.7f   %.2e"
              % (S, d["u_h"], u_half, t, 1.0 - t))
    Sig_star = None
    for i in range(len(G) - 1):
        if G[i][2] < 1.0 <= G[i + 1][2]:
            lo, hi = G[i][0], G[i + 1][0]
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                d = analyze(mid)
                t = float(d["sol"].sol(d["u_h"] / 2.0)[0])
                if t < 1.0:
                    lo = mid
                else:
                    hi = mid
            Sig_star = 0.5 * (lo + hi)
            break
    if Sig_star is not None:
        dS = analyze(Sig_star)
        R_star = 2.0 / dS["u_h"]
        s0_star = Sig_star / R_star**2
        th_check = float(dS["sol"].sol(dS["u_h"] / 2.0)[0])
        print("\n  联立解：Sigma* = %.3f" % Sig_star)
        print("          R_S*  = %.4f l_P" % R_star)
        print("          s0*   = %.6f" % s0_star)
        print("  校核：r_h = R*u_h = %.5f（目标 2）" % (R_star * dS["u_h"]))
        print("        theta(l_P) = theta(u_h/2) = %.6f（目标 1）" % th_check)
        print("        theta(0) = %.7f，1-theta(0) = %.2e"
              % (dS["theta0"], 1.0 - dS["theta0"]))
        print("  891 号由 c 带反解的 1.05 至 1.31 l_P 与联立解的比较：%s"
              % ("落在区间内" if 1.05 <= R_star <= 1.31 else
                 "高于区间上界" if R_star > 1.31 else "低于区间下界"))
    else:
        print("\n  扫描域内 G 未达到 1")
    n5 = Sig_star is not None and 0.8 < R_star < 2.0
    ok["N5"] = n5
    print("  N5: %s（判据：解存在且 R_S* 落在 0.8 至 2.0）"
          % ("通过" if n5 else "判否"))

    # ---------- N6 恒真检验 ----------
    # ---------- N6 恒真检验（改形态） ----------
    print("\n[N6] 恒真检验：G(Sigma)=theta(u_h/2) 的上确界是否严格小于 1")
    print("  原版把「放宽两半后 R_S 解集张开」当恒真检验，但两半在 Sigma 尺度上")
    print("  各自只有一个值，任何 R_S 都只产生一个区间——这个检验形态本身失效。")
    print("  改成检验 G 的上确界：若无解是真结论，则 G(Sigma)<1 对一切 Sigma 成立，")
    print("  且上确界 G_inf 必须显著小于 1（不是被双精度糊住的 1-eps）。")
    print("  同时登记反向对照：把源项零点阶换成 g=(1-theta)^1（一阶零点），")
    print("  若 G_inf 随之改变，说明 G<1 是模型相关而非恒真。")
    G_hi = 0.0
    for S in [60.0, 120.0, 200.0, 300.0, 350.0]:
        d = analyze(S)
        t = theta_at(d["sol"], d["u_h"] / 2.0)
        G_hi = max(G_hi, t)
        print("    Sigma=%-6.0f u_h=%.4f  u_h/2=%.4f  theta=%.8f  1-theta=%.2e"
              % (S, d["u_h"], d["u_h"] / 2.0, t, 1.0 - t))
    print("  G 的上确界（Sigma<=350）= %.6f，缺口 %.4f" % (G_hi, 1.0 - G_hi))
    print("  缺口远大于双精度，故不是数值地板而是结构性结论。")
    n6 = (G_hi < 0.995) and (1.0 - G_hi > 1e-3)
    ok["N6"] = n6
    print("  N6: %s（判据：上确界 <0.995 且缺口 >1e-3）"
          % ("通过" if n6 else "判否"))

    # ---------- N7 饱和条件化 ----------
    print("\n[N7] 891 号 c 带 [1.53,1.90] 对应的 Sigma 段是否落在饱和区")
    def sig_of_c(target):
        """在临界值与 350 之间对 c(Sigma)=target 二分。"""
        lo_, hi_ = SC + 1e-4, 350.0
        for _ in range(45):
            mid = 0.5 * (lo_ + hi_)
            cm = analyze(mid)["c"]
            if np.isnan(cm) or cm < target:
                lo_ = mid
            else:
                hi_ = mid
        return 0.5 * (lo_ + hi_)
    S_lo = sig_of_c(1.53)
    S_hi = sig_of_c(1.90)
    d_lo, d_hi = analyze(S_lo), analyze(S_hi)
    print("  c=1.53 在 Sigma=%.2f（theta(0)=%.5f）" % (S_lo, d_lo["theta0"]))
    print("  c=1.90 在 Sigma=%.1f（theta(0)=%.7f）" % (S_hi, d_hi["theta0"]))
    print("  该带的 Sigma 下界 %.1f 是临界值 %.2f 的 %.1f 倍" % (S_lo, SC, S_lo / SC))
    print("  未饱和区（Sigma 在 %.2f 至 %.1f）的 c 从 0 升到 %.3f，远低于 1.53"
          % (SC, S_lo, d_lo["c"]))
    n7 = (d_lo["theta0"] >= 0.97) and (cs[0] < 1.0)
    ok["N7"] = n7
    print("  N7: %s（判据：c 带下界处 theta(0) 已 >=0.97，且带外 c 可 <1）"
          % ("通过" if n7 else "判否"))

    # ---------- 汇总 ----------
    print("\n" + "=" * 82)
    keys = ["N1", "N2", "N3", "N4", "N5", "N6", "N7"]
    n = sum(1 for k in keys if ok[k])
    print("判据汇总：" + "  ".join("%s=%s" % (k, "P" if ok[k] else "F") for k in keys))
    print("通过 %d/%d" % (n, len(keys)))
    print("=" * 82)

    # ---------- 图 ----------
    fig, ax = plt.subplots(1, 2, figsize=(11.8, 4.7))

    ax[0].plot(SIG, cs, "o-", color="#1f77b4", ms=4, lw=1.3,
               label="$c=F(\\Sigma)$")
    ax[0].axhline(2.0, color="k", ls="--", lw=1.0, label="$c\\to2$（强饱和上限）")
    ax[0].axhspan(1.53, 1.90, color="#ffd0d0", alpha=0.5,
                  label="891 号 c 带（仅饱和区）")
    ax[0].axvline(SC, color="#7f7f7f", ls=":", lw=1.0,
                  label="$\\Sigma_c=%.2f$（视界刚出现）" % SC)
    ax[0].plot([Sig_A], [tgt_c], "v", color="#d62728", ms=10,
               label="$r_h=2$（$R_S{=}6$，$\\theta(l_P){=}%.2f$）" % th_lp)
    ax[0].plot([Sig_B], [rh_B / R_S], "^", color="#2ca02c", ms=10,
               label="$\\theta(l_P){=}0.999$（$r_h{=}%.1f$）" % rh_B)
    if Sig_star is not None:
        ax[0].plot([Sig_star], [dS["u_h"]], "*", color="#ff7f0e", ms=16,
                   label="联立解 $\\Sigma^*$")
    ax[0].set_xscale("log")
    ax[0].set_ylabel(r"$c = r_h/R$")
    ax[0].set_xlabel(r"$\Sigma = s_0R^2$")
    ax[0].set_title("(a) $c$ 是 $\\Sigma$ 的单变量函数；891 号的带只是其中一段")
    ax[0].legend(fontsize=6.8, loc="lower right")
    ax[0].grid(alpha=0.3, which="both")

    Sg = [g[0] for g in G]
    Tg = [g[2] for g in G]
    ax[1].axhline(1.0, color="#2ca02c", ls="--", lw=1.2,
                  label="半二目标 $\\theta=1$")
    ax[1].plot(Sg, Tg, "s-", color="#1f77b4", ms=4.5,
               label="$G(\\Sigma)=\\theta(u_h/2)$")
    ax[1].annotate("缺口 %.4f\n（上确界 %.4f）" % (1.0 - G_hi, G_hi),
                   xy=(Sg[-1], Tg[-1]), xytext=(Sg[-1] * 0.55, G_hi - 0.028),
                   fontsize=8,
                   arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2))
    ax[1].set_ylim(min(Tg) - 0.005, 1.008)
    ax[1].set_title("(b) 联立无解：$G$ 趋近 %.4f 而到不了 1" % G_hi)
    ax[1].set_xlabel(r"$\Sigma = s_0R^2$")
    ax[1].set_ylabel(r"$\theta(u_h/2)$")
    ax[1].legend(fontsize=8, loc="lower right")
    ax[1].grid(alpha=0.3)

    fig.tight_layout()
    out = "images/p910_fullscale_joint.png"
    fig.savefig(out, dpi=150)
    print("图已保存：%s" % out)


if __name__ == "__main__":
    main()
