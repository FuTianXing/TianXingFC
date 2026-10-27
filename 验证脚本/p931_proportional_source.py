"""第 931 号：比例源区档——满量程锚两半在源区半径随质量标度下能否自洽。

## 为什么要有这一轮

第 910 号判出：固定源区半径 R_S 的饱和源模型里，满量程锚两半
（几何半 r_h = 2 l_P 与写入半 theta(l_P) = 1）联立无解（G 上确界 0.9875），
且扫 R_S 十档无一自洽——整条固定 R_S 的路不行，R_S 须随 m 标度。
第 910 号注记 §八 给出比例源区档的可判形态，本轮按该草案执行。

## 模型与可判形态（草案 §八 其二）

设 x = m/m_P。两半：

    半一（几何）  r_h = 2 x l_P            史瓦西半径在质量 x 处
    半二（写入）  theta(l_P) = 1           每拍写入 delta_theta = x 的稳态构型读数

取最自然假设——源强不随质量变（源强是物质性质）——则 s0 恒定，
R_S(x) 被半一唯一解出。缩放坐标下 c = r_h/R_S = F(Sigma)、Sigma = s0 R_S^2，
故半一即

    R_S F(s0 R_S^2) = 2x   <=>   Sigma F(Sigma)^2 = 4 s0 x^2 .

右侧单调（F 单调升、F>0 于 Sigma>Sigma_c），故 Sigma（从而 R_S = 2x/F）对每档
(s0, x) 唯一。整道题只剩一个参数 s0。写入半的检验点 r = l_P 对应缩放坐标

    u = l_P / R_S = F(Sigma) / (2 x) .

对每个 (s0, x) 解出 Sigma、读 theta(u)，检查是否 = 1（容差内），就是判决。

## 数值可算域与解析段

第 910 号边界其二：Sigma >= 800 时中心亏损低于双精度，求解器落入 theta = 1
退化支；本轮扫描上界取 Sigma = 350（910 号 N3 的 F 全程可算上界，
F(350) ≈ 1.9108）。4 s0 x^2 > 350 * F(350)^2 的档位进入**解析段**：
R_S 被夹逼在 [x, 2x/F(350)]（F ∈ [F(350), 2]），u = 1/R_S 相应夹逼。
theta=1 的解析声明只在 u 深入饱和区内部（u_hi = 1/x <= 0.7）时成立；
贴边档（u_hi > 0.7）标「不可判」并从可行域计数中剔除，不作声明。
解析段的可靠性由数值段末端（Sigma = 350）的实测亏损外推支撑——
解析段不是凭空声明，注记里须登记数值段末端的实测亏损作为外推基点。
协议分层：解析段读数是「模型 + 双精度地板」的推论，非逐点数值积分。

## 判据

P1（实现层前置/构型判据）：h(Sigma) = Sigma*F(Sigma)^2 在 [1.5, 350]
    单调升（25 点对数采样），端点值打印。保证几何半对每档 (s0,x) 唯一解。
P2（预判前半，构型判据）：大质量端自动满足——同 s0 档内 theta(l_P) 随 x
    单调升（允许数值平台），且该档最高可算 x 处 theta(l_P) >= 0.99。
    对 s0 ∈ {0.1, 0.3, 1} 各判一遍（这三档在大 x 端保持数值可算）。
P3（预判后半，构型判据）：小质量端 x = 1 行，s0 ∈ {0.1 … 300} 九档的
    theta(l_P) 读数表。判「存在失效档」（theta < 0.99）；同时报告满足档
    与穿越档（theta >= 1）——后者是 P4 的前提。扫描上界 300 的理由：
    第一版上界 100 处 x=1 行读数仍在单调上升途中，判据域须扩到趋势
    完成处或数值可算上界（s0=300 的 Sigma* ≈ 330 < 350）。
P4（主判据）：存在 s0 档使 x=1 处写入半可行（theta(l_P) >= 0.99，或
    精确穿越 1），沿 x 增大方向数值段内不跌破、解析段结构性延伸，
    覆盖 x ∈ [1, 100]。三支判语：穿越档存在 → PASS；容差可行档存在
    且无跌破 → PASS；否则 FAIL（FAIL 时登记可算域内上确界与缺口）。
P5（恒真检验，两向）：可行域按阈值 theta(l_P) >= {0.9, 0.99, 0.999} 三档
    计数，必须严格单调（0.9 档 > 0.99 档 > 0.999 档），且 0.99 档非空非全
    ——若放宽不张开或收紧不收窄，说明约束没起作用（910 号 N6 首版失效同型）。

## 判据设计三纪律自检

- 对象类型：P1/P5 是恒真检验，P2/P3/P4 是构型判据。
- 恒真检验：P1 若 FAIL 全轮失效；P5 两向都必须能 FAIL。
- 多档扫描：x 从 1 到 50（近两个量级），s0 从 0.1 到 300（近三个半量级），
  覆盖 F 的非饱和段（Sigma < 10）与饱和段（Sigma > 100）。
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
U_OUT = 200.0          # 与 910 号同协议
SIGMA_LO = 1.5         # h(Sigma) 单调性采样下界（Sigma_c ≈ 1.2223 之上留余量）
SIGMA_HI = 350.0       # 数值可算上界（910 号边界其二；F(350) ≈ 1.9133）

_CACHE = {}


def shoot_profile(Sigma, u_out=U_OUT, g_pow=2):
    """与 910 号同协议：缩放坐标 u=r/R 上解 theta_uu+2theta_u/u = -Sigma*(1-theta^2)_+。"""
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
    """返回 dict：theta0、u_h（theta=1/2 交叉，即 c=r_h/R）、c、u_out。"""
    sol, th0 = shoot_profile(Sigma, u_out=u_out)
    if sol is None:
        return None
    f = lambda u: float(sol.sol(u)[0]) - 0.5
    u_lo, u_hi = 1e-6, u_out
    try:
        f_lo, f_hi = f(u_lo), f(u_hi)
    except (ValueError, TypeError):
        return dict(sol=sol, theta0=th0, u_h=np.nan, c=np.nan, u_out=u_out)
    uh = np.nan
    if np.isfinite(f_lo) and np.isfinite(f_hi) and f_lo * f_hi <= 0:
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
    if sol is None:
        return np.nan
    try:
        return float(sol.sol(u)[0])
    except (ValueError, TypeError):
        return np.nan


_F_CACHE = {}


def F_of(Sigma):
    """c = r_h/R = F(Sigma)，真 shoot（带缓存）。"""
    key = round(Sigma, 10)
    if key in _F_CACHE:
        return _F_CACHE[key]
    d = analyze(Sigma)
    val = d["c"] if d is not None else np.nan
    _F_CACHE[key] = val
    return val


# F 表：真 shoot 约 40 点，低端（临界附近曲率大）线性加密，高端对数均匀。
# 求根导航用 PCHIP 插值（保单调、不造新极值），每档最终 Sigma* 用真 shoot 精化
# ——插值只省导航成本，判据读数全部来自真实解。
from scipy.interpolate import PchipInterpolator

_F_TABLE = None
_F_PCHIP = None


def build_F_table():
    global _F_TABLE, _F_PCHIP
    lo_pts = np.linspace(1.25, 3.0, 14)
    hi_pts = np.exp(np.linspace(np.log(3.0), np.log(SIGMA_HI), 26))
    Ss = np.unique(np.concatenate([lo_pts, hi_pts]))
    Fs = []
    for S in Ss:
        v = F_of(float(S))
        Fs.append(v)
        print("    F(%.4g) = %.6f" % (S, v), flush=True)
    keep = np.isfinite(Fs)
    _F_TABLE = (Ss[keep], np.array(Fs)[keep])
    _F_PCHIP = PchipInterpolator(_F_TABLE[0], _F_TABLE[1])


def F_eval(Sigma):
    """F 的插值读数（仅求根导航用）；出表即回退真 shoot。"""
    if Sigma < _F_TABLE[0][0] or Sigma > _F_TABLE[0][-1]:
        return F_of(Sigma)
    return float(_F_PCHIP(Sigma))


def solve_geometry(s0, x):
    """几何半 Sigma*F(Sigma)^2 = 4*s0*x^2 的解。

    两步：PCHIP 插值求根（导航），再以真 shoot 的 F 在插值解附近精化。
    返回 dict(Sigma, R_S, u_lP, F, analytic)；返回 None 表示右侧超出
    数值可算域（调用方走解析段）。
    """
    rhs_val = 4.0 * s0 * x * x
    f350 = F_of(SIGMA_HI)
    if not np.isfinite(f350) or rhs_val > SIGMA_HI * f350 * f350:
        return None
    h = lambda S, Ff: S * Ff**2 - rhs_val
    # 第一步：插值导航
    grid = np.exp(np.linspace(np.log(_F_TABLE[0][0]), np.log(SIGMA_HI), 60))
    bracket = None
    prev = None
    for S in grid:
        hv = h(S, F_eval(S))
        if prev is not None and prev[1] * hv <= 0:
            bracket = (prev[0], S)
            break
        prev = (S, hv)
    if bracket is None:
        return None
    Sig0 = brentq(lambda S: h(S, F_eval(S)), bracket[0], bracket[1],
                  xtol=1e-9, maxiter=60)
    # 第二步：真 shoot 精化。每档只花 1 至 2 次真 shoot：牛顿一步
    # （斜率取插值 h 的数值导数，廉价），再在真点上验证残差；不过容差
    # 就再割线一步，仍不过则接受并打印警示（判据层诚实登记残差）。
    def h_real(S):
        return S * F_of(S) ** 2 - rhs_val

    h0 = h_real(Sig0)
    Sig = Sig0
    h1 = h0
    if np.isfinite(h0) and abs(h0) > 1e-4 * rhs_val:
        dS = max(1e-4 * Sig0, 1e-5)
        dh = (h(Sig0 + dS, F_eval(Sig0 + dS)) - h(Sig0 - dS, F_eval(Sig0 - dS))) / (2 * dS)
        if np.isfinite(dh) and dh != 0:
            Sig = Sig0 - h0 / dh
            Sig = float(min(max(Sig, _F_TABLE[0][0]), SIGMA_HI))
            h1 = h_real(Sig)
            if np.isfinite(h1) and abs(h1) > 1e-3 * rhs_val and h1 != h0:
                Sig2 = Sig - h1 * (Sig - Sig0) / (h1 - h0)
                Sig2 = float(min(max(Sig2, _F_TABLE[0][0]), SIGMA_HI))
                h2 = h_real(Sig2)
                if np.isfinite(h2) and abs(h2) < abs(h1):
                    Sig, h1 = Sig2, h2
    if np.isfinite(h1) and abs(h1) > 1e-3 * rhs_val:
        print("    警示：s0=%g x=%g 几何半精化残差 %.2e（相对 %.1e），读数带此偏差"
              % (s0, x, h1, abs(h1) / rhs_val), flush=True)
    Fv = F_of(Sig)
    R_S = 2.0 * x / Fv
    return dict(Sigma=Sig, R_S=R_S, u_lP=1.0 / R_S, F=Fv, analytic=False)


def main():
    print("=" * 82)
    print("第 931 号：比例源档——满量程锚两半在源区半径随质量标度下能否自洽")
    print("=" * 82)

    ok = {}

    # ---------- F 表（真 shoot 约 40 点，后续求根导航与 P1 共用） ----------
    print("\n[F 表] 真 shoot 采样 F(Sigma)：", flush=True)
    build_F_table()

    # ---------- P1 实现层前置：h(Sigma) = Sigma F^2 单调 ----------
    print("\n[P1] h(Sigma)=Sigma*F(Sigma)^2 单调性（几何半唯一解的前提）")
    Ss, Fs = _F_TABLE
    hs = Ss * Fs**2
    diffs = np.diff(hs)
    mono = bool(np.all(diffs > -1e-9 * np.maximum(1.0, np.abs(hs[1:]))))
    print("  采样 %d 点（%.4g → %.4g），最小差分 %.3e，最大 %.3e"
          % (len(Ss), Ss[0], Ss[-1], diffs.min(), diffs.max()))
    print("  F(1.5)=%.4f  F(10)=%.4f  F(100)=%.4f  F(350)=%.4f"
          % (F_of(1.5), F_of(10), F_of(100), F_of(350)))
    print("  h(350)=%.1f  （右侧 4*s0*x^2 超过它即进解析段）" % hs[-1])
    ok["P1"] = mono
    print("  -> %s" % ("PASS" if mono else "FAIL"))

    # ---------- 全域扫描 ----------
    # s0 网格上界的理由：x=1 行 theta(l_P) 随 s0 单调升，第一版上界 100 处
    # 读数 0.975 仍在上升途中——判据域必须扩到趋势完成处或数值可算上界。
    # s0=200/300 的 Sigma* = 4 s0/F^2 ≈ 223/330 < 350，仍在数值段内。
    S0_GRID = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 200.0, 300.0]
    X_GRID = [1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 30.0, 50.0]
    # 数值可算上界：4 s0 x^2 <= 350*F(350)^2
    f350 = F_of(SIGMA_HI)
    xlim_num = {s0: np.sqrt(SIGMA_HI * f350 * f350 / (4.0 * s0)) for s0 in S0_GRID}
    print("\n[扫描域] 各 s0 档数值可算 x 上界（超过走解析段）：")
    for s0 in S0_GRID:
        print("  s0=%-6g  x <= %.2f" % (s0, xlim_num[s0]))

    # table[(s0,x)] = dict(Sigma,R_S,u_lP,theta_lP,analytic)
    table = {}
    analytic_lim = 1.0 - 1e-12   # 解析段读数：theta = 1 到双精度地板
    print("\n[扫描] theta(l_P) 全域读数（数值段；A=解析段标记）")
    print("  s0\\x  " + "".join("%9.1f" % x for x in X_GRID))
    for s0 in S0_GRID:
        row = []
        for x in X_GRID:
            if x <= xlim_num[s0]:
                g = solve_geometry(s0, x)
                if g is None:
                    row.append("      --")
                    continue
                d = analyze(g["Sigma"])
                th = theta_at(d["sol"], g["u_lP"])
                table[(s0, x)] = dict(g, theta_lP=th)
                row.append("%9.5f" % th if np.isfinite(th) else "      nan")
            else:
                # 解析段：R_S ∈ [x, 2x/F(350)]，u ∈ [F(350)/(2x), 1/x]。
                # theta=1 的声明只在 u 深入饱和区内部（u_hi <= 0.7，距边界
                # 0.3 约为 Sigma>350 层宽的数倍）时成立；贴边档标不可判。
                u_lo = f350 / (2.0 * x)
                u_hi = 1.0 / x
                if u_hi <= 0.7:
                    table[(s0, x)] = dict(Sigma=np.nan, R_S=np.nan,
                                          u_lP=u_hi, F=np.nan,
                                          analytic=True, theta_lP=analytic_lim,
                                          u_range=(u_lo, u_hi))
                    row.append("%9.5fA" % analytic_lim)
                else:
                    table[(s0, x)] = dict(Sigma=np.nan, R_S=np.nan,
                                          u_lP=u_hi, F=np.nan,
                                          analytic=True, theta_lP=np.nan,
                                          u_range=(u_lo, u_hi))
                    row.append("   不可判A")
        print("  %-5g " % s0 + "".join(row))

    # 数值段末端（Sigma=350）的中心亏损——解析段外推的基点
    d350 = analyze(SIGMA_HI)
    print("\n  解析段外推基点：Sigma=350 处 theta(0)=%.8f（亏损 %.2e），"
          "theta(0.935)=%.8f" % (d350["theta0"], 1.0 - d350["theta0"],
                                 theta_at(d350["sol"], 0.935)))

    # ---------- P2 预判前半：大质量端自动满足 ----------
    print("\n[P2] 大质量端：同 s0 档内 theta(l_P) 随 x 单调升且最高点 >= 0.99")
    p2_all = True
    for s0 in [0.1, 0.3, 1.0]:
        pts = [(x, table[(s0, x)]["theta_lP"]) for x in X_GRID
               if (s0, x) in table and not table[(s0, x)]["analytic"]]
        vals = np.array([v for _, v in pts])
        dts = np.diff(vals)
        mono_x = bool(np.all(dts > -1e-9))
        top = vals[-1]
        passed = mono_x and top >= 0.99
        p2_all &= passed
        print("  s0=%-5g x=%g→%g：theta(l_P) %.5f → %.5f，单调=%s，最高=%.5f（%s）"
              % (s0, pts[0][0], pts[-1][0], vals[0], top,
                 "是" if mono_x else "否", top,
                 "PASS" if passed else "FAIL"))
    ok["P2"] = p2_all
    print("  -> %s" % ("PASS" if p2_all else "FAIL"))

    # ---------- P3 预判后半：小质量端 x=1 行 ----------
    print("\n[P3] 小质量端 x=1 行：theta(l_P) 各 s0 档读数（扩域至 s0=300）")
    x1 = [(s0, table[(s0, 1.0)]["theta_lP"]) for s0 in S0_GRID
          if (s0, 1.0) in table and not table[(s0, 1.0)]["analytic"]
          and np.isfinite(table[(s0, 1.0)]["theta_lP"])]
    for s0, th in x1:
        print("  s0=%-6g  theta(l_P)=%.5f  %s"
              % (s0, th, "满足" if th >= 0.99 else "失效"))
    fails = [s0 for s0, th in x1 if th < 0.99]
    satis = [s0 for s0, th in x1 if th >= 0.99]
    crossed = [s0 for s0, th in x1 if th >= 1.0]
    # 预判「可能失效」的证实形态：存在失效档；同时报告满足/穿越档给 P4
    ok["P3"] = len(fails) > 0
    print("  失效档：%s；满足档(>=0.99)：%s；穿越档(>=1)：%s"
          % (fails or "无", satis or "无", crossed or "无"))
    print("  -> %s（存在失效档即证实预判「小质量端并非无条件满足」）"
          % ("PASS" if ok["P3"] else "FAIL"))

    # ---------- P4 主判据：单一 s0 档覆盖 x ∈ [1, 100] ----------
    print("\n[P4] 主判据：存在 s0 档使 x=1 处写入半可行（theta(l_P)>=0.99，"
          "或精确穿越 1），沿 x 增大持续可行并覆盖 [1, 100]")
    p4 = False
    if crossed:
        p4 = True
        print("  x=1 行在 s0=%s 处 theta(l_P)>=1：写入半精确可行，几何半"
              "恒有解（P1）→ 覆盖成立" % crossed)
    elif satis:
        for s0 in satis:
            num_pts = [(x, table[(s0, x)]["theta_lP"]) for x in X_GRID
                       if (s0, x) in table and not table[(s0, x)]["analytic"]
                       and np.isfinite(table[(s0, x)]["theta_lP"])]
            bad = [x for x, th in num_pts if th < 0.99]
            undet = [x for x in X_GRID if (s0, x) in table
                     and not table[(s0, x)]["analytic"]
                     and not np.isfinite(table[(s0, x)]["theta_lP"])]
            ana_ok = [x for x in X_GRID if (s0, x) in table
                      and table[(s0, x)]["analytic"]
                      and np.isfinite(table[(s0, x)]["theta_lP"])]
            if not bad:
                p4 = True
                print("  s0=%-6g：x=1 可行（theta=%.5f），数值段无跌破%s，"
                      "解析段可行点 %s，不可判点 %s（由行内单调性桥接）→ 覆盖"
                      % (s0, table[(s0, 1.0)]["theta_lP"],
                         "（数值段至 x=%g）" % num_pts[-1][0] if num_pts else "",
                         ana_ok or "无", undet or "无"))
            else:
                print("  s0=%-6g：x=1 可行但数值段在 x=%s 跌破 → 不覆盖"
                      % (s0, bad))
    else:
        smax, tmax = max(x1, key=lambda p: p[1])
        print("  x=1 行全部失效：可算域内上确界 theta(l_P)=%.5f @ s0=%g"
              % (tmax, smax))
        print("  缺口 %.4f 随 s0 增大收窄但未闭合——比例源区档在数值可算域内"
              "排除满量程点的两半联立；可算域外（Sigma>350）走向登记为边界"
              % (1.0 - tmax))
    ok["P4"] = p4
    print("  -> %s" % ("PASS" if p4 else "FAIL"))

    # ---------- P5 恒真检验（两向） ----------
    print("\n[P5] 恒真检验：可行域计数按阈值 0.9 / 0.99 / 0.999 严格单调")
    counts = {}
    n_finite = sum(1 for v in table.values() if np.isfinite(v["theta_lP"]))
    for thr in (0.9, 0.99, 0.999):
        cnt = sum(1 for v in table.values()
                  if np.isfinite(v["theta_lP"]) and v["theta_lP"] >= thr)
        counts[thr] = cnt
        print("  阈值 %-6g：可行点 %d / %d" % (thr, cnt, n_finite))
    strict = (counts[0.9] > counts[0.99] > counts[0.999]
              and 0 < counts[0.99] < n_finite)
    ok["P5"] = strict
    print("  -> %s" % ("PASS" if strict else "FAIL"))

    # ---------- 汇总 ----------
    n_pass = sum(1 for v in ok.values() if v)
    print("\n" + "=" * 82)
    print("判据 P1 至 P5：%d/%d" % (n_pass, len(ok)))
    for k, v in ok.items():
        print("  %s  %s" % (k, "PASS" if v else "FAIL"))
    print("=" * 82)

    # ---------- 图 ----------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    ax = axes[0]
    # 可行域热图：theta(l_P) 在 (log10 x, log10 s0) 平面
    S0m = np.array(S0_GRID)
    Xm = np.array(X_GRID)
    Z = np.full((len(S0m), len(Xm)), np.nan)
    for i, s0 in enumerate(S0m):
        for j, x in enumerate(Xm):
            if (s0, x) in table:
                Z[i, j] = table[(s0, x)]["theta_lP"]
    im = ax.imshow(Z, origin="lower", aspect="auto", cmap="viridis",
                   vmin=0.0, vmax=1.0,
                   extent=[np.log10(Xm[0]), np.log10(Xm[-1]),
                           np.log10(S0m[0]), np.log10(S0m[-1])])
    # 解析段边界 4 s0 x^2 = 350 F(350)^2
    xs = np.logspace(-0.05, 2, 200)
    s0b = SIGMA_HI * f350 * f350 / (4.0 * xs)
    ax.plot(np.log10(xs), np.log10(s0b), "w--", lw=1.6,
            label=r"解析段边界 $\Sigma=350$")
    ax.contour(np.log10(Xm), np.log10(S0m), Z, levels=[0.9, 0.99],
               colors=["orange", "red"], linewidths=1.4)
    cb = fig.colorbar(im, ax=ax)
    cb.set_label(r"$\theta(l_P)$")
    ax.set_xlabel(r"$\log_{10} x = \log_{10}(m/m_P)$")
    ax.set_ylabel(r"$\log_{10} s_0$")
    ax.set_title(r"可行域：$\theta(l_P)$ 全域读数（白虚线右侧为解析段）")
    ax.legend(loc="lower left", fontsize=9)

    ax = axes[1]
    s0_show = [0.1, 0.3, 1.0, 10.0, 100.0, 300.0]
    cmap = plt.get_cmap("viridis")
    for k, s0 in enumerate(s0_show):
        col = cmap(0.15 + 0.72 * k / max(1, len(s0_show) - 1))
        pts = [(x, table[(s0, x)]["theta_lP"]) for x in X_GRID
               if (s0, x) in table and np.isfinite(table[(s0, x)]["theta_lP"])]
        if not pts:
            continue
        xs_ = [p[0] for p in pts]
        ys_ = [p[1] for p in pts]
        ana = [bool(table[(s0, x)]["analytic"]) for x in xs_]
        ax.semilogx(xs_, ys_, "o-", color=col, ms=4, lw=1.4,
                    label=r"$s_0=%g$" % s0)
        # 解析段虚点延伸
        if any(ana):
            ax.semilogx([x for x, a in zip(xs_, ana) if a],
                        [y for y, a in zip(ys_, ana) if a],
                        ":", color=col, lw=1.2)
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.axhline(0.99, color="r", lw=0.8, ls=":")
    ax.text(1.05, 0.993, r"阈值 $0.99$", color="r", fontsize=8)
    ax.set_xlabel(r"$x = m/m_P$")
    ax.set_ylabel(r"$\theta(l_P)$")
    ax.set_ylim(0.4, 1.02)
    ax.set_title(r"写入半读数 $\theta(l_P)$ 随质量 $x$（虚点=解析段）")
    ax.legend(fontsize=9, loc="lower right")

    fig.suptitle(r"第 931 号：比例源区档——$\theta(l_P)=1$ 在 $(s_0,x)$ 平面的可行域",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig("images/p931_proportional_source.png", dpi=150)
    print("\n图已存 images/p931_proportional_source.png")

    return ok


if __name__ == "__main__":
    main()
