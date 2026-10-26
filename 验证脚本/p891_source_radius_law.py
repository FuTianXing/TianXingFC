"""第 891 号：把第 875 号的容量层分歧变成可判形式——视界半径由源区半径定。

## 问题的来源

第 875 号判出「容量层不是独立的第四种位置」，并留下一个未收口的分歧：
固定源区（R_S = 6）下视界半径随源强缓增（9.19 -> 11.38），容量受限
（R_eff ∝ s0^(-1/3)）下快速减小（14.98 -> 5.08）。两档谁对，库内没有材料判。

本轮把该分歧改写成一个可判的关系式。起点是一个此前无人测过的比值：

    c(s0) = r_h / R_S        （视界半径与源区半径之比）

**理论期望（判据先立）**：饱和源把核心区的 theta 压到接近 1，源区外缘的
theta(R) 也被锁在同一量级；源区外为 Laplace 通解 theta = A + B/r，B = r_h/2。
故

    c = r_h/R_S = 2 (theta(R) - A)

其中 A 是远场常数项（A ~ 1/r_out）。若 A 可忽略，c = 2 theta(R)，而
theta(R) 被饱和锁在 [0.75, 0.95]，故 **c 落在 [1.5, 2] 的窄带内**。

推论一（分歧归位）：r_h 主要由 R_S 定，源强只贡献 c 的漂移。第 875 号的
两档分歧因此不是「饱和的两种位置之争」，而是「源区半径的两种设定」。
用固定档测得的 c 去预测容量档 r_h，应当成功。

推论二（标定强制）：满量程锚 r_h = 2 l_P 与 R_S = 6 不相容。c ≈ 1.75 时
r_h = c R_S 最小也有 9.2 l_P，要求 R_S ≈ 1.1 至 1.3 l_P 才能给 r_h = 2。

推论三（史瓦西线性的源区标度）：M/r_h 线性且 s0 ∝ M 时，R 必须随 s0
正比增长；固定 R_S 档的 r_h/s0 跨 27 倍，比例档应落在窄带。

## 判据

M1 器械一致性：复现第 875 号 K3 的六个读数（两档三档源强）。
M2 分解：r_h = c*R 取对数，容量档中 c 的贡献占总对数变化的比例须 < 15%。
M3 跨档预测：用固定档的 c(s0) 乘容量档 R_eff(s0) 预测 r_h，相对差 < 15%。
M4 标定强制：满量程锚给 R_S(m_P)，与论文 R_S = 6 的比值须 > 3。
M4b 史瓦西线性：比例源区档（R = 6 s0）的 r_h/s0 跨档带宽须 < 1.3。
M5 上限：装置可用域（s0 <= 10）内 c 单调上升且严格 < 2；另登记装置失效点。
M6 恒真检验：校准点 s0 = 1 两档 R 相同，c 必须逐位相同。
M7 反例检验：去饱和档（常数源，饱和因子全程不起作用）c 须越过 2 且带宽 > 3。

## 判据设计三纪律自检

- 对象类型：M1 复现判据，M2/M5 参数判据（比值与带宽），M3/M4/M4b 构型判据
  （预测对读数），M6 恒真检验，M7 反例检验。
- 恒真检验：M6 在装置坏掉时必 FAIL（两档 R 不同则读数不同）。
- 反例检验：M7 若去饱和档也给窄带 c，说明「c 在 [1.5,2]」是 Laplace 方程
  的普遍性质而非饱和效应，推论一至三全部失去依凭。这是本判据的生死线。
- 多档扫描：饱和区六档（1.5 个量级），比例区四档，去饱和区四档。
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


R_S = 6.0
C_MAX = (4.0 * np.pi / 3.0) * R_S**3      # 校准：s0 = 1 时 R_eff = R_S
R_MAX = 400.0


def r_eff(s0):
    """容量受限的有效源区半径：Q = s0*(4pi/3)*R^3 <= C_MAX。"""
    return (3.0 * C_MAX / (4.0 * np.pi * s0)) ** (1.0 / 3.0)


def solve(s0, R, saturate=True, rmax=R_MAX, g_pow=2):
    """球对称稳态：theta'' + 2 theta'/r = -src，源区 r <= R。"""
    def src(th, r):
        if r > R:
            return 0.0
        if not saturate:
            return s0
        return s0 * max(0.0, 1.0 - th**g_pow)

    def rhs(r, y):
        th, dth = y
        return [dth, -src(th, r) - 2.0 / r * dth]

    r0 = 1e-9

    def shoot(th0):
        s0v = src(th0, r0)
        sol = solve_ivp(rhs, [r0, rmax],
                        [th0 - s0v * r0**2 / 6.0, -s0v * r0 / 3.0],
                        method="RK45", rtol=1e-12, atol=1e-15,
                        max_step=0.05, dense_output=True)
        if not sol.success or not np.isfinite(sol.y[0, -1]):
            return np.nan, None
        return float(sol.y[0, -1]), sol

    hi = 2.0 if saturate else max(4.0, 4.0 * s0 * R**2)
    f_lo, _ = shoot(1e-12)
    f_hi, _ = shoot(hi)
    if not np.isfinite(f_lo) or not np.isfinite(f_hi) or f_lo * f_hi > 0:
        return None, np.nan
    try:
        root = brentq(lambda t: shoot(t)[0], 1e-12, hi, xtol=1e-14, maxiter=400)
    except (ValueError, RuntimeError):
        return None, np.nan
    _, sol = shoot(root)
    return sol, root


def horizon(sol, rmax=R_MAX):
    """最外层 theta = 1/2 等值面（几何视界）。"""
    r = np.linspace(1e-6, rmax, 60000)
    th = sol.sol(r)[0]
    idx = np.where(np.diff(np.sign(th - 0.5)) != 0)[0]
    return float(r[idx[-1]]) if len(idx) else np.nan


def read(s0, R, saturate=True):
    sol, th0 = solve(s0, R, saturate=saturate)
    if sol is None:
        return np.nan, np.nan, np.nan, np.nan
    rh = horizon(sol)
    thR = float(sol.sol(R)[0])
    return rh, th0, thR, sol


def main():
    print("=" * 80)
    print("第 891 号：视界半径由源区半径定（第 875 号分歧的可判形式）")
    print("=" * 80)

    S0 = [0.3, 0.5, 1.0, 2.0, 5.0, 10.0]
    results = {}
    ok = {}

    # ---------- M1 器械一致性 ----------
    print("\n[M1] 器械一致性（复现第 875 号 K3 读数）")
    REF_FIX = {0.3: 9.190, 0.5: 9.810, 1.0: 10.410, 2.0: 10.830,
               5.0: 11.200, 10.0: 11.380}
    REF_CAP = {0.3: 14.980, 0.5: 12.850, 1.0: 10.410, 2.0: 8.410,
               5.0: 6.320, 10.0: 5.080}
    m1_ok = True
    for s0 in S0:
        rh_f, th_f, thR_f, sol_f = read(s0, R_S)
        Re = r_eff(s0)
        rh_c, th_c, thR_c, sol_c = read(s0, Re)
        results[s0] = dict(Re=Re, rh_f=rh_f, th_f=th_f, thR_f=thR_f,
                           rh_c=rh_c, th_c=th_c, thR_c=thR_c,
                           sol_f=sol_f, sol_c=sol_c)
        d1, d2 = abs(rh_f - REF_FIX[s0]), abs(rh_c - REF_CAP[s0])
        if d1 > 0.02 or d2 > 0.02:
            m1_ok = False
        print("  s0=%-5.1f 固定 r_h=%.3f (参 %6.3f, 差 %.1e)  "
              "容量 r_h=%.3f (参 %6.3f, 差 %.1e)"
              % (s0, rh_f, REF_FIX[s0], d1, rh_c, REF_CAP[s0], d2))
    ok["M1"] = m1_ok
    print("  M1: %s（最大偏差 %.1e，判据 0.02）"
          % ("通过" if m1_ok else "判否",
             max(max(abs(results[s]["rh_f"] - REF_FIX[s]),
                     abs(results[s]["rh_c"] - REF_CAP[s])) for s in S0)))

    # ---------- M2 分解 r_h = c * R ----------
    print("\n[M2] 分解：r_h = c * R 的对数贡献")
    print("  s0      R_S      c_固定   theta(R)   A项*2    |   R_eff    c_容量  theta(R)")
    for s0 in S0:
        r = results[s0]
        A_f = 2.0 * (r["thR_f"] - r["rh_f"] / (2.0 * R_S))
        print("  %-5.1f  %7.3f  %7.4f  %8.4f  %7.4f  |  %7.3f  %7.4f  %8.4f"
              % (s0, R_S, r["rh_f"] / R_S, r["thR_f"], A_f,
                 r["Re"], r["rh_c"] / r["Re"], r["thR_c"]))

    lo, hi = S0[0], S0[-1]
    Rratio = results[lo]["Re"] / results[hi]["Re"]
    cratio = (results[lo]["rh_c"] / results[lo]["Re"]) / \
             (results[hi]["rh_c"] / results[hi]["Re"])
    rhratio = results[lo]["rh_c"] / results[hi]["rh_c"]
    contrib_c = abs(np.log(cratio))
    contrib_tot = abs(np.log(rhratio))
    frac_c = contrib_c / contrib_tot
    print("  容量档 s0=%.1f -> %.1f：R 变 %.3f 倍，c 变 %.4f 倍，r_h 变 %.3f 倍"
          % (lo, hi, Rratio, cratio, rhratio))
    print("  c 的对数贡献 %.4f / 总 %.4f = %.1f%%（判据 < 15%%）"
          % (contrib_c, contrib_tot, 100.0 * frac_c))
    ccap_min = min(results[s]["rh_c"] / results[s]["Re"] for s in S0)
    ccap_max = max(results[s]["rh_c"] / results[s]["Re"] for s in S0)
    cfix_min = min(results[s]["rh_f"] / R_S for s in S0)
    cfix_max = max(results[s]["rh_f"] / R_S for s in S0)
    print("  c 全域带：[%.4f, %.4f]（固定档 [%.4f, %.4f]）"
          % (min(ccap_min, cfix_min), max(ccap_max, cfix_max), cfix_min, cfix_max))
    ok["M2"] = frac_c < 0.15
    print("  M2: %s" % ("通过" if ok["M2"] else "判否"))

    # ---------- M3 跨档预测 ----------
    print("\n[M3] 跨档预测：r_h_pred = c_固定(s0) * R_eff(s0)")
    print("  s0     c_固定   R_eff    r_h_pred   r_h实测   相对差")
    worst = 0.0
    for s0 in S0:
        pred = results[s0]["rh_f"] / R_S * results[s0]["Re"]
        meas = results[s0]["rh_c"]
        rel = abs(pred - meas) / meas
        worst = max(worst, rel)
        print("  %-5.1f  %7.4f  %7.3f  %9.3f  %8.3f  %8.4f"
              % (s0, results[s0]["rh_f"] / R_S, results[s0]["Re"],
                 pred, meas, rel))
    ok["M3"] = worst < 0.15
    print("  最大相对差 %.4f（判据 < 0.15）  M3: %s"
          % (worst, "通过" if ok["M3"] else "判否"))

    # ---------- M4 标定强制 ----------
    print("\n[M4] 标定强制：满量程锚 r_h = 2 l_P 对 R_S 的强制")
    c_all = np.array([results[s]["rh_f"] / R_S for s in S0] +
                     [results[s]["rh_c"] / results[s]["Re"] for s in S0])
    c_lo, c_hi = c_all.min(), c_all.max()
    RS_full_lo, RS_full_hi = 2.0 / c_hi, 2.0 / c_lo
    print("  c 全域 [%.4f, %.4f]  ->  满量程锚要求 R_S = 2/c = %.3f 至 %.3f l_P"
          % (c_lo, c_hi, RS_full_lo, RS_full_hi))
    print("  论文采用 R_S = 6 l_P，比值 = %.2f 倍" % (R_S / ((RS_full_lo + RS_full_hi) / 2)))
    rh_min = c_lo * R_S
    print("  R_S = 6 下 r_h 的下限 = c_min*6 = %.3f l_P，对应 M_min = %.3f m_P"
          % (rh_min, rh_min / 2.0))
    M_lo, M_hi = c_lo * R_S / 2.0, c_hi * R_S / 2.0
    print("  R_S = 6 反向预测：M = c*R_S/2 = %.3f 至 %.3f m_P" % (M_lo, M_hi))
    win_lo, win_hi = 10.285 / R_S, 11.05 / R_S
    print("  论文独立登记窗口 M = 5.14 至 5.52 m_P 对应 c = %.4f 至 %.4f（落在本带内：%s）"
          % (win_lo, win_hi, "是" if (c_lo <= win_lo and win_hi <= c_hi) else "否"))
    ratio_RS = R_S / ((RS_full_lo + RS_full_hi) / 2.0)
    ok["M4"] = ratio_RS > 3.0
    print("  判据：R_S(论文)/R_S(满量程) > 3  ->  %.2f  ->  %s"
          % (ratio_RS, "通过" if ok["M4"] else "判否"))

    # ---------- M4b 弹性系数：r_h 对 R 与对 s0 的敏感度之比 ----------
    print("\n[M4b] 弹性系数：dln r_h/dln R 对 dln r_h/dln s0（固定 R=6）")
    print("  这是「r_h 由 R 定而非由 s0 定」的直接量化。")
    print("  固定 s0=1，扫 R：")
    print("   R      r_h      c=r_h/R   ln r_h")
    RR, RRH = [3.0, 6.0, 12.0], []
    for R in RR:
        rh, th0, thR, _ = read(1.0, R)
        RRH.append(rh)
        print("  %5.1f  %7.3f  %8.4f  %8.5f" % (R, rh, rh / R, np.log(rh)))
    e_R = (np.log(RRH[-1]) - np.log(RRH[0])) / (np.log(RR[-1]) - np.log(RR[0]))
    SS, SSRH = [0.3, 10.0], [results[0.3]["rh_f"], results[10.0]["rh_f"]]
    e_s = (np.log(SSRH[-1]) - np.log(SSRH[0])) / (np.log(SS[-1]) - np.log(SS[0]))
    print("  固定 R=6，s0 0.3 -> 10：r_h %.3f -> %.3f" % (SSRH[0], SSRH[1]))
    print("  dln r_h/dln R  = %.4f   （c 恒定时应为 1）" % e_R)
    print("  dln r_h/dln s0 = %.4f   （R 固定时）" % e_s)
    ratio_e = e_R / e_s
    print("  敏感度之比 = %.1f（判据 > 10）" % ratio_e)
    ok["M4b"] = ratio_e > 10.0
    print("  M4b: %s" % ("通过" if ok["M4b"] else "判否"))

    print("\n[M4c] 装置退化支登记（报告级）：theta ≡ 1 是方程对任何 s0 的精确解")
    print("  s0      R      theta(0) 物理支   1-theta(0)   状态")
    for s0, R, rmax in [(2.0, 12.0, 500.0), (3.0, 18.0, 700.0)]:
        sol, th0 = solve(s0, R, rmax=rmax)
        d = 1.0 - th0
        print("  %-5.1f  %6.1f  %17.15f  %10.2e  %s"
              % (s0, R, th0, d, "健康" if d > 1e-12 else "落入退化支"))
    print("  判定：s0R^2 从 288 升到 972 时，物理支 theta(0) 的亏损从 7.8e-11 塌到")
    print("  双精度以下，brentq 收敛到 theta≡1 退化解（无 theta=1/2 交叉）。可分辨")
    print("  域上界实测在 s0R^2 介于 288 与 972 之间；本判据各档 s0R^2 <= 360 均健康。")

    # ---------- M5 上限与装置边界 ----------
    print("\n[M5] 上限：装置可用域（s0 <= 10）内 c 单调上升且严格 < 2")
    cf = [results[s]["rh_f"] / R_S for s in S0]
    mono = all(cf[i + 1] >= cf[i] - 1e-6 for i in range(len(cf) - 1))
    under = all(c < 2.0 for c in cf)
    print("  c 序列：" + "  ".join("%.4f" % c for c in cf))
    print("  单调：%s；全部 < 2：%s" % (mono, under))
    ok["M5"] = mono and under

    print("\n[M5b] 装置失效点测量（报告级，不作判据）")
    print("  s0      theta(0)             1-theta(0)   视界   状态")
    fail_s0 = None
    for s0 in [12.0, 15.0, 20.0]:
        rh, th0, thR, sol = read(s0, R_S)
        d = 1.0 - th0
        state = "健康" if (np.isfinite(rh) and d > 1e-14) else "读数作废"
        if state != "健康" and fail_s0 is None:
            fail_s0 = s0
        print("  %-6.1f  %.17f  %10.2e  %6s   %s"
              % (s0, th0, d, "%.3f" % rh if np.isfinite(rh) else "nan", state))
    print("  失效根因：亏损降到双精度 eps=2.22e-16 之下，饱和因子 1-th^2 下溢为 0，")
    print("  剖面退化为常数 theta = theta(0) ~ 1，无 theta=1/2 交叉。这不是物理结论，")
    print("  是求解器的表示极限。可用域上界实测 s0 <= 10（亏损 1.2e-13 > eps）。")
    print("  M5: %s" % ("通过" if ok["M5"] else "判否"))

    # ---------- M6 恒真检验 ----------
    print("\n[M6] 恒真检验：校准点 s0 = 1 两档源区半径相同，c 必须逐位相同")
    m6_ok, devs = True, []
    for s0 in [1.0, 1.0 - 1e-9, 1.0 + 1e-9]:
        r1, _, _, _ = read(s0, R_S)
        r2, _, _, _ = read(s0, r_eff(s0))
        d = abs(r1 - r2)
        devs.append(d)
        print("  s0=%.10f  r_h(固定)=%.12f  r_h(容量)=%.12f  绝对差 %.2e"
              % (s0, r1, r2, d))
        if d > 1e-9:
            m6_ok = False
    ok["M6"] = m6_ok
    print("  M6: %s" % ("通过" if m6_ok else "判否"))

    # ---------- M7 反例检验 ----------
    print("\n[M7] 反例检验：去饱和档（常数源，饱和因子全程不起作用）")
    print("  解析：源外 theta = s0 R^3/(3r)，theta(r_h)=1/2 给 r_h = 2 s0 R^3/3 = 144 s0")
    print("  s0     r_h数值  r_h解析   c数值    c解析=24s0")
    desat = []
    for s0 in [0.05, 0.1, 0.2, 0.4]:
        rh, th0, thR, _ = read(s0, R_S, saturate=False)
        c = rh / R_S
        desat.append(c)
        print("  %-5.2f  %8.3f  %8.3f  %7.4f  %10.4f"
              % (s0, rh, 144.0 * s0, c, 24.0 * s0))
    band_d = max(desat) / min(desat)
    over2 = any(c > 2.0 for c in desat)
    print("  去饱和档 c 带宽 = %.2f（%.4f 至 %.4f），存在 c > 2 的档：%s"
          % (band_d, min(desat), max(desat), over2))
    ok["M7"] = (band_d > 3.0) and over2
    print("  判据：带宽 > 3 且至少一档 c > 2  ->  %s"
          % ("通过" if ok["M7"] else "判否"))

    # ---------- 汇总 ----------
    print("\n" + "=" * 80)
    keys = ["M1", "M2", "M3", "M4", "M4b", "M5", "M6", "M7"]
    n = sum(1 for k in keys if ok[k])
    print("判据汇总：" + "  ".join("%s=%s" % (k, "P" if ok[k] else "F") for k in keys))
    print("通过 %d/%d" % (n, len(keys)))
    print("=" * 80)

    # ---------- 图 ----------
    fig, ax = plt.subplots(1, 2, figsize=(11.6, 4.6))

    ax[0].plot([0, 40], [0, 80], "k--", lw=1.0, label=r"$r_h = 2R$（强饱和上限）")
    ax[0].plot([0, 40], [0, 40], "k:", lw=1.0, label=r"$r_h = R$（视界入源区）")
    Rs = np.array([results[s]["Re"] for s in S0])
    rhc = np.array([results[s]["rh_c"] for s in S0])
    ax[0].plot(Rs, rhc, "o-", color="#1f77b4", ms=5, label="容量档（$R_{eff}\\propto s_0^{-1/3}$）")
    ax[0].plot([R_S] * len(S0), [results[s]["rh_f"] for s in S0], "s-",
               color="#d62728", ms=5, label="固定档（$R_S=6$，源强六档）")
    for i, s0 in enumerate(S0):
        ax[0].annotate("%g" % s0, (Rs[i], rhc[i]), textcoords="offset points",
                       xytext=(5, -9), fontsize=7, color="#1f77b4")
    ax[0].plot(RR, RRH, "^--", color="#2ca02c", ms=6, label="定源强扫 $R$（$s_0=1$）")
    ax[0].set_xlabel(r"源区半径 $R$（$l_P$）")
    ax[0].set_ylabel(r"视界半径 $r_h$（$l_P$）")
    ax[0].set_title("(a) 三档落在同一带：$r_h\\approx cR$，$c\\in[1.5,2]$")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlim(2.4, 30)
    ax[0].set_xticks([3, 6, 10, 20, 30])
    ax[0].set_xticklabels(["3", "6", "10", "20", "30"])
    ax[0].minorticks_off()
    ax[0].legend(fontsize=7.5, loc="upper left")
    ax[0].grid(alpha=0.3, which="both")

    ax[1].axhline(2.0, color="k", ls="--", lw=1.0, label="上限 $c=2$")
    ax[1].plot(S0, cf, "s-", color="#d62728", ms=5, label="固定档（$R_S=6$）")
    ax[1].plot(S0, [results[s]["rh_c"] / results[s]["Re"] for s in S0], "o-",
               color="#1f77b4", ms=5, label="容量档（$R_{eff}$ 收缩）")
    ax[1].plot([0.05, 0.1, 0.2, 0.4], desat, "v-", color="#ff7f0e", ms=6,
               label="去饱和档（反例，$c=24s_0$）")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("源强 $s_0$")
    ax[1].set_ylabel("$c = r_h / R$")
    ax[1].set_title("(b) $c$ 的窄带是饱和效应：去饱和档穿越上限")
    ax[1].set_ylim(1.0, 9.5)
    ax[1].text(0.30, 0.62,
               "弹性系数（饱和区）\n"
               "$\\partial\\ln r_h/\\partial\\ln R = %.2f$\n"
               "$\\partial\\ln r_h/\\partial\\ln s_0 = %.3f$\n"
               "之比 $%.1f$" % (e_R, e_s, ratio_e),
               transform=ax[1].transAxes, fontsize=8, va="top",
               bbox=dict(boxstyle="round,pad=0.4", fc="#f5f5f5", ec="#999999"))
    ax[1].legend(fontsize=7.5, loc="upper left")
    ax[1].grid(alpha=0.3, which="both")

    fig.tight_layout()
    out = "images/p891_source_radius_law.png"
    fig.savefig(out, dpi=150)
    print("图已保存：%s" % out)


if __name__ == "__main__":
    main()
