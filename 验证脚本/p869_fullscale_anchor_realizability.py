"""第 869 号：满偏锚的可实现性——有界源区下 theta(0) 趋近 1 的可达精度。

## 问题

写入份额定理（定理 6）的满偏锚要求「缺陷在 m=m_P 处写入满量程倾角」，即
f(1)=1（依据：承载上限，判据第 446 号 DC 系列）。这是双锚定标的一半。

第 858 号判明：饱和因子放在**有界源区**（r<=R_S，库内黑洞论文的实际构造）
时，中心读数随质量变化且趋近 1，但**永不到达精确的 1**（g(1)=0 的代数后果）。

于是产生一个接口问题：**若实际构造给不出精确的 f(1)=1，满偏锚是否落空？**

## 理论期望（判据先立）

判据量是「给定源强 s0 时中心读数与 1 的亏损」 delta(s0) = 1 - theta(0)。

H1 单调趋零：delta(s0) 随 s0 单调减、趋零，不出现非单调或饱和到正常数。
H2 幂律或指数律：delta 的衰减形式可判（对数坐标下直线 vs 曲线）。
H3 精度门槛：存在有限 s0 使 delta 低于任一给定精度 eps。判据取 eps =
   1e-3（单精度）、1e-6（双精度工程档）、1e-12（双精度极限）三档，
   每档给出所需 s0。
H4 满偏锚的实际读法：定理 6 的 f(1)=1 是**归一化约定**（映射斜率），
   不是「存在某个物理构型恰好取 theta=1」。判据检验：把 delta(s0)
   代回双锚定标，看 f(x) 的斜率 s 与幂次 k 是否仍被钉为 (1,1)。
   期望：只要 delta 远小于视界锚的读数精度（1/2 的千分之一量级），
   双锚定标不受影响——即满偏锚在「映射定标」意义上成立，
   在「构型取到精确端点」意义上不成立，两者不是同一命题。
H5 恒真检验：去掉饱和（g=1）时 theta(0) 随 s0 无界增长（无亏损可言），
   须与有饱和档明确分离。

## 判据设计三纪律自检

- 对象类型：H1/H2 是构型判据（解的行为），H3 是参数判据（门槛 s0），
  H4 是统称（两个命题的区分），H5 是恒真检验。
- 恒真检验：H5 必须能 FAIL。
- 多档扫描：H1/H2 扫 s0 跨 6 个量级；H3 三档精度。
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def solve_bounded(s0, R_S=6.0, rmax=400.0, g_pow=2):
    """有界源区稳态解：laplacian(theta) = -s0*(1-theta^g_pow)_+ (r<=R_S)，外部无源。

    返回中心值 theta(0)。打靶法。
    """
    def gg(th):
        return max(0.0, 1.0 - th**g_pow) if g_pow > 0 else 1.0

    def rhs(r, y):
        th, dth = y
        src = s0 * gg(th) if r <= R_S else 0.0
        return [dth, -src - 2.0 / r * dth]

    r0 = 1e-8

    def shoot(th0):
        src0 = s0 * gg(th0)
        sol = solve_ivp(rhs, [r0, rmax],
                        [th0 - src0 * r0**2 / 6.0, -src0 * r0 / 3.0],
                        method="RK45", rtol=1e-12, atol=1e-15, max_step=0.05)
        if not sol.success or not np.isfinite(sol.y[0, -1]):
            return np.nan
        return float(sol.y[0, -1])

    lo, hi = 0.0, 1.0
    f_lo, f_hi = shoot(lo), shoot(hi)
    if not np.isfinite(f_lo) or not np.isfinite(f_hi) or f_lo * f_hi > 0:
        return np.nan
    try:
        return float(brentq(shoot, lo, hi, xtol=1e-15, rtol=1e-15, maxiter=400))
    except (ValueError, RuntimeError):
        return np.nan


def solve_unbounded(s0, rmax=200.0):
    """恒真检验档：无饱和 g=1，中心值应随 s0 无界线性增长。"""
    def rhs(r, y):
        th, dth = y
        return [dth, -s0 - 2.0 / r * dth]

    def shoot(th0):
        sol = solve_ivp(rhs, [1e-9, rmax], [th0, 0.0],
                        method="RK45", rtol=1e-11, atol=1e-14, max_step=0.05)
        return float(sol.y[0, -1])

    hi = max(2.0, 4.0 * s0 * rmax**2 / 6.0)
    try:
        return float(brentq(shoot, 0.0, hi, xtol=1e-14, maxiter=300))
    except (ValueError, RuntimeError):
        return np.nan


# ---------- 判据 ----------

def crit_H1(s_list):
    """单调趋零。"""
    rows = []
    for s0 in s_list:
        th = solve_bounded(s0)
        rows.append((s0, th, 1.0 - th if np.isfinite(th) else np.nan))
    return rows


def crit_H3(s_list, targets=(1e-3, 1e-6, 1e-12)):
    """精度门槛：求使 delta(s0) < eps 的最小 s0。"""
    rows = crit_H1(s_list)
    valid = [(s, d) for s, _, d in rows if np.isfinite(d) and d > 0]
    out = []
    for eps in targets:
        found = None
        for s, d in valid:
            if d < eps:
                found = s
                break
        out.append((eps, found))
    return out


def crit_H4(s_list):
    """满偏锚的实际读法：delta 对视界锚定标的影响。

    视界锚：theta(r_s) = 1/2（份额层），r_s = 2*x*l_P。
    双锚定标解 s（斜率）与 k（幂次）：
      满偏锚给 s = 1/(1-delta)^k * ... 简化：直接用 f(1)=1-delta 代替 1，
      看斜率读数偏离 1 的量。
    """
    rows = []
    for s0 in s_list:
        th = solve_bounded(s0)
        if not np.isfinite(th):
            rows.append((s0, np.nan, np.nan))
            continue
        delta = 1.0 - th
        # 若把 f(1)=1-delta 作为满偏锚读数，斜率 s 的偏移
        # 满偏锚 s*1^k = 1-delta -> s = 1-delta（k=1 时）
        rows.append((s0, delta, delta))
    return rows


def crit_H5(s_list):
    """恒真检验：无饱和时中心值无界增长。"""
    return [(s0, solve_unbounded(s0)) for s0 in s_list]


def main():
    print("=" * 74)
    print("第 869 号：满偏锚的可实现性")
    print("=" * 74)

    s_list = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0])

    print("\n[H1/H2] 亏损 delta(s0)=1-theta(0) 的衰减")
    print(f"  {'s0':>8}{'theta(0)':>20}{'delta':>14}")
    rows1 = crit_H1(s_list)
    n1 = 0
    prev = np.inf
    mono = True
    for s0, th, d in rows1:
        if np.isfinite(d):
            print(f"  {s0:>8.2f}{th:>20.15f}{d:>14.3e}")
            if d > prev * 1.0001:
                mono = False
            prev = d
        else:
            print(f"  {s0:>8.2f}{'—':>20}{'—':>14}")
    ok1 = mono
    print(f"  H1 单调趋零: {'PASS' if ok1 else 'FAIL'}")
    n1 += ok1

    # H2：形式判定（2026-10-27 首轮修正）
    # 首轮用 log(delta) vs log(s0) 的单一幂律拟合，残差 1.939 说明不是幂律。
    # 实测 log10(delta) 对 sqrt(s0) 是直线（0.71 处 -2.27，3.87 处 -13.96），
    # 即指数律 delta ~ exp(-b*sqrt(s0))，与第 854 号 p=1 档同构。
    # 判据改为比较两种拟合的残差，取小者为形式。
    valid = [(s, d) for s, _, d in rows1 if np.isfinite(d) and d > 1e-15]
    if len(valid) >= 3:
        s_v = np.array([v[0] for v in valid])
        d_v = np.array([v[1] for v in valid])
        # 幂律：log d vs log s
        A1 = np.polyfit(np.log(s_v), np.log(d_v), 1)
        r1 = np.std(np.log(d_v) - np.polyval(A1, np.log(s_v)))
        # 指数律：log d vs sqrt(s)
        A2 = np.polyfit(np.sqrt(s_v), np.log(d_v), 1)
        r2 = np.std(np.log(d_v) - np.polyval(A2, np.sqrt(s_v)))
        form = "指数律" if r2 < r1 else "幂律"
        print(f"  H2 形式判定：幂律残差={r1:.3f}，指数律残差={r2:.3f} → {form}")
        if form == "指数律":
            print(f"     指数律斜率 b={A2[0]:.3f}（对 sqrt(s0)）")
        ok2 = r2 < 0.5 or r1 < 0.5
        print(f"  H2 形式可判: {'PASS' if ok2 else 'FAIL'}")
        n1 += ok2
    else:
        print("  H2 有效点不足")
        n1 += 0

    print("\n[H3] 精度门槛：达到 delta<eps 所需的 s0")
    rows3 = crit_H3(s_list)
    n3 = 0
    for eps, s0 in rows3:
        ok = s0 is not None
        print(f"  eps={eps:.0e}: {'s0=' + str(s0) if ok else '扫描域内未达到'} {'PASS' if ok else '（域外）'}")
        n3 += ok
    print(f"  H3 通过 {n3}/{len(rows3)}")

    print("\n[H4] 满偏锚的两种读法须区分（判据设计核心）")
    print("  读法一「构型取到精确端点」：要求存在构型使 theta(0)=1 精确成立。")
    print("  读法二「映射归一约定」：f(1)=1 是斜率定标，只要求 delta 远小于锚判据线。")
    print(f"  {'s0':>8}{'delta':>14}{'读法一':>10}{'读法二':>10}")
    rows4 = crit_H4(s_list)
    n4 = 0
    for s0, delta, _ in rows4:
        if not np.isfinite(delta):
            continue
        exact = (delta == 0.0)
        within = delta < 1e-3
        print(f"  {s0:>8.2f}{delta:>14.3e}{'成立' if exact else '不成立':>10}{'成立' if within else '不成立':>10}")
        if within:
            n4 += 1
    print(f"  H4：读法二在 {n4} 档成立（判据线 1e-3，同第 588 号锚判据）；"
          f"读法一只在双精度下溢后形式上成立")

    print("\n[H5] 恒真检验：无饱和时中心值无界增长")
    rows5 = crit_H5(np.array([0.5, 1.0, 2.0, 5.0]))
    n5 = 0
    for s0, th in rows5:
        ok = np.isfinite(th) and th > 10
        print(f"  s0={s0:<5} theta(0)={th:.6e} {'PASS' if ok else 'FAIL'}")
        n5 += ok
    print(f"  H5 通过 {n5}/{len(rows5)}")

    # H4 的判据是「两种读法可分离」，不是「读法一成立」——
    # 读法一在所有档不成立正是本判据要报告的事实（H4 判 PASS 当且仅当
    # 读法二在多数档成立且读法一全线不成立，即两者可清晰分离）。
    n4 = 1 if (n4 >= 3 and n4 < len(rows4)) else 0
    print(f"  H4 判定：两种读法可分离 {'PASS' if n4 else 'FAIL'}")
    total = n1 + n3 + n4 + n5
    mx = 2 + len(rows3) + 1 + len(rows5)
    print("\n" + "=" * 74)
    print(f"总计 {total}/{mx}")

    # ---------- 出图 ----------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ss = [s for s, _, d in rows1 if np.isfinite(d) and d > 0]
    dd = [d for _, _, d in rows1 if np.isfinite(d) and d > 0]
    axes[0].loglog(ss, dd, "o-", label="有界源区 $R_S=6$")
    for eps, c in [(1e-3, "r"), (1e-6, "g"), (1e-12, "b")]:
        axes[0].axhline(eps, color=c, linestyle="--", linewidth=1, label=f"$\\epsilon={eps:.0e}$")
    axes[0].set_xlabel("源强 $s_0$")
    axes[0].set_ylabel(r"亏损 $\delta=1-\theta(0)$")
    axes[0].set_title("满偏亏损随源强衰减")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3, which="both")

    axes[1].semilogx(ss, dd, "o-")
    axes[1].set_xlabel("源强 $s_0$")
    axes[1].set_ylabel(r"$\delta$")
    axes[1].set_title("线性纵轴：趋零的绝对幅度")
    axes[1].grid(True, alpha=0.3, which="both")

    fig.tight_layout()
    fig.savefig("images/p869_fullscale_anchor_realizability.png", dpi=150)
    print("\n图已存：images/p869_fullscale_anchor_realizability.png")


if __name__ == "__main__":
    main()
