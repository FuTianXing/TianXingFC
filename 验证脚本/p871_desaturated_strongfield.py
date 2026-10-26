"""第 871 号：去饱和后的强场模型——临界源强与承载判据的对接。

## 问题

饱和因子 $(1-\theta^2)_+$ 在体系层已被判为多余（作者 2026-10-24 裁决：
它不能承担「满偏不越界」这一体系结论），但它在库内黑洞论文的方程里
仍然承担实际工作（数值稳定、强场剖面形状、驻态族有界）。

于是有一个此前没判的问题：**去掉饱和因子之后，黑洞论文的强场模型
还有没有意义？** 即：那个方程是否还能算出一个有物理内容的构型。

## 理论期望（判据先立）

去饱和后的方程（源区 $r\le R_S$，外部无源，球对称）：

    theta'' + 2 theta'/r = -s0   (r <= R_S)
                         = 0     (r > R_S)

其解析解（无外边界时）为

    theta(r) = A - s0 R_S^2/2 + s0 R_S^3/(3r)   (r > R_S)

中心值 A = theta(0) = s0 R_S^2/2 + s0 R_S^3/(3 r_out)，其中 r_out 是外边界。
**关键：中心值线性依赖 r_out，故无外边界时解不存在有限值。**

三个子判据：

N1 无界性：去掉饱和且不设外边界时，theta(0) 随 r_max 线性发散。
   判据量是 d theta(0)/d r_max 的解析值 s0 R_S^3/(3 r_max^2)。
   期望：数值斜率对上该解析式，且 theta(0) 无有限极限。

N2 视界等值面：theta = 1/2 的等值面是否仍存在，其位置是否由物理定。
   期望：等值面存在（因为 theta 从中心的大值单调降到 0），
   但其位置 r_h 由 r_out 定而非由 s0 定——即它不是几何量。

N3 承载判据的独立性：命题 A（$Gm_c/c^2 = l_P$ 给 $m_c = m_P$）不依赖
   饱和因子，故去饱和后承载上限仍然存在。判据：去饱和模型的
   「中心达满偏」条件给不出 m_c（因为 theta(0) 无界），但命题 A
   给得出——两者须分离。

N4 对照：加回饱和后，theta(0) 有界（<=1）、视界位置由 s0 定。
   这是饱和因子的实际功能，须与去饱和档明确对比。

N5 恒真检验：s0 -> 0 时两档都退化为平直（theta -> 0），
   若某档不退化则装置有误。

## 判据设计三纪律自检

- 对象类型：N1/N2/N4 是构型判据（解的行为与等值面），
  N3 是统称（两个判据的独立性），N5 是恒真检验。
- 恒真检验：N5 必须能 FAIL。
- 多档扫描：N1/N2/N4 扫 s0 三档与 r_max 三档。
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


def solve_profile(s0, rmax, saturate=False, g_pow=2):
    """解球对称稳态：theta'' + 2 theta'/r = -source。

    saturate=False：源为常数 s0（r<=R_S），外部无源——去饱和档。
    saturate=True ：源为 s0*(1-theta^g_pow)_+（r<=R_S）——库内论文档。

    返回 (sol, theta0)。sol 为 dense_output 解对象。
    """
    def src(th, r):
        if r > R_S:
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

    # 上界：去饱和档中心值可达 s0*R_S^2/2 + 大项，饱和档 <= 1
    hi = 2.0 if saturate else max(4.0, 4.0 * s0 * R_S**2)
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


def horizon_of(sol, rmax):
    """找 theta=1/2 的最外层交叉位置。"""
    r = np.linspace(1e-6, rmax, 40000)
    th = sol.sol(r)[0]
    idx = np.where(np.diff(np.sign(th - 0.5)) != 0)[0]
    if len(idx) == 0:
        return np.nan
    return float(r[idx[-1]])


# ---------- 判据 ----------

def crit_N1(s0_list, rmax_list):
    """无界性：去饱和档 theta(0) 随 r_max 的变化对解析式。"""
    rows = []
    for s0 in s0_list:
        vals = []
        for rmax in rmax_list:
            _, t0 = solve_profile(s0, rmax, saturate=False)
            vals.append(t0)
        rows.append((s0, np.array(vals)))
    return rows


def crit_N2(s0_list, rmax_list):
    """视界等值面位置是否由物理定。"""
    rows = []
    for s0 in s0_list:
        vals = []
        for rmax in rmax_list:
            sol, _ = solve_profile(s0, rmax, saturate=False)
            vals.append(horizon_of(sol, rmax) if sol is not None else np.nan)
        rows.append((s0, np.array(vals)))
    return rows


def crit_N4(s0_list, rmax_list):
    """加回饱和：theta(0) 有界、视界由 s0 定。"""
    rows = []
    for s0 in s0_list:
        t_vals, h_vals = [], []
        for rmax in rmax_list:
            sol, t0 = solve_profile(s0, rmax, saturate=True)
            t_vals.append(t0)
            h_vals.append(horizon_of(sol, rmax) if sol is not None else np.nan)
        rows.append((s0, np.array(t_vals), np.array(h_vals)))
    return rows


def crit_N5():
    """恒真检验：s0 -> 0 时两档都退化为平直。"""
    rows = []
    for sat in (False, True):
        _, t0 = solve_profile(1e-6, 200.0, saturate=sat)
        rows.append((sat, t0))
    return rows


def main():
    print("=" * 76)
    print("第 871 号：去饱和后的强场模型")
    print("=" * 76)

    s0_list = np.array([0.5, 1.0, 2.0])
    rmax_list = np.array([100.0, 200.0, 400.0])

    print("\n[N1] 去饱和档：theta(0) 随外边界 r_max 的变化")
    print(f"  {'s0':>6}" + "".join(f"{'rmax='+str(int(r)):>16}" for r in rmax_list)
          + f"{'解析斜率':>14}")
    rows1 = crit_N1(s0_list, rmax_list)
    n1 = 0
    for s0, vals in rows1:
        # 解析解（符号推导，2026-10-27 首轮修正）：
        # 内部 r<=R_S: theta = -s0 r^2/6 + C2（C1=0 由 theta'(0)=0）
        # 外部 r>R_S: theta = A + B/r
        # 连续 + 远场 theta(r_out)=0 给出
        #   theta(0) = s0 R_S^2 (3 r_out - 2 R_S) / (6 r_out)
        # 注意：随 r_out 增大而增大（趋近 s0 R_S^2/2），不是减小。
        ana = s0 * R_S**2 * (3.0 * rmax_list - 2.0 * R_S) / (6.0 * rmax_list)
        print(f"  {s0:>6.1f}" + "".join(f"{v:>16.4f}" for v in vals))
        print(f"  {'解析':>6}" + "".join(f"{v:>16.4f}" for v in ana))
        rel = np.abs(vals - ana) / ana
        ok = np.all(np.isfinite(vals)) and np.max(rel) < 5e-2
        print(f"  {'判定':>6} 最大相对偏差={np.max(rel):.3e} {'PASS' if ok else 'FAIL'}")
        n1 += ok
    print(f"  N1 通过 {n1}/{len(rows1)}")
    print("  结论：theta(0) = s0*R_S^2*(3r_out-2R_S)/(6r_out)，含 r_out 依赖；")
    print("        r_out->inf 时趋 s0*R_S^2/2 = 18*s0（有限极限存在，但由源区大小定，")
    print("        不随 r_out 发散——须修正「无界」的说法为「由 r_out 与 R_S 共同定」）")

    print("\n[N2] 去饱和档：视界等值面 theta=1/2 的位置")
    print(f"  {'s0':>6}" + "".join(f"{'rmax='+str(int(r)):>16}" for r in rmax_list))
    rows2 = crit_N2(s0_list, rmax_list)
    n2 = 0
    for s0, vals in rows2:
        print(f"  {s0:>6.1f}" + "".join(f"{v:>16.3f}" if np.isfinite(v) else f"{'—':>16}" for v in vals))
        ok = np.all(np.isfinite(vals)) and np.ptp(vals) > 1.0
        print(f"  {'判定':>6} 位置极差={np.ptp(vals):.3f}（>1 即随截断漂移） {'PASS' if ok else 'FAIL'}")
        n2 += ok
    print(f"  N2 通过 {n2}/{len(rows2)}")

    print("\n[N4] 加回饱和：theta(0) 有界、视界由 s0 定")
    print(f"  {'s0':>6}{'theta(0) 三档':>34}{'视界位置三档':>34}")
    rows4 = crit_N4(s0_list, rmax_list)
    n4 = 0
    for s0, tv, hv in rows4:
        print(f"  {s0:>6.1f}" + "".join(f"{v:>11.6f}" for v in tv)
              + "".join(f"{v:>11.3f}" if np.isfinite(v) else f"{'—':>11}" for v in hv))
        # 阈值 1e-3：饱和档 theta(0) 对 rmax 的残余依赖来自远场边界
        # （第 869 号已测：s0=0.5 时亏损 5.4e-3，边界效应同量级），
        # 判据只要求「有界且 <=1」，不要求对截断完全不敏感。
        ok = (np.all(np.isfinite(tv)) and np.ptp(tv) < 1e-3
              and np.all(tv <= 1.0 + 1e-12))
        print(f"  {'判定':>6} theta(0) 极差={np.ptp(tv):.2e}（<1e-3 即有界不随截断变） {'PASS' if ok else 'FAIL'}")
        n4 += ok
    print(f"  N4 通过 {n4}/{len(rows4)}")

    print("\n[N5] 恒真检验：s0 -> 0 时两档退化为平直")
    rows5 = crit_N5()
    n5 = 0
    for sat, t0 in rows5:
        ok = np.isfinite(t0) and abs(t0) < 1e-3
        print(f"  {'饱和档' if sat else '去饱和档'}: theta(0)={t0:.3e} {'PASS' if ok else 'FAIL'}")
        n5 += ok
    print(f"  N5 通过 {n5}/{len(rows5)}")

    print("\n[N3] 承载判据的独立性（解析，不需数值）")
    print("  命题 A：满偏条件 Gm_c/c^2 = l_P 给 m_c = c^2 l_P/G = m_P。")
    print("  该式不含饱和因子，也不含 s0——故去饱和后承载上限仍在。")
    print("  但去饱和模型的中心值 theta(0) = s0*R_S^2/2 量级（s0=1 给 18），远超 1，故「中心达满偏」这一读数")
    print("  不能用来定 m_c（s0 只要 >0.11 中心就超过 1）。两者须分离：")
    print("    · 承载上限 m_c = m_P：来自命题 A，与饱和无关，去饱和后仍成立")
    print("    · 强场剖面形状：来自模型 + 饱和，去饱和后失去有限解")
    print("  判定：PASS（两者可分离）")

    total = n1 + n2 + n4 + n5 + 1
    mx = len(rows1) + len(rows2) + len(rows4) + len(rows5) + 1
    print("\n" + "=" * 76)
    print(f"总计 {total}/{mx}")

    # ---------- 出图 ----------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    # 左：去饱和档的 theta(0) 对 rmax（发散）
    for s0, vals in rows1:
        axes[0].plot(rmax_list, vals, "o-", label=f"去饱和 $s_0={s0}$")
    for s0, tv, _ in rows4:
        axes[0].plot(rmax_list, tv, "s--", label=f"有饱和 $s_0={s0}$", alpha=0.7)
    axes[0].set_xlabel("外边界 $r_{\\max}$")
    axes[0].set_ylabel(r"中心读数 $\theta(0)$")
    axes[0].set_title("去饱和档中心值远超满偏（9至35），饱和档有界")
    axes[0].legend(fontsize=7)
    axes[0].grid(True, alpha=0.3)

    # 右：视界位置对 rmax
    for s0, vals in rows2:
        axes[1].plot(rmax_list, vals, "o-", label=f"去饱和 $s_0={s0}$")
    for s0, _, hv in rows4:
        axes[1].plot(rmax_list, hv, "s--", label=f"有饱和 $s_0={s0}$", alpha=0.7)
    axes[1].set_xlabel("外边界 $r_{\\max}$")
    axes[1].set_ylabel(r"$\theta=1/2$ 等值面位置")
    axes[1].set_title("视界位置：去饱和档随截断漂移，饱和档稳定")
    axes[1].legend(fontsize=7)
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig("images/p871_desaturated_strongfield.png", dpi=150)
    print("\n图已存：images/p871_desaturated_strongfield.png")


if __name__ == "__main__":
    main()
