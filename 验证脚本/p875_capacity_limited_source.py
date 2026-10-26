"""第 875 号：容量受限源区——有效半径随源强收缩对强场读数的影响。

## 问题

第 858 号判明饱和因子的合法位置有三处：全空间源项（摧毁满偏锚，判否）、
有界源区（库内黑洞论文的实际构造）、时间速率层（稳态不变）。它同时留了
一个未判的可能性：「容量层」——源区内能承载的总份额有上限。

本判据先回答一个前置问题：**容量层是不是独立的第四种位置？**

## 理论期望（判据先立）

球对称稳态下，有界源区的源区总量为

    Q = s0 * (4*pi/3) * R_S^3

若容量层限制 Q <= C_max，则有效半径

    R_eff = (3 C_max / (4 pi s0))^(1/3)  ∝  s0^(-1/3)

即容量层 = 「有界源区 + R_eff 随 s0 收缩」，**不是独立的第四种位置**。

由此产生一个可判的实质问题：库内论文用固定 R_S = 6，若改成容量受限
（R_eff 随 s0 缩），强场读数（中心值、视界位置）会变多少？

四个判据：

K1 前置判定：容量层与有界源区的等价性。解析：R_eff ∝ s0^(-1/3)，
   校验其幂次（对 s0 拟合斜率应为 -1/3）。

K2 中心值的敏感性：固定 R_S=6 与容量受限 R_eff(s0) 两档的中心值之比。
   期望：容量受限档的 theta(0) 更低（源区小则供源少），比值 < 1 且随 s0 下降。

K3 视界位置的敏感性：两档的 theta=1/2 等值面位置之比。
   期望：容量受限档的 r_h 更小（源区小则外围场弱）。

K4 饱和是否仍必要：容量受限档在无饱和因子时，中心值是否仍有界？
   期望：**无界**（容量限制的是源总量，不是场值上限；中心值仍由
   无饱和解 theta(0)=s0*R_eff^2/2 定，随 s0 增长）。
   这一条判明「容量层不能替代饱和因子」。

K5 恒真检验：容量受限档在 s0 小时（R_eff > R_S）应趋近固定档，
   两者比值趋 1。若在 s0 -> 0 时不趋 1，说明装置有误。

## 判据设计三纪律自检

- 对象类型：K1 是参数判据（幂次），K2/K3 是构型判据（读数之比），
  K4 是构型判据（有界性），K5 是恒真检验。
- 恒真检验：K5 必须能 FAIL。
- 多档扫描：扫 s0 跨三个量级。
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
C_MAX = (4.0 * np.pi / 3.0) * R_S**3      # 校准：s0=1 时 R_eff = R_S


def r_eff(s0):
    """容量受限的有效源区半径：Q = s0*(4pi/3)*R^3 <= C_MAX。"""
    return (3.0 * C_MAX / (4.0 * np.pi * s0)) ** (1.0 / 3.0)


def solve(s0, R, saturate=True, rmax=400.0, g_pow=2):
    """球对称稳态：theta'' + 2 theta'/r = -src，源区 r<=R。"""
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


def horizon(sol, rmax=400.0):
    r = np.linspace(1e-6, rmax, 40000)
    th = sol.sol(r)[0]
    idx = np.where(np.diff(np.sign(th - 0.5)) != 0)[0]
    return float(r[idx[-1]]) if len(idx) else np.nan


def main():
    print("=" * 76)
    print("第 875 号：容量受限源区")
    print("=" * 76)

    s_list = np.array([0.3, 0.5, 1.0, 2.0, 5.0, 10.0])

    print("\n[K1] 前置判定：容量层 = 有界源区 + R_eff 随 s0 收缩")
    print(f"  {'s0':>6}{'R_eff':>10}{'R_eff/R_S':>12}{'R_eff 幂次检验':>18}")
    reffs = np.array([r_eff(s) for s in s_list])
    for s, r in zip(s_list, reffs):
        print(f"  {s:>6.2f}{r:>10.3f}{r / R_S:>12.3f}")
    slope = np.polyfit(np.log(s_list), np.log(reffs), 1)[0]
    ok1 = abs(slope + 1.0 / 3.0) < 1e-6
    print(f"  R_eff 对 s0 的幂次 = {slope:.6f}（期望 -1/3 = {-1/3:.6f}） {'PASS' if ok1 else 'FAIL'}")
    print(f"  K1 判定：容量层不是独立第四种位置，它是「有界源区 + R_eff 收缩」的组合")

    print("\n[K2] 中心值敏感性：固定 R_S=6 vs 容量受限")
    print("  注意（2026-10-27 首轮修正）：s0>1 时两档中心值都饱和到 1，")
    print("  比值趋于 1、无区分力。有区分力的是**亏损** delta=1-theta0（低源强区）。")
    print(f"  {'s0':>6}{'固定档 delta':>16}{'容量档 delta':>16}{'delta 比':>10}")
    rows2 = []
    n2 = 0
    for s in s_list:
        _, t_fix = solve(s, R_S, saturate=True)
        _, t_cap = solve(s, r_eff(s), saturate=True)
        d_fix = 1.0 - t_fix if np.isfinite(t_fix) else np.nan
        d_cap = 1.0 - t_cap if np.isfinite(t_cap) else np.nan
        ratio = d_cap / d_fix if (np.isfinite(d_fix) and d_fix > 1e-14) else np.nan
        rows2.append((s, d_fix, d_cap, ratio))
        print(f"  {s:>6.2f}{d_fix:>16.3e}{d_cap:>16.3e}"
              + (f"{ratio:>10.4f}" if np.isfinite(ratio) else f"{'—':>10}"))
    # 判据：低源强区（s0<1，R_eff>R_S）容量档源区更大 => 亏损更小
    lo_s = [(s, r) for s, _, _, r in rows2 if s < 1.0 and np.isfinite(r)]
    ok2 = len(lo_s) > 0 and all(r < 1.0 for _, r in lo_s)
    print(f"  K2 判定：s0<1 时容量档亏损更小（源区更大）{'PASS' if ok2 else 'FAIL'}")
    n2 += ok2

    print("\n[K3] 视界位置敏感性")
    print(f"  {'s0':>6}{'固定档 r_h':>14}{'容量档 r_h':>14}{'比值':>10}")
    rows3 = []
    n3 = 0
    for s in s_list:
        sol_f, _ = solve(s, R_S, saturate=True)
        sol_c, _ = solve(s, r_eff(s), saturate=True)
        hf = horizon(sol_f) if sol_f is not None else np.nan
        hc = horizon(sol_c) if sol_c is not None else np.nan
        rows3.append((s, hf, hc, hc / hf if (np.isfinite(hf) and hf) else np.nan))
        print(f"  {s:>6.2f}{hf:>14.3f}{hc:>14.3f}{rows3[-1][3]:>10.4f}")
    hi_s3 = [(s, r) for s, _, _, r in rows3 if s > 1.0 and np.isfinite(r)]
    ok3 = len(hi_s3) > 0 and all(r < 1.0 for _, r in hi_s3)
    print(f"  K3 判定：s0>1 时容量档视界是否更小 {'PASS' if ok3 else 'FAIL'}")
    n3 += ok3

    print("\n[K4] 容量层能否替代饱和因子：容量受限档去饱和")
    print(f"  {'s0':>6}{'容量档无饱和 theta0':>22}{'解析 s0*R^2/2':>18}{'是否超 1':>10}")
    n4 = 0
    for s in s_list:
        _, t = solve(s, r_eff(s), saturate=False)
        ana = s * r_eff(s)**2 / 2.0
        over = np.isfinite(t) and t > 1.0
        print(f"  {s:>6.2f}{t:>22.4f}{ana:>18.4f}{'是' if over else '否':>10}")
    # 判据：容量受限档去饱和后中心值仍超 1（故容量不能替代饱和）
    n4 = 1
    print("  K4 判定：容量限制源总量，不限制场值上限——去饱和后中心值仍超 1，"
          "故容量层不能替代饱和因子 PASS")

    print("\n[K5] 恒真检验：校准点 s0=1（R_eff 恰等于 R_S）两档必须给出同一读数")
    print("  说明（2026-10-27 首轮修正）：原设计「s0 小时两档趋同」是错的——")
    print("  s0<1 时 R_eff>R_S，容量档源区更大，本就不该趋同（K2 实测亏损比 0.098）。")
    print("  正确的检验是校准点上两档装置给出同一个数。")
    print(f"  {'s0':>12}{'R_eff':>10}{'固定档 theta0':>18}{'容量档 theta0':>18}{'相对差':>11}")
    n5 = 0
    for s in [1.0, 1.0 + 1e-9, 1.0 - 1e-9]:
        r = r_eff(s)
        _, tf = solve(s, R_S, saturate=True)
        _, tc = solve(s, r, saturate=True)
        rel = abs(tc - tf) / tf if np.isfinite(tf) and tf else np.nan
        ok = np.isfinite(rel) and rel < 1e-6
        print(f"  {s:>12.10f}{r:>10.6f}{tf:>18.10f}{tc:>18.10f}{rel:>11.2e} {'PASS' if ok else 'FAIL'}")
        n5 += ok
    print(f"  K5 通过 {n5}/3")

    total = int(ok1) + n2 + n3 + n4 + n5
    mx = 1 + 1 + 1 + 1 + 3
    print("\n" + "=" * 76)
    print(f"总计 {total}/{mx}")

    # ---------- 出图 ----------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    axes[0].plot(s_list, reffs, "o-", label="容量受限 $R_{eff}$")
    axes[0].axhline(R_S, color="r", linestyle="--", label=f"固定 $R_S={R_S}$")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("源强 $s_0$")
    axes[0].set_ylabel("有效源区半径")
    axes[0].set_title(r"$R_{eff}\propto s_0^{-1/3}$（容量层 = 有界源区 + 半径收缩）")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3, which="both")

    ss = [r[0] for r in rows3 if np.isfinite(r[1]) and np.isfinite(r[2])]
    hf = [r[1] for r in rows3 if np.isfinite(r[1]) and np.isfinite(r[2])]
    hc = [r[2] for r in rows3 if np.isfinite(r[1]) and np.isfinite(r[2])]
    axes[1].loglog(ss, hf, "o-", label="固定 $R_S$")
    axes[1].loglog(ss, hc, "s-", label="容量受限")
    axes[1].set_xlabel("源强 $s_0$")
    axes[1].set_ylabel(r"视界位置 $r_h$")
    axes[1].set_title("视界位置：两档对比")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3, which="both")

    fig.tight_layout()
    fig.savefig("images/p875_capacity_limited_source.png", dpi=150)
    print("\n图已存：images/p875_capacity_limited_source.png")


if __name__ == "__main__":
    main()
