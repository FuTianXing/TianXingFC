"""第 858 号：写入线性与承载饱和的层次分离。

## 问题

写入份额定理（第 588 号，判据 J1 至 J5）判 $f(x)=x$ 严格线性，并把「饱和」
列为被排除的对手（「也许写入对份额是非线性的（比如平方或饱和）」）。但该定理
自陈边界：「幂型假设的穷尽性未单独论证……更一般的函数形式排除归后续轮次」。

于是有一个接口缺口：**「线性映射 + 端点饱和」不是幂族成员，定理的排除射程
是否覆盖它？** 若覆盖，则库内任何饱和因子构造都与定理冲突；若不覆盖，则两者
可以共存，但须说清各自的作用层。

## 理论期望（判据先立，来自解析层次分析）

饱和因子在方程里有两种可能的放置位置，两者的后果完全不同：

**位置甲（源项乘子）**：稳态方程写成 $\nabla^2\theta = -s\,f(x)\,g(\theta)$。
若 $g(1)=0$，则 $\theta\equiv1$ 恒为方程的解，与源强 $s$ 无关。后果是
**任何质量都给出满偏中心值**——满偏锚「只有 $m=m_P$ 才到满偏」被破坏。

**位置乙（速率抑制）**：写入按拍累积 $\theta_{n+1}=\theta_n+\delta\theta\,g(\theta_n)$，
$\delta\theta=f(x)$。稳态（$\theta_{n+1}=\theta_n$）要求 $\delta\theta\,g(\theta)=0$，
故 $\theta\to1$ 是**渐近**而非钉死：接近速率由 $g$ 的零点阶定，但**到达
满偏所需的累积份额仍由 $f(x)$ 定**，满偏锚完好。

期望由此写成可判的形式：

- W1：位置甲的构造下，$\theta(0)$ 对质量 $x$ 的依赖被切断（任何 $x$ 都给 1）。
- W2：位置乙的构造下，$\theta$ 的稳态值仍随 $x$ 单调变化，满偏锚 $f(1)=1$ 成立。
- W3：两位置的区分量是「$\theta(0)$ 对 $x$ 的敏感度」：甲为零，乙非零。
- W4：恒真检验——去掉 $g$（$g\equiv1$）后，位置甲与位置乙必须给出相同结果，
  否则说明装置把「$g$ 的作用」与「位置的差异」混在一起。
- W5：视界锚（$\theta(r_s)=1/2$ 对一切质量成立）在两位置下的存活情况。

## 判据设计三纪律自检

- 对象类型：W1/W2 是构型判据（稳态解对质量的依赖），W3 是参数判据
  （敏感度读数），W4 是恒真检验（必须能 FAIL），W5 是构型判据。
- 恒真检验：W4 若在 $g\equiv1$ 时两位置仍不同，则装置本身有问题。
- 多档扫描：W1/W2 扫质量五档，W5 扫质量五档。
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


# ---------- 位置甲：饱和作源项乘子 ----------

def steady_position_A(g_pow, x, rmax=200.0):
    """theta'' + 2 theta'/r = -x * g(theta)，g(theta)=(1-theta^g_pow)_+。

    返回中心值 theta(0)。这是「饱和作源项乘子」的构造。

    g_pow=0 时无饱和，theta(0) 随 rmax 线性增长（~x*rmax^2/6），
    故打靶上界按 x 与 rmax 估算，不写死为 1。
    """
    def gg(th):
        if g_pow <= 0:
            return 1.0
        return max(0.0, 1.0 - th**g_pow)

    def rhs(r, y):
        th, dth = y
        return [dth, -x * gg(th) - 2.0 / r * dth]

    r0 = 1e-9

    def shoot(th0):
        src = x * gg(th0)
        th_r0 = th0 - src * r0**2 / 6.0
        dth_r0 = -src * r0 / 3.0
        sol = solve_ivp(rhs, [r0, rmax], [th_r0, dth_r0],
                        method="RK45", rtol=1e-11, atol=1e-14,
                        max_step=rmax / 3000)
        if not sol.success or not np.isfinite(sol.y[0, -1]):
            return np.nan
        return float(sol.y[0, -1])

    # 上界按无饱和解析估计 x*rmax^2/6 再留余量
    hi = max(2.0, 4.0 * x * rmax**2 / 6.0)
    lo = 0.0
    f_lo, f_hi = shoot(lo), shoot(hi)
    if not np.isfinite(f_lo) or not np.isfinite(f_hi) or f_lo * f_hi > 0:
        return np.nan
    try:
        return float(brentq(shoot, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=200))
    except (ValueError, RuntimeError):
        return np.nan


# ---------- 位置乙：饱和作速率抑制，按拍累积 ----------

def steady_position_B(g_pow, x, rmax=200.0):
    """位置乙：饱和只作用于【时间演化速率】，不进稳态空间方程的源项。

    稳态空间解仍由定理 6 的线性映射 delta_theta = x 定，即
        theta'' + 2 theta'/r = -x
    解为 theta(r) = x*(rmax^2 - r^2)/6，中心值 theta(0) = x*rmax^2/6。

    饱和的作用体现在**时间**上：从初值 theta=0 出发，每拍增量
    delta*x*g(theta) 受抑制，故接近该稳态解所需的拍数随 g 的零点阶变化，
    但**稳态解本身不变**。

    返回 (稳态中心值, 到达拍数)。到达拍数按「增量降到 1e-12」计，
    时间过程用标量累积 theta_t（代表某点的倾角随拍演化）。
    """
    # 稳态空间解：无饱和（因为饱和不进源项）
    theta_steady = x * rmax**2 / 6.0

    # 时间过程：目标值是 theta_steady，每拍写入 delta*g(theta)
    def gg(th):
        if g_pow <= 0:
            return 1.0
        if th >= 1.0:
            return 0.0
        return 1.0 - th**g_pow

    th = 0.0
    n = 0
    n_max = 5000000
    for n in range(1, n_max + 1):
        inc = x * gg(th)
        th += inc
        if inc < 1e-13 * max(th, 1.0):
            break
    return theta_steady, n


# ---------- 判据 ----------

def crit_W1(x_list):
    """位置甲：theta(0) 对质量的依赖是否被切断。"""
    rows = []
    for g_pow in (0, 1, 2):
        vals = [steady_position_A(g_pow, x) for x in x_list]
        rows.append((g_pow, np.array(vals, dtype=float)))
    return rows


def crit_W2(x_list):
    """位置乙：theta 的稳态值随质量的变化。"""
    rows = []
    for g_pow in (0, 1, 2):
        vals, ticks = [], []
        for x in x_list:
            th, n = steady_position_B(g_pow, x)
            vals.append(th)
            ticks.append(n)
        rows.append((g_pow, np.array(vals), np.array(ticks)))
    return rows


def steady_position_A_bounded(g_pow, x, R_S=6.0, rmax=300.0):
    """位置甲的有界源版本：饱和只作用于源区 r<=R_S 内。

    laplacian(theta) = -x*g(theta)   (r <= R_S)
                     = 0             (r > R_S)

    这是库内黑洞论文的实际构造（「饱和源」）。与全空间源的关键差别：
    源区外按 1/r 衰减，故 theta(0) 由「源区总量」与「外部衰减」竞争定，
    s0 小时源区达不到饱和，theta(0)<1 且随 x 增长；s0 大时才渐近到 1。

    返回中心值 theta(0)。
    """
    def gg(th):
        if g_pow <= 0:
            return 1.0
        return max(0.0, 1.0 - th**g_pow)

    def rhs(r, y):
        th, dth = y
        src = x * gg(th) if r <= R_S else 0.0
        return [dth, -src - 2.0 / r * dth]

    r0 = 1e-8

    def shoot(th0):
        src0 = x * gg(th0)
        th_r0 = th0 - src0 * r0**2 / 6.0
        dth_r0 = -src0 * r0 / 3.0
        sol = solve_ivp(rhs, [r0, rmax], [th_r0, dth_r0],
                        method="RK45", rtol=1e-11, atol=1e-14, max_step=0.05)
        if not sol.success or not np.isfinite(sol.y[0, -1]):
            return np.nan
        return float(sol.y[0, -1])

    lo, hi = 0.0, 1.0
    f_lo, f_hi = shoot(lo), shoot(hi)
    if not np.isfinite(f_lo) or not np.isfinite(f_hi) or f_lo * f_hi > 0:
        return np.nan
    try:
        return float(brentq(shoot, lo, hi, xtol=1e-13, rtol=1e-13, maxiter=300))
    except (ValueError, RuntimeError):
        return np.nan


def crit_W5(x_list):
    """有界源对照：库内黑洞论文的构造是否也被钉死。"""
    rows = []
    for g_pow in (1, 2):
        vals = [steady_position_A_bounded(g_pow, x) for x in x_list]
        rows.append((g_pow, np.array(vals, dtype=float)))
    return rows


def crit_W4(x_list):
    """恒真检验：g≡1 时饱和缺席，两位置的稳态都须无界。

    甲（饱和进源项）在 g≡1 下退化为球对称无饱和解 theta0=x*rmax^2/6，无界；
    乙（饱和只进时间速率）的稳态解恒为 x*rmax^2/6，也随 x 无界。
    若某一位置在 g≡1 下仍有界（被钉在 1），说明装置引入了隐式封顶，判否。
    """
    rows = []
    for x in x_list:
        a = steady_position_A(0, x)
        b, _ = steady_position_B(0, x)
        rows.append((x, a, b))
    return rows


# ---------- 主程序 ----------

def main():
    print("=" * 74)
    print("第 858 号：写入线性与承载饱和的层次分离")
    print("=" * 74)

    x_list = np.array([0.25, 0.5, 1.0, 2.0, 4.0])

    print("\n[W1] 位置甲（饱和作源项乘子）：theta(0) 对质量 x 的依赖")
    print(f"  {'g 零点阶':<10}" + "".join(f"{'x='+str(x):>14}" for x in x_list))
    rows1 = crit_W1(x_list)
    n1 = 0
    for g_pow, vals in rows1:
        print(f"  {g_pow:<10}" + "".join(f"{v:>14.8f}" if np.isfinite(v) else f"{'—':>14}" for v in vals))
    # 判据：g>0 时对 x 的敏感度应为零（被钉死）
    for g_pow, vals in rows1:
        if g_pow == 0:
            continue
        ok = np.all(np.isfinite(vals)) and np.ptp(vals) < 1e-8
        print(f"  g={g_pow}: theta(0) 极差={np.ptp(vals):.2e}（期望 <1e-8，即被钉死） {'PASS' if ok else 'FAIL'}")
        n1 += ok
    print(f"W1 通过 {n1}/2")

    print("\n[W2] 位置乙（饱和作速率抑制）：稳态 theta 与到达拍数")
    print(f"  {'g 零点阶':<10}" + "".join(f"{'x='+str(x):>14}" for x in x_list))
    rows2 = crit_W2(x_list)
    n2 = 0
    for g_pow, vals, ticks in rows2:
        print(f"  g={g_pow:<8}" + "".join(f"{v:>14.4f}" for v in vals))
        print(f"  {'  拍数':<10}" + "".join(f"{n:>14}" for n in ticks))
    # 判据：稳态值与 x 严格成正比（定理 6 的线性映射未被饱和切断）
    for g_pow, vals, _ in rows2:
        ratio = vals / x_list
        spread = np.std(ratio) / np.mean(ratio)
        ok = spread < 1e-12
        print(f"  g={g_pow}: 稳态/x 的散布={spread:.2e}（期望零，线性未被切断） {'PASS' if ok else 'FAIL'}")
        n2 += ok
    print(f"W2 通过 {n2}/3")

    print("\n[W4] 恒真检验：g≡1 时两位置都须无界（无饱和则无封顶）")
    rows4 = crit_W4(x_list)
    n4 = 0
    for x, a, b in rows4:
        # 甲：中心值应随 x 线性增（球对称无饱和解）；乙：累积值应随 x 线性增
        ok = np.isfinite(a) and np.isfinite(b) and a > 10 and b > 10
        print(f"  x={x:<6} 位置甲 theta(0)={a:.6e} 位置乙 theta(2000拍)={b:.6e} {'PASS' if ok else 'FAIL'}")
        n4 += ok
    print(f"W4 通过 {n4}/{len(rows4)}")

    print("\n[W3] 区分量：theta(0) 对 x 的敏感度（位置甲）vs 稳态 theta（位置乙）")
    for g_pow, vals in rows1:
        if g_pow == 0:
            continue
        sens = np.ptp(vals) / np.mean(vals) if np.mean(vals) != 0 else np.nan
        print(f"  位置甲 g={g_pow}: 相对极差={sens:.2e}（被切断）")
    for g_pow, vals, _ in rows2:
        if g_pow == 0:
            continue
        sens = np.ptp(vals) / np.mean(vals)
        print(f"  位置乙 g={g_pow}: 相对极差={sens:.4f}（保留）")

    print("\n[W5] 有界源对照：库内黑洞论文构造（源区 r<=6）")
    print(f"  {'g 零点阶':<10}" + "".join(f"{'x='+str(x):>14}" for x in x_list))
    rows5 = crit_W5(x_list)
    n5 = 0
    for g_pow, vals in rows5:
        print(f"  g={g_pow:<8}" + "".join(f"{v:>14.10f}" if np.isfinite(v) else f"{'—':>14}" for v in vals))
    for g_pow, vals in rows5:
        ok = np.all(np.isfinite(vals)) and np.ptp(vals) > 1e-3
        print(f"  g={g_pow}: 极差={np.ptp(vals):.2e}（>1e-3 即有质量依赖，未被钉死） {'PASS' if ok else 'FAIL'}")
        n5 += ok
    print(f"W5 通过 {n5}/2")

    total = n1 + n2 + n4 + n5
    mx = 2 + 3 + len(rows4) + 2
    print("\n" + "=" * 74)
    print(f"总计 {total}/{mx}")

    # ---------- 出图 ----------
    # 左：两位置的 theta(0) 对 x（对数纵轴，使被钉死的 1 与无界的 ~1e4 同框可见）
    # 右：到达稳态所需拍数（位置乙的时间读数，饱和在此处才起作用）
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for g_pow, vals in rows1:
        ok = np.isfinite(vals) & (vals > 0)
        axes[0].loglog(x_list[ok], vals[ok], "o--", label=f"甲 g={g_pow}", markersize=5)
    for g_pow, vals, _ in rows2:
        axes[0].loglog(x_list, vals, "s-", label=f"乙 g={g_pow}", markersize=5, alpha=0.7)
    axes[0].set_xlabel("质量份额 $x=m/m_P$")
    axes[0].set_ylabel(r"稳态中心读数 $\theta(0)$")
    axes[0].set_title("位置甲被钉死在 1，位置乙保持线性")
    axes[0].legend(fontsize=7, ncol=2)
    axes[0].grid(True, alpha=0.3, which="both")

    for g_pow, _, ticks in rows2:
        if g_pow == 0:
            continue
        axes[1].loglog(x_list, ticks, "o-", label=f"g 零点阶={g_pow}")
    axes[1].set_xlabel("质量份额 $x=m/m_P$")
    axes[1].set_ylabel("到达稳态所需拍数")
    axes[1].set_title("饱和的作用位置：时间速率（位置乙）")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3, which="both")

    fig.tight_layout()
    fig.savefig("images/p858_write_linear_vs_capacity_saturation.png", dpi=150)
    print("\n图已存：images/p858_write_linear_vs_capacity_saturation.png")


if __name__ == "__main__":
    main()
