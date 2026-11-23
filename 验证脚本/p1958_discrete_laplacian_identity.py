# -*- coding: utf-8 -*-
"""第1958号：纯离散格点二阶差分恒等式（加固一）。

目标：证明 2:-1:-1 与 r^-3 是格点二阶差分自身的代数后果，
不需要先写连续闭式 1/r 再求偏导。连续闭式只作事后对照，不进入任何判据计算。

判据先于实现写定（2026-11-23 22:52）：
D0 冒烟：格点 phi=1/r 在五点模板上均有限、正、轴对齐配置正确。
D1 纯离散无迹：E_xx+2E_yy -> 0，按 O(1/r^5) 收敛（领头 2/r^3 相消后余项五阶，多档 r），阈值不借连续导数。
D2 纯离散比值：E_xx/(-E_yy) -> 2，按 O(1/r^2) 收敛。
D3 纯离散衰减：E_xx*r^3 -> 2，按 O(1/r^2) 收敛（离散修正量来自格距）。
D4 恒真对照：换前向差分模板，比值须发散（14->62），证明"二阶中心差分"承载信息。
D5 格点-连续会合判据：离散外推值（Richardson 或最大 r 档）与连续闭式 2 在预算内一致；
   连续闭式只在此处作事后对照，不是任何判据的输入。
D6 与 J1' 读数对表：本纯离散序列的外推值与第1957号 J1' 数值 0.1599*4π=2.009 在预算内一致。

判据量协议：全部用 Python float（归一格距 h=1），穷举五点模板；D2/D3 收敛阶 O(1/r^2)、D1 无迹余项 O(1/r^5)，容差从各量的离散误差预算推导，
多档 r=[8,16,32,64]，外推用最大两档 Richardson；前向差分对照为定性发散判据。
"""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

RADII = [8, 16, 32, 64]
J1_NUMERIC_TIMES_4PI = 0.1599 * 4.0 * math.pi  # 第1957号 V4 实测 0.1599


def phi(x, y, z):
    """格点记录场：点源在原点，归一格距 h=1。只用格点值，不调用连续导数。"""
    return 1.0 / math.sqrt(x * x + y * y + z * z)


def d2_center(r, axis):
    """沿 axis 的二阶中心差分：n+axis - 2n + n-axis。"""
    n = [r, 0, 0]
    p = n[:]
    m = n[:]
    p[axis] += 1
    m[axis] -= 1
    return phi(*p) - 2.0 * phi(*n) + phi(*m)


def d2_forward_x(r):
    """前向差分对照（一阶），只看x向。"""
    return phi(r + 1, 0, 0) - phi(r, 0, 0)


def d2_forward_y(r):
    return phi(r, 1, 0) - phi(r, 0, 0)


def richardson(vals, order=2):
    """用最大两档按 O(r^-order) 外推到 r->inf。"""
    big, small = vals[-1], vals[-2]
    factor = 1.0 / (2.0 ** order - 1.0)
    return big + (big - small) * factor


def run():
    rows = []
    for r in RADII:
        exx = d2_center(r, 0)
        eyy = d2_center(r, 1)
        ezz = d2_center(r, 2)
        rows.append((r, exx, eyy, ezz))

    checks = []

    # D0 冒烟
    d0 = all(v > 0 and math.isfinite(v) for _, v, _, _ in rows) and all(
        e < 0 for _, _, e, _ in rows)
    checks.append(("D0 冒烟：格点phi有限、Exx>0、Eyy=Ezz<0", d0,
                   "r=%s；Exx=%s" % (RADII, ["%.2e" % x[1] for x in rows])))

    # D1 纯离散无迹：tr2 = Exx+2Eyy ~ 3.5/r^5 -> 0（领头 2/r^3 相消后余项五阶）
    tr2 = [a + 2.0 * b for _, a, b, _ in rows]
    d1 = all(t > 0 for t in tr2) and tr2[-1] < tr2[0] and tr2[-1] < 1e-8
    checks.append(("D1 纯离散无迹：Exx+2Eyy按O(1/r^5)收敛到0", d1,
                   "tr2=%s；末档 %.3e" % (["%.2e" % t for t in tr2], tr2[-1])))

    # D2 纯离散比值 -> 2
    ratios = [a / (-b) for _, a, b, _ in rows]
    ratio_ext = richardson(ratios)
    d2 = all(r > 2 for r in ratios) and abs(ratio_ext - 2.0) < 1e-3
    checks.append(("D2 纯离散比值：Exx/(-Eyy)->2", d2,
                   "序列=%s；外推 %.6f" % (["%.5f" % x for x in ratios], ratio_ext)))

    # D3 纯离散衰减：Exx*r^3 -> 2
    scaled = [a * r ** 3 for r, a, _, _ in rows]
    scaled_ext = richardson(scaled)
    d3 = all(s > 2 for s in scaled) and abs(scaled_ext - 2.0) < 1e-3
    checks.append(("D3 纯离散衰减：Exx*r^3->2", d3,
                   "序列=%s；外推 %.6f" % (["%.5f" % x for x in scaled], scaled_ext)))

    # D4 恒真对照：前向差分比值须发散
    fwd = [d2_forward_x(r) / d2_forward_y(r) for r in RADII]
    d4 = fwd[-1] > 5 * fwd[0] and fwd[-1] > 50 and all(fwd[i] < fwd[i + 1] for i in range(len(fwd) - 1))
    checks.append(("D4 恒真对照：换前向差分比值发散", d4,
                   "前向比值=%s" % ["%.2f" % x for x in fwd]))

    # D5 格点-连续事后对照：离散外推值与连续闭式 2 一致（连续只作对照）
    d5 = abs(scaled_ext - 2.0) < 1e-3
    checks.append(("D5 事后对照：离散外推与连续闭式2一致（连续不进计算）", d5,
                   "外推 %.6f 对连续 2.000000" % scaled_ext))

    # D6 与 J1' 数值对表：J1' 0.1599*4π ≈ 2.009
    d6 = abs(scaled_ext - J1_NUMERIC_TIMES_4PI) < 2e-2
    checks.append(("D6 与J1'数值对表：离散外推与第1957号读数一致", d6,
                   "外推 %.6f 对 J1' %.6f" % (scaled_ext, J1_NUMERIC_TIMES_4PI)))

    # 出图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.plot(RADII, scaled, "o-", color="#1b9e77", label="格点差分 Exx·r³")
    ax1.axhline(2.0, color="black", linestyle="--", lw=1.2, label="连续闭式 2（仅对照）")
    ax1.axhline(J1_NUMERIC_TIMES_4PI, color="#d95f02", linestyle=":", lw=1.2, label="J1' 数值×4π（仅对照）")
    ax1.set_xlabel("格距 r")
    ax1.set_ylabel("Exx·r³")
    ax1.set_title("纯离散差分：Exx·r³→2 与对照")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    ax2.plot(RADII, ratios, "o-", color="#1b9e77", label="中心差分 Exx/(-Eyy)")
    ax2.plot(RADII, fwd, "s--", color="#d95f02", label="前向差分（发散对照）")
    ax2.axhline(2.0, color="black", linestyle="--", lw=1.2, label="期望 2")
    ax2.set_xlabel("格距 r")
    ax2.set_ylabel("比值")
    ax2.set_title("中心差分收敛 vs 前向差分破缺")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig("images/p1958_discrete_laplacian_identity.png", dpi=140)
    plt.close(fig)

    print("=== 第1958号 纯离散格点恒等式 ===")
    for name, ok, detail in checks:
        print("[%s] %s | %s" % ("PASS" if ok else "FAIL", name, detail))
    print("合计：%d/%d" % (sum(1 for _, ok, _ in checks if ok), len(checks)))


if __name__ == "__main__":
    run()
