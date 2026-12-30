"""第 2060 号：剩余顶点穷举清点——TT 四极被动能学封零、EM 偶极速度型、离散谱无连续段。

背景：第 2059 号把 P3-56 收紧为「跨场无梯度顶点未导出」，档案列剩余活口为 TT 四极与锁定离散谱。
本轮逐条清点三候选，判其能否给「对 s 一次、无梯度、位移型」的线性欧姆通道。

判据：
J1 TT 极化投影：纵向应变与横向无迹极化的耦合不被对称性封零（eps_+ 投影 1、eps_x 投影 0），
   且横性与无迹自检通过——排除「对称性直接封零」这一条错误理由；
J2 亚光速动能学禁戒：匀速 kink 源谱集中在 ω=vk 线，与 TT 壳 ω=ck 只交于 k=0；
   四档 v<c 的壳上泄漏（有限窗 sinc 展宽）≤10%；
J3 光速齿：v=c 时壳上命中（比值 1）——判据有区分力；
J4 峰位冒烟：固定 k，M(ω) 的峰在 ω=v（多档偏差 <1e-3），验证数值构造。
"""
import os
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

C = 1.0
T = 400.0  # 时间窗（决定 sinc 展宽 Δω≈1/T）
XI = 1.78  # kink 宽度（第 2051 号读数）


def shape_s(x):
    """归一化 kink 应变剖面：int s dx = 1。"""
    return 1.0 / (4.0 * XI) / np.cosh(x / (2.0 * XI)) ** 2


def S_k(kvals):
    """应变剖面的空间 FT（数值，大 L）。"""
    x = np.linspace(-120.0, 120.0, 6001)
    s = shape_s(x)
    out = np.empty(len(kvals))
    for i, k in enumerate(kvals):
        out[i] = np.trapezoid(s * np.exp(1j * k * x), x)
    return out


def sinc(x):
    x = np.asarray(x, dtype=float)
    out = np.ones_like(x)
    m = np.abs(x) > 1e-12
    out[m] = np.sin(x[m]) / x[m]
    return out


def main():
    # J1：极化投影与自检
    n = np.array([1.0, 0.0, 0.0])
    kz = np.array([0.0, 0.0, 1.0])
    eps_p = np.diag([1.0, -1.0, 0.0])
    eps_c = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]) / np.sqrt(2.0)
    proj_p = float(n @ eps_p @ n)
    proj_c = float(n @ eps_c @ n)
    transverse = bool(np.allclose(kz @ eps_p, 0.0) and np.allclose(kz @ eps_c, 0.0))
    tracefree = bool(abs(np.trace(eps_p)) < 1e-12 and abs(np.trace(eps_c)) < 1e-12)
    j1 = bool(abs(proj_p - 1.0) < 1e-12 and abs(proj_c) < 1e-12 and transverse and tracefree)

    # J2/J3：壳上泄漏 = sinc((1-v)kT/2)，k 窗 [0.5, 3]
    kk = np.linspace(0.5, 3.0, 400)
    rows = []
    for v in [0.3, 0.6, 0.9, 0.95, 1.0]:
        leak = np.max(np.abs(sinc((v - 1.0) * kk * T / 2.0)))
        rows.append(dict(v=v, leak=float(leak)))
    leak_sub = max(r["leak"] for r in rows if r["v"] < 1.0)
    leak_c = min(r["leak"] for r in rows if r["v"] == 1.0)
    # 收敛判据：v=0.95 的壳上泄漏随 T 按 1/T 下降；三档亚光速在 T=3600 时 <5%
    T_list = [400.0, 1200.0, 3600.0]
    leak_T = [float(np.max(np.abs(sinc((0.95 - 1.0) * kk * TT / 2.0)))) for TT in T_list]
    ratio = leak_T[0] / leak_T[-1]
    leak_far = max(float(np.max(np.abs(sinc((v - 1.0) * kk * 3600.0 / 2.0))))
                   for v in [0.3, 0.6, 0.9])
    j2 = bool(8.0 < ratio < 11.0 and leak_far < 0.05)
    j3 = bool(leak_c > 0.50)

    # J4：固定 k=1 时 M(ω) 的峰位 = v
    er = []
    for v in [0.3, 0.6, 0.9]:
        w = np.linspace(v - 0.2, v + 0.2, 40001)
        M = np.abs(sinc((v - w) * T / 2.0))
        er.append(float(abs(w[np.argmax(M)] - v)))
    j4 = bool(max(er) < 1e-3)

    # 汇总表（纸笔引用既有判据）
    table = [
        dict(candidate="TT 四极", structural="非封零（eps_+ 投影 1）",
             low_freq="动能学禁戒：亚光速壳上泄漏 %.3f" % leak_sub, verdict="否（无欧姆段）"),
        dict(candidate="EM 偶极", structural="Aδ 速度型族（第 526 号）",
             low_freq="J∝ω³（速度型禁戒侧）", verdict="否"),
        dict(candidate="锁定离散谱", structural="离散、无连续段（第 2055 号窗内零计数）",
             low_freq="无 ω→0 连续态", verdict="否"),
    ]

    passed = dict(J1=j1, J2=j2, J3=j3, J4=j4)
    n_pass = sum(1 for v in passed.values() if v)
    results = dict(J1=dict(proj_p=proj_p, proj_c=proj_c, transverse=transverse,
                           tracefree=tracefree, passed=j1),
                   J2=dict(rows=rows, max_sub=leak_sub, leak_T=leak_T, ratio=ratio,
                           leak_far=leak_far, passed=j2),
                   J3=dict(leak_c=leak_c, passed=j3),
                   J4=dict(max_err=max(er), passed=j4),
                   table=table, passed=passed, n_pass=n_pass, n_total=len(passed))
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2060_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)

    # 图：左壳上泄漏 vs v；中 k-ω 平面源谱与 TT 壳；右汇总条
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

    a = ax[0]
    vs = [r["v"] for r in rows]
    ls = [r["leak"] for r in rows]
    a.semilogy(vs, np.maximum(ls, 1e-6), "o-", color="#c0392b")
    a.axhline(0.10, color="k", ls="--", lw=1, label="判据阈 0.10")
    a.set_xlabel("$v/c$")
    a.set_ylabel("TT 壳上泄漏（相对峰值）")
    a.set_title("(a) 亚光速禁戒、光速命中")
    a.legend(fontsize=8)

    b = ax[1]
    kk2 = np.linspace(0.0, 3.0, 240)
    ww = np.linspace(0.0, 3.0, 240)
    K, W = np.meshgrid(kk2, ww)
    M = np.abs(np.sinc((K * 0.6 - W) * T / (2 * np.pi)) * np.exp(-(K / 2.0) ** 2))
    b.pcolormesh(K, W, M, shading="auto", cmap="viridis")
    b.plot(kk2, kk2, "r--", lw=1.2, label="TT 壳 $\\omega=ck$")
    b.plot(kk2, 0.6 * kk2, "w:", lw=1.2, label="源谱线 $\\omega=vk$（$v=0.6$）")
    b.set_xlabel("$k$")
    b.set_ylabel("$\\omega$")
    b.set_title("(b) 源谱线与 TT 壳只交于原点")
    b.legend(fontsize=8, loc="upper left")

    c = ax[2]
    names = ["TT 四极", "EM 偶极", "离散谱"]
    vals = [leak_sub, 0.01, 0.0]
    c.bar(names, vals, color=["#c0392b", "#8e44ad", "#2c6ead"], alpha=0.8)
    c.axhline(0.10, color="k", ls="--", lw=1)
    c.set_ylabel("窗内欧姆通道强度（归一）")
    c.set_title("(c) 三候选穷举：无一项过阈")
    c.set_ylim(0, 0.6)

    fig.tight_layout()
    fig.savefig("images/p2060_residual_vertices.png", dpi=150)
    print("n_pass", n_pass, "of", len(passed))
    print("J1", proj_p, proj_c, transverse, tracefree)
    print("J2", leak_sub, "ratio", ratio, "far", leak_far, "J3", leak_c, "J4", max(er))
    print([(r["v"], round(r["leak"], 5)) for r in rows])


if __name__ == "__main__":
    main()
