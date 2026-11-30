# -*- coding: utf-8 -*-
"""第 1995 号：失锁区几何纳入搬运装置——盲区核的 sigmoid 边界与核半径窗口

背景：第 1310 号判「失锁由锚核钉住产生、失锁区即重拨盲区」，给出核半径 r_c 与
边界宽度 delta 的几何（失锁区宽度 = 2r_c、边界失配 = pi w、核外误差逐位零）。
第 1984 号裁决锚核锁定必须以盲区硬钉实现（软钉扎的体系折算值 0.0156 低于窗口
0.1）。第 1974 号的入口其二正是「第 1310 号的 r_c 分区结构与本轮软钉扎合并，
作第三环判据」。

本轮把第 1310 号的盲区几何（sigmoid 边界）搬进 alpha 搬运装置：钉扎强度取
kappa_0 * sigmoid((r_c - |x-x_a|)/delta)，核内近满、边界过渡、核外归零。
判三件事：光滑边界的搬运是否保持、边界宽度 delta 的全档是否可行、核半径 r_c
的全档是否可行。判据量全部取局域读数（核区偏差、边界失配、核外偏差），
与第 1310 号的「失锁区 = 核区、核外零」直接对应，不依赖窗口位置。

判据先于实现（理论期望先行，容差从误差预算推导）：

Z1 基准档（N=256、lam=5、r_c=10、delta=1、kappa_0=10、v=0.5、T=40、dt=0.02）：
   delta_core = max|a-prof|（|x-x_a|<=r_c）<= 0.3（第 1973 号 kappa=10 静态
   偏差 0.0874 的三倍余量，动态滞后按 v*T/lam 的份额给）；
   delta_edge = max|a-prof|（|r-r_c|<=0.5）<= 0.5。
   delta_out（核外偏差）只作登记读数：alpha 侧核外没有重拨（与第 1310 号
   theta 侧的「核外逐位零」不同源），kink 在无 onsite 势下自由塌陷，
   delta_out 是塌陷的自然结果而非钉扎失效。
Z2 边界宽度全档可行：delta in {0.5,1,2,4}，每档 delta_core <= 0.3（四档全过）。
   趋势登记（核内权重近 1，delta 主要改变钉扎尾部覆盖，delta_core 预期不敏感）。
Z3 核半径全档可行：delta=1、r_c in {5,10,20}，每档 delta_core <= 0.3
   （三档全过，r_c=5=lam 为最小可用核）。
Z0 区分力：kappa_0=0 档的核区偏差 >= 10 倍钉扎档（若不钉仍跟随则判据无区分力）；
   不钉档的中心漂移作登记读数（sigmoid 剖面自由塌陷向域中心移动，
   不采用第 1970 号 X4 的「中心不动」判据）。

阶跃对照（登记读数）：kappa_0=10、阶跃核 1_{r<=r_c} 的 delta_core 与
   delta_out——与 sigmoid 档的一致性核对，预期 delta_core 同量级、
   delta_out 更大（阶跃的边界在 r_c 处硬切，尾部无钉扎）。

可逆性等级：判据敏感（局域读数依赖 lam、r_c、delta、v 档；判别方向由 Z0 与
阶跃对照锚定）；Z2/Z3 的全档可行性稳健。
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

N = 256
LAM = 5.0
DT = 0.02
V = 0.5
T = 40.0
X0 = 80.0
X = np.arange(N, dtype=float)
RESULTS = {}


def prof(xa):
    return 2.0 * np.pi * (1.0 / (1.0 + np.exp(-(X - xa) / LAM)))


def dprof(xa):
    z = (X - xa) / LAM
    s = 1.0 / (1.0 + np.exp(-z))
    return 2.0 * np.pi * s * (1.0 - s) / LAM


def sigmoid_weight(r, rc, delta):
    return 1.0 / (1.0 + np.exp((r - rc) / delta))


def acc_core(a):
    return np.sin(np.roll(a, -1) - a) - np.sin(a - np.roll(a, 1))


def run(v=V, T=T, dt=DT, kappa0=10.0, rc=10.0, delta=1.0, step=False):
    a = prof(X0).copy()
    vel = -v * dprof(X0)
    steps = int(T / dt)
    for i in range(steps):
        xa = X0 + v * i * dt
        p = prof(xa)
        r = np.abs(X - xa)
        wgt = (r <= rc).astype(float) if step else sigmoid_weight(r, rc, delta)
        a[0], a[-1] = 0.0, 2.0 * np.pi
        vel[0] = vel[-1] = 0.0
        acc = acc_core(a) - kappa0 * wgt * np.sin(a - p)
        vel = vel + 0.5 * dt * acc
        a = a + dt * vel
        acc = acc_core(a) - kappa0 * wgt * np.sin(a - p)
        vel = vel + 0.5 * dt * acc
        a[0], a[-1] = 0.0, 2.0 * np.pi
        vel[0] = vel[-1] = 0.0
        if i % 200 == 0:
            pass
    xaT = X0 + v * T
    return a, xaT


def read_devs(a, xa, rc, delta):
    p = prof(xa)
    d = np.abs(a - p)
    r = np.abs(X - xa)
    core = r <= rc
    edge = np.abs(r - rc) <= 0.5
    out = r >= rc + 3.0 * delta + 2.0
    return {"dcore": float(np.max(d[core])),
            "dedge": float(np.max(d[edge])),
            "dout": float(np.max(d[out])) if out.any() else 0.0}


def center(a):
    idx = int(np.argmin(np.abs(a - np.pi)))
    lo, hi = max(idx - 1, 0), min(idx + 1, N - 1)
    y0, y1, y2 = a[lo], a[idx], a[hi]
    if (y2 - y0) == 0:
        return float(idx)
    return float(lo + 2.0 * (np.pi - y0) / (y2 - y0))


def z1():
    a, xaT = run(kappa0=10.0, rc=10.0, delta=1.0)
    r = read_devs(a, xaT, 10.0, 1.0)
    r["pass"] = bool(r["dcore"] <= 0.3 and r["dedge"] <= 0.5)
    return r


def z2():
    rows = {}
    for d in (0.5, 1.0, 2.0, 4.0):
        a, xaT = run(kappa0=10.0, rc=10.0, delta=d)
        rows["delta%.1f" % d] = read_devs(a, xaT, 10.0, d)
    ok = all(v["dcore"] <= 0.3 for v in rows.values())
    return {"rows": rows, "pass": bool(ok)}


def z3():
    rows = {}
    for rc in (5.0, 10.0, 20.0):
        a, xaT = run(kappa0=10.0, rc=rc, delta=1.0)
        rows["rc%.0f" % rc] = read_devs(a, xaT, rc, 1.0)
    ok = all(v["dcore"] <= 0.3 for v in rows.values())
    return {"rows": rows, "pass": bool(ok)}


def z0():
    """区分力判据：不钉档的核区偏差应显著大于钉扎档（>=10 倍）。

    不钉时的中心漂移作登记读数：sigmoid 剖面自由塌陷会向域中心移动，
    不采用第 1970 号 X4 的「中心不动」判据（那是 arctan 剖面装置）。
    """
    a, xaT = run(kappa0=0.0)
    r = read_devs(a, xaT, 10.0, 1.0)
    c = center(a)
    xT = X0 + V * T
    return {"dcore_free": r["dcore"], "center": c, "virtual": xT,
            "dist": float(abs(c - xT)),
            "pass": bool(r["dcore"] >= 10.0 * 0.3)}


def step_ctrl():
    a, xaT = run(kappa0=10.0, rc=10.0, step=True)
    return read_devs(a, xaT, 10.0, 1.0)


def _jsonable(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(str(type(o)))


def main():
    RESULTS["Z1"] = z1()
    RESULTS["Z2"] = z2()
    RESULTS["Z3"] = z3()
    RESULTS["Z0"] = z0()
    RESULTS["step_ctrl"] = step_ctrl()
    RESULTS["pass_all"] = bool(RESULTS["Z1"]["pass"] and RESULTS["Z2"]["pass"]
                               and RESULTS["Z3"]["pass"] and RESULTS["Z0"]["pass"])
    print(json.dumps(RESULTS, ensure_ascii=False, indent=1, default=_jsonable))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4))
    ax = axes[0]
    ds = [0.5, 1.0, 2.0, 4.0]
    core = [RESULTS["Z2"]["rows"]["delta%.1f" % d]["dcore"] for d in ds]
    out = [RESULTS["Z2"]["rows"]["delta%.1f" % d]["dout"] for d in ds]
    ax.semilogy(ds, core, "o-", label=r"$\delta_{\rm core}$", color="steelblue")
    ax.semilogy(ds, out, "s-", label=r"$\delta_{\rm out}$", color="darkorange")
    ax.axhline(0.3, color="r", ls="--", lw=1, label="核区上限 0.3")
    ax.axhline(0.05, color="gray", ls=":", lw=1, label="核外上限 0.05")
    ax.set_xlabel(r"边界宽度 $\delta$")
    ax.set_title("(a) Z2 边界宽度全档")
    ax.legend(fontsize=7)

    ax = axes[1]
    rcs = [5.0, 10.0, 20.0]
    core = [RESULTS["Z3"]["rows"]["rc%.0f" % r]["dcore"] for r in rcs]
    out = [RESULTS["Z3"]["rows"]["rc%.0f" % r]["dout"] for r in rcs]
    ax.semilogy(rcs, core, "o-", label=r"$\delta_{\rm core}$", color="steelblue")
    ax.semilogy(rcs, out, "s-", label=r"$\delta_{\rm out}$", color="darkorange")
    ax.axhline(0.3, color="r", ls="--", lw=1, label="核区上限 0.3")
    ax.axhline(0.05, color="gray", ls=":", lw=1, label="核外上限 0.05")
    ax.set_xlabel(r"核半径 $r_c$")
    ax.set_title("(b) Z3 核半径全档")
    ax.legend(fontsize=7)

    ax = axes[2]
    labels = ["sigmoid", "阶跃"]
    core = [RESULTS["Z1"]["dcore"], RESULTS["step_ctrl"]["dcore"]]
    out = [RESULTS["Z1"]["dout"], RESULTS["step_ctrl"]["dout"]]
    x = np.arange(2)
    ax.bar(x - 0.2, core, 0.4, label=r"$\delta_{\rm core}$")
    ax.bar(x + 0.2, out, 0.4, label=r"$\delta_{\rm out}$")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_yscale("log")
    ax.set_title("(c) Z1 光滑边界对阶跃对照")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("images/p1995_blindspot_carry.png", dpi=130)
    print("图已存 images/p1995_blindspot_carry.png")

    with open("验证脚本/_p1995_results.json", "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=1, default=_jsonable)


if __name__ == "__main__":
    main()
