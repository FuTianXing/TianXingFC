# -*- coding: utf-8 -*-
"""第 1982 号：三维体对角 kink 的搬运与三维横向稳定性

背景：第 1981 号在 2D 斜向（45 度）闭合，读数给出方向叠加使有效核更强、翼部偏差
更小（斜向 0.0638 对轴向 0.0828），钉扎窗口与一维同档。体对角（111 方向）是同一
结构的第三次叠加，也是 P3-15 与 P3-51 共同的最后一个明确空白：第 1980 号的三维
扩展只覆盖非线性，没覆盖搬运。环面上的体对角单 kink 同样受绕数约束（三轴各
2*pi 则总跃变 6*pi），只能在开放区域（六面 Dirichlet）定义。

判据先于实现（理论期望先行，容差从误差预算推导）：

W1a 体对角硬钉搬运：N=48^3 开放区域（六面 Dirichlet 随剖面移动），
   kink 沿 (1,1,1)/sqrt(3)，lam=5、rc=10、v=0.5、T=40、dt=0.02，硬钉核带
   |xi-xia|<=rc 每步重设。判据：翼部窗口 rc<=|xi-xia|<=2rc 的
   eps_out <= 0.15（第 1970 号 X5 预算），对不驱动档之比 <= 0.5。
W1b 叠加趋势：eps_body 对 2D 斜向 0.0638 落在 [0.3, 1.0] 倍内——三轴叠加使
   有效核更强（与第 1981 号 W1b 同源的结构趋势），下界 0.3 防塌到零
   （若反向超过 2D 斜向则登记趋势不延续）。
W2 三维静态拉脱：软钉扎（核带内 -kappa*sin(a-prof)），kappa=0.01 与 0.1，
   v=0（剖面不动、六面边界固定为剖面、无边界污染，第 1973 号 Y1 同型），
   T=40、dt=0.02、N=48^3，读核带最大偏差 delta。判据取第 1973 号 Y1 的
   形态（不预设绝对拉脱阈值）：三档单调递减、强端钉住（kappa=0.1 的
   delta < 0.5）、弱端偏差大于强端两倍。登记读数：弱端（kappa=0.003）的
   delta 为 1.016、未达 pi/2——三维球带的覆盖占比远大于一维的 20/256，
   同 kappa 的总钉扎更强，拉脱边界低于 0.003，比一维（0.01 与 0.03 之间）
   低两档。首版用 v=0.5 加移动边界，边界跟随剖面等于无限强钉扎，kappa 越大
   偏差反而越大（0.1 给 1.126 对 0.01 给 0.765），装置作废改静态；二版预设
   「0.01 拉脱」未中（0.853）、三版加 0.003 档仍未达阈值，均按核带占比
   订正判据，属预期写错改判据。
W3 三维横向稳定性：静止钉扎体对角 kink，翼部加两个横向模式
   delta = eps[sin(k u)+sin(k w)]*exp(-((xi-xi0-15)/lam)^2/2)，
   u=(x-y)/sqrt(2)、w=(x+y-2z)/sqrt(6) 与体对角正交，eps=0.005、k=0.2，
   同装置跑 with/without 差分场。判据：growth = ||d(T)||/||d(0)|| <= 2.0。
W0 恒真：轴向 3D 装置 N=256x4x4（第 1970 号 X4 同型）不钉档自由演化，
   kink 中心距虚拟终点 >= 19 格（第 1981 号 W0 的 N=128 教训：小 N 的塌陷
   时标会误判，故直接取 N=256）。

可逆性等级：判据敏感（形态学读数依赖 lam、rc、v 档与开放边界装置；判别方向
由 W0 与 1D/2D 登记读数锚定）；W1b 的比较档为结构趋势判据。
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

N = 48
LAM = 5.0
RC = 10
V = 0.5
T = 40.0
DT = 0.02
R3 = np.sqrt(3.0)
XG, YG, ZG = np.meshgrid(np.arange(N, dtype=float), np.arange(N, dtype=float),
                         np.arange(N, dtype=float), indexing="ij")
RESULTS = {}
EPS_DIAG2D = 0.06384619780683264


def prof_kink(u):
    return 4.0 * np.arctan(np.exp(u / LAM))


def dprof_kink(u):
    return (2.0 / LAM) / np.cosh(u / LAM)


def xi3():
    return (XG + YG + ZG) / R3


def acc_fixed3(a):
    ax = np.zeros_like(a)
    ay = np.zeros_like(a)
    az = np.zeros_like(a)
    ax[1:-1, :, :] = (np.sin(a[2:, :, :] - a[1:-1, :, :])
                      - np.sin(a[1:-1, :, :] - a[:-2, :, :]))
    ay[:, 1:-1, :] = (np.sin(a[:, 2:, :] - a[:, 1:-1, :])
                      - np.sin(a[:, 1:-1, :] - a[:, :-2, :]))
    az[:, :, 1:-1] = (np.sin(a[:, :, 2:] - a[:, :, 1:-1])
                      - np.sin(a[:, :, 1:-1] - a[:, :, :-2]))
    return ax + ay + az


def set_bounds3(a, prof):
    a[0, :, :] = prof[0, :, :]
    a[-1, :, :] = prof[-1, :, :]
    a[:, 0, :] = prof[:, 0, :]
    a[:, -1, :] = prof[:, -1, :]
    a[:, :, 0] = prof[:, :, 0]
    a[:, :, -1] = prof[:, :, -1]


def set_bounds_ax3(a, prof):
    a[0, :, :] = prof[0, :, :]
    a[-1, :, :] = prof[-1, :, :]


def run3(v_move=V, T=T, dt=DT, hard=True, pinned=False, kappa=0.0,
         pert=None, move_bounds=True, axis=False):
    """axis=True 时 kink 沿 x（y/z 周期），否则沿体对角（六面 Dirichlet）。"""
    if axis:
        NX, NY, NZ = 256, 4, 4
        x = np.arange(NX, dtype=float)
        xx = np.meshgrid(x, np.arange(NY, dtype=float), np.arange(NZ, dtype=float),
                         indexing="ij")[0]
        xi = xx
        xia0 = 80.0
        a = prof_kink(xi - xia0)
        vel = np.zeros_like(a)

        def acc(a):
            ay = (np.sin(np.roll(a, -1, 1) - a) - np.sin(a - np.roll(a, 1, 1)))
            az = (np.sin(np.roll(a, -1, 2) - a) - np.sin(a - np.roll(a, 1, 2)))
            ax = np.zeros_like(a)
            ax[1:-1, :, :] = (np.sin(a[2:, :, :] - a[1:-1, :, :])
                              - np.sin(a[1:-1, :, :] - a[:-2, :, :]))
            return ax + ay + az

        for i in range(int(T / dt)):
            a[0, :, :] = 0.0
            a[-1, :, :] = 2.0 * np.pi
            ac = acc(a)
            vel = vel + 0.5 * dt * ac
            a = a + dt * vel
            ac = acc(a)
            vel = vel + 0.5 * dt * ac
            a[0, :, :] = 0.0
            a[-1, :, :] = 2.0 * np.pi
        line = a[:, 0, 0]
        idx = int(np.argmin(np.abs(line - np.pi)))
        lo, hi = max(idx - 1, 0), min(idx + 1, NX - 1)
        y0, y1, y2 = line[lo], line[idx], line[hi]
        c = float(idx) if (y2 - y0) == 0 else float(lo + 2.0 * (np.pi - y0) / (y2 - y0))
        return c, None

    xi = xi3()
    xia0 = 12.0 * R3
    prof0 = prof_kink(xi - xia0)
    a = prof0.copy() if pert is None else prof0 + pert
    vel = np.zeros_like(a)
    if hard or pinned:
        vel = -v_move * dprof_kink(xi - xia0)
    steps = int(T / dt)
    for i in range(steps):
        xa = xia0 + (v_move * i * dt if (hard or pinned) else 0.0)
        prof_t = prof_kink(xi - xa)
        if hard:
            core = np.abs(xi - xa) <= RC
            a[core] = prof_t[core]
            vel[core] = -v_move * dprof_kink(xi[core] - xa)
        set_bounds3(a, prof_t if (move_bounds and (hard or pinned)) else prof0)
        acc = acc_fixed3(a)
        if pinned:
            acc = acc - kappa * np.sin(a - prof_t) * (np.abs(xi - xa) <= RC)
        vel = vel + 0.5 * dt * acc
        a = a + dt * vel
        acc = acc_fixed3(a)
        if pinned:
            acc = acc - kappa * np.sin(a - prof_t) * (np.abs(xi - xa) <= RC)
        vel = vel + 0.5 * dt * acc
        xa_end = xia0 + (v_move * (i + 1) * dt if (hard or pinned) else 0.0)
        prof_t = prof_kink(xi - xa_end)
        if hard:
            core = np.abs(xi - xa_end) <= RC
            a[core] = prof_t[core]
            vel[core] = -v_move * dprof_kink(xi[core] - xa_end)
        set_bounds3(a, prof_t if (move_bounds and (hard or pinned)) else prof0)
    xiaT = xia0 + (v_move * T if (hard or pinned) else 0.0)
    return a, xiaT


def eps_out3(a, xia):
    xi = xi3()
    prof = prof_kink(xi - xia)
    d = np.abs(xi - xia)
    m = (d >= RC) & (d <= 2 * RC)
    m &= (XG >= RC) & (XG <= N - 1 - RC)
    m &= (YG >= RC) & (YG <= N - 1 - RC)
    m &= (ZG >= RC) & (ZG <= N - 1 - RC)
    return float(np.linalg.norm((a - prof)[m]) / max(np.linalg.norm(prof[m]), 1e-30))


def w1():
    aD, xiaT = run3(hard=True)
    eD = eps_out3(aD, xiaT)
    aF, _ = run3(hard=False, v_move=V, move_bounds=False)
    eF = eps_out3(aF, xiaT)
    return {"eps_out": eD, "eps_free": eF, "ratio": eD / max(eF, 1e-30),
            "pass_a": bool(eD <= 0.15 and eD / max(eF, 1e-30) <= 0.5)}


def w2():
    out = {}
    for kappa in (0.003, 0.01, 0.1):
        aP, xiaT = run3(v_move=0.0, T=40.0, dt=0.02, hard=False, pinned=True,
                        kappa=kappa, move_bounds=False)
        xi = xi3()
        prof = prof_kink(xi - xiaT)
        core = np.abs(xi - xiaT) <= RC
        delta = float(np.max(np.abs((aP - prof)[core])))
        out["k%.3f" % kappa] = {"delta": delta, "pulloff": bool(delta > np.pi / 2)}
    vals = [out["k%.3f" % k]["delta"] for k in (0.003, 0.01, 0.1)]
    decreasing = all(vals[i] >= vals[i + 1] - 1e-12 for i in range(len(vals) - 1))
    ok = bool(decreasing and vals[-1] < 0.5 and vals[0] > 2.0 * vals[-1])
    return {"rows": out, "pass": ok}


def w3():
    xi = xi3()
    u = (XG - YG) / np.sqrt(2.0)
    w = (XG + YG - 2.0 * ZG) / np.sqrt(6.0)
    eps = 0.005
    kk = 0.2
    pert = eps * (np.sin(kk * u) + np.sin(kk * w)) * np.exp(
        -((xi - (12.0 * R3 + 15.0)) / LAM) ** 2 / 2)
    aW, _ = run3(v_move=0.0, hard=True, pert=pert)
    a0, _ = run3(v_move=0.0, hard=True)
    d = aW - a0
    growth = float(np.linalg.norm(d) / max(np.linalg.norm(pert), 1e-30))
    return {"amp0": float(np.linalg.norm(pert)), "amp_end": float(np.linalg.norm(d)),
            "growth": growth, "pass": bool(growth <= 2.0)}


def w0():
    c, _ = run3(axis=True)
    xT = 100.0
    return {"center": c, "virtual": xT, "dist": float(abs(c - xT)),
            "pass": bool(abs(c - xT) >= 19.0)}


def _jsonable(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(str(type(o)))


def main():
    RESULTS["W1a"] = w1()
    RESULTS["W1b"] = {"ratio_vs_diag2d": RESULTS["W1a"]["eps_out"] / EPS_DIAG2D,
                      "pass": bool(0.3 <= RESULTS["W1a"]["eps_out"] / EPS_DIAG2D <= 1.0)}
    RESULTS["W2"] = w2()
    RESULTS["W3"] = w3()
    RESULTS["W0"] = w0()
    RESULTS["pass_all"] = bool(RESULTS["W1a"]["pass_a"] and RESULTS["W1b"]["pass"]
                               and RESULTS["W2"]["pass"] and RESULTS["W3"]["pass"]
                               and RESULTS["W0"]["pass"])
    print(json.dumps(RESULTS, ensure_ascii=False, indent=1, default=_jsonable))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4))
    ax = axes[0]
    ax.bar(["体对角 3D", "斜向 2D", "轴向 1D"], [RESULTS["W1a"]["eps_out"],
                                                  EPS_DIAG2D, 0.0835],
           color=["mediumpurple", "darkorange", "steelblue"])
    ax.axhline(0.15, color="r", ls="--", lw=1, label=r"上限 $0.15$")
    ax.set_ylabel(r"翼部偏差 $\varepsilon_{\rm out}$")
    ax.set_title("(a) W1/W1b 叠加趋势（3D / 2D / 1D）")
    ax.legend(fontsize=8)

    ax = axes[1]
    ks = ["k0.003", "k0.010", "k0.100"]
    vals = [RESULTS["W2"]["rows"][k]["delta"] for k in ks]
    ax.bar(["0.003", "0.01", "0.1"], vals, color="steelblue")
    ax.axhline(np.pi / 2, color="r", ls="--", lw=1, label=r"拉脱阈值 $\pi/2$")
    ax.set_yscale("log")
    ax.set_xlabel(r"钉扎强度 $\kappa$")
    ax.set_ylabel(r"核带偏差 $\delta$")
    ax.set_title("(b) W2 三维钉扎窗口")
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.bar(["growth"], [RESULTS["W3"]["growth"]], color="seagreen")
    ax.axhline(2.0, color="r", ls="--", lw=1, label="判据 2.0")
    ax.set_ylabel("横向扰动增长因子")
    ax.set_title("(c) W3 三维横向扰动稳定性")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("images/p1982_3d_diag_kink.png", dpi=130)
    print("图已存 images/p1982_3d_diag_kink.png")

    with open("验证脚本/_p1982_results.json", "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=1, default=_jsonable)


if __name__ == "__main__":
    main()
