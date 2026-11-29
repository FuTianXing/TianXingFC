# -*- coding: utf-8 -*-
"""第 1981 号：斜向 kink 的搬运与横向稳定性——二维搬运判据的方向推广

背景：第 1970 号在 1D 用硬钉闭合搬运可行性（v=0.5 翼部偏差 eps_out=0.0835，
上限 0.15），第 1973 号给有限钉扎窗口（拉脱边界在 kappa=0.01 与 0.03 之间）。
第 1980 号把「斜向 kink」登记为射程外，理由是周期边界与 kink 跃变冲突。本轮
先把这条理由的拓扑强度写清：环面上绕数为 (1,0) 的场，跃变必须沿 x 铺满一整周；
斜向单 kink 的跃变跨两条边（绕数 (1,1) 要求每轴各 2*pi、总跃变 4*pi），与单
kink 的 2*pi 矛盾——故斜向单 kink 在环面上不存在，只能放在开放区域（四边
Dirichlet）。本轮在开放区域判三件事：斜向搬运可行性与方向依赖、斜向有限钉扎
窗口是否与 1D 同档、横向扰动是否出现增长型不稳定性。

判据先于实现（理论期望先行，容差从误差预算推导）：

W1a 斜向 kink 驱动搬运：N=128 开放区域（四边 Dirichlet 随剖面移动），
   kink 沿 (1,1)/sqrt(2)，lam=5、rc=10、v=0.5、T=40、dt=0.02，硬钉 core 条带
   |xi-xia|<=rc 每步重设为剖面。判据：翼部窗口 rc<=|xi-xia|<=2rc 的
   eps_out <= 0.15（第 1970 号 X5 上限，全链跃变 2*pi 的 2.4%），
   且 eps_out 对不驱动档（同装置、剖面不动）的比 <= 0.5（X3 同型对照）。
W1b 方向依赖有界：|eps_diag - eps_ax2d|/eps_ax2d <= 1.0（2 倍内）。
   预算：斜向 kink 的有效差分核是两轴叠加（与第 1980 号 W3b 的 sqrt(2) 结构
   同源），有效 lam 变窄到 1/sqrt(2) 档；若 eps 按 1/lam 标度则约 1.4 倍，
   取 2 倍上界。
W2 轴向 2D 对照：kink 沿 x（x 向 Dirichlet、y 向周期），同参数搬 20 格，
   eps_ax2d 对第 1970 号 1D 登记值 0.0835 相对差 <= 30%（格点 N=128 对 256
   的边界距离差异预算）。
W3 斜向有限钉扎窗口：软钉扎 acc = 周期核 - kappa*sin(a-prof)（条带内），
   kappa 三档 0.01、0.1、1.0，v=0.5、T=100、dt=0.01（第 1973 号同装置），
   读核区最大偏差 delta。判据：kappa=0.01 拉脱（delta > pi/2）、
   kappa=0.1 与 1.0 跟随（delta < pi/2）——窗口与 1D 同档（1D 边界在
   0.01 与 0.03 之间）。若斜向边界移到 0.1 以上，登记为方向依赖。
W4 横向扰动稳定性：静止钉扎 kink（v=0，core 硬钉），翼部初值叠加
   delta = eps*sin(2*pi*2*y/N)*exp(-((x-52)/lam)^2/2)，eps=0.01，同一装置跑
   with/without 差分场，按 y 投影到 sin 模式测幅度。判据：
   growth = amp(T)/amp(0) <= 2.0（无增长型不稳定性；横向模式色散
   omega^2=4sin^2(k_y/2)>=0，背景梯度只给有界耦合）。
W0 恒真：轴向装置 N=256（x 向饱和 Dirichlet、y 向周期）不钉档自由演化，
   kink 中心距虚拟终点 >= 19 格（第 1970 号 X4 同型；若仍跟随则判据无区分力）。
   斜向开放区域不用于此判——四边固定值携带沿边梯度，自由场漂移是装置效应；
   首版用 N=128 轴向装置判否（自由 kink 塌陷使中心漂 8 格），按探针订正到
   N=256 并登记。

可逆性等级：判据敏感（形态学读数依赖 lam、rc、v 档与开放边界装置；判别方向
由 W0 与 1D 登记读数锚定）；W1b/W2 的比较档比值稳健。
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

N = 128
LAM = 5.0
RC = 10
V = 0.5
T = 40.0
DT = 0.02
XG, YG = np.meshgrid(np.arange(N, dtype=float), np.arange(N, dtype=float), indexing="ij")
R2 = np.sqrt(2.0)
RESULTS = {}


# ---------------------------------------------------------------- 剖面
def prof_kink(u):
    return 4.0 * np.arctan(np.exp(u / LAM))


def dprof_kink(u):
    """d(prof)/du = (2/lam) sech(u/lam)，正值。"""
    return (2.0 / LAM) / np.cosh(u / LAM)


def xi_of(kind):
    return (XG + YG) / R2 if kind == "diag" else XG


# ---------------------------------------------------------------- 算子
def acc_fixed(a):
    """双 Dirichlet：两轴切片差分。"""
    ax = np.zeros_like(a)
    ay = np.zeros_like(a)
    ax[1:-1, :] = np.sin(a[2:, :] - a[1:-1, :]) - np.sin(a[1:-1, :] - a[:-2, :])
    ay[:, 1:-1] = np.sin(a[:, 2:] - a[:, 1:-1]) - np.sin(a[:, 1:-1] - a[:, :-2])
    return ax + ay


def acc_mixed(a):
    """x 向 Dirichlet（切片），y 向周期（roll）。"""
    ay = np.sin(np.roll(a, -1, axis=1) - a) - np.sin(a - np.roll(a, 1, axis=1))
    ax = np.zeros_like(a)
    ax[1:-1, :] = np.sin(a[2:, :] - a[1:-1, :]) - np.sin(a[1:-1, :] - a[:-2, :])
    return ax + ay


def set_bounds(a, kind, prof):
    if kind == "diag":
        a[0, :] = prof[0, :]
        a[-1, :] = prof[-1, :]
        a[:, 0] = prof[:, 0]
        a[:, -1] = prof[:, -1]
    else:
        a[0, :] = prof[0, :]
        a[-1, :] = prof[-1, :]


# ---------------------------------------------------------------- 装置
def run(kind, v_move=V, T=T, dt=DT, hard=True, pinned=False, kappa=0.0,
        pert=None, move_bounds=True):
    xi = xi_of(kind)
    xia0 = 32.0 * (R2 if kind == "diag" else 1.0)
    prof0 = prof_kink(xi - xia0)
    a = prof0.copy()
    if pert is not None:
        a = a + pert
    vel = np.zeros_like(a)
    if hard or pinned:
        vel = -v_move * dprof_kink(xi - xia0)
    accf = acc_fixed if kind == "diag" else acc_mixed
    steps = int(T / dt)
    for i in range(steps):
        xa = xia0 + (v_move * i * dt if (hard or pinned) else 0.0)
        prof_t = prof_kink(xi - xa)
        if hard:
            core = np.abs(xi - xa) <= RC
            a[core] = prof_t[core]
            vel[core] = -v_move * dprof_kink(xi[core] - xa)
        set_bounds(a, kind, prof_t if (move_bounds and (hard or pinned)) else prof0)
        acc = accf(a)
        if pinned:
            acc = acc - kappa * np.sin(a - prof_t) * (np.abs(xi - xa) <= RC)
        vel = vel + 0.5 * dt * acc
        a = a + dt * vel
        acc = accf(a)
        if pinned:
            acc = acc - kappa * np.sin(a - prof_t) * (np.abs(xi - xa) <= RC)
        vel = vel + 0.5 * dt * acc
        xa_end = xia0 + (v_move * (i + 1) * dt if (hard or pinned) else 0.0)
        prof_t = prof_kink(xi - xa_end)
        if hard:
            core = np.abs(xi - xa_end) <= RC
            a[core] = prof_t[core]
            vel[core] = -v_move * dprof_kink(xi[core] - xa_end)
        set_bounds(a, kind, prof_t if (move_bounds and (hard or pinned)) else prof0)
    xiaT = xia0 + (v_move * T if (hard or pinned) else 0.0)
    return a, xiaT


def eps_out(a, kind, xia):
    xi = xi_of(kind)
    prof = prof_kink(xi - xia)
    d = np.abs(xi - xia)
    m = (d >= RC) & (d <= 2 * RC)
    if kind == "diag":
        m &= (XG >= 2 * RC) & (XG <= N - 1 - 2 * RC)
        m &= (YG >= 2 * RC) & (YG <= N - 1 - 2 * RC)
    else:
        m &= (XG >= 2 * RC) & (XG <= N - 1 - 2 * RC)
    return float(np.linalg.norm((a - prof)[m]) / max(np.linalg.norm(prof[m]), 1e-30))


def center_diag(a):
    """沿 x=y 对角线找 a=pi 的位置，返回 (c, c)。"""
    line = np.array([a[i, i] for i in range(N)])
    idx = int(np.argmin(np.abs(line - np.pi)))
    if idx == 0 or idx == N - 1:
        return float(idx)
    lo, hi = idx - 1, idx + 1
    # 三点线性插值（按 a 值）
    y0, y1, y2 = line[lo], line[idx], line[hi]
    if (y2 - y0) == 0:
        return float(idx)
    return float(lo + 2.0 * (np.pi - y0) / (y2 - y0))


# ---------------------------------------------------------------- 判据
def w1():
    aD, xiaT = run("diag", hard=True)
    eD = eps_out(aD, "diag", xiaT)
    aF, _ = run("diag", hard=False, v_move=V, move_bounds=False)
    eF = eps_out(aF, "diag", xiaT)
    return {"eps_out": eD, "eps_free": eF, "ratio": eD / max(eF, 1e-30),
            "pass_a": bool(eD <= 0.15 and eD / max(eF, 1e-30) <= 0.5)}


def w2():
    aA, xiaT = run("ax", hard=True)
    eA = eps_out(aA, "ax", xiaT)
    rel = abs(eA - 0.0835) / 0.0835
    return {"eps_ax2d": eA, "rel_vs_1d": float(rel), "pass": bool(rel <= 0.30)}


def w3():
    out = {}
    for kappa in (0.01, 0.1, 1.0):
        aP, xiaT = run("diag", v_move=V, T=100.0, dt=0.01, hard=False,
                       pinned=True, kappa=kappa)
        xi = xi_of("diag")
        prof = prof_kink(xi - xiaT)
        core = np.abs(xi - xiaT) <= RC
        delta = float(np.max(np.abs((aP - prof)[core])))
        out["k%.2f" % kappa] = {"delta": delta,
                                "pulloff": bool(delta > np.pi / 2)}
    ok = bool(out["k0.01"]["pulloff"]
              and not out["k0.10"]["pulloff"]
              and not out["k1.00"]["pulloff"])
    return {"rows": out, "pass": ok}


def w4():
    N2 = N
    eps = 0.01
    pert = eps * np.sin(2 * np.pi * 2 * YG / N2) * np.exp(-((XG - 52.0) / LAM) ** 2 / 2)
    aW, _ = run("ax", v_move=0.0, hard=True, pert=pert)
    a0, _ = run("ax", v_move=0.0, hard=True)
    d = aW - a0
    spec = np.abs(np.fft.rfft(d, axis=1))
    m = 2
    lo, hi = max(2 * m - 2, 1), min(2 * m + 3, spec.shape[1])
    amp_end = float(np.max(spec[:, lo:hi]))
    spec0 = np.abs(np.fft.rfft(pert, axis=1))
    amp0 = float(np.max(spec0[:, lo:hi]))
    growth = amp_end / max(amp0, 1e-30)
    return {"amp0": amp0, "amp_end": amp_end, "growth": growth,
            "pass": bool(growth <= 2.0)}


def center_ax(a):
    """沿 x 取一列找 a=pi 的位置（轴向 kink，y 均匀）。"""
    line = a[:, 0]
    idx = int(np.argmin(np.abs(line - np.pi)))
    lo, hi = max(idx - 1, 0), min(idx + 1, N - 1)
    y0, y1, y2 = line[lo], line[idx], line[hi]
    if (y2 - y0) == 0:
        return float(idx)
    return float(lo + 2.0 * (np.pi - y0) / (y2 - y0))


def w0():
    """恒真用 N=256 的轴向装置（第 1970 号 X4 同型）。

    过程记录：首版用 N=128 轴向装置，自由 kink 塌陷已使中心漂 8 格（探针
    _probe_1981_center：N=128 终态中心 39.7，N=256 同初速不动），距虚拟终点
    只剩 15.1 格，判据误判否；第 1970 号 X4 的 N=256 装置下塌陷时标远大于
    T=40，中心不动。
    """
    NX, NY = 256, 4
    x = np.arange(NX, dtype=float)
    xx, yy = np.meshgrid(x, np.arange(NY, dtype=float), indexing="ij")
    a = prof_kink(xx - 80.0)
    vel = np.zeros_like(a)

    def acc(a):
        ay = np.sin(np.roll(a, -1, 1) - a) - np.sin(a - np.roll(a, 1, 1))
        ax = np.zeros_like(a)
        ax[1:-1, :] = np.sin(a[2:, :] - a[1:-1, :]) - np.sin(a[1:-1, :] - a[:-2, :])
        return ax + ay

    dt = 0.02
    for i in range(int(40.0 / dt)):
        a[0, :] = 0.0
        a[-1, :] = 2.0 * np.pi
        ac = acc(a)
        vel = vel + 0.5 * dt * ac
        a = a + dt * vel
        ac = acc(a)
        vel = vel + 0.5 * dt * ac
        a[0, :] = 0.0
        a[-1, :] = 2.0 * np.pi
    line = a[:, 0]
    idx = int(np.argmin(np.abs(line - np.pi)))
    lo, hi = max(idx - 1, 0), min(idx + 1, NX - 1)
    y0, y1, y2 = line[lo], line[idx], line[hi]
    c = float(idx) if (y2 - y0) == 0 else float(lo + 2.0 * (np.pi - y0) / (y2 - y0))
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
    RESULTS["W2"] = w2()
    RESULTS["W1b"] = {"rel": abs(RESULTS["W1a"]["eps_out"] - RESULTS["W2"]["eps_ax2d"])
                      / RESULTS["W2"]["eps_ax2d"],
                      "pass": bool(abs(RESULTS["W1a"]["eps_out"] - RESULTS["W2"]["eps_ax2d"])
                                   / RESULTS["W2"]["eps_ax2d"] <= 1.0)}
    RESULTS["W3"] = w3()
    RESULTS["W4"] = w4()
    RESULTS["W0"] = w0()
    RESULTS["pass_all"] = bool(RESULTS["W1a"]["pass_a"] and RESULTS["W1b"]["pass"]
                               and RESULTS["W2"]["pass"] and RESULTS["W3"]["pass"]
                               and RESULTS["W4"]["pass"] and RESULTS["W0"]["pass"])
    print(json.dumps(RESULTS, ensure_ascii=False, indent=1, default=_jsonable))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4))
    ax = axes[0]
    ax.bar(["斜向", "轴向 2D", "1D 登记"], [RESULTS["W1a"]["eps_out"],
                                            RESULTS["W2"]["eps_ax2d"], 0.0835],
           color=["darkorange", "steelblue", "gray"])
    ax.axhline(0.15, color="r", ls="--", lw=1, label=r"上限 $0.15$")
    ax.set_ylabel(r"翼部偏差 $\varepsilon_{\rm out}$")
    ax.set_title("(a) W1/W2 搬运翼部偏差")
    ax.legend(fontsize=8)

    ax = axes[1]
    ks = ["k0.01", "k0.10", "k1.00"]
    vals = [RESULTS["W3"]["rows"][k]["delta"] for k in ks]
    ax.bar(["0.01", "0.1", "1.0"], vals, color="steelblue")
    ax.axhline(np.pi / 2, color="r", ls="--", lw=1, label=r"拉脱阈值 $\pi/2$")
    ax.set_yscale("log")
    ax.set_xlabel(r"钉扎强度 $\kappa$")
    ax.set_ylabel(r"核区偏差 $\delta$")
    ax.set_title("(b) W3 斜向有限钉扎窗口")
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.bar(["growth"], [RESULTS["W4"]["growth"]], color="seagreen")
    ax.axhline(2.0, color="r", ls="--", lw=1, label="判据 2.0")
    ax.set_ylabel("横向扰动增长因子")
    ax.set_title("(c) W4 横向扰动稳定性")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("images/p1981_diag_kink.png", dpi=130)
    print("图已存 images/p1981_diag_kink.png")

    with open("验证脚本/_p1981_results.json", "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=1, default=_jsonable)


if __name__ == "__main__":
    main()
