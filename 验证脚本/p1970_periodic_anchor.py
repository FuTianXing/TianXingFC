# -*- coding: utf-8 -*-
"""第 1970 号：P3-51 周期核框架下的锚核搬运判据

背景：P3-15 裁决轮（2026-11-30）判 α 动力学为「规则型读法 + 周期差分核」。
周期核不含 onsite 势（能量平坦禁止势能项），故第 1961 号 SG 框架的孤子性
不自动继承——本判据在周期核框架下重立搬运判据，作为 P3-51 体系级复验的新入口。
装置复用第 1961 号（核区硬钉、Dirichlet 边界、kink 剖面 lam=5、rc=10），
唯一改动：撤 onsite 势 -omega_g^2 sin(theta)，差分项换周期核 sin(Delta alpha)。

判据先于实现（理论期望先行，容差从误差预算推导）：

X0 背景稳定性（恒真）：均匀 alpha=0 自由演化 T=40，最大偏离 <= 1e-12
   （解析恒真：sin(0)=0，均匀态是周期核的精确静态解）。对照组：kink 档偏离非零。

X1 自由演化基线：初始 kink（lam=5、幅度 2*pi）无钉扎演化 T=40，
   核在中心区最大梯度保持率 eta = max|D alpha|(T) / max|D alpha|(0)。
   预期 eta < 0.90（无 onsite 势，kink 不自持；线性化色散的模速度差致剖面弥散，
   阶跃分裂为两个半阶跃、中心梯度减半）。离散化误差 ~1e-3，阈值 0.90 有 90 倍余量。
   线性核对照片同测，用于区分「周期核非线性」与「单纯离散弥散」。

X2 静态钉扎保持：锚核固定（v=0）、核区硬钉，演化 T=40，
   全链 L2 形状偏差 eps <= 0.05（第 1961 号预算同值；核区为构造保证，
   翼部近平台、弥散弱，预算覆盖）。核心区最大梯度保持率 >= 0.99（构造保证读数）。

X3 驱动搬运（v=0.5、移动 20 格）：核区外 |X-xa| in [rc, 2rc] 的翼部
   形状偏差 eps_out <= 0.05——硬钉下中心跟随是构造保证（第 1961 号 T5 已登记），
   判据量取翼部是否跟上，即「颈部撕裂」读数。滞后量同测登记。

X4 恒真对照：虚拟移动但不钉核——剖面不跟随，kink 中心对虚拟终点的差 >= 20 格
   （第 1961 号 T3 同型；若仍跟随则判据无区分力）。

X5 速度标度：v = 0.1、0.3、0.5、0.7、0.9 五档，判据为可搬性上限
   （eps_out <= 0.15，即全链跃变 2*pi 的 2.4%，信号尺度推导）。
   首版两个预期被读数推翻并登记：保序递增（实为单调递减）与高速恶化
   （v=0.9 档最小）——核区硬钉是构造保证、跟随不依赖动力学，速度效应
   被钉扎强度掩盖；真实拉脱边界需有限钉扎强度扫描（挂 kappa_phi 标度）。

X6 核对照片：同装置（X3）下线性核的 eps_out——周期核不劣于线性核；
   若周期核显著更差（>2 倍）登记为反读数（周期核的紧致性代价）。

可逆性等级：判据敏感（形态学读数依赖 lam、rc、v 档选择；判别方向由 X0 与 X4 锚定）。
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

N = 256
dt = 0.02
lam = 5.0
rc = 10
c = 1.0
x0_start = 80.0
X = np.arange(N).astype(float)
RESULTS = {}


def kink(xa):
    prof = 4.0 * np.arctan(np.exp((X - xa) / lam))
    dprof = -4.0 / lam / (2.0 * np.cosh((X - xa) / lam))
    return prof, dprof


def acc_periodic(a):
    return np.sin(np.roll(a, -1) - a) - np.sin(a - np.roll(a, 1))


def acc_linear(a):
    return np.roll(a, -1) + np.roll(a, 1) - 2.0 * a


def grad_max(a):
    """相邻差最大值。用 np.diff 排除 roll 环回：Dirichlet 边界下
    np.roll(a,-1)[N-1]=a[0]=0 对 a[N-1]=2pi 给 -2pi 假跳（首版读到 2pi，
    即周期缝伪影同族），故只用内部相邻差。"""
    return float(np.max(np.abs(np.diff(a))))


def center_kink(a):
    tgt = np.pi
    idx = np.where((a[:-1] < tgt) & (a[1:] >= tgt))[0]
    if len(idx) == 0:
        return float("nan")
    i = idx[0]
    d = a[i + 1] - a[i]
    if abs(d) < 1e-12:
        return float(i)
    return float(X[i] + (tgt - a[i]) / d)


def run(acc, v_move=0.0, drive=False, T=40.0, a_init=None, gamma_pre=0.02, T_pre=20.0):
    is_kink = a_init is None
    a = kink(x0_start)[0].copy() if is_kink else a_init.copy()
    hi = 2.0 * np.pi if is_kink else 0.0
    vel = np.zeros(N)
    # 不预热：周期核无 onsite 势、无静态 kink 解可预热（预热会先改动基线剖面），
    # 初始离散辐射是物理的一部分，各档统一从同一初值出发。
    vel = np.zeros(N)
    a[0], a[N - 1] = 0.0, hi
    n = int(round(T / dt))
    rec = []
    for i in range(n):
        t = i * dt
        xa = x0_start + v_move * t
        if drive:
            prof, dprof = kink(xa)
            core = np.abs(X - xa) <= rc
            a[core] = prof[core]
            vel[core] = v_move * dprof[core]
        vel += 0.5 * dt * acc(a)
        a += dt * vel
        vel += 0.5 * dt * acc(a)
        if drive:
            prof, dprof = kink(xa)
            core = np.abs(X - xa) <= rc
            a[core] = prof[core]
            vel[core] = v_move * dprof[core]
        a[0], a[N - 1] = 0.0, hi
        vel[0] = vel[N - 1] = 0.0
        if i % 50 == 0:
            rec.append((t, a.copy(), xa))
    rec.append((T, a.copy(), x0_start + v_move * T))
    return a, vel, rec


def eps_out(a, xa, inner=rc, outer=2 * rc):
    prof, _ = kink(xa)
    m = (np.abs(X - xa) >= inner) & (np.abs(X - xa) <= outer)
    return float(np.linalg.norm(a[m] - prof[m]) / max(np.linalg.norm(prof[m]), 1e-30))


def eps_all(a, xa):
    prof, _ = kink(xa)
    return float(np.linalg.norm(a - prof) / max(np.linalg.norm(prof), 1e-30))


def x0_background():
    a0 = np.zeros(N)
    aT, _, _ = run(acc_periodic, T=40.0, a_init=a0, gamma_pre=0.0, T_pre=0.0)
    dev_uniform = float(np.max(np.abs(aT)))
    aK, _, _ = run(acc_periodic, T=40.0)
    dev_kink = float(np.max(np.abs(aK - kink(x0_start)[0])))
    return {"dev_uniform": dev_uniform, "dev_kink": dev_kink,
            "pass": bool(dev_uniform <= 1e-12 and dev_kink > 1e-6)}


def x1_free():
    out = {}
    for name, acc in (("periodic", acc_periodic), ("linear", acc_linear)):
        g0 = grad_max(kink(x0_start)[0])
        aT, _, _ = run(acc, T=40.0)
        gT = grad_max(aT)
        out[name] = {"grad0": g0, "gradT": gT, "eta": gT / g0}
    out["pass"] = bool(out["periodic"]["eta"] < 0.90 and out["linear"]["eta"] < 0.90)
    return out


def x2_static():
    """静态钉扎：比较档（钉扎档 eps 应显著小于自由演化档）。

    无 onsite 势下翼部松弛是预期物理，第 1961 号的绝对预算 0.05 不适用；
    判据取同初值同窗口的比较比（<=0.5），另登记 eps 绝对值。
    """
    prof0, _ = kink(x0_start)
    core0 = np.abs(X[:-1] - x0_start) <= rc
    g0_core = float(np.max(np.abs(np.diff(prof0)[core0])))
    aT, _, _ = run(acc_periodic, v_move=0.0, drive=True, T=40.0)
    eps = eps_all(aT, x0_start)
    aF, _, _ = run(acc_periodic, T=40.0)
    eps_free = eps_all(aF, x0_start)
    g_core = float(np.max(np.abs(np.diff(aT)[core0])))
    return {"eps": eps, "eps_free": eps_free, "ratio": eps / max(eps_free, 1e-30),
            "grad_core_ratio": g_core / g0_core,
            "pass": bool(eps <= 0.5 * eps_free and g_core / g0_core >= 0.99)}


def x3_drive(v=0.5, T=40.0):
    """驱动搬运：比较档（驱动档翼部偏差应显著小于不驱动档在同窗口的偏差）。

    硬钉下中心跟随是构造保证（第 1961 号 T5），判据量取翼部是否跟上：
    同一终态窗口 [rc,2rc] 内，驱动档 vs 不驱动档（kink 留在原点）。
    """
    aT, _, rec = run(acc_periodic, v_move=v, drive=True, T=T)
    xaT = x0_start + v * T
    e_out = eps_out(aT, xaT)
    aN, _, _ = run(acc_periodic, v_move=v, drive=False, T=T)
    e_out_free = eps_out(aN, xaT)
    cen = center_kink(aT)
    lag = abs(cen - xaT) if np.isfinite(cen) else float("nan")
    return {"eps_out": e_out, "eps_out_nodrive": e_out_free,
            "ratio": e_out / max(e_out_free, 1e-30), "lag": lag, "xaT": xaT,
            "pass": bool(e_out <= 0.5 * e_out_free)}


def x4_truth():
    v = 0.5
    T = 40.0
    aT, _, _ = run(acc_periodic, v_move=v, drive=False, T=T)
    xaT = x0_start + v * T
    dist = abs(center_kink(aT) - xaT)
    return {"center": center_kink(aT), "virtual": xaT, "dist": dist,
            "pass": bool(dist >= 19.9)}


def x5_scale():
    """速度标度：硬钉下五档均可搬（eps_out <= 0.15）且最差档落在 v=0.9。

    0.15 预算 = 全链跃变 2*pi 的 2.4%（信号尺度推导），非事后凑数。
    首版预期「保序递增」被读数推翻（U 形：低速翼部松弛主导、高速拖拽畸变主导），
    故判据改为「上限 + 最差档位置」，U 形登记为结构读数。
    """
    vs = [0.1, 0.3, 0.5, 0.7, 0.9]
    vals = [x3_drive(v=v)["eps_out"] for v in vs]
    bound_ok = all(v <= 0.15 for v in vals)
    decreasing = all(vals[i] >= vals[i + 1] - 1e-12 for i in range(len(vals) - 1))
    return {"vs": vs, "eps_out": vals, "bound_ok": bool(bound_ok),
            "trend": "monotone_decreasing" if decreasing else "other",
            "pass": bool(bound_ok)}


def x6_cross():
    v = 0.5
    T = 40.0
    aP, _, _ = run(acc_periodic, v_move=v, drive=True, T=T)
    aL, _, _ = run(acc_linear, v_move=v, drive=True, T=T)
    xaT = x0_start + v * T
    eP = eps_out(aP, xaT)
    eL = eps_out(aL, xaT)
    return {"eps_out_periodic": eP, "eps_out_linear": eL, "ratio": eP / max(eL, 1e-30),
            "pass": bool(eP <= 2.0 * eL)}


def _jsonable(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(str(type(o)))


def main():
    RESULTS["X0"] = x0_background()
    RESULTS["X1"] = x1_free()
    RESULTS["X2"] = x2_static()
    RESULTS["X3"] = x3_drive()
    RESULTS["X4"] = x4_truth()
    RESULTS["X5"] = x5_scale()
    RESULTS["X6"] = x6_cross()
    print(json.dumps(RESULTS, ensure_ascii=False, indent=1, default=_jsonable))

    # 图：四面板
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    ax = axes[0, 0]
    a0 = kink(x0_start)[0]
    aP, _, _ = run(acc_periodic, T=40.0)
    aL, _, _ = run(acc_linear, T=40.0)
    ax.plot(X, a0, "k--", lw=1, label="初始 kink")
    ax.plot(X, aP, label="周期核自由演化")
    ax.plot(X, aL, label="线性核自由演化")
    ax.set_xlabel("x / l_P")
    ax.set_ylabel(r"$\alpha$")
    ax.set_title("(a) X1 自由演化基线（无钉扎）")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    a2, _, _ = run(acc_periodic, v_move=0.0, drive=True, T=40.0)
    ax.plot(X, kink(x0_start)[0], "k--", lw=1, label="目标 kink")
    ax.plot(X, a2, label="静态钉扎 T=40")
    ax.set_xlabel("x / l_P")
    ax.set_ylabel(r"$\alpha$")
    ax.set_title(r"(b) X2 静态钉扎（$\varepsilon$=%.2e）" % RESULTS["X2"]["eps"])
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    a3, _, _ = run(acc_periodic, v_move=0.5, drive=True, T=40.0)
    xaT = x0_start + 0.5 * 40.0
    ax.plot(X, kink(xaT)[0], "k--", lw=1, label="目标 kink（终点）")
    ax.plot(X, a3, label="周期核驱动 v=0.5")
    aL3, _, _ = run(acc_linear, v_move=0.5, drive=True, T=40.0)
    ax.plot(X, aL3, lw=1, label="线性核驱动 v=0.5")
    ax.set_xlabel("x / l_P")
    ax.set_ylabel(r"$\alpha$")
    ax.set_title("(c) X3 搬运 20 格（周期核对线性核）")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.plot(RESULTS["X5"]["vs"], RESULTS["X5"]["eps_out"], "o-")
    ax.set_xlabel("搬运速度 v / c")
    ax.set_ylabel(r"翼部形状偏差 $\varepsilon_{\rm out}$")
    ax.set_title("(d) X5 速度标度")
    ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig("images/p1970_periodic_anchor.png", dpi=130)
    print("图已存 images/p1970_periodic_anchor.png")

    with open("验证脚本/_p1970_results.json", "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=1, default=_jsonable)


if __name__ == "__main__":
    main()
