"""第1197号：密度模能隙与顶点强度的同源定标。

判据 Q1 至 Q5：
  Q1 能隙比 x = omega0^2/K 的 kappa_phi 无关性与 omega_P^2 归一依赖
  Q2 时间口径筛选（弧度族与周期族各自的可行归一窗口）
  Q3 端点分解表 (x, n) -> kappa/K（带宽 [2,3]）
  Q4 斜率不可分性（(0,2) 与 (1,1) 同为 2）
  Q5 比例因子 c 的区间

两个带不可混：x 的自由域是 [1,2]（第 1195 号四格表），kappa/K 的可行域是 [2,3]（第 1195 号双边界）。
"""

import json
import os
import numpy as np

X_LOW, X_HIGH = 1.0, 2.0        # x = omega0^2/K 的可行域
K_LOW, K_HIGH = 2.0, 3.0        # kappa_phi/K 的可行域
TOL_ALG = 1e-12


def t_bar(wp=1.0):
    """弧度族时间，等于 1/omega_P。"""
    return 1.0 / wp


def t_per(wp=1.0):
    """周期 t_P = 2*pi/omega_P。"""
    return 2.0 * np.pi / wp


def omega0_sq(kp, wp=1.0):
    return 3.0 * wp * kp


def K_vx(kp, t):
    return 3.0 * kp * t


def x_of(kp, wp=1.0, use="bar"):
    t = t_bar(wp) if use == "bar" else t_per(wp) if use == "period" else 1.0
    return omega0_sq(kp, wp) / K_vx(kp, t)


def x_in(v):
    return X_LOW - 1e-12 <= v <= X_HIGH + 1e-12


def kap_in(v):
    return K_LOW - 1e-12 <= v <= K_HIGH + 1e-12


def smoke():
    out = {}
    wp = 1.0
    out["S1 t_P=2pi, tbar=1"] = ((t_per(wp), t_bar(wp)),
                                 abs(t_per(wp) - 2 * np.pi) < TOL_ALG and abs(t_bar(wp) - 1.0) < TOL_ALG)
    out["S2 omega0^2(kp=1)=3"] = (omega0_sq(1.0), abs(omega0_sq(1.0) - 3.0) < TOL_ALG)
    out["S3 K(kp=1,wp=1)=3"] = (K_vx(1.0, t_bar(wp)), abs(K_vx(1.0, t_bar(wp)) - 3.0) < TOL_ALG)
    r1, r2 = t_per(1.0) / t_bar(1.0), t_per(2.0) / t_bar(2.0)
    out["S4 t_P/tbar=2pi 两档"] = ((r1, r2), abs(r1 - 2 * np.pi) < TOL_ALG and abs(r2 - 2 * np.pi) < TOL_ALG)
    return out


# ---------- Q1 ----------

def q1():
    # 与 kappa_phi 无关：同一 wP 下三档 kp 给同一 x
    vals = [x_of(kp) for kp in (0.5, 1.0, 2.0)]
    spread = max(vals) - min(vals)
    # 归一依赖：x = omega_P^2（弧度族），三档 wp 全对
    wp_tab = [(wp, x_of(1.0, wp, "bar")) for wp in (1.0, 2.0, 3.0)]
    dev_wp = max(abs(x - wp ** 2) for wp, x in wp_tab)
    ctrl = x_of(1.0, 1.0, "bar", ) if False else None
    # 恒真对照：把 K 公式里的 3 换成 4，x 变 3/4
    ctrl = omega0_sq(1.0, 1.0) / (4.0 * 1.0 * t_bar(1.0))
    ok = spread < TOL_ALG and dev_wp < TOL_ALG and abs(ctrl - 0.75) < TOL_ALG
    return dict(vals=vals, spread=spread, wp_tab=wp_tab, dev_wp=dev_wp, ctrl=ctrl), ok


# ---------- Q2 ----------

def q2():
    table = []
    for wp in (1.0, 2.0, 3.0):
        for use in ("bar", "period", "none"):
            x = x_of(1.0, wp, use)
            table.append([wp, use, x, bool(x_in(x))])
    # 可行归一窗口：bar 要求 wp in [1, sqrt2]；period 要求 wp in [sqrt(2pi), 2 sqrt(pi)]
    bar_lo, bar_hi = 1.0, np.sqrt(X_HIGH)
    per_lo, per_hi = np.sqrt(2 * np.pi * X_LOW), np.sqrt(2 * np.pi * X_HIGH)
    ok = (table[0][3] and not table[1][3] and table[2][3]
          and not table[3][3] and not table[4][3] and table[5][3])
    return dict(table=table, bar_window=[bar_lo, bar_hi],
                per_window=[per_lo, per_hi]), ok


# ---------- Q3 ----------

def q3():
    combos = [(0, 2), (0, 3), (1, 1), (1, 2), (1, 3), (0, 1)]
    rows = []
    for x, n in combos:
        kap = x + n
        rows.append([x, n, kap, bool(kap_in(kap))])
    ok = ([r[3] for r in rows] == [True, True, True, True, False, False])
    return rows, ok


# ---------- Q4 ----------

def q4():
    ks = np.array([1.5, 3.0, 6.0])
    h = 1e-4

    def slope(xv, n):
        def kap(K):
            return xv * K + n * K
        return np.array([(kap(K + h) - kap(K - h)) / (2 * h) for K in ks])

    s02, s11, s03 = slope(0.0, 2), slope(1.0, 1), slope(0.0, 3)
    ok = (np.allclose(s02, 2.0, atol=1e-9) and np.allclose(s11, 2.0, atol=1e-9)
          and np.allclose(s03, 3.0, atol=1e-9) and np.allclose(s02, s11, atol=1e-9))
    return dict(s_02=s02.tolist(), s_11=s11.tolist(), s_03=s03.tolist(),
                same=bool(np.allclose(s02, s11, atol=1e-9))), ok


# ---------- Q5 ----------

def q5():
    cs = np.linspace(0.3, 1.8, 1501)
    yi = cs * 2.0    # x=1, n=1 -> kappa/K = 2c
    jia = cs * 4.0   # x=1, n=3 -> kappa/K = 4c
    sel_yi = (yi >= K_LOW - 1e-9) & (yi <= K_HIGH + 1e-9)
    sel_jia = (jia >= K_LOW - 1e-9) & (jia <= K_HIGH + 1e-9)
    ryi = (float(cs[sel_yi].min()), float(cs[sel_yi].max()))
    rjia = (float(cs[sel_jia].min()), float(cs[sel_jia].max()))
    ok = (abs(ryi[0] - 1.0) < 2e-3 and abs(ryi[1] - 1.5) < 2e-3
          and abs(rjia[0] - 0.5) < 2e-3 and abs(rjia[1] - 0.75) < 2e-3)
    ctrl = dict(yi_at_05=0.5 * 2.0, jia_at_05=0.5 * 4.0,
                yi_in=bool(kap_in(0.5 * 2.0)), jia_in=bool(kap_in(0.5 * 4.0)))
    ok = ok and (not ctrl["yi_in"]) and ctrl["jia_in"]
    return dict(yi=ryi, jia=rjia, ctrl=ctrl), ok


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    wps = np.linspace(0.5, 3.5, 400)
    axes[0].plot(wps, [x_of(1.0, wp, "bar") for wp in wps], color="#2b6cb0", lw=2.2,
                 label=r"弧度族 $\bar t_P$：$x=\omega_P^2$")
    axes[0].plot(wps, [x_of(1.0, wp, "period") for wp in wps], color="#c53030", lw=2.0,
                 label=r"周期族 $t_P$：$x=\omega_P^2/2\pi$")
    axes[0].axhspan(X_LOW, X_HIGH, color="#f6ad55", alpha=0.3, label="可行域 [1,2]")
    axes[0].axvline(1.0, color="#4a5568", ls=":", lw=1.2)
    axes[0].set_xlabel(r"$\omega_P$（归一档）")
    axes[0].set_ylabel(r"$x=\omega_0^2/K$")
    axes[0].set_title("两条口径的可行归一窗口不同")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.3)

    cs = np.linspace(0.0, 1.8, 400)
    axes[1].axhline(K_LOW, color="#4a5568", lw=1.0)
    axes[1].axhline(K_HIGH, color="#4a5568", lw=1.0)
    axes[1].plot(cs, 2 * cs, color="#2f855a", lw=2.0, label=r"乙型：$\kappa/K=2c$")
    axes[1].plot(cs, 4 * cs, color="#c53030", lw=2.0, label=r"甲型：$\kappa/K=4c$")
    axes[1].axvspan(1.0, 1.5, color="#2f855a", alpha=0.18)
    axes[1].axvspan(0.5, 0.75, color="#c53030", alpha=0.18)
    axes[1].axvline(1.0, color="#2b6cb0", lw=1.6, ls=":", label="$c=1$（曲率即能隙）")
    axes[1].set_xlabel(r"$c=\kappa_\varphi/\omega_0^2$")
    axes[1].set_ylabel(r"$\kappa_\varphi/K$")
    axes[1].set_title(r"比例因子区间：乙 $c\in[1,1.5]$、甲 $c\in[0.5,0.75]$")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "图-第1197号-同源定标.png")
    fig.savefig(p, dpi=160)
    print(f"\n图：{p}")


def main():
    rep = {}
    print("== 冒烟 ==")
    for k, (v, ok) in smoke().items():
        rep.setdefault("smoke", {})[k] = bool(ok)
        print(f"  {k}: {v} -> {'PASS' if ok else 'FAIL'}")

    q1r, ok1 = q1()
    rep["Q1"] = dict(data=q1r, ok=ok1)
    print(f"\n== Q1 ==\n  三档 kp 的 x={q1r['vals']} spread={q1r['spread']:.2e}")
    print(f"  归一表 {q1r['wp_tab']} 对 wp^2 偏差 {q1r['dev_wp']:.2e} 对照={q1r['ctrl']:.6f}")

    q2r, ok2 = q2()
    rep["Q2"] = dict(data=q2r, ok=ok2)
    print("\n== Q2 ==")
    for wp, use, x, ok in q2r["table"]:
        print(f"  wp={wp:.1f} {use:6s} x={x:.6f} in_band={ok}")
    print(f"  bar 窗口 {q2r['bar_window']}  period 窗口 {q2r['per_window']}")

    q3r, ok3 = q3()
    rep["Q3"] = dict(table=q3r, ok=ok3)
    print("\n== Q3 ==")
    for x, n, kap, ok in q3r:
        print(f"  (x={x}, n={n}) -> kappa/K={kap:.3f} in_band={ok}")

    q4r, ok4 = q4()
    rep["Q4"] = dict(data=q4r, ok=ok4)
    print(f"\n== Q4 ==\n  slope(0,2)={q4r['s_02']}\n  slope(1,1)={q4r['s_11']}\n  相同={q4r['same']} slope(0,3)={q4r['s_03']}")

    q5r, ok5 = q5()
    rep["Q5"] = dict(data=q5r, ok=ok5)
    print(f"\n== Q5 ==\n  乙 c in {q5r['yi']} 甲 c in {q5r['jia']} ctrl={q5r['ctrl']}")

    total = sum([ok1, ok2, ok3, ok4, ok5])
    rep["total"] = f"{total}/5"
    print(f"\n判据 {total}/5")
    plot()
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "_tools", "_p1197_results.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
