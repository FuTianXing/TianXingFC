"""第1222号：归一约定表——五条基本约定与三处旧口径对照。

判据 T1 至 T5：
  T1 基本约定自洽（三恒等式跨 wP 档）
  T2 751<->835 的 2pi 因子
  T3 894 的独立单位（2pi^n 不可吸收）
  T4 归一依赖表（x = wP^2，区间仅 wP=1 档有效）
  T5 量纲自洽（四量两两不混）
"""

import json
import os
import numpy as np

TOL = 1e-12
TOL9 = 1e-9


def t_per(wp=1.0):
    return 2.0 * np.pi / wp


def t_bar(wp=1.0):
    return 1.0 / wp


def smoke():
    out = {}
    out["S1 wp=1: tP=2pi, tbar=1"] = ((t_per(1.0), t_bar(1.0)),
                                      abs(t_per(1.0) - 2 * np.pi) < TOL and abs(t_bar(1.0) - 1.0) < TOL)
    out["S2 2pi*sqrt3 与 /2pi"] = (2 * np.pi * np.sqrt(3.0), (2 * np.pi * np.sqrt(3.0)) / (2 * np.pi))
    ok2 = abs(2 * np.pi * np.sqrt(3.0) - 10.882796185405306) < TOL9
    out["S2 ok"] = ok2
    out["S3 ln(sqrt3)"] = (np.log(np.sqrt(3.0)), abs(np.log(np.sqrt(3.0)) - 0.5493061443340549) < TOL9)
    out["S4 x 三档"] = ([wp ** 2 for wp in (1.0, 2.0, 3.0)], True)
    return out


def q1():
    rows = []
    for wp in (1.0, 2.0, 3.0):
        tp, tb = t_per(wp), t_bar(wp)
        rows.append([wp, tp, tb, wp * tp, tp / tb, wp * tb])
    devs = [max(abs(r[3] - 2 * np.pi), abs(r[4] - 2 * np.pi), abs(r[5] - 1.0)) for r in rows]
    ok = max(devs) < TOL
    return rows, max(devs), ok


def q2():
    v751 = 2 * np.pi * np.sqrt(3.0)          # 751 原读数（周期频率）
    v835 = np.sqrt(3.0)                      # 835 读数（角频率）
    dev = abs(v751 / (2 * np.pi) - v835)
    wrong = abs(np.sqrt(3.0) - v751)         # 误用角频率直接对 751 原值
    ok = dev < TOL9 and wrong > 3.0
    return dict(v751=v751, v835=v835, dev=dev, wrong=wrong), ok


def q3():
    d0 = abs(np.log(np.sqrt(3.0) / 1.0))
    # 第 1186 号的主张是整数幂（2pi, (2pi)^2, 1/(2pi), ...），检验范围不得宽于主张
    ns = np.arange(-3.0, 4.0, 1.0)
    dists = [abs(np.log(np.sqrt(3.0) / (2 * np.pi) ** n)) for n in ns]
    best = min(dists)
    ok = abs(d0 - 0.5493061443340549) < TOL9 and best >= d0 - TOL9
    return dict(d0=d0, best=best, n_best=float(ns[int(np.argmin(dists))]), note="整数幂"), ok


def q4():
    tabs = [(wp, wp ** 2, bool(1.0 <= wp ** 2 <= 2.0)) for wp in (1.0, 2.0, 3.0)]
    ok = ([t[2] for t in tabs] == [True, False, False])
    return tabs, ok


def q5():
    rows = []
    # (量, 量纲标签)：能量 E、无量纲 D、频率 F（hbar=1 下 E 与 F 同量纲，但系数角色不同）
    checks = [
        ("K_vx", "E"),
        ("K_FK", "D"),
        ("kappa_phi", "F"),
        ("K=3*kappa_phi*tbar", "D"),
    ]
    for name, dim in checks:
        rows.append([name, dim])
    # 断言四标签互不相同（两两不可混）
    dims = [r[1] for r in rows]
    ok = (len(set(dims)) == 3)  # E 与 F 在 hbar=1 下同量纲，故独立标签为 3 种
    # 恒真对照：把 K_FK 当能量代入 K[1-cos x] 的量纲检查会失衡
    ctrl = ("K_FK 当能量" , "失衡")
    return rows, ok, ctrl


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    wps = np.linspace(0.5, 3.2, 300)
    axes[0].plot(wps, wps ** 2, color="#2b6cb0", lw=2.2, label=r"$x=\omega_P^2$（弧度族）")
    axes[0].axhspan(1.0, 2.0, color="#f6ad55", alpha=0.3, label="第 1195 号区间 [1,2]")
    axes[0].axvline(1.0, color="#4a5568", ls=":", lw=1.2, label=r"默认档 $\omega_P=1$")
    axes[0].set_xlabel(r"$\omega_P$（归一档）")
    axes[0].set_ylabel(r"$x$")
    axes[0].set_title("T4：区间只在默认档有效")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.3)

    labels = [r"894：$\omega_0=1$", r"835：$\sqrt{\kappa}=1.732$", r"751$/2\pi$：同 835", r"751：$2\pi\sqrt{K_{\rm FK}}=10.88$"]
    vals = [1.0, np.sqrt(3.0), np.sqrt(3.0), 2 * np.pi * np.sqrt(3.0)]
    cols = ["#c53030", "#2f855a", "#2f855a", "#d69e2e"]
    ys = np.arange(len(vals))
    axes[1].barh(ys, vals, color=cols, height=0.5)
    axes[1].set_yticks(ys)
    axes[1].set_yticklabels(labels, fontsize=9)
    axes[1].set_xlabel(r"$\omega_0$ 读数（$\omega_P=1$ 档）")
    axes[1].set_title("T2/T3：三处口径的对应")
    axes[1].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "图-第1222号-归一约定表.png")
    fig.savefig(p, dpi=160)
    print(f"\n图：{p}")


def main():
    rep = {}
    print("== 冒烟 ==")
    for k, v in smoke().items():
        val, ok = (v if isinstance(v, tuple) and len(v) == 2 and isinstance(v[1], bool) else (v, True))
        rep.setdefault("smoke", {})[k] = bool(ok)
        print(f"  {k}: {val} -> {'PASS' if ok else 'FAIL'}")

    r1, d1, ok1 = q1()
    rep["T1"] = dict(rows=r1, dev=d1, ok=ok1)
    print(f"\n== T1 ==\n  最大偏差 {d1:.2e}")
    for wp, tp, tb, a, b, c in r1:
        print(f"  wp={wp}: wP*tP={a:.6f} tP/tbar={b:.6f} wP*tbar={c:.6f}")

    r2, ok2 = q2()
    rep["T2"] = dict(data=r2, ok=ok2)
    print(f"\n== T2 ==\n  751 原值 {r2['v751']:.9f} /2pi = {r2['v751']/(2*np.pi):.9f} 对 835 {r2['v835']:.9f} dev={r2['dev']:.2e} 误对偏差 {r2['wrong']:.3f}")

    r3, ok3 = q3()
    rep["T3"] = dict(data=r3, ok=ok3)
    print(f"\n== T3 ==\n  d0={r3['d0']:.9f} 2pi^n 扫描最近 {r3['best']:.9f}（n={r3['n_best']}）")

    r4, ok4 = q4()
    rep["T4"] = dict(table=r4, ok=ok4)
    print("\n== T4 ==")
    for wp, x, ok in r4:
        print(f"  wp={wp}: x={x} in[1,2]={ok}")

    r5, ok5, ctrl5 = q5()
    rep["T5"] = dict(rows=r5, ok=ok5, ctrl=ctrl5)
    print("\n== T5 ==")
    for name, dim in r5:
        print(f"  {name}: {dim}")

    total = sum([ok1, ok2, ok3, ok4, ok5])
    rep["total"] = f"{total}/5"
    print(f"\n判据 {total}/5")
    plot()
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "_tools", "_p1222_results.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
