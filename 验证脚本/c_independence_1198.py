"""第1198号：比例因子 c 的独立性检验。

判据 Q1 至 Q5：
  Q1 c = (x+n)/x 是导出量
  Q2 第 1197 号 Q5 的公式更正：c(x+n) 应为 c*x
  Q3 修正后的 c 区间（x=1 时乙 2、甲 4；kappa/K in [2,3] <=> c in [2,3]）
  Q4 简并曲线 c=2 <=> n=x
  Q5 独立性判定（残差为零）
"""

import json
import os
import numpy as np

K_LOW, K_HIGH = 2.0, 3.0
TOL = 1e-12


def c_of(x, n):
    return (x + n) / x


def kap_of(x, n):
    return x + n


def kap_in(v):
    return K_LOW - 1e-12 <= v <= K_HIGH + 1e-12


def smoke():
    out = {}
    out["S1 c(1,1)=2"] = (c_of(1.0, 1.0), abs(c_of(1.0, 1.0) - 2.0) < TOL)
    out["S2 c(2,1)=1.5"] = (c_of(2.0, 1.0), abs(c_of(2.0, 1.0) - 1.5) < TOL)
    out["S3 c(1,3)=4"] = (c_of(1.0, 3.0), abs(c_of(1.0, 3.0) - 4.0) < TOL)
    ratio = (c_of(2.0, 1.0) * kap_of(2.0, 1.0)) / (c_of(2.0, 1.0) * 2.0)
    out["S4 错式/正式=1.5"] = (ratio, abs(ratio - 1.5) < TOL)
    return out


def q1():
    combos = [(1.0, 1.0), (2.0, 1.0), (1.0, 3.0), (2.0, 2.0)]
    rows = [[x, n, c_of(x, n), 1.0 + n / x, abs(c_of(x, n) - (1 + n / x))] for x, n in combos]
    dev = max(r[4] for r in rows)
    ctrl = 1.0  # 把 c 当自由参数取 1 时反解 n = x(c-1) = 0
    n_implied = 1.0 * (ctrl - 1.0)
    ok = dev < TOL and abs(n_implied) < TOL
    return dict(rows=rows, dev=dev, n_implied=n_implied), ok


def q2():
    # 错误式 c*(x+n) 与正确式 c*x
    pts = [(1.0, 1.0), (2.0, 1.0), (1.0, 3.0), (3.0, 2.0)]
    rows = []
    for x, n in pts:
        c = c_of(x, n)
        wrong = c * (x + n)
        right = c * x
        rows.append([x, n, c, wrong, right, wrong / right])
    dev = max(abs(r[5] - r[2]) for r in rows)
    # x=1 时两式只在 c=1 处相同
    only_one = abs((c_of(1.0, 0.0) * (1.0 + 0.0)) - (c_of(1.0, 0.0) * 1.0)) < TOL
    ok = dev < TOL and only_one
    return dict(rows=rows, dev=dev, only_at_c1=only_one), ok


def q3():
    # 修正区间：x 固定时的 c 范围
    out = {}
    for x in (1.0, 2.0):
        lo = c_of(x, K_LOW - x) if (K_LOW - x) > -1e-12 else None
        hi = c_of(x, K_HIGH - x) if (K_HIGH - x) > -1e-12 else None
        # 直接按 kappa/K in [2,3] 解 n = kappa - x, 统计整数 n 可行档
        feas = [n for n in range(0, 5) if kap_in(x + n)]
        out[x] = dict(c_range=[lo, hi], feasible_n=feas,
                      c_values=[c_of(x, n) for n in feas])
    ok = (abs(out[1.0]["c_range"][0] - 2.0) < TOL and abs(out[1.0]["c_range"][1] - 3.0) < TOL
          and out[1.0]["feasible_n"] == [1, 2]
          and abs(out[2.0]["c_range"][0] - 1.0) < TOL and abs(out[2.0]["c_range"][1] - 1.5) < TOL
          and out[2.0]["feasible_n"] == [0, 1])
    return out, ok


def q4():
    out = {}
    # c=2 <=> n=x
    diag = [(1.0, 1.0), (2.0, 2.0), (3.0, 3.0)]
    rows2 = [[x, n, c_of(x, n), kap_of(x, n), bool(kap_in(kap_of(x, n)))] for x, n in diag]
    out["c2"] = dict(rows=rows2, all_c2=all(abs(r[2] - 2.0) < TOL for r in rows2),
                     hit=[r[4] for r in rows2])
    # c=3 <=> n=2x
    diag3 = [(1.0, 2.0), (2.0, 4.0), (3.0, 6.0)]
    rows3 = [[x, n, c_of(x, n), kap_of(x, n), bool(kap_in(kap_of(x, n)))] for x, n in diag3]
    out["c3"] = dict(rows=rows3, all_c3=all(abs(r[2] - 3.0) < TOL for r in rows3),
                     hit=[r[4] for r in rows3])
    ok = (out["c2"]["all_c2"] and out["c2"]["hit"] == [True, False, False]
          and out["c3"]["all_c3"] and out["c3"]["hit"] == [True, False, False])
    return out, ok


def q5():
    pts = [(1.0, 1.0), (2.0, 1.0), (1.0, 3.0), (3.0, 2.0), (0.5, 1.0)]
    cs = np.array([c_of(x, n) for x, n in pts])
    pred = np.array([1.0 + n / x for x, n in pts])
    resid = float(np.max(np.abs(cs - pred)))
    # 加假想独立项 delta 后残差 = delta
    delta = 0.07
    resid_delta = float(np.max(np.abs((cs + delta) - pred)))
    ok = resid < TOL and abs(resid_delta - delta) < TOL
    return dict(resid=resid, resid_delta=resid_delta, delta=delta), ok


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    xs = np.linspace(0.5, 3.0, 300)
    for n, col in ((1, "#2f855a"), (2, "#d69e2e"), (3, "#c53030")):
        axes[0].plot(xs, 1 + n / xs, color=col, lw=2.0, label=f"$n={n}$")
    axes[0].axhline(2.0, color="#4a5568", lw=1.0, ls=":")
    axes[0].set_xlabel(r"$x=\omega_0^2/K$")
    axes[0].set_ylabel(r"$c=1+n/x$")
    axes[0].set_title(r"$c$ 是导出量：每个 $n$ 给一条曲线")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.3)

    ns = np.arange(0, 5)
    ks = np.arange(0, 5)
    for x, col in ((1.0, "#2f855a"), (2.0, "#c53030"), (3.0, "#718096")):
        axes[1].scatter(ks + (x - 2) * 0.06, x + ks, color=col, s=45,
                        label=f"$x={x:g}$")
    axes[1].axhspan(K_LOW, K_HIGH, color="#f6ad55", alpha=0.3, label="落带 [2,3]")
    axes[1].set_xlabel(r"$n$（顶点对数）")
    axes[1].set_ylabel(r"$\kappa/K=x+n$")
    axes[1].set_title("给定 $c$ 有简并：$c=2$ 即 $n=x$")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "图-第1198号-c的导出性.png")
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
    print(f"\n== Q1 ==\n  dev={q1r['dev']:.2e} 反解 n(c=1)={q1r['n_implied']:.2e}")
    for x, n, c, c2, d in q1r["rows"]:
        print(f"  (x={x:g}, n={n:g}) c={c:.6f} 1+n/x={c2:.6f}")

    q2r, ok2 = q2()
    rep["Q2"] = dict(data=q2r, ok=ok2)
    print("\n== Q2 ==")
    for x, n, c, w, r, rr in q2r["rows"]:
        print(f"  (x={x:g},n={n:g}) c={c:.3f} 错式={w:.3f} 正式={r:.3f} 比={rr:.3f}")

    q3r, ok3 = q3()
    rep["Q3"] = dict(data={str(k): v for k, v in q3r.items()}, ok=ok3)
    print("\n== Q3 ==")
    for x, v in q3r.items():
        print(f"  x={x:g}: c_range={v['c_range']} 可行 n={v['feasible_n']} c 值={[round(u,4) for u in v['c_values']]}")

    q4r, ok4 = q4()
    rep["Q4"] = dict(data=q4r, ok=ok4)
    print("\n== Q4 ==")
    for key in ("c2", "c3"):
        print(f"  {key}: rows={q4r[key]['rows']} hit={q4r[key]['hit']}")

    q5r, ok5 = q5()
    rep["Q5"] = dict(data=q5r, ok=ok5)
    print(f"\n== Q5 ==\n  残差={q5r['resid']:.2e} 加 delta 后残差={q5r['resid_delta']:.4f}")

    total = sum([ok1, ok2, ok3, ok4, ok5])
    rep["total"] = f"{total}/5"
    print(f"\n判据 {total}/5")
    plot()
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "_tools", "_p1198_results.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
