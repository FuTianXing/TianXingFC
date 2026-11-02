"""
判据第 1211 号：三模式绕数分配与色态的组合判据

背景
----
第 1210 号与本轮裁决把电荷写成 Q = W0/3，W0 取三元组三模式绕数之和（总绕数）。
本轮把分配 (n_X, n_Y, n_Z) 显式化，检验四件事：分配是否存在；Q 单独能否决定色态；
「W0 mod 3 = 0 即色单态」是否只是必要条件；给定色态后分配是否唯一。

判据表（期望先立）
------------------
A1  存在性：八个分量各存在整数分配，三模式绕数之和等于 3Q
A2  选择性：Q 单独决定色态（同一 Q 只有一种色态型分配）
A3  必要性：色单态 => W0 mod 3 = 0
A4  充分性：W0 mod 3 = 0 => 色单态（在分配空间找反例）
A5  唯一性：给定色态约束后，分配模置换唯一
A6  恒真检验：去掉色态约束，判据失效（任意整数总和都有解）

运行：python 验证脚本/p1211_mode_winding_assignment.py
产物：_tools/_p1211_results.json、images/p1211_mode_winding_assignment.png
"""

import json
import os
from fractions import Fraction
from itertools import product

RANGE = 8


def is_singlet(ns):
    return len(set(ns)) == 1


def is_single_mode(ns):
    return sum(1 for x in ns if x != 0) == 1


def mod3_class(ns):
    return tuple(sorted(x % 3 for x in ns))


def main():
    fermions = [
        ("Q_L(u)", 1, 1, Fraction(2, 3)),
        ("Q_L(d)", 1, 1, Fraction(-1, 3)),
        ("u_R", 1, 0, Fraction(2, 3)),
        ("d_R", 1, 0, Fraction(-1, 3)),
        ("L_L(nu)", 0, 1, Fraction(0)),
        ("L_L(e)", 0, 1, Fraction(-1)),
        ("e_R", 0, 0, Fraction(-1)),
        ("nu_R", 0, 0, Fraction(0)),
    ]

    space = [ns for ns in product(range(-RANGE, RANGE + 1), repeat=3)]
    by_sum = {}
    for ns in space:
        by_sum.setdefault(sum(ns), []).append(ns)

    rows = []
    a1 = True
    a2 = True
    a5 = True
    for name, t, d, Q in fermions:
        target = 3 * Q
        assert target.denominator == 1, name
        target = int(target)
        sols = by_sum.get(target, [])
        single = [ns for ns in sols if is_single_mode(ns)]
        singlet = [ns for ns in sols if is_singlet(ns)]
        if t == 1:
            allowed = single
        else:
            allowed = singlet
        a1 = a1 and len(allowed) > 0
        # A2：同一 Q 是否只有一种色态型；t=1 期望单模式，t=0 期望对称，
        # 若另一种色态型也存在，则 Q 单独不决定色态
        other = singlet if t == 1 else single
        a2 = a2 and len(other) == 0
        canon = sorted(set(tuple(sorted(ns)) for ns in allowed))
        a5 = a5 and len(canon) == 1
        rows.append({
            "name": name,
            "t": t,
            "d": d,
            "Q": str(Q),
            "W0": target,
            "W0_mod3": target % 3,
            "n_total": len(sols),
            "n_single": len(single),
            "n_singlet": len(singlet),
            "canonical_allowed": [list(c) for c in canon],
        })

    # A3（逻辑）：色单态 => sum = 3n => mod 3 = 0
    a3 = all(sum(ns) % 3 == 0 for ns in space if is_singlet(ns))

    # A4：mod 3 = 0 但非色单态的反例
    counter = [ns for ns in space if sum(ns) % 3 == 0 and not is_singlet(ns)]
    counter.sort(key=lambda ns: (sum(abs(x) for x in ns), ns))
    a4 = len(counter) == 0

    # A6：去掉色态约束后，任意整数总和都有解 => 约束是判据核心
    a6 = all(len(by_sum.get(q, [])) > 0 for q in range(-4, 5))

    results = {
        "criterion": 1211,
        "rows": rows,
        "A1_pass": a1,
        "A2_pass": a2,
        "A3_pass": a3,
        "A4_pass": a4,
        "A5_pass": a5,
        "A6_constraint_necessary": a6,
        "counterexample_count": len(counter),
        "counterexamples_min": [
            {"n": list(ns), "W0": sum(ns), "mod3_class": list(mod3_class(ns))}
            for ns in counter[:10]
        ],
    }
    results["verdict"] = (
        "mod3_is_necessary_not_sufficient"
        if (a1 and a3 and a5 and a6 and (not a2) and (not a4))
        else "unexpected"
    )
    results["conclusion"] = (
        "分配存在且给定色态后唯一（A1、A5）；色单态蕴含总绕数被 3 整除（A3 必要）；"
        "但总绕数被 3 整除不蕴含色单态（A4 判否，存在反例）；Q 单独不决定色态（A2 判否）。"
        "故 W0 mod 3 = 0 是色单态的必要条件，不是判据。"
        if results["verdict"] == "mod3_is_necessary_not_sufficient"
        else "组合判据未给出预期结论。"
    )

    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_tools")
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "_p1211_results.json")
    with open(outpath, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False

        fig = plt.figure(figsize=(11, 4.2))
        ax1 = fig.add_subplot(1, 2, 1, projection="3d")
        sing = [ns for ns in space if is_singlet(ns) and abs(sum(ns)) <= 9]
        non = [ns for ns in space if sum(ns) % 3 == 0 and not is_singlet(ns) and abs(sum(ns)) <= 9]
        if sing:
            ax1.scatter([p[0] for p in sing], [p[1] for p in sing], [p[2] for p in sing],
                        c="#4f81bd", s=28, label="色单态（三相等）")
        if non:
            ax1.scatter([p[0] for p in non], [p[1] for p in non], [p[2] for p in non],
                        c="#c0504d", s=10, alpha=0.5, label="mod3=0 但非单态")
        ax1.set_xlabel("n_X")
        ax1.set_ylabel("n_Y")
        ax1.set_zlabel("n_Z")
        ax1.set_title("总绕数被 3 整除的分配：蓝点之外全是反例")
        ax1.legend(loc="upper left", fontsize=8)

        ax2 = fig.add_subplot(1, 2, 2)
        names = [r["name"] for r in rows]
        w0 = [r["W0"] for r in rows]
        colors = ["#4f81bd" if r["t"] == 1 else "#c0504d" for r in rows]
        ax2.bar(names, w0, color=colors)
        ax2.axhline(0, color="k", lw=0.8)
        ax2.set_ylabel("W0 = 3Q（总绕数）")
        ax2.set_title("八分量总绕数：蓝=夸克(t=1)，红=轻子(t=0)")
        ax2.tick_params(axis="x", rotation=45)
        ax2.grid(alpha=0.3, axis="y")
        fig.tight_layout()

        imgdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "images")
        os.makedirs(imgdir, exist_ok=True)
        imgpath = os.path.join(imgdir, "p1211_mode_winding_assignment.png")
        fig.savefig(imgpath, dpi=160)
        plt.close(fig)
        results["figure"] = imgpath
        with open(outpath, "w", encoding="utf-8") as fh:
            json.dump(results, fh, ensure_ascii=False, indent=2)
    except Exception as exc:  # noqa: BLE001
        results["figure_error"] = repr(exc)

    print(json.dumps(results, ensure_ascii=False, indent=2))
    print("saved:", outpath)


if __name__ == "__main__":
    main()
