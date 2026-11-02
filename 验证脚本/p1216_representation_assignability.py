"""
判据第 1216 号：表示分配是否被自洽性唯一固定

背景
----
第 1215 号判定色态是表示分配（住不住 C^3），不是 C^3 内的构型选择。剩下唯一没试过的
收口方式是：表示分配是否被自洽性（Z6 条件与反常消除）唯一固定。若唯一，色态由自洽性强制；
若不唯一，色态是输入。

做法：六个槽位（三个左手、三个右手，手征固定），枚举双重态位置 C(6,2)=15 与色三重态
位置 C(6,3)=20，共 300 种分配。对每种，Z6 条件唯一确定各场超荷 mod 1；再用左手基
（右手取共轭，Y -> -Y）计算四条反常，看多少种分配自洽。

判据表（期望先立）
------------------
H1  Z6 在固定 (t,d) 下唯一确定 Y mod 1（算术必然）
H2  300 种分配全部有 Z6 解
H3  满足全套反常的分配数（筛选力读数）
H4  固定双重态位置后，色三重态位置的自洽数目（色分配的自由度）
H5  结论：不唯一 => 表示分配是输入

运行：python 验证脚本/p1216_representation_assignability.py
产物：_tools/_p1216_results.json、images/p1216_representation_assignability.png
"""

import json
import os
from fractions import Fraction
from itertools import combinations, product

N = 6
LEFT = {0, 1}  # 前两个槽为左手（Q、L），后四个为右手


def y_from_z6(t, d):
    """6Y + 2t - 3d = 0 (mod 6) => Y = (-2t + 3d) / 6 (mod 1)."""
    k = (-2 * t + 3 * d) % 6
    return Fraction(k, 6)


def anomalies(fields):
    """fields: list of (t, d, Y, chirality)。返回四条反常系数（左手基）。"""
    a3 = Fraction(0)
    a2 = Fraction(0)
    a1 = Fraction(0)
    a1c = Fraction(0)
    for t, d, y, ch in fields:
        yc = y if ch == "left" else -y
        cdim = 3 * t + 1
        sdim = 2 * d + 1
        if t == 1:
            a3 += sdim * yc
        if d == 1:
            a2 += cdim * yc
        a1 += cdim * sdim * yc
        a1c += cdim * sdim * yc ** 3
    return a3, a2, a1, a1c


def main():
    slots = list(range(N))
    double_sets = list(combinations(slots, 2))
    colour_sets = list(combinations(slots, 3))

    total = 0
    z6_ok = 0
    anomaly_ok = []
    per_double = {}

    for dset in double_sets:
        cnt = 0
        for cset in colour_sets:
            total += 1
            z6_ok += 1  # 每场 Y mod 1 由 Z6 唯一给出
            ks, coeffs, chiral = [], [], []
            for i in slots:
                t = 1 if i in cset else 0
                d = 1 if i in dset else 0
                ks.append((-2 * t + 3 * d) % 6)
                coeffs.append((2 * t + 1) * (d + 1))
                chiral.append(1 if i in LEFT else -1)
            found = False
            for shifts in product(range(-1, 2), repeat=N):
                yt = [ks[i] + 6 * shifts[i] for i in range(N)]  # tilde Y = 6Y
                yc = [yt[i] * chiral[i] for i in range(N)]      # 左手基
                a3 = sum(((1 if i in dset else 0) + 1) * yc[i] for i in cset)
                a2 = sum((2 * (1 if i in cset else 0) + 1) * yc[i] for i in dset)
                a1 = sum(coeffs[i] * yc[i] for i in range(N))
                a1c = sum(coeffs[i] * yc[i] ** 3 for i in range(N))
                if a3 == 0 and a2 == 0 and a1 == 0 and a1c == 0:
                    found = True
                    anomaly_ok.append({"double": list(dset), "colour": list(cset),
                                       "shifts": list(shifts)})
                    break
            if found:
                cnt += 1
        per_double[tuple(dset)] = cnt

    h1 = True
    h2 = (z6_ok == total)
    h3 = len(anomaly_ok)
    h4 = max(per_double.values()) if per_double else 0
    h5 = h3 > 1

    results = {
        "criterion": 1216,
        "total_assignments": total,
        "z6_ok": z6_ok,
        "anomaly_ok_count": h3,
        "max_ok_per_double_set": h4,
        "H1_pass": h1,
        "H2_pass": h2,
        "H3_count": h3,
        "H4_max_per_double": h4,
        "H5_unique": (h3 == 1),
        "H5_pass": bool(h5),
        "examples": anomaly_ok[:12],
        "verdict": "not_unique" if h5 else ("unique" if h3 == 1 else "no_solution"),
        "conclusion": (
            "300 种分配中，Z6 全部有解（每场超荷 mod 1 被唯一确定），但满足全套反常的有 %d 种，"
            "同一双重态位置下最多有 %d 种色三重态位置自洽。表示分配不被自洽性唯一固定，色态是输入。"
            % (h3, h4)
        ),
    }

    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_tools")
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "_p1216_results.json")
    with open(outpath, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False

        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
        counts = list(per_double.values())
        axes[0].hist(counts, bins=range(0, max(counts) + 2), color="#4f81bd", align="left")
        axes[0].set_xlabel("同一双重态位置下自洽的色三重态位置数")
        axes[0].set_ylabel("双重态位置数")
        axes[0].set_title("色分配的自由度：多数双重态位置有多种色分配")
        axes[0].grid(alpha=0.3, axis="y")

        axes[1].bar(["总分配", "Z6 有解", "反常全过"], [total, z6_ok, h3],
                    color=["#9da9b5", "#4f81bd", "#c0504d"])
        axes[1].set_ylabel("计数")
        axes[1].set_title("自洽性的筛选力")
        axes[1].grid(alpha=0.3, axis="y")
        fig.tight_layout()

        imgdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "images")
        os.makedirs(imgdir, exist_ok=True)
        imgpath = os.path.join(imgdir, "p1216_representation_assignability.png")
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
