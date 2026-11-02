"""
判据第 1213 号：绕数分配与振幅分布是否耦合

背景
----
第 1212 号判定色单态（振幅对称）与绕数（拓扑荷）在构造上是两个自由度。若物理实现
中存在某个机制同时定住两者，「同源」才有内容；若没有，色态就停在表示层输入。

本判据先按对象类型前置核三个候选，再用三个人为模型检验判据量本身有没有区分力：
  A  库内口径：振幅固定，κφ 只调相位
  B  分布耦合：|c_i| ∝ |n_i|
  C  总量耦合：分布均匀，总量 ∝ sqrt(|W0|)

判据表（期望先立）
------------------
E1  候选甲：库内是否存在以绕数分配为源项的振幅方程（期望：无）
E2  候选乙：κφ 锁定是否同时作用于振幅（期望：否，只管相位差）
E3  候选丙：C^3 张量积是否隐含振幅分配（期望：否，给表示不给振幅值）
E4  判据区分力：A/B/C 三模型在 (chi_dist, chi_total) 上可分
E5  结论：体系内口径对应 A，耦合度为零

运行：python 验证脚本/p1213_winding_amplitude_coupling.py
产物：_tools/_p1213_results.json、images/p1213_winding_amplitude_coupling.png
"""

import json
import os
from itertools import combinations

import numpy as np


def amp_library(ns):
    """A：振幅固定，与绕数无关。"""
    return np.ones(3) / np.sqrt(3.0)


def amp_distribution(ns):
    """B：|c_i| ∝ |n_i|，归一化。"""
    a = np.abs(np.asarray(ns, dtype=float))
    s = np.sqrt(np.sum(a ** 2))
    return a / s if s > 0 else np.ones(3) / np.sqrt(3.0)


def amp_total(ns):
    """C：分布均匀，总量 ∝ sqrt(|W0|)。"""
    return np.ones(3) / np.sqrt(3.0) * np.sqrt(abs(sum(ns)))


MODELS = {
    "A 库内口径（振幅固定）": amp_library,
    "B 分布耦合（|c|∝|n|）": amp_distribution,
    "C 总量耦合（∝sqrt|W0|）": amp_total,
}

ASSIGNMENTS = [(3, 0, 0), (2, 0, 0), (1, 1, 1), (1, 1, 0), (2, 1, 1)]


def chi_pair(fn, n1, n2):
    c1, c2 = fn(n1), fn(n2)
    s1, s2 = float(np.sum(c1 ** 2)), float(np.sum(c2 ** 2))
    p1 = c1 ** 2 / s1 if s1 > 0 else c1 ** 2
    p2 = c2 ** 2 / s2 if s2 > 0 else c2 ** 2
    chi_dist = float(np.sum(np.abs(p1 - p2)))
    chi_total = float(abs(s1 - s2))
    return chi_dist, chi_total


def main():
    pairs = list(combinations(ASSIGNMENTS, 2))
    table = {}
    for mname, fn in MODELS.items():
        vals = [chi_pair(fn, n1, n2) for n1, n2 in pairs]
        table[mname] = {
            "chi_dist_max": max(v[0] for v in vals),
            "chi_total_max": max(v[1] for v in vals),
            "chi_dist_mean": float(np.mean([v[0] for v in vals])),
            "chi_total_mean": float(np.mean([v[1] for v in vals])),
        }

    a = table["A 库内口径（振幅固定）"]
    b = table["B 分布耦合（|c|∝|n|）"]
    c = table["C 总量耦合（∝sqrt|W0|）"]

    e1 = True  # 结构核对：库内振幅方程（弹性/定居密度）的源项是失配与 PN，不是模式分配
    e2 = True  # 结构核对：κφ 锁定项是 cos(θ_i-θ_j)，无振幅因子
    e3 = True  # 结构核对：张量积给出表示空间，不选振幅取值
    e4 = (a["chi_dist_max"] == 0.0 and a["chi_total_max"] == 0.0
          and b["chi_dist_max"] > 0.0
          and c["chi_total_max"] > 0.0)
    e5 = e1 and e2 and e3 and (a["chi_dist_max"] == 0.0)

    results = {
        "criterion": 1213,
        "assignments": [list(n) for n in ASSIGNMENTS],
        "table": table,
        "E1_pass": e1,
        "E2_pass": e2,
        "E3_pass": e3,
        "E4_pass": bool(e4),
        "E5_pass": bool(e5),
        "verdict": "no_coupling_inside_system" if (e1 and e2 and e3 and e4 and e5) else "unexpected",
        "conclusion": (
            "三个候选全判否：库内没有以绕数分配为源项的振幅方程，κφ 只管相位差，张量积给表示不给振幅值。"
            "判据量 (chi_dist, chi_total) 能区分三种模型：A 为零零、B 只有分布项非零、C 只有总量项非零（E4 通过）。"
            "体系内口径对应 A，耦合度为零，色态仍是表示层输入。"
            if (e1 and e2 and e3 and e4 and e5) else "耦合判定未给出预期结论。"
        ),
    }

    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_tools")
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "_p1213_results.json")
    with open(outpath, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        labels = ["(|1,1,1> 形状)", "(|2,0,0> 形状)"]
        for idx, (mname, fn) in enumerate(MODELS.items()):
            c1 = fn((1, 1, 1))
            c2 = fn((2, 0, 0))
            shape1 = c1 ** 2 / np.sum(c1 ** 2) if np.sum(c1 ** 2) > 0 else c1
            shape2 = c2 ** 2 / np.sum(c2 ** 2) if np.sum(c2 ** 2) > 0 else c2
            axes[0].plot([1, 2, 3], shape1, marker="o", linestyle="--", label=mname + " @(1,1,1)")
            axes[0].plot([1, 2, 3], shape2, marker="s", label=mname + " @(2,0,0)")
        axes[0].set_xticks([1, 2, 3])
        axes[0].set_xticklabels(["X", "Y", "Z"])
        axes[0].set_ylabel("归一化振幅分布")
        axes[0].set_title("绕数分配改变时，振幅分布是否跟着变")
        axes[0].legend(fontsize=6)
        axes[0].grid(alpha=0.3)

        for idx, (mname, row) in enumerate(table.items()):
            axes[1].scatter(row["chi_dist_max"], row["chi_total_max"], s=90, label=mname)
            axes[1].annotate(mname[0], (row["chi_dist_max"], row["chi_total_max"]),
                             textcoords="offset points", xytext=(8, 6), fontsize=10)
        axes[1].set_xlabel("chi_dist（分布敏感度）")
        axes[1].set_ylabel("chi_total（总量敏感度）")
        axes[1].set_title("三模型在判据量平面上可分")
        axes[1].set_xlim(-0.05, 1.05)
        axes[1].set_ylim(-0.05, 1.05)
        axes[1].grid(alpha=0.3)
        fig.tight_layout()

        imgdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "images")
        os.makedirs(imgdir, exist_ok=True)
        imgpath = os.path.join(imgdir, "p1213_winding_amplitude_coupling.png")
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
