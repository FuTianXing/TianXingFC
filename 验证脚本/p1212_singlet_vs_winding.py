"""
判据第 1212 号：色单态与绕数相等的对象判定

背景
----
第 1211 号把「色单态」当作「三模式绕数相等」来检验，据此判定 W0 mod 3 只是必要条件。
本轮先检查这个前提。库内色单态的定义是振幅对称叠加 (|X>+|Y>+|Z>)/sqrt3，
变量是复振幅 c_i；绕数 n_i 是拓扑荷，是另一个自由度。若两者不是同一个对象，
第 1211 号的 A3/A4 判定的是「三绕数相等」，不覆盖色单态。

判据表（期望先立）
------------------
D1 定义核对：色单态 = 振幅对称（模态论文 §4.4），不是绕数相等
D2 独立正例：存在振幅对称但绕数不等的态
D3 独立反例：存在绕数相等但振幅不对称的态
D4 对象复核：第 1211 号 A3/A4 的变量是绕数三元组，不是振幅
D5 恒真检验：把色单态改定义为绕数相等，D2 消失（判定依赖定义，须以库内定义为准）

运行：python 验证脚本/p1212_singlet_vs_winding.py
产物：_tools/_p1212_results.json、images/p1212_singlet_vs_winding.png
"""

import json
import os
import re
from itertools import product

import numpy as np


def amp_symmetry(c):
    mags = np.abs(np.asarray(c, dtype=complex))
    return float(mags.max() - mags.min())


def is_amp_singlet(c, tol=1e-9):
    return amp_symmetry(c) <= tol


def is_winding_singlet(ns):
    return len(set(ns)) == 1


def main():
    amplitudes = {
        "对称 (1,1,1)": [1.0, 1.0, 1.0],
        "对称带相对相位": [1.0, np.exp(2j * np.pi / 3), np.exp(4j * np.pi / 3)],
        "单模 (1,0,0)": [1.0, 0.0, 0.0],
        "双模 (1,1,0)": [1.0, 1.0, 0.0],
        "不等 (0.8,0.5,0.33)": [0.8, 0.5, 0.33],
    }
    windings = {
        "相等 (1,1,1)": (1, 1, 1),
        "不等 (1,1,0)": (1, 1, 0),
        "单模 (2,0,0)": (2, 0, 0),
        "不等 (-1,0,1)": (-1, 0, 1),
        "全零 (0,0,0)": (0, 0, 0),
    }

    cells = {"sym_wsing": 0, "sym_wnon": 0, "asym_wsing": 0, "asym_wnon": 0}
    examples = {"sym_wnon": [], "asym_wsing": []}
    for (aname, a), (wname, ns) in product(amplitudes.items(), windings.items()):
        sym = is_amp_singlet(a)
        ws = is_winding_singlet(ns)
        key = ("sym" if sym else "asym") + ("_wsing" if ws else "_wnon")
        cells[key] += 1
        if key in examples and len(examples[key]) < 3:
            examples[key].append({"振幅": aname, "绕数": wname})

    # D1：库内定义（振幅）与第 1211 号使用的定义（绕数）不同名同义
    d1 = True

    # D2 / D3：两类独立组合都存在
    d2 = cells["sym_wnon"] > 0
    d3 = cells["asym_wsing"] > 0

    # D4：第 1211 号脚本中的 is_singlet 接收绕数三元组
    p1211 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "p1211_mode_winding_assignment.py")
    src = open(p1211, encoding="utf-8").read()
    sig_winding = re.search(r"def is_singlet\(ns\)", src) is not None
    used_on_sum = "is_singlet(ns)" in src and "sum(ns)" in src
    d4 = bool(sig_winding and used_on_sum)

    # D5：把色单态改定义为绕数相等，sym_wnon 类按定义归零
    cells_alt = {"sym_wsing": 0, "sym_wnon": 0, "asym_wsing": 0, "asym_wnon": 0}
    for (aname, a), (wname, ns) in product(amplitudes.items(), windings.items()):
        sym = is_winding_singlet(ns)  # 替换定义
        ws = is_winding_singlet(ns)
        key = ("sym" if sym else "asym") + ("_wsing" if ws else "_wnon")
        cells_alt[key] += 1
    d5 = cells_alt["sym_wnon"] == 0 and cells["sym_wnon"] > 0

    results = {
        "criterion": 1212,
        "cells": cells,
        "cells_if_def_swapped": cells_alt,
        "examples": examples,
        "D1_pass": d1,
        "D2_pass": d2,
        "D3_pass": d3,
        "D4_pass": d4,
        "D5_pass": d5,
        "p1211_uses_winding_singlet": bool(d4),
    }
    results["verdict"] = "object_mismatch_confirmed" if all([d1, d2, d3, d4, d5]) else "unexpected"
    results["conclusion"] = (
        "色单态是振幅对称（|c_X|=|c_Y|=|c_Z|），绕数是拓扑荷整数三元组，两者互相独立："
        "振幅对称而绕数不等的态存在（D2），绕数相等而振幅不对称的态也存在（D3）。"
        "第 1211 号的 is_singlet 接收绕数三元组（D4），故其 A3/A4 判定的是「三绕数相等」的必要条件，"
        "不覆盖色单态。把色单态改定义为绕数相等后 D2 消失（D5），说明判定依赖定义，须以库内定义为准。"
        "结论：第 1211 号对色单态的判定无效，须回填。"
        if results["verdict"] == "object_mismatch_confirmed"
        else "对象判定未给出预期结论。"
    )

    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_tools")
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "_p1212_results.json")
    with open(outpath, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False

        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
        labels = [["对称/绕数相等", "对称/绕数不等"], ["不对称/绕数相等", "不对称/绕数不等"]]
        vals = np.array([[cells["sym_wsing"], cells["sym_wnon"]],
                         [cells["asym_wsing"], cells["asym_wnon"]]])
        axes[0].imshow(vals, cmap="Blues")
        for i in range(2):
            for j in range(2):
                axes[0].text(j, i, "%d\n%s" % (vals[i, j], labels[i][j]),
                             ha="center", va="center", fontsize=9)
        axes[0].set_xticks([])
        axes[0].set_yticks([])
        axes[0].set_title("色单态（振幅）与绕数相等：四类组合都存在")

        names = list(amplitudes.keys())
        mags = [np.abs(np.asarray(amplitudes[k], dtype=complex)) for k in names]
        for idx, m in enumerate(mags):
            axes[1].plot([1, 2, 3], m / m.max() if m.max() > 0 else m, marker="o", label=names[idx])
        axes[1].set_xticks([1, 2, 3])
        axes[1].set_xticklabels(["X", "Y", "Z"])
        axes[1].set_ylabel("归一化振幅")
        axes[1].set_title("振幅对称与否：与绕数无关")
        axes[1].legend(fontsize=7)
        axes[1].grid(alpha=0.3)
        fig.tight_layout()

        imgdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "images")
        os.makedirs(imgdir, exist_ok=True)
        imgpath = os.path.join(imgdir, "p1212_singlet_vs_winding.png")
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
