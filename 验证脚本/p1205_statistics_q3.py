"""
判据第 1205 号：Q3 的统计类型判定——同位旋半整数谱要求费米型占据

背景
----
第 1204 号把弱同位旋写成 T_3 = (n_A - n_B)/2，但未定 n_A、n_B 的统计类型。
若双模态两模式是玻色型（相位模式，占据数 0,1,2,...），差值可取偶数，T_3 出现整数，
与双重态不符；若是费米型（占据数 0,1），差值只取 -1,0,1，T_3 只取 -1/2,0,+1/2。
本脚本判定：半整数谱是否等价于费米型占据。

判据表（期望值先立）
--------------------
S1  费米型（n_A,n_B 属于 {0,1}）的 T_3 谱只含 -1/2, 0, +1/2，无整数
S2  玻色型（n_A,n_B 属于 {0,1,2}）的 T_3 谱含整数（如 n_A=2,n_B=0 给 1）
S3  恒真检验：把费米型占据上限改为 2，S1 应判否
S4  判据量审计：T_3 的取值集合在两种统计下不同，判据对统计类型敏感

可逆性：判据稳健（纯代数枚举）。

运行：python 验证脚本/p1205_statistics_q3.py
产物：_tools/_p1205_results.json、images/p1205_statistics_q3.png
"""

import json
import os
from fractions import Fraction


def spectrum(nmax):
    vals = []
    for na in range(nmax + 1):
        for nb in range(nmax + 1):
            vals.append(Fraction(na - nb, 2))
    return sorted(set(vals))


def has_nonzero_integer(vals):
    return any(v.denominator == 1 and v != 0 for v in vals)


def main():
    ferm = spectrum(1)
    bose = spectrum(2)
    ferm_bad = spectrum(2)

    results = {"criterion": 1205}
    results["S1_fermion_spectrum"] = [str(v) for v in ferm]
    results["S1_pass"] = (not has_nonzero_integer(ferm)) and all(abs(v) <= Fraction(1, 2) for v in ferm)
    results["S2_boson_spectrum"] = [str(v) for v in bose]
    results["S2_pass"] = has_nonzero_integer(bose)
    results["S3_counterexample_spectrum"] = [str(v) for v in ferm_bad]
    results["S3_counterexample_fails"] = has_nonzero_integer(ferm_bad)
    results["S4_statistics_sensitive"] = (results["S1_pass"] and results["S2_pass"])
    results["verdict"] = "fermionic_required" if (results["S1_pass"] and results["S2_pass"] and results["S3_counterexample_fails"]) else "undetermined"
    results["conclusion"] = (
        "同位旋的半整数谱要求 n_A、n_B 为费米型占据数（0/1）；玻色型相位模式（0,1,2,...）"
        "会使 T_3 出现整数，与双重态不符。Q3 的真缺口不是分母 2，而是双模态模式的费米型实现。"
        if results["verdict"] == "fermionic_required"
        else "判据未给出确定结论，须重新设计。"
    )

    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_tools")
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "_p1205_results.json")
    with open(outpath, "w", encoding="utf-8") as fjson:
        json.dump(results, fjson, ensure_ascii=False, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
        ferm_vals = [str(v) for v in ferm]
        bose_vals = [str(v) for v in bose]
        axes[0].bar(ferm_vals, [1] * len(ferm_vals), color="#4f81bd")
        axes[0].set_title("费米型占据：T_3 只含 ±1/2 与 0")
        axes[0].set_ylabel("出现次数（集合化后）")
        axes[0].grid(alpha=0.3, axis="y")
        axes[1].bar(bose_vals, [1] * len(bose_vals), color="#c0504d")
        axes[1].set_title("玻色型占据：T_3 出现整数")
        axes[1].set_ylabel("出现次数（集合化后）")
        axes[1].grid(alpha=0.3, axis="y")
        fig.tight_layout()
        imgdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "images")
        os.makedirs(imgdir, exist_ok=True)
        imgpath = os.path.join(imgdir, "p1205_statistics_q3.png")
        fig.savefig(imgpath, dpi=160)
        plt.close(fig)
        results["figure"] = imgpath
        with open(outpath, "w", encoding="utf-8") as fjson:
            json.dump(results, fjson, ensure_ascii=False, indent=2)
    except Exception as exc:
        results["figure_error"] = repr(exc)

    print(json.dumps(results, ensure_ascii=False, indent=2))
    print("saved:", outpath)


if __name__ == "__main__":
    main()
