"""
判据第 1217 号：三代的表示复制来源判定

背景
----
质量谱方案把代际归因于公设 2 三类等价方向的 Z3 轮换 |X> -> |Y> -> |Z> -> |X>。
但该轮换是置换矩阵，属于 SU(3)。第 1215 号已判色态是表示分配（住不住 C^3），
本判据问：同一个 C^3 能否同时承载色与代。

物理要求：代变换必须与色变换对易，否则「换一代」会改变色，与「每代都有完整三色」矛盾。

三个候选 Z3：
  P  置换矩阵（质量谱方案所用）
  D  对角 diag(1, w, w^2)
  C  中心 w*I

判据表（期望先立）
------------------
J1  置换 P 与色生成元不对易（P 是色变换）
J2  对角 D 与色生成元不对易
J3  中心 C 与色生成元对易，但只给整体相位，三代同态
J4  代变换须与色对易：仅 C 合格，而 C 给不出三代
J5  结论：代需独立因子，不能由色空间的三给出

运行：python 验证脚本/p1217_generation_replication_source.py
产物：_tools/_p1217_results.json、images/p1217_generation_replication_source.png
"""

import json
import os

import numpy as np

OMEGA = np.exp(2j * np.pi / 3)

LAMBDAS = [
    np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]]),
    np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]]),
    np.array([[1, 0, 0], [0, -1, 0], [0, 0, 0]]),
    np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]]),
    np.array([[0, 0, -1j], [0, 0, 0], [1j, 0, 0]]),
    np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]]),
    np.array([[0, 0, 0], [0, 0, -1j], [0, 1j, 0]]),
    np.array([[1, 0, 0], [0, 1, 0], [0, 0, -2]]) / np.sqrt(3.0),
]
GENS = [lam / 2.0 for lam in LAMBDAS]

P = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=complex)  # |X>->|Y>->|Z>
D = np.diag([1.0, OMEGA, OMEGA ** 2]).astype(complex)
C = OMEGA * np.eye(3, dtype=complex)


def max_commutator_norm(a):
    return float(max(np.linalg.norm(a @ g - g @ a) for g in GENS))


def main():
    j1 = max_commutator_norm(P) > 1e-9
    j2 = max_commutator_norm(D) > 1e-9
    j3_commutes = max_commutator_norm(C) < 1e-12
    # C 作用只给整体相位：C|x> 与 |x> 只差常数
    x = np.array([1.0, 0.0, 0.0], dtype=complex)
    j3_same_state = bool(np.allclose(C @ x, OMEGA * x, atol=1e-12))
    j3 = bool(j3_commutes and j3_same_state)

    # 置换给出的三个「代」是三个色基矢
    orbit = np.array([np.linalg.matrix_power(P, k) @ x for k in range(3)])
    probs = np.abs(orbit) ** 2
    # 每行恰有一个 1，即为某个色基矢，顺序无关
    j4_orbit_is_colour_basis = bool(
        np.all(np.isclose(np.sum(probs, axis=1), 1.0))
        and np.all(np.isclose(np.max(probs, axis=1), 1.0))
    )

    # 代变换与色对易是物理要求；满足者只有 C，而 C 不给三代
    commuting_candidates = {"P": max_commutator_norm(P), "D": max_commutator_norm(D),
                            "C": max_commutator_norm(C)}
    only_centre_commutes = (
        commuting_candidates["P"] > 1e-9
        and commuting_candidates["D"] > 1e-9
        and commuting_candidates["C"] < 1e-12
    )
    j4 = bool(only_centre_commutes and j3_same_state)
    j5 = j1 and j2 and j3 and j4

    results = {
        "criterion": 1217,
        "commutator_max": commuting_candidates,
        "P_orbit_is_colour_basis": j4_orbit_is_colour_basis,
        "J1_pass": bool(j1),
        "J2_pass": bool(j2),
        "J3_pass": bool(j3),
        "J4_pass": bool(j4),
        "J5_pass": bool(j5),
        "verdict": "generation_needs_independent_factor" if j5 else "unexpected",
        "conclusion": (
            "置换 P 与色生成元不对易（最大对易子范数 %.3g），它本身是色变换：P^k|X> 给出三个色基矢，"
            "不是三个代。对角 D 同样不对易。与色对易的 Z3 只有中心 w*I，但它只给整体相位，"
            "三代会是同一个态。代变换与色对易是「每代都有完整三色」的必要条件，"
            "故代不能由色空间的三给出，需要独立的代因子；代结构在体系内仍是输入。"
            % commuting_candidates["P"]
        ),
    }

    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_tools")
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "_p1217_results.json")
    with open(outpath, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False

        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
        names = list(commuting_candidates.keys())
        vals = [commuting_candidates[k] for k in names]
        axes[0].bar(names, vals, color=["#c0504d", "#c0504d", "#4f81bd"])
        axes[0].set_ylabel("与色生成元对易子的最大范数")
        axes[0].set_title("只有中心与色对易，但它给不出三代")
        axes[0].grid(alpha=0.3, axis="y")

        for k in range(3):
            v = np.abs(np.linalg.matrix_power(P, k) @ x) ** 2
            axes[1].plot([1, 2, 3], v, marker="o", label="P^%d|X>" % k)
        axes[1].set_xticks([1, 2, 3])
        axes[1].set_xticklabels(["X", "Y", "Z"])
        axes[1].set_ylabel("占据概率")
        axes[1].set_title("置换轨道是三个色基矢，不是三个代")
        axes[1].legend(fontsize=8)
        axes[1].grid(alpha=0.3)
        fig.tight_layout()

        imgdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "images")
        os.makedirs(imgdir, exist_ok=True)
        imgpath = os.path.join(imgdir, "p1217_generation_replication_source.png")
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
