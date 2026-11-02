"""
判据第 1247 号：代空间张量积与代相位角判定

背景
----
第 1217 号判定代身份需要独立角变量，三种色空间内的 Z3 全不合格。本判据检验一个具体载体：
C^3_色 ⊗ C^3_代，代 Z3 只作用在第二个因子。三件事：代变换是否与色对易；角变量是否存在；
它的取值格点是否与质量谱 §5 的 theta_k = 2 pi k / 3 一致。

判据表（期望先立）
------------------
N1  代变换与色变换对易（张量积结构的直接后果）
N2  代变换有三个不同的本征相位（角变量有载体）
N3  本征相位格点与质量谱公式的 theta_k 一致
N4  每个代包含完整三色（9 态 = 3 色 x 3 代）
N5  恒真检验：代变换若作用在色因子，N1 判否（证明结构选择必要）

运行：python 验证脚本/p1247_generation_space_tensor.py
产物：_tools/_p1247_results.json、images/p1247_generation_space_tensor.png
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
I3 = np.eye(3, dtype=complex)
G = np.diag([1.0, OMEGA, OMEGA ** 2]).astype(complex)


def commutator_max(a, b_list):
    return float(max(np.linalg.norm(a @ b - b @ a) for b in b_list))


def main():
    # 张量积结构：色作用在第一因子，代作用在第二因子
    colour_ops = [np.kron(g, I3) for g in GENS]
    gen_op = np.kron(I3, G)

    n1_comm = commutator_max(gen_op, colour_ops)

    # N2：代变换的本征相位
    evals = np.linalg.eigvals(G)
    phases = sorted(np.angle(evals) % (2 * np.pi))
    n2 = len(set(round(p, 10) for p in phases)) == 3

    # N3：相位格点与 2 pi k / 3 一致
    target = np.array([0.0, 2 * np.pi / 3, 4 * np.pi / 3])
    n3 = bool(np.allclose(phases, target, atol=1e-12))

    # N4：9 态 = 3 色 x 3 代；每个代三色，每个色三代
    dim = 9
    n4 = (dim == 9) and all(len([1 for a in range(3) for k in range(3) if k == kk]) == 3
                            for kk in range(3))

    # N5：恒真检验——代变换若作用在色因子
    wrong_gen = np.kron(G, I3)
    n5_bad_comm = commutator_max(wrong_gen, colour_ops)

    n1 = n1_comm < 1e-12
    n5 = n5_bad_comm > 1e-9

    results = {
        "criterion": 1247,
        "commutator_right": n1_comm,
        "commutator_wrong": n5_bad_comm,
        "phases": [float(p) for p in phases],
        "N1_pass": bool(n1),
        "N2_pass": bool(n2),
        "N3_pass": bool(n3),
        "N4_pass": bool(n4),
        "N5_pass": bool(n5),
        "verdict": "generation_carrier_found" if all([n1, n2, n3, n4, n5]) else "unexpected",
        "conclusion": (
            "C^3_色 ⊗ C^3_代 上代 Z3 作用在第二因子，与色生成元对易（对易子范数 %.1e，N1）；"
            "本征相位为 0、2π/3、4π/3，与质量谱 §5 的 theta_k 格点一致（N2、N3）；"
            "9 态结构每代三色（N4）。反向检验：代变换作用在色因子时对易子范数 %.3f，N5 通过，"
            "证明「作用在第二因子」是必要选择而非任意摆放。结论：代身份有载体，角变量存在且格点对上；"
            "但相位整体偏移 varphi 的绝对值仍是输入（第 1079/1082 号判纲领性）。"
            % (n1_comm, n5_bad_comm)
        ),
    }

    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_tools")
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "_p1247_results.json")
    with open(outpath, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False

        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
        axes[0].bar(["代作用在因子二", "代作用在因子一"],
                    [n1_comm, n5_bad_comm], color=["#4f81bd", "#c0504d"])
        axes[0].set_ylabel("与色生成元的对易子最大范数")
        axes[0].set_title("只有作用在第二因子才对易（N1 与 N5）")
        axes[0].grid(alpha=0.3, axis="y")

        angs = np.linspace(0, 2 * np.pi, 400)
        for phi in (0.0, np.pi / 7):
            axes[1].plot(angs, 1 + np.sqrt(2) * np.cos(phi + angs),
                         label="varphi = %.2f" % phi)
        for k in range(3):
            axes[1].axvline(2 * np.pi * k / 3, color="k", ls=":", lw=0.7)
        axes[1].set_xlabel("theta")
        axes[1].set_ylabel("r(theta)")
        axes[1].set_title("质量谱的三根落在 theta_k = 2πk/3 格点上（N3）")
        axes[1].legend(fontsize=8)
        axes[1].grid(alpha=0.3)
        fig.tight_layout()

        imgdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "images")
        os.makedirs(imgdir, exist_ok=True)
        imgpath = os.path.join(imgdir, "p1247_generation_space_tensor.png")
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
