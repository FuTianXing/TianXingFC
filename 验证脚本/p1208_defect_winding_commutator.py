"""
判据第 1208 号：缺陷同源的判据层次——局域缺陷与全局绕数不对易

背景
----
第 1207 号把三分量方案的表示层判据面做齐（Q1 至 Q5）。上一轮推荐用「缺陷算符的
联合本征态」判同源。本脚本检验这个判据形式是否成立：局域缺陷算符改变绕数，与绕数
算符不对易；若不对易，联合本征态不存在，同源须改用渐近绕数判据。

判据表（期望值先立）
--------------------
R1  局域升降算符 D（连接 n 与 n+1）与 W0 的对易子范数非零
R2  缺陷叠加态 (|0>+|1>)/sqrt2 的 <W0> = 0.5，方差 0.25（非整数、不确定）
R3  恒真对照：W0^2 与 W0 对易，范数 0
R4  对照：绕数本征态 |0> 的 <W0> = 0、方差 0（整数、确定）
R5  判据层次结论：联合本征态不可行，缺陷的拓扑荷须读渐近绕数

可逆性：判据稳健（有限维代数，无采样）。

运行：python 验证脚本/p1208_defect_winding_commutator.py
产物：_tools/_p1208_results.json、images/p1208_defect_winding_commutator.png
"""

import json
import os
import numpy as np


def main():
    N = 6
    ns = np.arange(-N, N + 1)
    dim = len(ns)
    W0 = np.diag(ns.astype(float))
    idx0 = int(np.where(ns == 0)[0][0])
    idx1 = int(np.where(ns == 1)[0][0])

    D = np.zeros((dim, dim))
    D[idx0, idx1] = 1.0
    D[idx1, idx0] = 1.0

    comm_D = np.linalg.norm(D @ W0 - W0 @ D)
    G = W0 @ W0
    comm_G = np.linalg.norm(G @ W0 - W0 @ G)

    psi = np.zeros(dim)
    psi[idx0] = 1 / np.sqrt(2)
    psi[idx1] = 1 / np.sqrt(2)
    exp_W = float(psi @ W0 @ psi)
    var_W = float(psi @ (W0 @ W0) @ psi - exp_W ** 2)

    phi = np.zeros(dim)
    phi[idx0] = 1.0
    exp_phi = float(phi @ W0 @ phi)
    var_phi = float(phi @ (W0 @ W0) @ phi - exp_phi ** 2)

    results = {
        "criterion": 1208,
        "dim": dim,
        "R1_commutator_local_vs_W0": comm_D,
        "R1_pass": bool(comm_D > 1e-6),
        "R2_defect_overlap_expectation": exp_W,
        "R2_defect_overlap_variance": var_W,
        "R2_pass": bool(abs(exp_W - 0.5) < 1e-12 and abs(var_W - 0.25) < 1e-12),
        "R3_commutator_global": comm_G,
        "R3_pass": bool(comm_G < 1e-10),
        "R4_eigenstate_expectation": exp_phi,
        "R4_eigenstate_variance": var_phi,
        "R4_pass": bool(abs(exp_phi) < 1e-12 and abs(var_phi) < 1e-12),
    }
    results["R5_conclusion"] = (
        "局域缺陷算符与绕数不对易（R1），缺陷叠加态的绕数非整数且不确定（R2），"
        "而全局算符与绕数对易（R3）、绕数本征态确定（R4）。故「联合本征态」不是同源的合法判据形式："
        "缺陷的拓扑荷须读渐近边界绕数，不读缺陷算符的本征值。"
    )
    results["verdict"] = "joint_eigenstate_invalid" if (results["R1_pass"] and results["R2_pass"] and results["R3_pass"] and results["R4_pass"]) else "undetermined"

    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_tools")
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "_p1208_results.json")
    with open(outpath, "w", encoding="utf-8") as fjson:
        json.dump(results, fjson, ensure_ascii=False, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
        axes[0].bar(["局域 D", "全局 W0^2"], [comm_D, comm_G], color=["#c0504d", "#4f81bd"])
        axes[0].set_ylabel("与 W0 的对易子范数")
        axes[0].set_title("局域缺陷改变绕数，全局量不对易")
        axes[0].grid(alpha=0.3, axis="y")
        theta = np.linspace(0, np.pi / 2, 121)
        expv = [np.sin(t) ** 2 for t in theta]
        axes[1].plot(theta / (np.pi / 2), expv, lw=1.6, color="#4f81bd")
        axes[1].scatter([0.0, 0.5, 1.0], [0.0, 0.5, 1.0], color="#c0504d", zorder=3)
        axes[1].set_xlabel("叠加权重 s")
        axes[1].set_ylabel("<W0>")
        axes[1].set_title("缺陷叠加态：绕数期望值连续，不量子化")
        axes[1].grid(alpha=0.3)
        fig.tight_layout()
        imgdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "images")
        os.makedirs(imgdir, exist_ok=True)
        imgpath = os.path.join(imgdir, "p1208_defect_winding_commutator.png")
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
