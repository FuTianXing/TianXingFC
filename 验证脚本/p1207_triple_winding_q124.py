"""
判据第 1207 号：三分量绕数向量的 Q1、Q2、Q4 判定

背景
----
第 1204 号提案三分量绕数向量 (W0, W3, W2)，第 1206 号判 Q3（弱同位旋）通过。
本脚本执行剩余三条：Q1（三谱整数）、Q2（色指标与 triality）、Q4（交叉响应为零）。

判据表（期望值先立）
--------------------
Q1a  W0 截断谱为整数（{-3,...,3}）
Q1b  W3 谱为整数（{0,1,2}）
Q1c  W2 谱为整数（{-1,+1}）
Q2a  中心 Z3 在 C3 上给整体相位 omega，三重态 triality = 1
Q2b  色指标置换 P 满足 P^-1 W3 P = (W3 + 1) mod 3
Q4a  三个分量作用在不同张量因子上，两两对易（对易子范数 0）
Q4b  恒真检验：把 W2 改放到 C3 上（W2'），[W3, W2'] 非零

可逆性：判据稳健（有限维代数，无采样）。

运行：python 验证脚本/p1207_triple_winding_q124.py
产物：_tools/_p1207_results.json、images/p1207_triple_winding_q124.png
"""

import json
import os
import numpy as np

OMEGA = np.exp(2j * np.pi / 3)


def main():
    results = {"criterion": 1207}

    # Q1: 三谱
    W0 = np.diag(np.arange(-3, 4, dtype=float))
    W3 = np.diag([0.0, 1.0, 2.0])
    W2 = np.diag([1.0, -1.0])
    spec0 = np.linalg.eigvalsh(W0)
    spec3 = np.linalg.eigvalsh(W3)
    spec2 = np.linalg.eigvalsh(W2)
    results["Q1a_W0_spectrum"] = [int(x) for x in spec0]
    results["Q1b_W3_spectrum"] = [int(x) for x in spec3]
    results["Q1c_W2_spectrum"] = [int(x) for x in spec2]
    results["Q1a_pass"] = bool(np.all(np.abs(spec0 - np.round(spec0)) < 1e-12))
    results["Q1b_pass"] = bool(np.all(np.abs(spec3 - np.round(spec3)) < 1e-12))
    results["Q1c_pass"] = bool(np.all(np.abs(spec2 - np.round(spec2)) < 1e-12))

    # Q2a: 中心 Z3 给整体相位 omega
    Zc = OMEGA * np.eye(3)
    results["Q2a_center_phase"] = str(np.round(Zc[0, 0], 12))
    results["Q2a_pass"] = bool(abs(Zc[0, 0] - OMEGA) < 1e-12 and abs(OMEGA ** 3 - 1) < 1e-12 and abs(OMEGA - 1) > 1e-6)

    # Q2b: 置换循环 W3
    P = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=float)
    W3_shift = (W3 + np.eye(3)) % 3
    conj = np.linalg.inv(P) @ W3 @ P
    results["Q2b_shifted_target"] = W3_shift.tolist()
    results["Q2b_conjugated"] = np.round(conj, 12).tolist()
    results["Q2b_pass"] = bool(np.allclose(conj, W3_shift, atol=1e-12))

    # Q4a: 不同张量因子的两两对易
    d0, d3, d2 = W0.shape[0], W3.shape[0], W2.shape[0]
    A0 = np.kron(np.kron(W0, np.eye(d3)), np.eye(d2))
    A3 = np.kron(np.kron(np.eye(d0), W3), np.eye(d2))
    A2 = np.kron(np.kron(np.eye(d0), np.eye(d3)), W2)
    c03 = np.linalg.norm(A0 @ A3 - A3 @ A0)
    c02 = np.linalg.norm(A0 @ A2 - A2 @ A0)
    c32 = np.linalg.norm(A3 @ A2 - A2 @ A3)
    results["Q4a_commutator_norms"] = [float(c03), float(c02), float(c32)]
    results["Q4a_pass"] = bool(c03 < 1e-10 and c02 < 1e-10 and c32 < 1e-10)

    # Q4b: 恒真检验，把非对角的色置换 P 放到同一因子（C3）上
    W2p = P
    c3p = np.linalg.norm(W3 @ W2p - W2p @ W3)
    results["Q4b_cross_commutator_norm"] = float(c3p)
    results["Q4b_counterexample_fails"] = bool(c3p > 1e-6)

    q1 = results["Q1a_pass"] and results["Q1b_pass"] and results["Q1c_pass"]
    q2 = results["Q2a_pass"] and results["Q2b_pass"]
    q4 = results["Q4a_pass"] and results["Q4b_counterexample_fails"]
    results["Q1_pass"] = bool(q1)
    results["Q2_pass"] = bool(q2)
    results["Q4_pass"] = bool(q4)
    results["verdict"] = "pass" if (q1 and q2 and q4) else "fail"
    results["conclusion"] = (
        "Q1、Q2、Q4 全部通过：三谱整数、中心 Z3 给三重态 triality 1、色指标置换循环 W3、"
        "三分量两两对易且恒真检验有区分力。三分量方案判据面齐（Q1 至 Q4），可进入激发形态对接。"
        if results["verdict"] == "pass"
        else "至少一条未通过，三分量方案须修正。"
    )
    results["note"] = (
        "W3 是色指标（标记三个基矢），不是 triality；triality 是表示层属性，由中心 Z3 给整体相位 omega。"
        "第 1204 号把 W3 mod 3 直接称作 triality，本轮修正为色指标。"
    )

    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_tools")
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "_p1207_results.json")
    with open(outpath, "w", encoding="utf-8") as fjson:
        json.dump(results, fjson, ensure_ascii=False, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
        axes[0].bar([str(v) for v in results["Q4a_commutator_norms"]], results["Q4a_commutator_norms"], color="#4f81bd")
        axes[0].set_xticks(range(3))
        axes[0].set_xticklabels(["[W0,W3]", "[W0,W2]", "[W3,W2]"])
        axes[0].set_title("Q4a：不同因子的对易子为零")
        axes[0].set_ylabel("范数")
        axes[0].grid(alpha=0.3, axis="y")
        axes[1].bar(["同因子 [W3,W2']"], [results["Q4b_cross_commutator_norm"]], color="#c0504d")
        axes[1].set_title("Q4b：恒真检验（改放同因子后非零）")
        axes[1].set_ylabel("范数")
        axes[1].grid(alpha=0.3, axis="y")
        fig.tight_layout()
        imgdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "images")
        os.makedirs(imgdir, exist_ok=True)
        imgpath = os.path.join(imgdir, "p1207_triple_winding_q124.png")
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
