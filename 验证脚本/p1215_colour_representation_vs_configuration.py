"""
判据第 1215 号：色态是表示分配还是构型选择

背景
----
第 1214 号用 E(S) = bS + cS^2 + g(1-S)/2，S = sum |c_i|^4，给出单模式与三模式对称的相图，
并据此判「库内缺排斥项」。本轮检查这个判据的前提：S 是否 SU(3) 不变。若不不变，
相图的选择是人造的；而 SU(3) 不变泛函在不可约表示 C^3 上只能给常数，给不出选择。

同时核对「色单态」一词的两个用法：
  严格表示论：色单态 = 平凡表示（维数 1），单粒子住 C^1（轻子 (1,2)）；
  宽松用法：色单态 = 等模叠加 (|X>+|Y>+|Z>)/sqrt3，仍是 C^3 的向量。

判据表（期望先立）
------------------
G1  等模叠加在 SU(3) 下不是不变的（随机 U 作用后偏离）
G2  等模叠加的色荷期望不为零（T^1、T^4、T^6 给 1/3）
G3  C^3 不可约：C_2 = (4/3) I，任何 SU(3) 不变泛函在球面上为常数
G4  第 1214 号的 S = sum |c_i|^4 破坏 SU(3)：随机 U 下方差非零
G5  结论：色态是表示分配（住不住 C^3），不是 C^3 内的构型选择

运行：python 验证脚本/p1215_colour_representation_vs_configuration.py
产物：_tools/_p1215_results.json、images/p1215_colour_representation_vs_configuration.png
"""

import json
import os

import numpy as np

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


def random_su3(rng):
    """用 Gell-Mann 生成元指数化后 QR 正交化，得到 SU(3) 元素。"""
    coeff = rng.normal(size=8)
    h = sum(c * g for c, g in zip(coeff, GENS))
    u = np.eye(3, dtype=complex)
    term = np.eye(3, dtype=complex)
    for k in range(1, 14):
        term = term @ (1j * h) / k
        u = u + term
    q, r = np.linalg.qr(u)
    d = np.diag(r)
    phase = d / np.abs(d)
    return q * phase.conj()


def main():
    rng = np.random.default_rng(1215)
    singlet = np.ones(3, dtype=complex) / np.sqrt(3.0)

    # G1：等模叠加是否 SU(3) 不变
    devs = []
    for _ in range(200):
        u = random_su3(rng)
        devs.append(float(np.linalg.norm(u @ singlet - singlet)))
    g1 = min(devs) > 1e-3  # 不是对某些 U 恰好不变

    # G2：色荷期望
    charges = [float(np.real(np.vdot(singlet, g @ singlet))) for g in GENS]
    g2 = max(abs(q) for q in charges) > 1e-3  # 非零：等模叠加不是无色

    # G3：Casimir 与不可约性
    casimir = sum(g @ g for g in GENS)
    g3 = bool(np.allclose(casimir, (4.0 / 3.0) * np.eye(3), atol=1e-12))

    # G4：S = sum |c_i|^4 是否 SU(3) 不变
    def s4(v):
        return float(np.sum(np.abs(v) ** 4))

    s_vals = []
    for _ in range(500):
        u = random_su3(rng)
        s_vals.append(s4(u @ singlet))
    g4 = float(np.std(s_vals)) > 1e-3

    g5 = g1 and g2 and g3 and g4

    results = {
        "criterion": 1215,
        "G1_pass": bool(g1),
        "G2_pass": bool(g2),
        "G3_pass": bool(g3),
        "G4_pass": bool(g4),
        "G5_pass": bool(g5),
        "singlet_dev_min": float(np.min(devs)),
        "singlet_dev_max": float(np.max(devs)),
        "colour_charge_max": float(max(abs(q) for q in charges)),
        "casimir_diag": [float(np.real(casimir[i, i])) for i in range(3)],
        "s4_mean": float(np.mean(s_vals)),
        "s4_std": float(np.std(s_vals)),
        "s4_min": float(np.min(s_vals)),
        "s4_max": float(np.max(s_vals)),
        "verdict": "representation_assignment" if g5 else "unexpected",
        "conclusion": (
            "等模叠加 (1,1,1)/sqrt3 在 SU(3) 下不是不变的（偏离最大 %.3g），色荷期望也不为零（T^1、T^4、T^6 均给 1/3）；"
            "C^3 不可约，Casimir = (4/3)I，任何 SU(3) 不变泛函在球面上为常数，给不出构型选择。"
            "第 1214 号使用的 S = sum|c_i|^4 在随机 SU(3) 下方差非零，破坏色规范对称性，"
            "其相图的选择是人造的。结论：色态是表示分配（住不住 C^3），不是 C^3 内的构型选择。"
            % float(np.max(devs))
        ),
    }

    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_tools")
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "_p1215_results.json")
    with open(outpath, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False

        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
        axes[0].hist(devs, bins=30, color="#4f81bd")
        axes[0].set_xlabel("|| U |singlet> - |singlet> ||")
        axes[0].set_ylabel("计数")
        axes[0].set_title("等模叠加在随机 SU(3) 下偏离（G1）")
        axes[0].grid(alpha=0.3)

        axes[1].hist(s_vals, bins=30, color="#c0504d")
        axes[1].set_xlabel("S = sum |c_i|^4")
        axes[1].set_ylabel("计数")
        axes[1].set_title("第 1214 号判据量在随机 SU(3) 下变化（G4）")
        axes[1].grid(alpha=0.3)
        fig.tight_layout()

        imgdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "images")
        os.makedirs(imgdir, exist_ok=True)
        imgpath = os.path.join(imgdir, "p1215_colour_representation_vs_configuration.png")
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
