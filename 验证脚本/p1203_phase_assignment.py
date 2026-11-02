"""
判据第 1203 号：载体差异的相内/绝对判定

背景
----
第 1202 号表示构造说左手住双圆 C2、右手住单圆 C1。第 1062 号说手征标签是相属性：
两个真空各一套定义，壁是切换面。本判据检验：在 J -> -J 的另一个真空相中，C2 的
gamma_5 本征值是否翻转。若翻转，载体差异是相内分配；若不翻转，是绝对分配并与相属性冲突。

判据表（期望值先立）
--------------------
P1  theta=0（J=L_i）时 gamma_5 全部本征值为 -1
    期望：4 个本征值全为 -1，容差 1e-12
P2  theta=pi（J=-L_i）时 gamma_5 全部本征值为 +1
    期望：4 个本征值全为 +1，容差 1e-12
P3  theta=pi/2 时 gamma_5 本征值为 ±i，||gamma_5^2 - I|| = 2（不良定）
    期望：本征值实部 0、虚部 ±1；谱范数 2，容差 1e-10
P4  翻转判定：P1 与 P2 的本征值符号相反
    期望：成立；结论为载体差异是相内分配
P5  恒真检验：theta=pi/4 与 3pi/4 时 ||gamma_5^2 - I|| 严格介于 0 与 2 之间
    期望：sqrt(2) 附近，容差 1e-10

可逆性：判据稳健（四元数实表示的解析结构，数值只作确认）。

运行：python 验证脚本/p1203_phase_assignment.py
产物：_tools/_p1203_results.json、images/p1203_phase_assignment.png
"""

import json
import os
import numpy as np

I4 = np.eye(4)
LI = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]], dtype=float)
LJ = np.array([[0, 0, -1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, -1, 0, 0]], dtype=float)
LK = LI @ LJ


def gamma5(theta):
    j = LI * np.cos(theta) + LJ * np.sin(theta)
    return LI @ j


def spec_norm(m):
    return float(np.max(np.linalg.svd(m, compute_uv=False)))


def main():
    thetas = [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi]
    rows = []
    results = {"criterion": 1203, "rows": rows}

    for th in thetas:
        g = gamma5(th)
        ev = np.linalg.eigvals(g)
        g2 = g @ g
        norm = spec_norm(g2 - I4)
        rows.append({
            "theta_over_pi": th / np.pi,
            "eig_real": [float(x.real) for x in ev],
            "eig_imag": [float(x.imag) for x in ev],
            "max_abs_imag": float(np.max(np.abs(ev.imag))),
            "norm_g2_minus_I": norm,
        })

    ev0 = np.array([complex(r, i) for r, i in zip(rows[0]["eig_real"], rows[0]["eig_imag"])])
    evpi = np.array([complex(r, i) for r, i in zip(rows[4]["eig_real"], rows[4]["eig_imag"])])
    g2_mid = gamma5(np.pi / 2) @ gamma5(np.pi / 2)
    ev_mid = np.linalg.eigvals(gamma5(np.pi / 2))

    results["P1_all_minus_one"] = bool(np.all(np.abs(ev0 + 1) < 1e-12))
    results["P2_all_plus_one"] = bool(np.all(np.abs(evpi - 1) < 1e-12))
    results["P3_mid_imag_and_norm2"] = bool(
        np.all(np.abs(ev_mid.real) < 1e-12)
        and np.all(np.abs(np.abs(ev_mid.imag) - 1) < 1e-12)
        and abs(spec_norm(g2_mid - I4) - 2.0) < 1e-10
    )
    results["P4_sign_flip"] = bool(np.all(np.sign(ev0.real) == -1) and np.all(np.sign(evpi.real) == 1))
    results["P5_intermediate"] = bool(
        abs(rows[1]["norm_g2_minus_I"] - np.sqrt(2)) < 1e-10
        and abs(rows[3]["norm_g2_minus_I"] - np.sqrt(2)) < 1e-10
        and rows[1]["norm_g2_minus_I"] < 2.0
        and rows[3]["norm_g2_minus_I"] < 2.0
    )

    results["verdict"] = "phase_internal" if results["P4_sign_flip"] else "absolute"
    results["conclusion"] = (
        "载体差异为相内分配：C2 的手征标签随相翻转（-1 -> +1），"
        "「双圆=左手」只在 theta=0 相成立；必须加相内限定，与相属性并立。"
        if results["P4_sign_flip"]
        else "载体差异为绝对分配：与相属性冲突，须裁。"
    )

    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_tools")
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "_p1203_results.json")
    with open(outpath, "w", encoding="utf-8") as fjson:
        json.dump(results, fjson, ensure_ascii=False, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
        th_grid = np.linspace(0, np.pi, 241)
        eig_plus = []
        eig_minus = []
        norms = []
        for th in th_grid:
            ev = np.linalg.eigvals(gamma5(th))
            ev = sorted(ev, key=lambda z: (z.imag, z.real))
            eig_plus.append(ev[-1])
            eig_minus.append(ev[0])
            norms.append(spec_norm(gamma5(th) @ gamma5(th) - I4))
        axes[0].plot([z.real for z in eig_plus], [z.imag for z in eig_plus], lw=1.6, label="本征值 +")
        axes[0].plot([z.real for z in eig_minus], [z.imag for z in eig_minus], lw=1.6, label="本征值 -")
        axes[0].set_xlabel("Re")
        axes[0].set_ylabel("Im")
        axes[0].set_title("gamma_5 本征值随相的翻转（-1 到 +1）")
        axes[0].legend(frameon=False)
        axes[0].grid(alpha=0.3)
        axes[1].plot(th_grid / np.pi, norms, lw=1.6, color="#c0504d")
        axes[1].set_xlabel("theta / pi")
        axes[1].set_ylabel("||gamma_5^2 - I||")
        axes[1].set_title("手征良定度：相内为 0，壁心为 2")
        axes[1].grid(alpha=0.3)
        fig.tight_layout()
        imgdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "images")
        os.makedirs(imgdir, exist_ok=True)
        imgpath = os.path.join(imgdir, "p1203_phase_assignment.png")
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
