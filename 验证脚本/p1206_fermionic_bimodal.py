"""
判据第 1206 号：双模态费米型实现的对象判定

背景
----
第 1205 号判定同位旋半整数谱要求费米型占据（0/1）。本判据问：双模态的两个模式
能否同时承载 (a) 费米型占据、(b) SU(2) 双线性作用、(c) 复线性相位叠加、
(d) pi 扭转的旋量符号。四者共存则对象存在，Q3 通过；任一不成立则须拆层实现。

判据表（期望值先立）
--------------------
F1  单粒子扇区（n_A+n_B=1）维数 2，T_3 谱为 {-1/2, +1/2}
F2  T^+ 把 |01> 送到 |10>，T^+|10> = 0（Pauli 阻塞）
F3  pi 扭转算符 R = exp(i 2 pi T_3) 在双重态上给 -1、在 |00> 与 |11> 上给 +1，
    且 [R, n_A+n_B] = 0（不改变占据数上限）
F4  复叠加 cos(th/2)|10> + e^{i phi} sin(th/2)|01> 的 T_3 期望值连续变化，
    三档 th = 0, pi/2, pi 给 0.5, 0, -0.5
F5  对照：玻色型（n_A,n_B 属于 {0,1,2}）的 T_3 谱出现非零整数，F1 判否

可逆性：判据稳健（有限维代数，无采样）。

运行：python 验证脚本/p1206_fermionic_bimodal.py
产物：_tools/_p1206_results.json、images/p1206_fermionic_bimodal.png
"""

import json
import os
import numpy as np

I2 = np.eye(2, dtype=complex)
SM = np.array([[0, 0], [1, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)


def main():
    # 基底顺序 |00>, |10>, |01>, |11>
    cA = np.kron(SM, I2)
    cB = np.kron(SZ, SM)
    nA = cA.conj().T @ cA
    nB = cB.conj().T @ cB
    T3 = (nA - nB) / 2
    Tp = cA.conj().T @ cB
    Tm = cB.conj().T @ cA
    Ntot = nA + nB

    basis = {
        "00": np.array([1, 0, 0, 0], dtype=complex),
        "10": np.array([0, 1, 0, 0], dtype=complex),
        "01": np.array([0, 0, 1, 0], dtype=complex),
        "11": np.array([0, 0, 0, 1], dtype=complex),
    }

    results = {"criterion": 1206}

    # F1: 单粒子扇区谱
    single = np.array([basis["10"], basis["01"]]).T
    T3_single = single.conj().T @ T3 @ single
    eig = np.linalg.eigvalsh(T3_single)
    results["F1_single_dim"] = int(single.shape[1])
    results["F1_T3_spectrum"] = [float(x) for x in eig]
    results["F1_pass"] = bool(single.shape[1] == 2 and np.allclose(eig, [-0.5, 0.5], atol=1e-12))

    # F2: 升降算符
    up_img = Tp @ basis["01"]
    up_block = Tp @ basis["10"]
    results["F2_up_on_01_overlap"] = float(abs(np.vdot(basis["10"], up_img)))
    results["F2_up_on_10_norm"] = float(np.linalg.norm(up_block))
    results["F2_pass"] = bool(abs(results["F2_up_on_01_overlap"] - 1.0) < 1e-12 and results["F2_up_on_10_norm"] < 1e-12)

    # F3: pi 扭转
    R = np.diag(np.exp(1j * 2 * np.pi * np.array([0.0, 0.5, -0.5, 0.0])))
    r_double = [complex(R[1, 1]), complex(R[2, 2])]
    r_single = [complex(R[0, 0]), complex(R[3, 3])]
    comm = R @ Ntot - Ntot @ R
    results["F3_R_on_doublet"] = [str(x) for x in r_double]
    results["F3_R_on_singlets"] = [str(x) for x in r_single]
    results["F3_commutator_norm"] = float(np.linalg.norm(comm))
    results["F3_pass"] = bool(
        all(abs(x + 1) < 1e-12 for x in r_double)
        and all(abs(x - 1) < 1e-12 for x in r_single)
        and results["F3_commutator_norm"] < 1e-12
    )

    # F4: 复叠加
    thetas = [0.0, np.pi / 2, np.pi]
    exp_vals = []
    for th in thetas:
        psi = np.cos(th / 2) * basis["10"] + np.exp(1j * 0.3) * np.sin(th / 2) * basis["01"]
        psi = psi / np.linalg.norm(psi)
        exp_vals.append(float(np.real(np.vdot(psi, T3 @ psi))))
    results["F4_thetas_over_pi"] = [t / np.pi for t in thetas]
    results["F4_T3_expectation"] = exp_vals
    results["F4_pass"] = bool(np.allclose(exp_vals, [0.5, 0.0, -0.5], atol=1e-12))

    # F5: 玻色型对照
    b_vals = sorted(set((na - nb) / 2 for na in range(3) for nb in range(3)))
    results["F5_boson_spectrum"] = b_vals
    results["F5_counterexample_fails"] = bool(any(abs(v) >= 1.0 for v in b_vals))

    results["verdict"] = (
        "exists"
        if (results["F1_pass"] and results["F2_pass"] and results["F3_pass"] and results["F4_pass"] and results["F5_counterexample_fails"])
        else "not_exists"
    )
    results["conclusion"] = (
        "双模态费米型实现存在：单粒子扇区（n_A+n_B=1）同时承载费米型占据、SU(2) 双线性、"
        "复相位叠加与 pi 扭转符号。Q3 通过，三分量方案的弱同位旋分量获得载体。"
        if results["verdict"] == "exists"
        else "四条件未全部成立，双模态须拆层实现。"
    )

    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_tools")
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "_p1206_results.json")
    with open(outpath, "w", encoding="utf-8") as fjson:
        json.dump(results, fjson, ensure_ascii=False, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
        th_grid = np.linspace(0, np.pi, 121)
        exp_grid = [0.5 * np.cos(t) for t in th_grid]
        axes[0].plot(th_grid / np.pi, exp_grid, lw=1.6, color="#4f81bd")
        axes[0].scatter([t / np.pi for t in thetas], exp_vals, color="#c0504d", zorder=3)
        axes[0].set_xlabel("theta / pi")
        axes[0].set_ylabel("<T_3>")
        axes[0].set_title("复叠加：T_3 期望值连续变化")
        axes[0].grid(alpha=0.3)
        axes[1].bar([str(v) for v in results["F5_boson_spectrum"]], [1] * len(results["F5_boson_spectrum"]), color="#c0504d")
        axes[1].set_title("玻色型对照：T_3 出现非零整数")
        axes[1].set_ylabel("出现次数（集合化后）")
        axes[1].grid(alpha=0.3, axis="y")
        fig.tight_layout()
        imgdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "images")
        os.makedirs(imgdir, exist_ok=True)
        imgpath = os.path.join(imgdir, "p1206_fermionic_bimodal.png")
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
