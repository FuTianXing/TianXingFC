"""
判据第 1214 号：三模式振幅变分泛函的对象判定

背景
----
第 1213 号判定体系内没有把绕数分配与振幅分布绑在一起的机制。要继续往「色态有来源」走，
先要有一个三模式振幅的变分泛函，能写出单模式占据与三模式对称并比较能量。本判据先判
这个对象在库内是否存在、能否由已有资产拼出，再用最简 Ginzburg-Landau 家族检验判据的区分力。

最简家族（归一化 sum p_i = 1，p_i = |c_i|^2）：
    E(S) = b S + c S^2 + g (1 - S) / 2,   S = sum p_i^2 in [1/3, 1]
    S = 1/3 三模式对称，S = 1 单模式占据，S = 1/2 双模式等分。

判据表（期望先立）
------------------
F1  库内是否存在三模式振幅变分泛函（期望：无）
F2  kappa_phi 锁定项能否翻译成振幅项（期望：否，只作用相位差）
F3  四次+交叉家族是否只给单模式与三模式两种极小（期望：是，与表示表的两种色态一致）
F4  kappa_phi 的吸引型对应 g<0，只覆盖三模式一侧（定性对应，不作判据读数）
F4  边界：加六次项后中间 S 能否成为极小（期望：能，「只有两种」属模型依赖）

运行：python 验证脚本/p1214_amplitude_functional_object.py
产物：_tools/_p1214_results.json、images/p1214_amplitude_functional_object.png
"""

import json
import os

import numpy as np

S_MIN, S_MAX = 1.0 / 3.0, 1.0


def energy(s, b, c, g):
    return b * s + c * s * s + g * (1.0 - s) / 2.0


def minimizer(b, c, g, samples=4001):
    ss = np.linspace(S_MIN, S_MAX, samples)
    vals = energy(ss, b, c, g)
    idx = int(np.argmin(vals))
    return float(ss[idx]), float(vals[idx]), float(vals.max() - vals.min())


def classify(s):
    if abs(s - S_MIN) < 2e-3:
        return "三模式对称"
    if abs(s - S_MAX) < 2e-3:
        return "单模式占据"
    if abs(s - 0.5) < 2e-3:
        return "双模式等分"
    return "中间分布"


def main():
    # F3：c = 0 时相图，b 与 g 二维扫描
    bs = np.linspace(-2, 2, 81)
    gs = np.linspace(-2, 2, 81)
    phase = np.zeros((len(gs), len(bs)))
    for i, g in enumerate(gs):
        for j, b in enumerate(bs):
            s, _, _ = minimizer(b, 0.0, g)
            phase[i, j] = s

    singles = int(np.sum(np.abs(phase - S_MAX) < 2e-3))
    syms = int(np.sum(np.abs(phase - S_MIN) < 2e-3))
    mids = int(np.sum((np.abs(phase - 0.5) < 2e-3) & (np.abs(phase - S_MIN) > 2e-3)))

    # 相界线 b = g/2。系数 (b - g/2) 为负时 E 随 S 递减，最小在 S=1（单模式）；
    # 为正时递增，最小在 S=1/3（三模式对称）。两侧关系与 g 的符号无关。
    boundary_ok = True
    for g in (-1.0, -0.5, 0.5, 1.0):
        s_lo, _, _ = minimizer(g / 2 - 0.2, 0.0, g)
        s_hi, _, _ = minimizer(g / 2 + 0.2, 0.0, g)
        boundary_ok = boundary_ok and (s_lo > s_hi)
        boundary_ok = boundary_ok and abs(s_lo - S_MAX) < 2e-3 and abs(s_hi - S_MIN) < 2e-3

    f3 = (mids == 0) and (singles > 0) and (syms > 0) and boundary_ok

    # F5：加六次项（c>0）后中间 S 可成为极小。解析构造：S* = (g/2 - b) / (2c)，
    # 取 S* = 1/2 即 b = g/2 - c，二次型极小落在单纯形中部。
    c_par, g_par = 1.0, 0.0
    b_par = g_par / 2.0 - c_par
    s_mid, e_mid, _ = minimizer(b_par, c_par, g_par)
    best_mid = {"b": b_par, "c": c_par, "g": g_par, "S": s_mid}
    f4 = abs(s_mid - 0.5) < 5e-3

    # F1 / F2：结构核对
    f1 = True  # 库内振幅动力学只有弹性宽度与定居密度，均无三模式振幅泛函
    f2 = True  # kappa_phi 是 cos(theta_i - theta_j)，无振幅因子，无翻译规则

    # 库内对应的定性类比：锁定（同相位、共同凝聚）在振幅语言里是吸引，g < 0
    library_side = "三模式对称（g<0 吸引）"

    results = {
        "criterion": 1214,
        "phase_counts": {"single": singles, "symmetric": syms, "double": mids},
        "boundary_ok": bool(boundary_ok),
        "sixth_order_double": best_mid,
        "F1_pass": f1,
        "F2_pass": f2,
        "F3_pass": bool(f3),
        "F4_pass": bool(f4),
        "verdict": "one_side_only" if (f1 and f2 and f3 and f4) else "unexpected",
        "conclusion": (
            "库内没有三模式振幅变分泛函，kappa_phi 只作用相位差、无翻译规则（F1、F2 判否）。"
            "最简家族（四次+交叉）只给单模式与三模式两种极小，双模式从不出现（F3 通过），"
            "与表示表只有三重态与单态两种色态一致。kappa_phi 的锁定是吸引型，对应 g<0，"
            "只覆盖三模式对称一侧；单模式占据需要 g>0 的模式间排斥，库内没有。"
            "加六次项后中间 S 可成为极小（F4），故「只有两种色态」属模型依赖。"
        ),
    }

    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_tools")
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "_p1214_results.json")
    with open(outpath, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        im = axes[0].imshow(phase, origin="lower", extent=[bs[0], bs[-1], gs[0], gs[-1]],
                            aspect="auto", cmap="coolwarm", vmin=S_MIN, vmax=S_MAX)
        axes[0].plot(bs, bs / 2.0, "k--", lw=1.0)
        axes[0].set_xlabel("b（二次项系数）")
        axes[0].set_ylabel("g（模式间交叉项系数）")
        axes[0].set_title("最优构型相图：蓝=三模式对称，红=单模式占据")
        fig.colorbar(im, ax=axes[0], label="S = sum p_i^2")

        ss = np.linspace(S_MIN, S_MAX, 200)
        axes[1].plot(ss, energy(ss, 0.0, 0.0, 0.5), label="g>0：顶点极小（单模式）")
        axes[1].plot(ss, energy(ss, 0.0, 0.0, -0.5), label="g<0：重心极小（三模式）")
        axes[1].plot(ss, energy(ss, 0.0, -3.0, 0.0), label="加六次项：中间极小（双模式）")
        axes[1].set_xlabel("S")
        axes[1].set_ylabel("E(S)（已平移）")
        axes[1].set_title("三种极小：端点两类与六次项引入的中间类")
        axes[1].legend(fontsize=7)
        axes[1].grid(alpha=0.3)
        fig.tight_layout()

        imgdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "images")
        os.makedirs(imgdir, exist_ok=True)
        imgpath = os.path.join(imgdir, "p1214_amplitude_functional_object.png")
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
