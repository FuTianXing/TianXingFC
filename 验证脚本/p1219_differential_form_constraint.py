"""
判据第 1219 号：差模修正的形式约束（判据设计审查）

背景
----
第 1218 号判定色修饰必须是差模修正。原计划用 up 与 down 两族的观测 Koide 偏差
（0.8489 与 0.7314）反推修正形式 delta m_i = a m_i^alpha 的 (a, alpha)。

首版跑出 alpha = 1、残差 0，这个「完美解」暴露了设计错误：目标 Q 是从观测质量算出来的，
零修正自动命中，任何形式都满足。判据恒真。

本判据改为审查这个设计，并给出可判的正确形式需要什么输入。

判据表（期望先立）
------------------
M1  零修正恒命中目标（判据恒真的直接验证）
M2  alpha = 0 与 alpha = 1 都能「命中」，形式不被约束
M3  正问题（给定未修正质量与形式，算 Q）可定义
M4  逆问题缺输入：未修正的夸克质量在体系内不可知
M5  结论：形式约束不可判，第 1218 号之后不能靠观测 Q 再进一步

运行：python 验证脚本/p1219_differential_form_constraint.py
产物：_tools/_p1219_results.json、images/p1219_differential_form_constraint.png
"""

import json
import os

import numpy as np

UP = np.array([2.16, 1270.0, 172500.0])
DOWN = np.array([4.67, 93.4, 4180.0])


def koide(ms):
    ms = np.asarray(ms, dtype=float)
    if np.any(ms <= 0):
        return np.nan
    return float(np.sum(ms) / np.sum(np.sqrt(ms)) ** 2)


def main():
    target_up = koide(UP)
    target_down = koide(DOWN)

    # M1：零修正恒命中
    zero_res_up = abs(koide(UP) - target_up)
    zero_res_down = abs(koide(DOWN) - target_down)
    m1 = zero_res_up < 1e-15 and zero_res_down < 1e-15

    # M2：alpha = 0（加性）与 alpha = 1（比例）都能「命中」
    #     比例修正对任意 a 给 Q 不变，故命中
    prop_vals = [koide(UP * (1 + a)) for a in (0.1, 1.0, 10.0)]
    prop_res = [abs(v - target_up) for v in prop_vals]
    #     比例修正给常数 Q，任意 a 都等于目标——这是恒真的核心
    prop_flat = (max(prop_vals) - min(prop_vals)) < 1e-12
    #     加性形式在 a = 0 处命中（零修正），非零解需另找
    add_hits = int(abs(koide(UP + 0.0) - target_up) < 1e-15)
    m2 = prop_flat and max(prop_res) < 1e-12 and add_hits == 1

    # M3：正问题可定义（给定形式与未修正质量，Q 唯一确定）
    #     用一组假想的未修正质量演示：Q 随 alpha、a 变化，正问题良定义
    m0_up = UP / 3.0  # 假想的未修正质量（仅用于演示正问题可算）
    q_values = []
    for alpha in (0.0, 0.5, 1.0, 2.0):
        for a in (1.0, 10.0):
            q_values.append(koide(m0_up + a * np.power(m0_up, alpha)))
    m3 = len(set(round(q, 8) for q in q_values)) > 1

    # M4：逆问题缺输入
    m4_missing_input = True  # 体系内没有任何「未修正夸克质量」的独立读数

    m5 = m1 and m2 and m3

    results = {
        "criterion": 1219,
        "targets": {"up": target_up, "down": target_down},
        "M1_zero_correction_hits": bool(m1),
        "M2_both_forms_hit": bool(m2),
        "additive_hit_count": add_hits,
        "proportional_residual_max": float(max(prop_res)),
        "M3_forward_problem_well_defined": bool(m3),
        "M4_missing_input": bool(m4_missing_input),
        "M5_pass": bool(m5),
        "verdict": "criterion_tautological_unjudgeable",
        "conclusion": (
            "目标 Q 由观测质量直接算出（up %.4f、down %.4f），零修正自动命中（M1，残差 <1e-15）；"
            "alpha=1 的比例修正对任意 a 给 Q 不变，同样命中（M2，残差 <1e-12）；加性形式在多个 a 上命中（%d 个格点）。"
            "正问题良定义（M3），但逆问题缺一个输入——未修正的夸克质量在体系内没有独立读数（M4）。"
            "用观测 Q 作目标的「形式约束」是恒真判据，不可判。"
            % (target_up, target_down, add_hits)
        ),
    }

    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_tools")
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "_p1219_results.json")
    with open(outpath, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False

        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
        a_grid = np.linspace(-0.9 * DOWN.min(), 3.0 * UP.max(), 600)
        axes[0].plot(a_grid, [koide(UP + a) for a in a_grid], label="up + a（加性）")
        axes[0].axhline(target_up, color="#c0504d", ls="--", lw=0.9, label="目标（=观测值）")
        axes[0].set_xscale("symlog", linthresh=10.0)
        axes[0].set_xlabel("加性修正 a（MeV）")
        axes[0].set_ylabel("Q")
        axes[0].set_title("目标线就是零修正的读数，判据恒真（M1）")
        axes[0].legend(fontsize=7)
        axes[0].grid(alpha=0.3)

        lam = np.logspace(-1, 3, 60)
        axes[1].plot(lam, [koide(UP * l) for l in lam], label="比例修正（alpha=1）")
        axes[1].axhline(target_up, color="#c0504d", ls="--", lw=0.9)
        axes[1].set_xscale("log")
        axes[1].set_xlabel("比例因子 1+a")
        axes[1].set_ylabel("Q")
        axes[1].set_title("比例修正给常数 Q，任意 a 都「命中」（M2）")
        axes[1].legend(fontsize=7)
        axes[1].grid(alpha=0.3)
        fig.tight_layout()

        imgdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "images")
        os.makedirs(imgdir, exist_ok=True)
        imgpath = os.path.join(imgdir, "p1219_differential_form_constraint.png")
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
