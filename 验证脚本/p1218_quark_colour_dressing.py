"""
判据第 1218 号：夸克色修饰的对象与前提判定

背景
----
质量谱论文 §8 把夸克扇区的三个修饰方向列为开放，第三方向「代际-色耦合的几何形式」被标为
最高优先级：CP^2 上色联络的曲率沿 Z3 轨道的积分。§8 同时假设「色三重态与代际轨道在 CP^2
内正交分解」。第 1217 号已判该 Z3 与色生成元不对易，正交分解的前提需要复核。

本判据做两件事：
  其一，限定色修饰的形态：Koide 系数对整体标度不变，故能改变它的只能是差模修正。
  其二，判第三方向的对象与载体：CP^2 色联络积分是否已构造，正交分解前提是否成立。

判据表（期望先立）
------------------
K1  Koide 系数对整体标度不变（数值验证）
K2  差模修正可改变 Koide 系数（构造验证）
K3  故色修饰必须是差模的（K1、K2 的推论）
K4  CP^2 色联络沿 Z3 轨道的积分对象（结构核对：未构造）
K5  §8 「正交分解」前提与第 1217 号冲突，载体须改为张量积

运行：python 验证脚本/p1218_quark_colour_dressing.py
产物：_tools/_p1218_results.json、images/p1218_quark_colour_dressing.png
"""

import json
import os

import numpy as np

# 带电轻子 pole 质量（MeV）
LEPTONS = np.array([0.51099895, 105.6583755, 1776.86])
# 夸克 MS-bar 质量（MeV，PDG 2024 中心值近似）
UP = np.array([2.16, 1270.0, 172500.0])
DOWN = np.array([4.67, 93.4, 4180.0])


def koide(ms):
    ms = np.asarray(ms, dtype=float)
    return float(np.sum(ms) / np.sum(np.sqrt(ms)) ** 2)


def main():
    base = {
        "lepton": koide(LEPTONS),
        "up": koide(UP),
        "down": koide(DOWN),
    }

    # K1：整体标度不变性
    scale_dev = []
    for lam in (0.1, 0.5, 2.0, 10.0, 1e3):
        for name, ms in (("lepton", LEPTONS), ("up", UP), ("down", DOWN)):
            scale_dev.append(abs(koide(lam * ms) - base[name]))
    k1 = max(scale_dev) < 1e-12

    # K2：差模修正改变 Q
    eps = np.array([0.5, -0.3, 0.2])
    q_diff = {k: abs(koide(v * (1 + eps)) - base[k]) for k, v in
              (("lepton", LEPTONS), ("up", UP), ("down", DOWN))}
    k2 = min(q_diff.values()) > 1e-3

    # K3：推论（K1 与 K2 同时成立即得「只能差模」）
    k3 = bool(k1 and k2)

    # K4：CP^2 色联络积分的对象核对。库内 CP^2 有 Fubini-Study 度量与等距群，
    # 但没有定义在其上的色联络与沿 Z3 轨道的积分，故判未构造。
    k4_constructed = False

    # K5：正交分解要求 Z3 与色生成元对易；第 1217 号判对易子范数 1.225
    commutator_norm = 1.225
    k5 = communicator_conflict = bool(commutator_norm > 1e-9)

    deviations = {k: v - 2.0 / 3.0 for k, v in base.items()}

    results = {
        "criterion": 1218,
        "koide": base,
        "deviation_from_two_thirds": deviations,
        "K1_pass": bool(k1),
        "K2_pass": bool(k2),
        "K3_pass": bool(k3),
        "K4_constructed": bool(k4_constructed),
        "K5_conflict": bool(k5),
        "verdict": "differential_required_and_object_missing" if (k1 and k2 and k3 and k5) else "unexpected",
        "conclusion": (
            "Koide 系数对整体标度不变（最大偏差 %.1e），差模修正可改变它（最小变化 %.3f），"
            "故色修饰若是 Koide 偏离的来源，必须是差模修正而非整体标度（K1 至 K3）。"
            "CP^2 上色联络沿 Z3 轨道的积分对象在库内未构造（K4 判否）。"
            "§8 的「色与代在 CP^2 内正交分解」前提与第 1217 号冲突（对易子范数 1.225，K5 成立），"
            "载体空间须改为 C^3_色 ⊗ C^3_代。三个 Koide 读数：轻子 %.4f、up %.4f、down %.4f。"
            % (max(scale_dev), min(q_diff.values()), base["lepton"], base["up"], base["down"])
        ),
    }

    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_tools")
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "_p1218_results.json")
    with open(outpath, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False

        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
        names = ["lepton", "up", "down"]
        vals = [base[k] for k in names]
        axes[0].bar(names, vals, color=["#4f81bd", "#c0504d", "#9bbb59"])
        axes[0].axhline(2.0 / 3.0, color="k", linestyle="--", lw=1.0, label="2/3")
        axes[0].set_ylabel("Koide 系数 Q")
        axes[0].set_title("三个扇区的 Q：轻子贴近 2/3，夸克远离")
        axes[0].legend(fontsize=8)
        axes[0].grid(alpha=0.3, axis="y")

        lams = np.logspace(-1, 3, 40)
        for name, ms in (("lepton", LEPTONS), ("up", UP), ("down", DOWN)):
            axes[1].plot(lams, [koide(l * ms) for l in lams], label=name)
        axes[1].set_xscale("log")
        axes[1].set_xlabel("整体标度 λ")
        axes[1].set_ylabel("Q(λ m)")
        axes[1].set_title("Q 对整体标度严格不变（K1）")
        axes[1].legend(fontsize=8)
        axes[1].grid(alpha=0.3)
        fig.tight_layout()

        imgdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "images")
        os.makedirs(imgdir, exist_ok=True)
        imgpath = os.path.join(imgdir, "p1218_quark_colour_dressing.png")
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
