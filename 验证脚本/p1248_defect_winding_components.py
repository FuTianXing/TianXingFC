"""
判据第 1248 号：缺陷层三分量渐近绕数构造

背景
----
第 1204 号提出三分量荷向量 (W0, W3, W2)，第 1208 号判定同源须读缺陷态的渐近边界绕数，
第 1209 号验了渐近绕数的拓扑不变性。缺的是在一个缺陷构型上同时读出分量。

本判据构造三模式环装置：每个格点三个相位 theta^X, theta^Y, theta^Z，缺陷是相位的 kink。
读渐近绕数 W^a，取 W0 = sum_a W^a（第 1210 号裁决的总绕数），W3 = 非零模式标签。

判据表（期望先立）
------------------
P1  单模式缺陷：W0 = 1，W3 标记该模式
P2  换模式不改变 W0（交叉响应为零），只改 W3
P3  三模式缺陷：W0 = 3
P4  同源：同一构型同时给出 W0 与 W3，不是两个独立缺陷
P5  恒真检验：两模式同时有 kink 时 W3 的单值标记失效

运行：python 验证脚本/p1248_defect_winding_components.py
产物：_tools/_p1248_results.json、images/p1248_defect_winding_components.png
"""

import json
import os

import numpy as np

N = 128


def smooth_kink(x, amp=1.0, width=0.35):
    """平滑 kink：从 0 单调升到 2*pi*amp，宽度由 width 控制。"""
    t = (x - x.min()) / (x.max() - x.min())
    return 2 * np.pi * amp * (t - np.sin(2 * np.pi * t) / (2 * np.pi) * (1 - width))


def winding(theta):
    d = np.diff(np.concatenate([theta, theta[:1]]))
    d = (d + np.pi) % (2 * np.pi) - np.pi
    return int(round(np.sum(d) / (2 * np.pi)))


def build(pattern, width=0.35):
    """pattern: dict mode -> amp。模式顺序 X, Y, Z。"""
    x = np.arange(N, dtype=float)
    return {m: smooth_kink(x, pattern.get(m, 0.0), width) for m in ("X", "Y", "Z")}


def main():
    results = {"criterion": 1248, "N": N}

    # P1：单模式缺陷
    single = {}
    for m in ("X", "Y", "Z"):
        fields = build({m: 1.0})
        ws = {k: winding(v) for k, v in fields.items()}
        single[m] = {"w": ws, "W0": sum(ws.values()),
                     "W3": [k for k, v in ws.items() if v != 0]}
    p1 = all(single[m]["W0"] == 1 and single[m]["W3"] == [m] for m in single)

    # P2：换模式，W0 不变
    w0_set = {single[m]["W0"] for m in single}
    p2 = len(w0_set) == 1

    # P3：三模式缺陷
    triple = build({"X": 1.0, "Y": 1.0, "Z": 1.0})
    w_triple = {k: winding(v) for k, v in triple.items()}
    W0_triple = sum(w_triple.values())
    p3 = W0_triple == 3

    # P4：同源——同一构型给出两个分量
    p4 = all(isinstance(single[m]["W0"], int) and len(single[m]["W3"]) == 1 for m in single)

    # P5：恒真检验——两模式同时有 kink
    two = build({"X": 1.0, "Y": 1.0})
    w_two = {k: winding(v) for k, v in two.items()}
    W3_two = [k for k, v in w_two.items() if v != 0]
    p5_single_valued = len(W3_two) == 1  # 期望：否，失去单值标记

    results.update({
        "single_mode": {m: {"W0": single[m]["W0"], "W3": single[m]["W3"]} for m in single},
        "triple": {"w": w_triple, "W0": W0_triple},
        "two_mode": {"w": w_two, "W3": W3_two},
        "P1_pass": bool(p1),
        "P2_pass": bool(p2),
        "P3_pass": bool(p3),
        "P4_pass": bool(p4),
        "P5_pass": bool(not p5_single_valued),
        "verdict": "components_readable_same_defect" if all([p1, p2, p3, p4, not p5_single_valued]) else "unexpected",
        "conclusion": (
            "单模式缺陷 W0=1、W3 标记该模式（P1）；换模式 W0 恒为 1（P2）；"
            "三模式缺陷 W0=3（P3）。同一构型同时给出 W0 与 W3（P4）。"
            "两模式同时有 kink 时 W3 不再单值（P5），说明 W3 的单值标记依赖「单模式占据」。"
            "三分量荷向量在缺陷层可读，W0 与 W3 同源于同一缺陷。"
        ),
    })

    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_tools")
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "_p1248_results.json")
    with open(outpath, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False

        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
        x = np.arange(N)
        for mode, field in build({"X": 1.0}).items():
            axes[0].plot(x, field, label=mode)
        axes[0].set_xlabel("格点")
        axes[0].set_ylabel("相位")
        axes[0].set_title("单模式缺陷：只有 X 有 kink")
        axes[0].legend(fontsize=8)
        axes[0].grid(alpha=0.3)

        names = ["单模 X", "单模 Y", "单模 Z", "三模式"]
        vals = [single[m]["W0"] for m in ("X", "Y", "Z")] + [W0_triple]
        axes[1].bar(names, vals, color=["#4f81bd", "#4f81bd", "#4f81bd", "#c0504d"])
        axes[1].set_ylabel("W0 = 总绕数")
        axes[1].set_title("W0 随模式数变，不随模式标签变（P2、P3）")
        axes[1].grid(alpha=0.3, axis="y")
        fig.tight_layout()

        imgdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "images")
        os.makedirs(imgdir, exist_ok=True)
        imgpath = os.path.join(imgdir, "p1248_defect_winding_components.png")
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
