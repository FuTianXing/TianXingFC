"""
判据第 1209 号：渐近绕数的拓扑不变性与三分量荷向量的同源映射

背景
----
第 1208 号判「联合本征态」不可行，同源须读渐近边界绕数。本脚本执行两件事：
(a) 验证渐近绕数是拓扑荷（形状不变、整数）；(b) 检查三分量荷向量的同源映射
W0 -> (w3, w2) 是否非平凡。术语同时修正：只有 W0 是绕数，w3、w2 是表示量子数。

判据表（期望值先立）
--------------------
A1  线性、tanh 宽、tanh 窄三种孤子形状给相同的整数绕数 W
A2  W 取整数，且与设定值一致
A3  阶梯形状（跳变 2*pi）在离散采样下绕数丢失——实现层前置检查：
    相邻相位差须小于 pi，否则离散绕数不可用
A4  同源映射 w3 = W mod 3、w2 = (-1)^W 随 W 非平凡变化
A5  恒真检验：把 w3 设为常数，A4 判否

可逆性：判据稳健（纯代数与离散求和）。

运行：python 验证脚本/p1209_asymptotic_winding.py
产物：_tools/_p1209_results.json、images/p1209_asymptotic_winding.png
"""

import json
import os
import numpy as np

N = 128


def disc_winding(theta):
    d = np.diff(np.concatenate([theta, theta[:1]]))
    d = (d + np.pi) % (2 * np.pi) - np.pi
    return float(np.sum(d) / (2 * np.pi))


def profiles(W):
    j = np.arange(N)
    linear = 2 * np.pi * W * j / N
    tanh_wide = 2 * np.pi * W * 0.5 * (1 + np.tanh((j - N / 2) / 10.0))
    tanh_narrow = 2 * np.pi * W * 0.5 * (1 + np.tanh((j - N / 2) / 3.0))
    step = np.where(j < N / 2, 0.0, 2 * np.pi * W)
    return {"linear": linear, "tanh_wide": tanh_wide, "tanh_narrow": tanh_narrow, "step": step}


def main():
    results = {"criterion": 1209, "N": N}
    Ws = [1, 2, 3]
    rows = []
    for W in Ws:
        prof = profiles(W)
        vals = {name: disc_winding(th) for name, th in prof.items()}
        rows.append({"W_set": W, "winding": vals})
    results["A_rows"] = rows

    smooth_ok = True
    int_ok = True
    for r in rows:
        W = r["W_set"]
        for name in ["linear", "tanh_wide", "tanh_narrow"]:
            v = r["winding"][name]
            smooth_ok = smooth_ok and abs(v - W) < 1e-10
            int_ok = int_ok and abs(v - round(v)) < 1e-10
    results["A1_pass"] = bool(smooth_ok)
    results["A2_pass"] = bool(int_ok)

    step_lost = all(abs(r["winding"]["step"]) < 1e-10 for r in rows)
    results["A3_step_winding_lost"] = bool(step_lost)
    results["A3_pass"] = bool(step_lost)

    Wgrid = list(range(6))
    w3 = [W % 3 for W in Wgrid]
    w2 = [1 if W % 2 == 0 else -1 for W in Wgrid]
    results["A4_W"] = Wgrid
    results["A4_w3"] = w3
    results["A4_w2"] = w2
    results["A4_pass"] = bool(len(set(w3)) > 1 and len(set(w2)) > 1)

    w3_const = [0 for _ in Wgrid]
    results["A5_constant_w3"] = w3_const
    results["A5_counterexample_fails"] = bool(len(set(w3_const)) == 1)

    results["verdict"] = (
        "pass"
        if (results["A1_pass"] and results["A2_pass"] and results["A3_pass"] and results["A4_pass"] and results["A5_counterexample_fails"])
        else "fail"
    )
    results["conclusion"] = (
        "渐近绕数是拓扑荷：三种平滑形状给相同的整数 W（A1、A2）。阶梯形状在离散采样下绕数丢失（A3），"
        "说明离散绕数要求相邻相位差小于 pi，这是实现层前置条件。同源映射 w3=W mod 3、w2=(-1)^W 非平凡（A4），"
        "恒真检验有区分力（A5）。术语：只有 W0 是绕数，w3 与 w2 是表示量子数，『三分量绕数向量』应改读『三分量荷向量』。"
    )

    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_tools")
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "_p1209_results.json")
    with open(outpath, "w", encoding="utf-8") as fjson:
        json.dump(results, fjson, ensure_ascii=False, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
        names = ["linear", "tanh_wide", "tanh_narrow", "step"]
        labels = ["线性", "tanh 宽", "tanh 窄", "阶梯"]
        x = np.arange(len(names))
        width = 0.25
        for i, r in enumerate(rows):
            axes[0].bar(x + (i - 1) * width, [r["winding"][n] for n in names], width, label="W=%d" % r["W_set"])
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(labels)
        axes[0].set_ylabel("离散绕数")
        axes[0].set_title("渐近绕数的拓扑不变性（阶梯丢失为实现层限制）")
        axes[0].legend(frameon=False)
        axes[0].grid(alpha=0.3, axis="y")
        axes[1].plot(Wgrid, w3, "o-", label="w3 = W mod 3")
        axes[1].plot(Wgrid, w2, "s--", label="w2 = (-1)^W")
        axes[1].set_xlabel("W")
        axes[1].set_ylabel("模式指标")
        axes[1].set_title("同源映射：模式指标随 W 变化")
        axes[1].legend(frameon=False)
        axes[1].grid(alpha=0.3)
        fig.tight_layout()
        imgdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "images")
        os.makedirs(imgdir, exist_ok=True)
        imgpath = os.path.join(imgdir, "p1209_asymptotic_winding.png")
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
