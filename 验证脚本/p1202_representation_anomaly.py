"""
判据第 1202 号：表示构造首轮的张量积对应与两条反常判据

背景
----
上一轮判定双圆取相邻格点为工作读法（路径乙），本轮据此给出 C3 (x) C2 的表示构造：
三元组三模式给 C3 与 SU(3)_C，双圆两模式给 C2 与 SU(2)_L，右手单态住单圆（SU(2) 单态、
U(1)_Y 载体）。本脚本不构造动力学，只检查表示内容的两条自洽性判据。

判据表（期望值先立）
--------------------
R1  表示维数：左手夸克 6、左手轻子 2、右手夸克 3+3、右手轻子 1（含右手中微子再 +1），
    合计 15（含 nu_R 为 16）
    期望：与标准模型一代的 Weyl 分量数一致
R2  Witten 全局反常：半整数同位旋表示数为偶数
    期望：Q_L 三个色各一个双重态加 L_L 一个，共 4，偶数
R3  Z6 量子化：每个费米子满足 6Y + 2t - 3d = 0 (mod 6)
    期望：六个场逐一通过
R4  反例 1（Witten 区分力）：把 Q_L 的色数改为 2，双重态数变 3（奇数）
    期望：R2 判 FAIL，证明判据对色数敏感
R5  反例 2（Z6 区分力）：把 u_R 的超荷改为 1/3
    期望：R3 判 FAIL，证明判据对超荷赋值敏感

可逆性：判据稳健（纯代数，无采样）。

运行：python 验证脚本/p1202_representation_anomaly.py
产物：_tools/_p1202_results.json、images/p1202_representation_anomaly.png
"""

import json
import os
from fractions import Fraction


def mod6(x):
    x = Fraction(x)
    r = x % 6
    return int(r) if r.denominator == 1 else float(r)


def check_z6(fermions):
    rows = []
    ok = True
    for f in fermions:
        val = 6 * Fraction(f["Y"]) + 2 * f["t"] - 3 * f["d"]
        r = val % 6
        passed = (r == 0)
        ok = ok and passed
        rows.append({
            "name": f["name"],
            "rep": f["rep"],
            "t": f["t"],
            "d": f["d"],
            "Y": str(f["Y"]),
            "six_Y_plus_2t_minus_3d": str(val),
            "mod6": str(r),
            "pass": passed,
        })
    return ok, rows


def witten_count(fermions):
    n = 0
    for f in fermions:
        if f["d"] == 1:
            n += f["colors"]
    return n


def main():
    fermions = [
        {"name": "Q_L", "rep": "(3,2)", "colors": 3, "t": 1, "d": 1, "Y": Fraction(1, 6)},
        {"name": "u_R", "rep": "(3,1)", "colors": 3, "t": 1, "d": 0, "Y": Fraction(2, 3)},
        {"name": "d_R", "rep": "(3,1)", "colors": 3, "t": 1, "d": 0, "Y": Fraction(-1, 3)},
        {"name": "L_L", "rep": "(1,2)", "colors": 1, "t": 0, "d": 1, "Y": Fraction(-1, 2)},
        {"name": "e_R", "rep": "(1,1)", "colors": 1, "t": 0, "d": 0, "Y": Fraction(-1)},
        {"name": "nu_R", "rep": "(1,1)", "colors": 1, "t": 0, "d": 0, "Y": Fraction(0)},
    ]
    results = {"criterion": 1202}

    dims = {}
    for f in fermions:
        dims[f["name"]] = f["colors"] * (2 if f["d"] == 1 else 1)
    results["R1_dims"] = dims
    results["R1_total"] = sum(dims.values())
    results["R1_pass"] = dims["Q_L"] == 6 and dims["L_L"] == 2 and dims["u_R"] == 3 and dims["d_R"] == 3 and dims["e_R"] == 1

    n_w = witten_count(fermions)
    results["R2_doublets"] = n_w
    results["R2_pass"] = (n_w % 2 == 0)

    ok, rows = check_z6(fermions)
    results["R3_rows"] = rows
    results["R3_pass"] = ok

    bad_w = [dict(f) for f in fermions]
    bad_w[0]["colors"] = 2
    results["R4_counterexample_doublets"] = witten_count(bad_w)
    results["R4_counterexample_fails"] = (witten_count(bad_w) % 2 == 1)

    bad_z = [dict(f) for f in fermions]
    bad_z[1]["Y"] = Fraction(1, 3)
    ok_bad, rows_bad = check_z6(bad_z)
    results["R5_counterexample_rows"] = [r for r in rows_bad if not r["pass"]]
    results["R5_counterexample_fails"] = (not ok_bad)

    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_tools")
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "_p1202_results.json")
    with open(outpath, "w", encoding="utf-8") as fjson:
        json.dump(results, fjson, ensure_ascii=False, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
        names = [r["name"] for r in rows]
        vals = [float(Fraction(r["mod6"])) for r in rows]
        axes[0].bar(names, vals, color="#4f81bd")
        axes[0].axhline(0.0, color="k", lw=0.8)
        axes[0].set_ylabel("(6Y + 2t - 3d) mod 6")
        axes[0].set_title("Z6 量子化：一代费米子逐一通过")
        axes[0].grid(alpha=0.3, axis="y")
        bad_names = [r["name"] for r in rows_bad]
        bad_vals = [float(Fraction(r["mod6"])) for r in rows_bad]
        axes[1].bar(bad_names, bad_vals, color="#c0504d")
        axes[1].axhline(0.0, color="k", lw=0.8)
        axes[1].set_title("反例：u_R 超荷改为 1/3 后判否")
        axes[1].grid(alpha=0.3, axis="y")
        fig.tight_layout()
        imgdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "images")
        os.makedirs(imgdir, exist_ok=True)
        imgpath = os.path.join(imgdir, "p1202_representation_anomaly.png")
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
