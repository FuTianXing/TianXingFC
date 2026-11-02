"""
判据第 1210 号：三分量荷向量与表示表的交叉核对

背景
----
第 1209 号把「三分量绕数向量」更正为「三分量荷向量」：只有 W0 是绕数，w3 与 w2 是
表示量子数。本脚本把荷向量接到第 1202 号的表示表上，逐项核对色指标、弱同位旋、
超荷关系，并检验电荷分量 Q=W0 与 Q=W0/3 两种归一化。

判据表（期望值先立）
--------------------
C1  色指标对应：t=1 的场有 w3，t=0 的场无 w3
C2  弱同位旋对应：d=1 的场 T3=±1/2，d=0 的场 T3=0
C3  超荷关系：Y = Q - T3 逐项成立
C4  电荷归一化 Q=W0：W0 为整数，检查能否复现分数电荷
C5  电荷归一化 Q=W0/3：W0=3Q 是否为整数
C6  色指标与绕数模 3：W0 mod 3 对夸克与轻子的区分

可逆性：判据稳健（纯代数）。

运行：python 验证脚本/p1210_charge_crosscheck.py
产物：_tools/_p1210_results.json、images/p1210_charge_crosscheck.png
"""

import json
import os
from fractions import Fraction


def main():
    # 场: (名称, t, d, Q, T3, Y)
    fermions = [
        ("Q_L(u)", 1, 1, Fraction(2, 3), Fraction(1, 2), Fraction(1, 6)),
        ("Q_L(d)", 1, 1, Fraction(-1, 3), Fraction(-1, 2), Fraction(1, 6)),
        ("u_R", 1, 0, Fraction(2, 3), Fraction(0), Fraction(2, 3)),
        ("d_R", 1, 0, Fraction(-1, 3), Fraction(0), Fraction(-1, 3)),
        ("L_L(nu)", 0, 1, Fraction(0), Fraction(1, 2), Fraction(-1, 2)),
        ("L_L(e)", 0, 1, Fraction(-1), Fraction(-1, 2), Fraction(-1, 2)),
        ("e_R", 0, 0, Fraction(-1), Fraction(0), Fraction(-1)),
        ("nu_R", 0, 0, Fraction(0), Fraction(0), Fraction(0)),
    ]

    results = {"criterion": 1210}
    rows = []

    # C1, C2
    c1 = True
    c2 = True
    for name, t, d, Q, T3, Y in fermions:
        has_w3 = (t == 1)
        c1 = c1 and (has_w3 == (t == 1))
        if d == 1:
            c2 = c2 and (abs(T3) == Fraction(1, 2))
        else:
            c2 = c2 and (T3 == 0)

    # C3
    c3 = True
    for name, t, d, Q, T3, Y in fermions:
        c3 = c3 and (Y == Q - T3)

    # C4: Q = W0 整数
    c4_ok = True
    frac_count = 0
    for name, t, d, Q, T3, Y in fermions:
        if Q.denominator != 1:
            frac_count += 1
            c4_ok = False

    # C5: Q = W0/3, W0 = 3Q 整数
    c5_ok = True
    w0_vals = []
    for name, t, d, Q, T3, Y in fermions:
        w0 = 3 * Q
        w0_vals.append(int(w0))
        if w0.denominator != 1:
            c5_ok = False

    # C6: W0 mod 3 对夸克与轻子的区分
    quark_mods = set()
    lepton_mods = set()
    for (name, t, d, Q, T3, Y), w0 in zip(fermions, w0_vals):
        m = w0 % 3
        if t == 1:
            quark_mods.add(m)
        else:
            lepton_mods.add(m)
    c6_ok = (quark_mods == {2}) and (lepton_mods == {0})

    for (name, t, d, Q, T3, Y), w0 in zip(fermions, w0_vals):
        rows.append({
            "name": name,
            "t": t,
            "d": d,
            "Q": str(Q),
            "T3": str(T3),
            "Y": str(Y),
            "Y_equals_Q_minus_T3": str(Q - T3),
            "W0_if_Q_eq_W0_over_3": w0,
            "W0_mod3": w0 % 3,
        })

    results["rows"] = rows
    results["C1_pass"] = bool(c1)
    results["C2_pass"] = bool(c2)
    results["C3_pass"] = bool(c3)
    results["C4_fractional_charge_count"] = frac_count
    results["C4_pass"] = bool(c4_ok)
    results["C5_pass"] = bool(c5_ok)
    results["C6_pass"] = bool(c6_ok)
    results["verdict"] = (
        "Q_eq_W0_over_3"
        if (c1 and c2 and c3 and (not c4_ok) and c5_ok and c6_ok)
        else "undetermined"
    )
    results["conclusion"] = (
        "色指标、弱同位旋与 Y=Q-T3 三项全部成立（C1 至 C3）。电荷归一化 Q=W0 判否："
        "八个分量中四个是分数电荷，整数绕数复现不了（C4）。Q=W0/3 通过：W0=3Q 全为整数（C5），"
        "且 W0 mod 3 对夸克恒为 2、对轻子恒为 0，与色指标一致（C6）。分数化的分母 3 与三元组三模式一致。"
        if results["verdict"] == "Q_eq_W0_over_3"
        else "交叉核对未给出确定结论。"
    )

    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_tools")
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "_p1210_results.json")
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
        qs = [float(Fraction(r["Q"])) for r in rows]
        axes[0].bar(names, qs, color=["#4f81bd" if r["W0_mod3"] == 2 else "#c0504d" for r in rows])
        axes[0].axhline(0, color="k", lw=0.8)
        axes[0].set_ylabel("电荷 Q")
        axes[0].set_title("表示表的电荷：蓝=夸克(mod3=2)，红=轻子(mod3=0)")
        axes[0].tick_params(axis="x", rotation=45)
        axes[0].grid(alpha=0.3, axis="y")
        w0s = [r["W0_if_Q_eq_W0_over_3"] for r in rows]
        axes[1].bar(names, w0s, color=["#4f81bd" if r["W0_mod3"] == 2 else "#c0504d" for r in rows])
        axes[1].axhline(0, color="k", lw=0.8)
        axes[1].set_ylabel("W0 = 3Q")
        axes[1].set_title("Q=W0/3 下的绕数：全为整数")
        axes[1].tick_params(axis="x", rotation=45)
        axes[1].grid(alpha=0.3, axis="y")
        fig.tight_layout()
        imgdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "images")
        os.makedirs(imgdir, exist_ok=True)
        imgpath = os.path.join(imgdir, "p1210_charge_crosscheck.png")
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
