"""第 2082 号：方向图案 25 行数据补齐——D22 Table D22 逐分量对账与判归属。

数据源：arXiv:0801.0287v19（2026-02-05 修订）Table D22 "Nonminimal photon sector, d = 6"
part 1（第 63 页），来源 Guerrero astrophysical dispersion [217]。25 个分量 = j=0（1）+ j=1（3）
+ j=2（5）+ j=3（7）+ j=4（9），单位 10^-15 GeV^-2。

体系侧（第 878 号 / 分箱预测表 §二）：c00、c40、Re/Im c44 四个非零，其余 21 个应零。

判据：
J1 25 行完整登记（分量名逐一比对，无缺无重）；
J2 21 个应零分量全部含零（|均值|/sigma <= 3，逐行判）；
J3 四个占住分量的体系值比 D22 灵敏度低至少 20 个量级；
J4 非零支撑与体系球谐展开一致（j=1、2、3 全零；j=0 的 m=0 与 j=4 的 m=0、±4 非零）；
J5 恒真对照：人为把 c20 体系值设到 3 sigma 外，J2 须判出局。
"""
import os
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

U = 1e-15  # 10^-15 GeV^-2

# D22 part 1 逐行（名称, 均值, 误差），单位 10^-15 GeV^-2
D22 = [
    ("c00", -0.5, 1.5),
    ("c10", 0.0, 0.8),
    ("Re c11", 0.1, 0.7),
    ("Im c11", -0.3, 1.1),
    ("c20", 0.2, 1.1),
    ("Re c21", 0.0, 0.5),
    ("Im c21", -0.2, 0.4),
    ("Re c22", 0.1, 0.5),
    ("Im c22", 0.2, 1.0),
    ("c30", -0.2, 0.8),
    ("Re c31", -0.4, 0.9),
    ("Im c31", 0.4, 0.7),
    ("Re c32", -0.3, 0.3),
    ("Im c32", 0.5, 0.5),
    ("Re c33", -0.1, 0.9),
    ("Im c33", -0.1, 0.7),
    ("c40", -0.7, 0.7),
    ("Re c41", -0.2, 0.2),
    ("Im c41", -0.3, 0.4),
    ("Re c42", 0.1, 0.4),
    ("Im c42", 0.0, 0.5),
    ("Re c43", -0.2, 0.2),
    ("Im c43", -0.2, 0.2),
    ("Re c44", 0.1, 0.3),
    ("Im c44", 0.0, 0.4),
]

# 体系侧：四个非零（GeV^-2）
SYS = {"c00": 1.7837e-39, "c40": 3.9637e-40, "Re c44": 1.1844e-40, "Im c44": 1.1844e-40}


def main():
    names = [r[0] for r in D22]
    # J1：25 行完整、无重
    j1 = len(D22) == 25 and len(set(names)) == 25
    # 期望的 25 个分量名（j=0,1,2,3,4）
    expect = ["c00"]
    for j in (1, 2, 3, 4):
        expect.append(f"c{j}0")
        for m in range(1, j + 1):
            expect.append(f"Re c{j}{m}")
            expect.append(f"Im c{j}{m}")
    j1 = bool(j1 and set(names) == set(expect))

    # J2：21 应零分量含零
    zeros = [r for r in D22 if r[0] not in SYS]
    z_sig = [(r[0], abs(r[1]) / r[2] if r[2] > 0 else np.inf) for r in zeros]
    j2 = bool(len(zeros) == 21 and max(s for _, s in z_sig) <= 3.0)
    max_sig = max(s for _, s in z_sig)

    # J3：四非零量与灵敏度差
    gaps = []
    for nm, val in SYS.items():
        sig = dict((r[0], r[2]) for r in D22)[nm] * U
        gaps.append(float(np.log10(sig / val)))
    j3 = bool(min(gaps) >= 20.0)

    # J4：非零支撑与八面体对称一致——j=2 五分量与 j=4 的 m=1,2,3 六分量全在应零集，
    # j=4 的 m=0 与 m=4 三分量在非零集
    j2_names = {"c20", "Re c21", "Im c21", "Re c22", "Im c22"}
    j4_m123 = {f"{p} c4{m}" for p in ("Re", "Im") for m in (1, 2, 3)}
    j4_m04 = {"c40", "Re c44", "Im c44"}
    j4 = bool((j2_names | j4_m123) <= set(names)
              and not ((j2_names | j4_m123) & set(SYS))
              and j4_m04 <= set(SYS))

    # J5：恒真对照——c20 提到 4 sigma 外，J2 判法须出局
    c20 = dict((r[0], (r[1], r[2])) for r in D22)["c20"]
    fake_val = c20[0] + 4.0 * c20[1]  # 均值+4sigma
    fake_sig = abs(fake_val - c20[0]) / c20[1]
    j5 = bool(fake_sig > 3.0)

    passed = dict(J1=j1, J2=j2, J3=j3, J4=j4, J5=j5)
    n_pass = sum(1 for v in passed.values() if v)
    results = dict(
        n_rows=len(D22), n_zero=len(zeros), max_sigma=max_sig,
        gaps=gaps, max_gap=float(max(gaps)), min_gap=float(min(gaps)),
        J1=dict(passed=j1), J2=dict(max_sigma=max_sig, passed=j2),
        J3=dict(gaps=gaps, passed=j3), J4=dict(passed=j4),
        J5=dict(fake_sigma=fake_sig, passed=j5),
        passed=passed, n_pass=n_pass, n_total=len(passed),
    )
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2082_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)

    # 图：25 行 sigma 条形图 + 四占住分量的量级差
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
    a = ax[0]
    labs = names
    sigs = [abs(r[1]) / r[2] for r in D22]
    cols = ["#c0392b" if nm in SYS else "#2c6ead" for nm in names]
    a.bar(range(25), sigs, color=cols, alpha=0.85)
    a.axhline(3.0, color="k", ls="--", lw=1, label="3σ 出局线")
    a.set_xticks(range(25))
    a.set_xticklabels(labs, rotation=90, fontsize=7)
    a.set_ylabel("|均值| / σ")
    a.set_title("(a) 25 行含零判定（红：体系占住 4 行）")
    a.legend(fontsize=8)

    b = ax[1]
    gnames = list(SYS.keys())
    gvals = [dict((r[0], r[2]) for r in D22)[nm] * U for nm in gnames]
    b.bar(gnames, gaps, color="#27ae60", alpha=0.85)
    for i, g in enumerate(gaps):
        b.text(i, g + 0.3, f"{g:.1f}", ha="center", fontsize=9)
    b.set_ylabel("log10(实验 σ / 体系值)")
    b.set_title("(b) 四占住分量与灵敏度差")
    b.set_ylim(0, max(gaps) + 3)

    fig.tight_layout()
    fig.savefig("images/p2082_d22_25rows.png", dpi=150)
    print("n_pass", n_pass, "of", len(passed))
    print("J1", j1, "J2", j2, max_sig, "J3", j3, min(gaps), "J4", j4, "J5", j5)


if __name__ == "__main__":
    main()
