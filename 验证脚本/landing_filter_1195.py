"""第1195号：三代模态落点载体筛选（窄带反用）。

判据 Q1 至 Q5：
  Q1 纯顶点档两构型的 kappa 与 u/K（甲 3K，乙 K）
  Q2 窄带 u/K in [5/8, 7/12] 与 kappa/K in [2, 3] 的双边界
  Q3 三类载体的 kappa/K 表（三对逐代 3、共享单对 1、内部三相位沿 delta 3 沿 Phi 0）
  Q4 含裸刚度档的可行域（甲 x in [-1,0]，乙 x in [1,2]）
  Q5 四格汇总表

读数只用体系内代数与格点势的二阶差分，无观测输入。
"""

import json
import os
import numpy as np

K0 = 1.0
H = 1e-3


def d2(f, x0, h=H):
    """五点二阶差分。系数 (-1, 16, -30, 16, -1) / (12 h^2)。"""
    return (-f(x0 + 2 * h) + 16.0 * f(x0 + h) - 30.0 * f(x0)
            + 16.0 * f(x0 - h) - f(x0 - 2 * h)) / (12.0 * h * h)


# ---------- 势 ----------

def V_jia(phi, chi, K=K0):
    """甲：逐代顶点，三对等强。"""
    return K * np.sum(1.0 - np.cos(np.asarray(phi) - chi))


def V_yi(phi, chi, K=K0):
    """乙：共享顶点，单对（以 S_w 参数化）。"""
    return K * (1.0 - np.cos(np.sum(phi) - chi))


def V_internal(theta, K=K0, pairs=3):
    """内部三相位异类势；pairs=1 时只留一对，作恒真对照。"""
    t = np.asarray(theta, dtype=float)
    idx = [(0, 1), (0, 2), (1, 2)][:pairs]
    return sum(K * (1.0 - np.cos(t[a] - t[b])) for a, b in idx)


def theta_from_basis(Phi, d1, d2):
    """第 1186 号 R2 的基：三个相位由对称模与两个差值方向给出。"""
    s3, s2, s6 = np.sqrt(3.0), np.sqrt(2.0), np.sqrt(6.0)
    return np.array([
        Phi / s3 + d1 / s2 + d2 / s6,
        Phi / s3 - d1 / s2 + d2 / s6,
        Phi / s3 - np.sqrt(2.0 / 3.0) * d2,
    ])


def u_over_K(kappa, K=K0):
    """生成条件 u/K = 1/2 + K/(4 kappa)。"""
    return 0.5 + K / (4.0 * kappa)


# u/K 随 kappa 增大而下降：kappa=3K 给 7/12（数值小），kappa=2K 给 5/8（数值大）
U_AT_K3 = 7.0 / 12.0   # 0.583333，窄带下端
U_AT_K2 = 5.0 / 8.0    # 0.625000，窄带上端
TOL_D2 = 1e-8
TOL_ALG = 1e-12


def in_band(u):
    return U_AT_K3 - 1e-12 <= u <= U_AT_K2 + 1e-12


# ---------- 冒烟 ----------

def smoke():
    out = {}
    # 1 二阶差分在 q^2 上恢复 2
    v = d2(lambda x: x * x, 0.37)
    out["S1 d2(q^2)=2"] = (abs(v - 2.0), abs(v - 2.0) < TOL_D2)
    # 2 二阶模态块本征值：甲全 K，乙 {3K,0,0}
    Cj = K0 * np.eye(3)
    Cy = K0 * np.ones((3, 3))
    ej, ey = np.linalg.eigvalsh(Cj), np.linalg.eigvalsh(Cy)
    out["S2 甲谱"] = (ej.tolist(), np.allclose(ej, [K0] * 3, atol=1e-12))
    out["S2 乙谱"] = (ey.tolist(), np.allclose(ey, [0.0, 0.0, 3 * K0], atol=1e-12))
    # 3 映射在 kappa=K 处给 0.75（乙型闭式）
    v = u_over_K(K0)
    out["S3 u/K(kappa=K)=0.75"] = (v, abs(v - 0.75) < TOL_ALG)
    # 4 双边界端点往返
    a, b = u_over_K(2 * K0), u_over_K(3 * K0)
    out["S4 端点往返"] = ((a, b), abs(a - U_AT_K2) < TOL_ALG and abs(b - U_AT_K3) < TOL_ALG)
    return out


# ---------- Q1 ----------

def q1():
    kap_j = d2(lambda c: V_jia(np.zeros(3), c), 0.0)
    kap_y = d2(lambda c: V_yi(np.zeros(3), c), 0.0)
    kap_j2 = d2(lambda c: V_jia(np.zeros(3), c, 2 * K0), 0.0)
    kap_y2 = d2(lambda c: V_yi(np.zeros(3), c, 2 * K0), 0.0)
    rows = {
        "jia": (kap_j, u_over_K(kap_j), abs(kap_j - 3 * K0)),
        "yi": (kap_y, u_over_K(kap_y), abs(kap_y - K0)),
    }
    ctrl = (abs(kap_j2 - 2 * kap_j) < TOL_D2 and abs(kap_y2 - 2 * kap_y) < TOL_D2)
    ok = all(d < TOL_D2 for _, _, d in rows.values()) and ctrl
    return rows, ctrl, ok


# ---------- Q2 ----------

def q2():
    grid = np.array([1.5, 2.0, 2.5, 3.0, 4.0])
    us = np.array([u_over_K(k) for k in grid])
    inside = np.array([in_band(u) for u in us])
    ok_fwd = (not inside[0]) and inside[1] and inside[2] and inside[3] and (not inside[4])
    # 反向映射（把 K/(4 kappa) 误写为 4 kappa/K）：三档全部落带外
    wrong = 0.5 + 4.0 * np.array([2.0, 2.5, 3.0]) / K0
    ok_rev = not any(in_band(u) for u in wrong)
    endpoints = (abs(u_over_K(2 * K0) - U_AT_K2), abs(u_over_K(3 * K0) - U_AT_K3))
    ok_ep = max(endpoints) < TOL_ALG
    return dict(grid=grid.tolist(), u=us.tolist(), inside=inside.tolist(),
                wrong=wrong.tolist(), endpoints=endpoints), ok_fwd and ok_rev and ok_ep


# ---------- Q3 ----------

def q3():
    kap_multi = d2(lambda c: V_jia(np.zeros(3), c), 0.0)
    kap_shared = d2(lambda c: V_yi(np.zeros(3), c), 0.0)
    kPhi = d2(lambda p: V_internal(theta_from_basis(p, 0.0, 0.0)), 0.0)
    kd1 = d2(lambda d: V_internal(theta_from_basis(0.0, d, 0.0)), 0.0)
    kd2 = d2(lambda d: V_internal(theta_from_basis(0.0, 0.0, d)), 0.0)
    kp1 = d2(lambda d: V_internal(theta_from_basis(0.0, d, 0.0), pairs=1), 0.0)
    rows = {
        "三对逐代": (kap_multi, abs(kap_multi - 3 * K0)),
        "共享单对": (kap_shared, abs(kap_shared - K0)),
        "内部沿 Phi": (kPhi, abs(kPhi - 0.0)),
        "内部沿 d1": (kd1, abs(kd1 - 3 * K0)),
        "内部沿 d2": (kd2, abs(kd2 - 3 * K0)),
    }
    ctrl = abs(kp1 - 2 * K0) < TOL_D2
    ok = all(d < TOL_D2 for _, d in rows.values()) and ctrl
    return rows, kp1, ctrl, ok


# ---------- Q4 ----------

def q4():
    xs = np.linspace(-2.0, 3.0, 501)
    res = {}
    for name, n in (("jia", 3), ("yi", 1), ("ctrl_n2", 2)):
        kaps = (xs + n) * K0
        ok = kaps > 0
        us = np.where(ok, 0.5 + K0 / (4.0 * np.maximum(kaps, 1e-12)), np.nan)
        sel = np.array([in_band(u) for u in us]) & ok
        lo_x, hi_x = (xs[sel].min(), xs[sel].max()) if sel.any() else (np.nan, np.nan)
        # 端点处的 u/K
        u_lo, u_hi = u_over_K((lo_x + n) * K0), u_over_K((hi_x + n) * K0)
        res[name] = dict(x_range=[lo_x, hi_x], u_at_ends=[u_lo, u_hi], n=n)
    exp = {"jia": [-1.0, 0.0], "yi": [1.0, 2.0], "ctrl_n2": [0.0, 1.0]}
    ok = all(abs(res[k]["x_range"][0] - exp[k][0]) < 1e-2
             and abs(res[k]["x_range"][1] - exp[k][1]) < 1e-2 for k in exp)
    ep = all(abs(res[k]["u_at_ends"][0] - U_AT_K2) < 1e-3
             and abs(res[k]["u_at_ends"][1] - U_AT_K3) < 1e-3 for k in exp)
    return res, exp, (ok and ep)


# ---------- Q5 ----------

def q5():
    table = []
    for name, kappa in (("纯顶点·甲", 3 * K0), ("纯顶点·乙", K0)):
        u = u_over_K(kappa)
        table.append([name, kappa / K0, u, bool(in_band(u))])
    for name, x in (("裸刚度·甲(x=0)", 0.0), ("裸刚度·乙(x=1)", 1.0), ("裸刚度·乙(x=2)", 2.0)):
        n = 3 if "甲" in name else 1
        u = u_over_K((x + n) * K0)
        table.append([name, (x + n), u, bool(in_band(u))])
    # 裁决：纯顶点档只容甲（唯一 True）
    pure = [row for row in table if row[0].startswith("纯顶点")]
    ok_pure = ([r[3] for r in pure] == [True, False])
    # 裸刚度档：甲的可行 x 上界为 0（x=0 即退化到纯顶点），乙在 x in [1,2] 可行
    bare = [row for row in table if row[0].startswith("裸刚度")]
    ok_bare = all(r[3] for r in bare)
    # 恒真对照：乙的 n 误写为 3，则纯顶点两格双命中，表失去区分力
    k_ctrl = 3 * K0
    ctrl_double = in_band(u_over_K(k_ctrl))
    ok_ctrl = ctrl_double  # 双命中确实发生，证明表对 n 敏感
    return table, ok_pure and ok_bare, ok_ctrl


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ks = np.linspace(0.6, 6.0, 400)
    axes[0].plot(ks, 0.5 + 1.0 / (4.0 * ks), color="#2b6cb0", lw=2.0)
    axes[0].axhspan(U_AT_K3, U_AT_K2, color="#f6ad55", alpha=0.35, label="窄带 [7/12, 5/8]")
    for k, lab, c in ((1.0, "乙（共享顶点）", "#c53030"),
                      (2.0, "κ=2K", "#2f855a"), (3.0, "甲（三对）", "#2f855a")):
        axes[0].plot([k], [u_over_K(k)], "o", color=c, ms=6)
        axes[0].annotate(lab, (k, u_over_K(k)), textcoords="offset points",
                         xytext=(6, 7), fontsize=9)
    axes[0].set_xlabel(r"$\kappa_\varphi/K$")
    axes[0].set_ylabel(r"$u/K$")
    axes[0].set_title("窄带反用：$u/K$ 随刚度比单调下降")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.3)

    cands = [("内部沿 Φ（零曲率）", 0.0), ("乙（共享单对）", 1.0),
             ("裸刚度乙 x=1", 2.0), ("甲（三对逐代）", 3.0),
             ("内部沿 δ", 3.0), ("裸刚度乙 x=2", 3.0)]
    ys = np.arange(len(cands))
    cols = ["#2f855a" if 2.0 - 1e-9 <= v <= 3.0 + 1e-9 else "#c53030"
            for _, v in cands]
    axes[1].barh(ys, [max(v, 0.03) for _, v in cands], color=cols, height=0.55)
    axes[1].set_xlim(0.0, 3.4)
    axes[1].axvspan(2.0, 3.0, color="#f6ad55", alpha=0.25, label="可落带区 [2,3]")
    axes[1].set_yticks(ys)
    axes[1].set_yticklabels([n for n, _ in cands], fontsize=9)
    axes[1].set_xlabel(r"$\kappa_\varphi/K$")
    axes[1].set_title("载体筛选：带宽 [2,3]")
    axes[1].legend(fontsize=9)
    axes[1].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "图-第1195号-窄带反用.png")
    fig.savefig(p, dpi=160)
    print(f"\n图：{p}")


def main():
    report = {}
    smoke_res = smoke()
    report["smoke"] = {k: (v[1] if isinstance(v[1], (bool, np.bool_)) else bool(v[1])) for k, v in smoke_res.items()}
    print("== 冒烟 ==")
    for k, (val, ok) in smoke_res.items():
        print(f"  {k}: {val} -> {'PASS' if ok else 'FAIL'}")

    rows, ctrl, ok1 = q1()
    report["Q1"] = {"rows": rows, "ctrl": ctrl, "pass": ok1}
    print(f"\n== Q1 ==\n  甲 kappa={rows['jia'][0]:.9f} u/K={rows['jia'][1]:.9f} dev={rows['jia'][2]:.2e}")
    print(f"  乙 kappa={rows['yi'][0]:.9f} u/K={rows['yi'][1]:.9f} dev={rows['yi'][2]:.2e}")

    q2r, ok2 = q2()
    report["Q2"] = {"data": q2r, "pass": ok2}
    print(f"\n== Q2 ==\n  u/K={[round(u,6) for u in q2r['u']]} inside={q2r['inside']} endpoints={q2r['endpoints']}")

    q3r, kp1, ctrl3, ok3 = q3()
    report["Q3"] = {"rows": q3r, "pairs1": kp1, "ctrl": ctrl3, "pass": ok3}
    print("\n== Q3 ==")
    for k, (v, d) in q3r.items():
        print(f"  {k}: kappa={v:.9f} dev={d:.2e}")
    print(f"  对照(一对)= {kp1:.9f}")

    q4r, exp, ok4 = q4()
    report["Q4"] = {"res": q4r, "exp": exp, "pass": ok4}
    print("\n== Q4 ==")
    for k, v in q4r.items():
        print(f"  {k}: x in {v['x_range']}, u ends {[round(x,6) for x in v['u_at_ends']]}")

    table, ok5, ctrl5 = q5()
    report["Q5"] = {"table": table, "pass": ok5, "ctrl": ctrl5}
    print("\n== Q5 ==")
    for row in table:
        print(f"  {row[0]}: kappa/K={row[1]:.6f} u/K={row[2]:.9f} in_band={row[3]}")

    total = sum([ok1, ok2, ok3, ok4, ok5])
    report["total"] = f"{total}/5"
    print(f"\n判据 {total}/5")
    plot()
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "_tools", "_p1195_results.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1, default=str)
    return report


if __name__ == "__main__":
    main()
