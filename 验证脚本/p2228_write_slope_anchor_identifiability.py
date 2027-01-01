# -*- coding: utf-8 -*-
"""
第 2228 号：写入份额定理前提 5 与两锚定标的准入预审（Plan-N 组）

对象类型前置：
  N1、N4 属「弱场一阶可观测量的代数不变性核验」（符号式公式的精确浮点复算）；
  N2 属「视界锚条件只定乘积的代数核验」；
  N3 属「作用量-角动量量子化候选的斜率表判否」（将候选映射公式与允许量子数集对照）。
  本脚本不作数值物理仿真，全部为精确代数关系与容许集判定，可逆性等级判据稳健。

模型设定（来自定理 6 与其边界审查，不作新假设）：
  写入映射 f(x)=s x^k，x=m/m_P；由线性场方程 k=1，待定斜率为 s；
  度规扰动一阶 h00=2 κ θ、hij=2 λ θ δij；θ=s Gm/(c^2 r)（几何因子按现有约定归并）；
  令 P=κ s、γ=λ/κ，则弱场一阶观测量只经 (P, γ) 出现。
  对照组：满偏锚 f(1)=1 是归一约定；视界锚 θ(r_s)=1/2 用 r_s=2Gm/c^2 只给 P=κ s。

理论期望（先于实现写死）：
  N1：对 ρ∈{0.5,2,10}，(s,κ,λ)→(ρs,κ/ρ,λ/ρ) 下，牛顿势、红移、光线偏折、Shapiro 系数
      逐位不变（相对差 <1e-14），而 s 取值不同。
  N2：固定 P=1 扫描 κ∈{0.5,1,2,5}，视界条件残差 |2κs·0.5−1|<1e-15，s=1/κ 随 κ 变化。
  N3：j∈{1/2,1,3/2,2,5/2,3} 时 s_j=1/(πj)，全部 |s_j−1|>0.1（最近 j=1/2 给 2/π≈0.63662，
      相对差 0.36338）；只有非物理 j=1/π 才给 s=1。
  N4：固定 P=1、γ=1 下取 (s,κ)=(0.5,2),(1,1),(2,0.5) 三组，全部弱场观测量逐位相同；
      再额外固定 κ=1 后仅 s=1 一组保留——缺的是独立固定 κ 的条件。
  H1（恒真）：在 N1 同类观测量上额外固定 κ=1，比较 s=1 与 s=2 两组，观测量必须出现
      相对差 >0.5，证明 N1 的不变性来自真实一参数对称性而非构造恒真。
  H2（恒真）：N3 的 j 换成 1/π，必须得 s=1（残差 <1e-15），证明 N3 判否来自 j 的容许集限制。

输出：同目录 p2228_results.json 与 images/p2228_write_slope_anchor_identifiability.png。
"""

import os
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
IMG_DIR = os.path.join(ROOT, "images")


def observables(s, kappa, lam, u):
    """由 h00=2 κ s u、hij=2 λ s u δij 计算一阶弱场观测量（u=Gm/(c^2 r)）。"""
    A = kappa * s * u
    B = lam * s * u
    phi = A                      # 牛顿势 / c^2
    redshift = A                 # 静态红移 z = ΔΦ/c²
    deflection = 2.0 * (A + B)   # 光线偏折 α（GR: 4u）
    shapiro = 2.0 * (A + B)      # Shapiro 系数（与 α 同组合）
    gamma = B / A if A != 0 else float("inf")
    return np.array([phi, redshift, deflection, shapiro]), gamma


def run_n():
    det = {}
    ok = {}

    # ---- N1：乘积退化 ----
    u = 1e-6
    base = (1.0, 1.0, 1.0)
    obs0, gam0 = observables(*base, u)
    max_rel = 0.0
    rows = []
    for rho in (0.5, 2.0, 10.0):
        s2, k2, l2 = rho * base[0], base[1] / rho, base[2] / rho
        obs2, gam2 = observables(s2, k2, l2, u)
        rel = float(np.max(np.abs(obs2 - obs0) / np.maximum(np.abs(obs0), 1e-300)))
        max_rel = max(max_rel, rel)
        rows.append({"rho": rho, "s": s2, "kappa": k2, "lambda": l2,
                     "max_rel_diff": rel, "gamma": gam2})
    ok["N1_weak_field_product_degeneracy"] = bool(max_rel < 1e-14)
    det["N1"] = {"base_obs": obs0.tolist(), "base_gamma": gam0,
                 "max_rel_diff": max_rel, "rows": rows}

    # ---- N2：视界锚只给乘积 ----
    horizon_ok = True
    s_list = []
    for kap in (0.5, 1.0, 2.0, 5.0):
        P = 1.0
        s = P / kap
        res = abs(2.0 * kap * s * 0.5 - 1.0)
        if res > 1e-15:
            horizon_ok = False
        s_list.append({"kappa": kap, "s": s, "residual": float(res)})
    ok["N2_horizon_anchor_product_only"] = bool(horizon_ok and len({round(r["s"], 12) for r in s_list}) == 4)
    det["N2"] = {"rows": s_list}

    # ---- N3：作用量-角动量候选的量子化斜率表 ----
    js = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    table = []
    all_far = True
    for j in js:
        sj = 1.0 / (math.pi * j)
        dev = abs(sj - 1.0)
        if dev <= 0.1:
            all_far = False
        table.append({"j": j, "s_j": float(sj), "abs_dev_from_1": float(dev)})
    min_dev = min(t["abs_dev_from_1"] for t in table)
    need_j = 1.0 / math.pi
    ok["N3_action_angular_momentum_candidate_rejected"] = bool(all_far and min_dev > 0.1 and need_j not in js)
    det["N3"] = {"table": table, "min_dev": float(min_dev), "required_j": float(need_j)}

    # ---- N4：归一口径敏感度与额外独立条件 ----
    u2 = 1e-6
    sets = [(0.5, 2.0), (1.0, 1.0), (2.0, 0.5)]
    obs_list = []
    for s, kap in sets:
        lam = kap  # 保持 gamma=1、Q=λs=P
        o, g = observables(s, kap, lam, u2)
        obs_list.append(o)
    max_span = float(max(np.max(np.abs(o - obs_list[0])) for o in obs_list))
    survivors = [s for s, kap in sets if abs(kap - 1.0) < 1e-15]
    ok["N4_normalization_sensitivity_and_extra_condition"] = bool(
        max_span < 1e-14 and survivors == [1.0]
    )
    det["N4"] = {"sets": sets, "max_span": max_span, "kappa1_survivors": survivors}

    # ---- H1：额外独立固定 κ=1 打破退化 ----
    o1, _ = observables(1.0, 1.0, 1.0, u)
    o2, _ = observables(2.0, 1.0, 1.0, u)
    rel_h1 = float(np.max(np.abs(o2 - o1) / np.maximum(np.abs(o1), 1e-300)))
    ok["H1_extra_kappa_condition_breaks_degeneracy"] = bool(rel_h1 > 0.5)
    det["H1"] = {"kappa_fixed": 1.0, "s_values": [1.0, 2.0], "max_rel_diff": rel_h1}

    # ---- H2：非物理 j=1/pi 恢复 s=1 ----
    j_unphys = 1.0 / math.pi
    s_unphys = 1.0 / (math.pi * j_unphys)
    ok["H2_unphysical_j_recovers_unit_slope"] = bool(abs(s_unphys - 1.0) < 1e-15)
    det["H2"] = {"j_unphysical": float(j_unphys), "s": float(s_unphys),
                 "residual": float(abs(s_unphys - 1.0))}

    return ok, det, {"N1_rows": rows, "N3_table": table, "u": u}


def make_figure(plot_data):
    det = plot_data["det"] if "det" in plot_data else {}
    rows = plot_data["N1_rows"]
    table = plot_data["N3_table"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # Panel A: 弱场观测量随 rho 的相对差
    ax = axes[0]
    rhos = [r["rho"] for r in rows]
    diffs = [max(r["max_rel_diff"], 1e-18) for r in rows]
    ax.plot(rhos, diffs, "o-", color="#4C78A8")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axhline(1e-14, color="crimson", ls="--", lw=1, label="threshold 1e-14")
    ax.set_xlabel("rescaling rho (s -> rho s, kappa -> kappa/rho, lambda -> lambda/rho)")
    ax.set_ylabel("max relative difference of observables")
    ax.set_title("N1: weak-field product degeneracy")
    ax.legend(fontsize=8)

    # Panel B: 候选斜率 s_j vs j
    ax = axes[1]
    js = [t["j"] for t in table]
    sj = [t["s_j"] for t in table]
    ax.plot(js, sj, "s-", color="#F58518", label="s_j = 1/(pi j)")
    ax.axhline(1.0, color="crimson", ls="--", lw=1.2, label="required s = 1")
    ax.set_xlabel("allowed j (units of hbar, half-integers)")
    ax.set_ylabel("map slope s_j")
    ax.set_title("N3: quantized action-angle candidate")
    ax.legend(fontsize=8)

    plt.tight_layout()
    os.makedirs(IMG_DIR, exist_ok=True)
    plt.savefig(os.path.join(IMG_DIR, "p2228_write_slope_anchor_identifiability.png"), dpi=160)
    plt.close(fig)


def run():
    ok, det, plot = run_n()
    n_keys = [k for k in ok if k.startswith("N")]
    h_keys = [k for k in ok if k.startswith("H")]
    summary = {
        "n_pass": int(sum(ok[k] for k in n_keys)), "n_total": len(n_keys),
        "h_pass": int(sum(ok[k] for k in h_keys)), "h_total": len(h_keys),
        "verdict": "Plan-N all pass" if all(ok.values()) else "Plan-N has failures",
    }
    results = {"criteria": ok, "summary": summary, "details": det}
    with open(os.path.join(HERE, "p2228_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    plot["det"] = det
    make_figure(plot)
    return results


if __name__ == "__main__":
    res = run()
    print(json.dumps(res["summary"], ensure_ascii=False))
    for k, v in res["criteria"].items():
        print(("PASS " if v else "FAIL ") + k)
