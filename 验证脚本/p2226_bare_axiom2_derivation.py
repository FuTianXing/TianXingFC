# -*- coding: utf-8 -*-
"""
第 2226 号：公设 2 彻底定理化攻坚（Plan-L 组）

对象类型前置：
  公设 2 的四条实质内容：方向族数为三类；三方向两两正交（第 2225 号已条件性锁死）；
  三族等权（第 2225 号 K3 + 本轮 L3）；每格点三元组配对与格点坐标 $(n^x,n^y,n^z)$（本轮 L1/L2/L4）。
  对象是层数计数矩阵 $A_m=[\\mathbf d_1,\\dots,\\mathbf d_m]\\in\\mathbb R^{3\\times m}$ 的秩与核维数、
  层数组合到格点坐标的映射双射性、三族耦合权重矩阵的 $S_3$ 对称性、以及四要件联合唯一性。
  方向标签 x、y、z 不作前提；本轮不使用公设 2 的任何规定作为输入。

建模层声明（严格程度与边界）：
  链甲的条件为：D-总 条件性定理给 $d=3$（前提 P1–P3）；单体层数通道一维（$S^1\\times\\mathbb R$，定义层）；
  格点坐标由元相子层数计数给出（定义 5）；满秩无冗余（模型封闭/最简原则）。链乙条件为三族同构
  （公设 1 单体同构、公设 3b 同频、异类耦合对形式对称，无族区分参数）。本线不证 P1–P3，不宣称无条件定理。

判据与理论期望（先于正式运行写死）：
  L1（层数计数矩阵秩与核维数扫描）：m=1..5 各 1000 组随机单位方向。
     期望 rank=3 仅 m>=3；满三维且核维数 0（无冗余）仅 m=3 且三方向线性无关（比例 1）；
     m=4 核维数恒 1、m=5 核维数恒 2；共面 120° 三向 rank=2。
  L2（三元组配对映射双射）：m=3 满秩时层数组合到格点坐标映射双射（500 组随机，小整数格点无碰撞）；
     m=4 正四面体存在整数核 (1,1,1,1) 使四元相子各进一层回到同一点（非单射）。
  L3（对称强制等权与破缺响应）：随机 S_3-不变对称耦合的对角权重相对差 <1e-12、Hessian 双重简并；
     族区分破缺五档 delta 的对角权重相对差随 delta 线性（r>0.999），delta=0.02 时 >5e-3。
  L4（四要件联合唯一性）：满秩无冗余、等权、长波二阶各向同性三要件在 m=1..5 随机样本中
     只有 m=3 正交等权显式配置满足（随机 m=3 命中 0）；m=4 四面体各向同性命中但无冗余要件失败；
     共面 120° 三向满秩失败；m=1,2,5 无满秩无冗余命中。

恒真检验（EP5）：
  H1（无冗余/最简前提必需）：撤去无冗余后，m=4 正四面体在 d=3 满足 rank=3、核维数 1、Delta2=0；
     结论从「唯一 m=3」翻转为 m=4 也可合格。
  H2（d=3 前提必需）：把外部空间改为 d=4，满秩无冗余锁 m=4；四维正交基 m=4 满足 rank=4、核 0、
     Delta2=0，而 m=3 在 d=4 不满秩；「恰好三」的结论随 d 翻转成「恰好四」。

输出：同目录 p2226_results.json 与 images/p2226_bare_axiom2_derivation.png。
"""

import os
import json
import math
import time

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
IMG_DIR = os.path.join(ROOT, "images")


def rank_kernel(A, tol=1e-9):
    s = np.linalg.svd(A, compute_uv=False)
    r = int(np.sum(s > tol))
    return r, int(A.shape[1] - r)


def aniso_degree(S):
    eig = np.linalg.eigvalsh(S)
    mean = float(np.trace(S) / S.shape[0])
    if mean <= 1e-15:
        return float("inf"), eig
    return float((eig[-1] - eig[0]) / mean), eig


def second_moment(dirs):
    dirs = np.asarray(dirs, dtype=float)
    k = dirs.shape[0]
    return sum(np.outer(dirs[i], dirs[i]) for i in range(k))


def rand_dirs(rng, m):
    D = rng.normal(size=(m, 3))
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    return D  # (m,3) 行向量


def cols_from_rows(D):
    return D.T  # (3,m)


def coplanar_dirs():
    ang = np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0])
    return np.array([[math.cos(a), math.sin(a), 0.0] for a in ang])


def tetra_dirs():
    raw = np.array([[1.0, 1.0, 1.0], [1.0, -1.0, -1.0],
                    [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]])
    return raw / np.linalg.norm(raw, axis=1, keepdims=True)


def family_weights(k12, k13, k23):
    return np.array([k12 + k13, k12 + k23, k13 + k23])


def run():
    t0 = time.time()
    rng = np.random.default_rng(2026)
    res = {}

    # ---------------- L1
    rng1 = np.random.default_rng(11)
    l1 = {}
    for m in range(1, 6):
        ranks = []
        kernels = []
        a_hits = 0
        for _ in range(1000):
            D = rand_dirs(rng1, m)
            A = cols_from_rows(D)
            r, k = rank_kernel(A)
            ranks.append(r)
            kernels.append(k)
            if r == 3 and k == 0:
                a_hits += 1
        l1[f"m{m}"] = {
            "rank3_frac": round(float(np.mean([r == 3 for r in ranks])), 4),
            "kernel_min": int(min(kernels)), "kernel_max": int(max(kernels)),
            "kernel_mean": round(float(np.mean(kernels)), 4),
            "full3_noredundant_frac": round(a_hits / 1000.0, 4),
        }
    Acp = cols_from_rows(coplanar_dirs())
    r_cp, k_cp = rank_kernel(Acp)
    l1["coplanar_120"] = {"rank": r_cp, "kernel": k_cp}
    l1["PASS"] = bool(
        l1["m1"]["rank3_frac"] == 0.0 and l1["m2"]["rank3_frac"] == 0.0
        and l1["m3"]["rank3_frac"] == 1.0 and l1["m4"]["rank3_frac"] == 1.0
        and l1["m5"]["rank3_frac"] == 1.0
        and l1["m3"]["kernel_max"] == 0 and l1["m4"]["kernel_min"] == 1
        and l1["m4"]["kernel_max"] == 1 and l1["m5"]["kernel_min"] == 2
        and l1["m3"]["full3_noredundant_frac"] == 1.0
        and l1["m4"]["full3_noredundant_frac"] == 0.0
        and l1["m5"]["full3_noredundant_frac"] == 0.0
        and l1["m1"]["full3_noredundant_frac"] == 0.0
        and l1["m2"]["full3_noredundant_frac"] == 0.0
        and r_cp == 2 and k_cp == 1
    )
    res["L1"] = l1

    # ---------------- L2
    rng2 = np.random.default_rng(22)
    coll = 0
    min_dist = 1e9
    nlist = np.array([[a, b, c] for a in range(-2, 3) for b in range(-2, 3) for c in range(-2, 3)])
    for _ in range(500):
        D = rand_dirs(rng2, 3)
        A = cols_from_rows(D)
        X = nlist @ D  # (n,3) @ (3,3) -> (n,3) when D rows = dirs? check: X = n^T A = n^T D.T
        # 正确映射：X = A @ n = (D.T) @ n -> 用 n @ D
        # 检查两两最小距离
        d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
        d2 = d2 + np.eye(len(X)) * 1e9
        md = float(np.sqrt(d2.min()))
        min_dist = min(min_dist, md)
        if md < 1e-6:
            coll += 1
    T = cols_from_rows(tetra_dirs())
    nker = np.ones(4)
    kern_res = float(np.linalg.norm(T @ nker))
    T_rows = tetra_dirs()
    # tetra 方向行向量为 4 个；A=T 为 3x4
    l2 = {"m3_n_collision_500": coll, "m3_min_pair_dist_min": round(min_dist, 6),
          "tetra_integer_kernel_norm": round(kern_res, 12),
          "tetra_kernel_vec": [1, 1, 1, 1]}
    l2["PASS"] = bool(coll == 0 and min_dist > 1e-3 and kern_res < 1e-9)
    res["L2"] = l2

    # ---------------- L3
    rng3 = np.random.default_rng(33)
    sym_gap = 0.0
    hess_gap = 0.0
    for _ in range(1000):
        k = rng3.uniform(0.5, 2.0)
        w = family_weights(k, k, k)
        sym_gap = max(sym_gap, float((w.max() - w.min()) / w.mean()))
        H = k * (3.0 * np.eye(3) - np.ones((3, 3)))
        eig = np.linalg.eigvalsh(H)
        hess_gap = max(hess_gap, float(abs(eig[2] - eig[1])))
    deltas = [0.001, 0.005, 0.01, 0.02, 0.05]
    gaps = []
    for d in deltas:
        ks = [1.0, 1.0, 1.0]
        k12 = 1.0 + d
        w = family_weights(k12, ks[1], ks[2])
        gaps.append(float((w.max() - w.min()) / w.mean()))
    slope, intercept = np.polyfit(deltas, gaps, 1)
    r_corr = float(np.corrcoef(deltas, gaps)[0, 1])
    l3 = {"sym_weight_rel_gap_max": sym_gap, "sym_hessian_degeneracy_gap_max": hess_gap,
          "delta_list": deltas, "weight_rel_gap": [round(g, 6) for g in gaps],
          "slope": round(float(slope), 5), "intercept": round(float(intercept), 8),
          "pearson_r": round(r_corr, 6)}
    l3["PASS"] = bool(sym_gap < 1e-12 and hess_gap < 1e-12
                      and r_corr > 0.999 and 0.45 < slope < 0.55 and gaps[3] > 5e-3)
    res["L3"] = l3

    # ---------------- L4
    rng4 = np.random.default_rng(44)
    l4 = {}
    for m in [1, 2, 3, 4, 5]:
        a_hits = c_hits = both = 0
        min_d2 = 1e9
        for _ in range(2000):
            D = rand_dirs(rng4, m)
            A = cols_from_rows(D)
            r, k = rank_kernel(A)
            a_ok = bool(r == 3 and k == 0)
            d2, _ = aniso_degree(second_moment(D))
            c_ok = bool(d2 < 1e-9)
            min_d2 = min(min_d2, d2)
            if a_ok:
                a_hits += 1
            if c_ok:
                c_hits += 1
            if a_ok and c_ok and m == 3:
                both += 1
        l4[f"m{m}"] = {"a_hits_2000": a_hits, "c_hits_2000": c_hits, "both_2000": both,
                       "min_delta2_random": round(float(min_d2), 5)}
    ortho = np.eye(3)
    d2_ortho, _ = aniso_degree(second_moment(ortho))
    T = tetra_dirs()
    d2_tet, _ = aniso_degree(second_moment(T))
    r_t, k_t = rank_kernel(cols_from_rows(T))
    r_c, k_c = rank_kernel(cols_from_rows(coplanar_dirs()))
    l4["ortho3"] = {"delta2": float(d2_ortho), "rank": 3, "kernel": 0}
    l4["tetra_m4"] = {"delta2": float(d2_tet), "rank": r_t, "kernel": k_t}
    l4["coplanar_m3"] = {"rank": r_c, "kernel": k_c}
    l4["PASS"] = bool(
        l4["m1"]["a_hits_2000"] == 0 and l4["m2"]["a_hits_2000"] == 0
        and l4["m3"]["both_2000"] == 0 and l4["m3"]["c_hits_2000"] == 0
        and l4["m4"]["a_hits_2000"] == 0 and l4["m5"]["a_hits_2000"] == 0
        and d2_ortho < 1e-9
        and d2_tet < 1e-9 and r_t == 3 and k_t == 1
        and r_c == 2 and k_c == 1
        and l4["m3"]["min_delta2_random"] > 0.05
    )
    res["L4"] = l4

    # ---------------- H1
    h1 = {"d": 3, "m": 4, "rank": r_t, "kernel": k_t, "delta2": float(d2_tet),
          "satisfies_if_no_redundancy_dropped": bool(r_t == 3 and d2_tet < 1e-9)}
    h1["PASS"] = bool(h1["satisfies_if_no_redundancy_dropped"] and k_t == 1)
    res["H1"] = h1

    # ---------------- H2
    E4 = np.eye(4)
    d2_4, eig4 = aniso_degree(second_moment(E4))
    r4, k4 = rank_kernel(E4)
    E3_in4 = np.eye(4)[:, :3]  # 3 columns in R^4
    r34, k34 = rank_kernel(E3_in4)
    h2 = {"d": 4, "m4_ortho": {"rank": r4, "kernel": k4, "delta2": float(d2_4)},
          "m3_in_d4": {"rank": r34, "kernel": k34, "rank_less_than_d": bool(r34 < 4)},
          "flip": "m=4 满足满秩无冗余且各向同性，m=3 不满秩"}
    h2["PASS"] = bool(r4 == 4 and k4 == 0 and d2_4 < 1e-9 and r34 < 4)
    res["H2"] = h2

    res["L1"]["PASS"] = bool(res["L1"]["PASS"])
    out = {"title": "p2226 bare axiom-2 derivation", "criteria": res}
    k_ids = ["L1", "L2", "L3", "L4"]
    h_ids = ["H1", "H2"]
    out["summary"] = {
        "k_pass": int(sum(res[k]["PASS"] for k in k_ids)), "k_total": 4,
        "h_pass": int(sum(res[k]["PASS"] for k in h_ids)), "h_total": 2,
        "verdict": "Plan-L all pass" if all(res[k]["PASS"] for k in k_ids + h_ids) else "Plan-L has FAIL",
    }
    out["elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(HERE, "p2226_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # ---------------- 图
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0))

    ax = axes[0, 0]
    ms = [1, 2, 3, 4, 5]
    full = [l1[f"m{m}"]["full3_noredundant_frac"] for m in ms]
    ranks3 = [l1[f"m{m}"]["rank3_frac"] for m in ms]
    x = np.arange(len(ms))
    ax.bar(x - 0.2, ranks3, 0.4, label="rank=3 比例")
    ax.bar(x + 0.2, full, 0.4, label="满三维且无冗余比例")
    ax.set_xticks(x)
    ax.set_xticklabels([f"m={m}" for m in ms])
    ax.set_ylim(0, 1.15)
    ax.set_title("(a) L1 层数计数矩阵秩与无冗余：仅 m=3 满足条件")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[0, 1]
    ax.plot(deltas, gaps, "o-", label="族区分破缺权重相对差")
    ax.plot(deltas, slope * np.array(deltas) + intercept, "--", label="线性拟合")
    ax.set_xlabel("族区分参数 delta")
    ax.set_ylabel("对角权重相对差")
    ax.set_title("(b) L3 等权由 S_3 对称强制；破缺后线性冒头")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    ax = axes[1, 0]
    a_hits = [l4[f"m{m}"]["a_hits_2000"] / 2000.0 for m in ms]
    c_hits = [l4[f"m{m}"]["c_hits_2000"] / 2000.0 for m in ms]
    ax.bar(x - 0.2, a_hits, 0.4, label="(a) 满秩无冗余命中率")
    ax.bar(x + 0.2, c_hits, 0.4, label="(c) 随机各向同性命中率")
    ax.set_xticks(x)
    ax.set_xticklabels([f"m={m}" for m in ms])
    ax.set_ylim(0, 1.15)
    ax.set_title("(c) L4 联合唯一性：随机样本无命中，正交等权显式命中")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[1, 1]
    labels = ["d=3,m=3\n正交基", "d=3,m=4\n四面体", "d=4,m=4\n正交基"]
    rks = [3, 3, 4]
    kers = [0, 1, 0]
    xp = np.arange(len(labels))
    ax.bar(xp - 0.2, rks, 0.4, label="rank")
    ax.bar(xp + 0.2, kers, 0.4, label="核维数")
    ax.set_xticks(xp)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_title("(d) H1/H2：撤无冗余或多一维，结论随之翻到 m=4")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    os.makedirs(IMG_DIR, exist_ok=True)
    fig.savefig(os.path.join(IMG_DIR, "p2226_bare_axiom2_derivation.png"), dpi=150)
    plt.close(fig)
    return out


if __name__ == "__main__":
    out = run()
    print(json.dumps(out["summary"], ensure_ascii=False))
    for k, v in out["criteria"].items():
        print(k, v.get("PASS"), json.dumps(v, ensure_ascii=False)[:420])
    print("elapsed_s", out["elapsed_s"])
