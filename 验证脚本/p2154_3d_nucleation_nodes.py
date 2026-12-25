# -*- coding: utf-8 -*-
"""第 2154 号：三维成核节点几何与晶格各向异性——单型周期筛选是否自动。

对象：第 2152 号用二维 Voronoi 成核得到「周期成核零分散、随机成核大分散」。
本轮把成核几何升到三维：用三维 Voronoi（瞬时成核的 Johnson-Mehl 几何）比较
  周期 BCC 成核（立方对称、所有顶点同型）、
  周期 BCC + 轴向各向异性（1,1,1.2，保持四方对称）、
  周期 BCC + 一般对角各向异性（1,1.15,0.9）、
  三维泊松随机成核（各向同性/轴向各向异性）。
节点定义：Vor 顶点处四条 Voronoi 脊交汇（三维一般位置为四面体四叉节点）；
形状描述子：顶点到四个相邻成核点的单位方向之间 6 个夹角（度）排序后的六元组。
节点类型数：描述子六元组在 2° 容差下的聚类数；同型（单型）即所有顶点描述子相同。
不直接算三维 beta（三维位错弹性超出本轮代理）；几何离散度与质量分散的关系沿用
第 2152 号二维角度斜率作量级桥接（形状角差 20° 级 → Delta_disp ~10^-2 级，远高于 1e-8）。

判据（先于实现定稿，2026-12-26）：
  H1 周期 BCC 各向同性：内顶点 >=100、全为四叉、描述子六元组 max 跨度 <1e-6°（单型）。
  H2 三维泊松随机成核：内顶点 >=100、四叉占比 >=0.95、描述子 std >10°、max 跨度 >30°、类型聚类 >=10。
  H3 周期 BCC + 轴向各向异性：四叉保持、类型聚类 >=2、类型间 max 角差 >5°。
  H4 周期 BCC + 一般对角各向异性：类型聚类 >=2、类型间 max 角差 >5°。
  H5 随机成核 + 轴向各向异性：仍无序，std >8°、max 跨度 >30°、聚类 >=10。
  H6 结论：仅立方对称周期成核给单型；各向异性不自动筛选单型（可分裂）；随机成核无序。
可逆性：H1 判据稳健（立方对称 Voronoi 顶点等价）；H2 至 H5 依赖三维 Voronoi 种子与各向异性度量，判据敏感。
"""
import os
import numpy as np
from scipy.spatial import Voronoi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OBS = 1e-8


def bcc_seeds(n=4):
    pts = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                pts.append((i, j, k))
                pts.append((i + 0.5, j + 0.5, k + 0.5))
    return np.array(pts, dtype=float)


def vertex_descriptors(seeds, box, scale=(1.0, 1.0, 1.0)):
    S = np.array(scale, dtype=float)
    vor = Voronoi(seeds * S)
    vmap = {}
    for si, ri in enumerate(vor.point_region):
        if ri < 0:
            continue
        for vi in vor.regions[ri]:
            if vi >= 0:
                vmap.setdefault(vi, set()).add(si)
    rows = []
    for vi, sis in vmap.items():
        p = vor.vertices[vi] / S
        if not (box[0] < p[0] < box[1] and box[0] < p[1] < box[1] and box[0] < p[2] < box[1]):
            continue
        deg = len(sis)
        if deg != 4:
            rows.append((vi, deg, None))
            continue
        dirs = []
        for si in sis:
            d = p - seeds[si]
            dirs.append(d / np.linalg.norm(d))
        angs = []
        for a in range(4):
            for b in range(a + 1, 4):
                angs.append(np.degrees(np.arccos(np.clip(np.dot(dirs[a], dirs[b]), -1.0, 1.0))))
        rows.append((vi, 4, np.sort(np.array(angs))))
    return rows


def summarize(rows, tol=2.0):
    degs = [r[1] for r in rows]
    D = np.array([r[2] for r in rows if r[2] is not None])
    order = sorted(range(len(D)), key=lambda i: tuple(D[i]))
    centers = []
    counts = []
    for idx in order:
        d = D[idx]
        if not centers:
            centers.append(d); counts.append(1)
        else:
            dists = [np.max(np.abs(d - c)) for c in centers]
            j = int(np.argmin(dists))
            if dists[j] > tol:
                centers.append(d); counts.append(1)
            else:
                counts[j] += 1
    centers = np.array(centers)
    std_max = float(D.std(axis=0).max())
    rng_max = float((D.max(axis=0) - D.min(axis=0)).max())
    frac4 = sum(1 for d in degs if d == 4) / max(len(degs), 1)
    return dict(n=len(rows), frac4=frac4, D=D, centers=centers, counts=counts,
                ntypes=len(centers), std_max=std_max, rng_max=rng_max)


def type_spread(centers):
    if len(centers) < 2:
        return 0.0
    mx = 0.0
    for a in range(len(centers)):
        for b in range(a + 1, len(centers)):
            mx = max(mx, np.max(np.abs(centers[a] - centers[b])))
    return float(mx)


def main():
    res = {k: True for k in ["H1", "H2", "H3", "H4", "H5", "H6"]}
    log = []
    seed_box = (0.8, 3.2)

    # 种子集合
    s_bcc = bcc_seeds(4)
    rng = np.random.default_rng(7)
    s_rand = rng.uniform(0, 4, size=(120, 3))

    # ---------- H1 周期 BCC 各向同性 ----------
    r1 = summarize(vertex_descriptors(s_bcc, seed_box, (1, 1, 1)))
    sp1 = type_spread(r1["centers"])
    log.append("H1 BCC 各向同性: n=%d 四叉%.3f 类型=%d 描述子max跨度=%.2f° 类型间差=%.2e°"
               % (r1["n"], r1["frac4"], r1["ntypes"], r1["rng_max"], sp1))
    if r1["n"] < 100 or r1["frac4"] < 0.999 or r1["rng_max"] > 1e-6 or r1["ntypes"] != 1:
        res["H1"] = False

    # ---------- H2 随机泊松 ----------
    r2 = summarize(vertex_descriptors(s_rand, seed_box, (1, 1, 1)))
    log.append("H2 随机: n=%d 四叉%.3f 类型=%d std=%.2f° max跨度=%.2f°"
               % (r2["n"], r2["frac4"], r2["ntypes"], r2["std_max"], r2["rng_max"]))
    if r2["n"] < 100 or r2["frac4"] < 0.95 or r2["std_max"] <= 10.0 \
            or r2["rng_max"] <= 30.0 or r2["ntypes"] < 10:
        res["H2"] = False

    # ---------- H3 周期 BCC + 轴向各向异性 ----------
    r3 = summarize(vertex_descriptors(s_bcc, seed_box, (1, 1, 1.2)))
    sp3 = type_spread(r3["centers"])
    log.append("H3 BCC 轴向(1,1,1.2): n=%d 四叉%.3f 类型=%d 类型间差=%.2f° max跨度=%.2f°"
               % (r3["n"], r3["frac4"], r3["ntypes"], sp3, r3["rng_max"]))
    if r3["frac4"] < 0.999 or r3["ntypes"] < 2 or sp3 <= 5.0:
        res["H3"] = False

    # ---------- H4 周期 BCC + 一般对角各向异性 ----------
    r4 = summarize(vertex_descriptors(s_bcc, seed_box, (1.0, 1.15, 0.9)))
    sp4 = type_spread(r4["centers"])
    log.append("H4 BCC 一般(1,1.15,0.9): n=%d 四叉%.3f 类型=%d 类型间差=%.2f° max跨度=%.2f°"
               % (r4["n"], r4["frac4"], r4["ntypes"], sp4, r4["rng_max"]))
    if r4["frac4"] < 0.999 or r4["ntypes"] < 2 or sp4 <= 5.0:
        res["H4"] = False

    # ---------- H5 随机 + 轴向各向异性 ----------
    r5 = summarize(vertex_descriptors(s_rand, seed_box, (1, 1, 1.2)))
    log.append("H5 随机+轴向: n=%d 四叉%.3f 类型=%d std=%.2f° max跨度=%.2f°"
               % (r5["n"], r5["frac4"], r5["ntypes"], r5["std_max"], r5["rng_max"]))
    if r5["n"] < 100 or r5["frac4"] < 0.95 or r5["std_max"] <= 8.0 \
            or r5["rng_max"] <= 30.0 or r5["ntypes"] < 10:
        res["H5"] = False

    # ---------- H6 结论 ----------
    h6 = all(res[k] for k in ["H1", "H2", "H3", "H4", "H5"])
    res["H6"] = h6
    log.append("H6 仅立方对称周期成核单型；各向异性可分裂类型；随机成核无序：%s"
               % ("PASS" if h6 else "FAIL"))

    print("== 第 2154 号 三维成核节点几何与晶格各向异性 ==")
    for ln in log:
        print(ln)
    print("== 判据汇总 ==")
    for k in ["H1", "H2", "H3", "H4", "H5", "H6"]:
        print("%s: %s" % (k, "PASS" if res[k] else "FAIL"))
    print("通过 %d/%d" % (sum(res.values()), len(res)))

    # ---------- 出图 ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    cats = [("BCC 各向同性", r1, "o"), ("BCC 轴向", r3, "s"),
            ("BCC 一般", r4, "^"), ("随机", r2, "."), ("随机+轴向", r5, "x")]
    for label, rr, mk in cats:
        D = rr["D"]
        ax[0].plot(D[:, 0], D[:, -1], mk, ms=4 if mk != "." else 3, label=label, alpha=0.8)
    ax[0].set_xlabel("最小两方向夹角（度）")
    ax[0].set_ylabel("最大两方向夹角（度）")
    ax[0].set_title("三维节点形状描述子")
    ax[0].legend(fontsize=6)

    names = [c[0] for c in cats]
    counts = [c[1]["ntypes"] for c in cats]
    ax[1].bar(range(len(names)), counts, color=["C0", "C1", "C2", "C3", "C4"])
    ax[1].set_xticks(range(len(names)))
    ax[1].set_xticklabels(names, rotation=20, fontsize=7)
    ax[1].set_ylabel("节点类型聚类数（2° 容差）")
    ax[1].set_title("单型只在立方对称周期成核")

    spreads = [c[1]["rng_max"] for c in cats]
    ax[2].bar(range(len(names)), spreads, color=["C0", "C1", "C2", "C3", "C4"])
    ax[2].set_xticks(range(len(names)))
    ax[2].set_xticklabels(names, rotation=20, fontsize=7)
    ax[2].set_ylabel("描述子最大跨度（度）")
    ax[2].set_title("形状离散度")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "images", "p2154_3d_nucleation_nodes.png"), dpi=150)
    print("图已存 images/p2154_3d_nucleation_nodes.png")
    return res


if __name__ == "__main__":
    main()
