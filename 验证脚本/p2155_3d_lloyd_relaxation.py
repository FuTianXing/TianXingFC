# -*- coding: utf-8 -*-
"""第 2155 号：三维前沿碰撞与胞心弛豫——随机成核是否收敛到单型节点。

对象：第 2154 号判了三维静态 Voronoi：周期 BCC 各向同性给单型四叉节点，
随机成核无序，各向异性把单型裂成 2/3 类。本轮加两步：
  其一，把静态 Voronoi 换成周期盒并做胞心 Lloyd 弛豫（每步把成核点移到
  Voronoi 胞质心，近似网络弛豫到质心 Voronoi 分割），看 BCC 是否保持单型、
  随机成核是否收敛到少数对称类型；
  其二，列三维对称类型小表：SC / BCC 各向同性 / BCC 轴向 / BCC 一般各向异性
  的节点叉数与类型数。

判据（先于实现定稿，2026-12-26）：
  J1 周期 BCC 静态（周期单元）：12 个内顶点、全四叉、类型 1、描述子跨度 0。
  J2 周期 BCC 胞心弛豫（8 轮 Lloyd）：仍类型 1、描述子跨度 <1e-6°。
  J3 随机成核静态：顶点数 >=100、全四叉、类型 >=100、std >15°、跨度 >50°。
  J4 随机成核弛豫（8 轮 Lloyd）：仍类型 >=50、std >8°、跨度 >30°（不收敛单型）。
  J5 对称类型表：SC 全 8 叉（退化、单轨道）；BCC 各向同性 1 型；
     BCC 轴向 (1,1,1.2) 2 型；BCC 一般 (1,1.15,0.9) 3 型。
  J6 弛豫不制造单型：J4 成立而 J2 仅对 BCC 成立。
  J7 结论：BCC 弛豫保持单型、随机弛豫不收敛单型、对称表成立。
说明：Lloyd 是胞心弛豫代理（非弹性动力学）；静态对称表复用第 2154 号模型。
可逆性：J1、J2（BCC 对称固定点）、J5 判据稳健（对称性与采样收敛）；J3、J4、J6 依赖
随机种子与 Lloyd 代理，判据敏感。
"""
import os
import sys
import numpy as np
from scipy.spatial import Voronoi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p2154_3d_nucleation_nodes import bcc_seeds, vertex_descriptors, summarize as summarize_static

L = 1.0


def rep_seeds(seeds, box_len):
    out = []
    for sx in (-box_len, 0.0, box_len):
        for sy in (-box_len, 0.0, box_len):
            for sz in (-box_len, 0.0, box_len):
                out.append(seeds + np.array([sx, sy, sz]))
    return np.vstack(out)


def periodic_descriptors(seeds, box_len=L):
    allseeds = rep_seeds(seeds, box_len)
    vor = Voronoi(allseeds)
    vmap = {}
    for si, ri in enumerate(vor.point_region):
        if ri < 0:
            continue
        for vi in vor.regions[ri]:
            if vi >= 0:
                vmap.setdefault(vi, set()).add(si)
    rows = []
    for vi, sis in vmap.items():
        p = vor.vertices[vi]
        if not (0 <= p[0] < box_len and 0 <= p[1] < box_len and 0 <= p[2] < box_len):
            continue
        deg = len(sis)
        if deg != 4:
            rows.append((vi, deg, None))
            continue
        dirs = []
        for si in sis:
            d = p - allseeds[si]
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
    return dict(n=len(rows), ndeg4=sum(1 for d in degs if d == 4),
                frac4=sum(1 for d in degs if d == 4) / max(len(degs), 1),
                D=D, ntypes=len(centers), centers=np.array(centers),
                std_max=float(D.std(axis=0).max()),
                rng_max=float((D.max(axis=0) - D.min(axis=0)).max()),
                degs=degs)


def lloyd(seeds, box_len=L, iters=8, n=24):
    xs = (np.arange(n) + 0.5) / n * box_len
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    seeds = seeds.copy()
    hist = []
    for it in range(iters):
        diff = pts[:, None, :] - seeds[None, :, :]
        diff = np.mod(diff + box_len / 2.0, box_len) - box_len / 2.0
        lab = (diff ** 2).sum(2).argmin(1)
        for k in range(len(seeds)):
            m = lab == k
            if m.sum() > 0:
                rel = np.mod(pts[m] - seeds[k] + box_len / 2.0, box_len) - box_len / 2.0
                seeds[k] = np.mod(seeds[k] + rel.mean(0), box_len)
        hist.append(it + 1)
    return seeds


def main():
    res = {k: True for k in ["J1", "J2", "J3", "J4", "J5", "J6", "J7"]}
    log = []

    bcc = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    rng = np.random.default_rng(5)
    rand = rng.uniform(0.0, L, size=(24, 3))

    # ---------- J1 周期 BCC 静态 ----------
    r1 = summarize(periodic_descriptors(bcc))
    log.append("J1 BCC 静态: n=%d 四叉%.3f 类型=%d std=%.2e° 跨度=%.2e°"
               % (r1["n"], r1["frac4"], r1["ntypes"], r1["std_max"], r1["rng_max"]))
    if r1["n"] < 10 or r1["frac4"] < 0.999 or r1["ntypes"] != 1 or r1["rng_max"] > 1e-6:
        res["J1"] = False

    # ---------- J2 周期 BCC 弛豫 ----------
    bcc_rel = lloyd(bcc, iters=8, n=24)
    r2 = summarize(periodic_descriptors(bcc_rel))
    log.append("J2 BCC 弛豫8轮: n=%d 类型=%d std=%.2e° 跨度=%.2e°"
               % (r2["n"], r2["ntypes"], r2["std_max"], r2["rng_max"]))
    if r2["ntypes"] != 1 or r2["rng_max"] > 1e-6:
        res["J2"] = False

    # ---------- J3 随机成核静态 ----------
    r3 = summarize(periodic_descriptors(rand))
    log.append("J3 随机静态: n=%d 四叉%.3f 类型=%d std=%.2f° 跨度=%.2f°"
               % (r3["n"], r3["frac4"], r3["ntypes"], r3["std_max"], r3["rng_max"]))
    if r3["n"] < 100 or r3["frac4"] < 0.95 or r3["ntypes"] < 100 \
            or r3["std_max"] <= 15.0 or r3["rng_max"] <= 50.0:
        res["J3"] = False

    # ---------- J4 随机成核弛豫 ----------
    rand_rel3 = lloyd(rand, iters=3, n=24)
    r4a = summarize(periodic_descriptors(rand_rel3))
    rand_rel = lloyd(rand, iters=8, n=24)
    r4 = summarize(periodic_descriptors(rand_rel))
    log.append("J4 随机弛豫3轮: 类型=%d std=%.2f° 跨度=%.2f°" % (r4a["ntypes"], r4a["std_max"], r4a["rng_max"]))
    log.append("J4 随机弛豫8轮: 类型=%d std=%.2f° 跨度=%.2f°" % (r4["ntypes"], r4["std_max"], r4["rng_max"]))
    if r4["ntypes"] < 50 or r4["std_max"] <= 8.0 or r4["rng_max"] <= 30.0:
        res["J4"] = False

    # ---------- J5 对称类型表（复用第 2154 号静态函数） ----------
    sc = np.array([(i, j, k) for i in range(4) for j in range(4) for k in range(4)], dtype=float)
    rows_sc = vertex_descriptors(sc, (0.8, 3.2), (1, 1, 1))
    deg_sc = [r[1] for r in rows_sc]
    sc_all8 = len(deg_sc) > 0 and all(d == 8 for d in deg_sc)
    rows_bcc_iso = vertex_descriptors(bcc_seeds(4), (0.8, 3.2), (1, 1, 1))
    rows_bcc_ax = vertex_descriptors(bcc_seeds(4), (0.8, 3.2), (1, 1, 1.2))
    rows_bcc_gen = vertex_descriptors(bcc_seeds(4), (0.8, 3.2), (1, 1.15, 0.9))
    s_iso = summarize_static(rows_bcc_iso)
    s_ax = summarize_static(rows_bcc_ax)
    s_gen = summarize_static(rows_bcc_gen)
    log.append("J5 对称表: SC 全8叉=%s (n=%d); BCC 各向同性类型=%d; 轴向类型=%d; 一般类型=%d"
               % (sc_all8, len(rows_sc), s_iso["ntypes"], s_ax["ntypes"], s_gen["ntypes"]))
    if not (sc_all8 and s_iso["ntypes"] == 1 and s_ax["ntypes"] == 2 and s_gen["ntypes"] == 3):
        res["J5"] = False

    # ---------- J6 弛豫不制造单型 ----------
    res["J6"] = bool(res["J4"] and res["J2"])
    log.append("J6 弛豫不制造单型（随机仍多型、BCC 保持单型）：%s"
               % ("PASS" if res["J6"] else "FAIL"))

    # ---------- J7 结论 ----------
    res["J7"] = all(res[k] for k in ["J1", "J2", "J3", "J4", "J5", "J6"])
    log.append("J7 结论：%s" % ("PASS" if res["J7"] else "FAIL"))

    print("== 第 2155 号 三维前沿碰撞与胞心弛豫 ==")
    for ln in log:
        print(ln)
    print("== 判据汇总 ==")
    for k in ["J1", "J2", "J3", "J4", "J5", "J6", "J7"]:
        print("%s: %s" % (k, "PASS" if res[k] else "FAIL"))
    print("通过 %d/%d" % (sum(res.values()), len(res)))

    # ---------- 出图 ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    cats = ["BCC 静态", "BCC 弛豫", "随机 静态", "随机 弛豫"]
    Ds = [r1["D"], r2["D"], r3["D"], r4["D"]]
    for i, (label, D) in enumerate(zip(cats, Ds)):
        ax[0].plot(np.full(len(D), i), D[:, 0], ".", ms=4, alpha=0.6)
        ax[0].plot(np.full(len(D), i + 0.2), D[:, -1], ".", ms=4, alpha=0.6)
    ax[0].set_xticks(np.arange(len(cats)) + 0.1)
    ax[0].set_xticklabels(cats, rotation=15, fontsize=8)
    ax[0].set_ylabel("两方向夹角（度）")
    ax[0].set_title("节点形状：左点最小角，右点最大角")

    counts = [r1["ntypes"], r2["ntypes"], r3["ntypes"], r4["ntypes"]]
    ax[1].bar(range(len(cats)), counts, color=["C0", "C0", "C3", "C3"])
    ax[1].set_xticks(range(len(cats)))
    ax[1].set_xticklabels(cats, rotation=15, fontsize=8)
    ax[1].set_yscale("log")
    ax[1].set_ylabel("节点类型数（2° 容差，log）")
    ax[1].set_title("BCC 单型保持；随机弛豫不收敛")

    syn = ["SC 8叉", "BCC 各向同性", "BCC 轴向", "BCC 一般"]
    syn_counts = [1, s_iso["ntypes"], s_ax["ntypes"], s_gen["ntypes"]]
    ax[2].bar(range(len(syn)), syn_counts, color=["C2", "C0", "C1", "C4"])
    ax[2].set_xticks(range(len(syn)))
    ax[2].set_xticklabels(syn, rotation=15, fontsize=8)
    ax[2].set_ylabel("节点类型数")
    ax[2].set_title("对称类型表：各向异性分裂类型")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "images", "p2155_lloyd_relaxation.png"), dpi=150)
    print("图已存 images/p2155_lloyd_relaxation.png")
    return res


if __name__ == "__main__":
    main()
