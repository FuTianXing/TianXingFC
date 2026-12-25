# -*- coding: utf-8 -*-
"""第 2156 号：三维周期成核的对称类型分类——单型节点轨道条件。

对象：第 2154/2155 号只测了 SC/BCC 与两档各向异性。本轮把三维周期种子系统枚举：
  14 种 Bravais 点阵（各向同性欧氏 Voronoi）+ 两个多原子基点例子（HCP、金刚石立方）
  + 立方三晶格的轴向各向异性对照。
  节点 = 周期 Voronoi 顶点；对每个顶点取所有等距最近种子（CGAL/Qhull 数值容差 1e-5），
  以「顶点到各最近种子方向的全部两两夹角排序」为形状描述子；按度数分组、2° 容差聚类得
  节点类型数。单型 = 一个周期单元内全部顶点同属一个类型（同一对称轨道）。

判据（先于实现定稿，2026-12-26）：
  T1 冒烟：Cubic P=SC 度数 8 单型；Cubic I=BCC 度数 4 单型（复现 2154/2155）。
  T2 Cubic F=FCC：出现度数 4 与 6 两类，总类型数 2。
  T3 四方/正交 primitive：Tetragonal P 与 Orthorhombic P 均单型、度数 8。
  T4 14 种 Bravais 全表：单型 7 种（度数在 {4,6,8}），多型 7 种；其中唯一单型四叉为 Cubic I。
  T5 多原子基点：HCP 与金刚石立方均 >=2 型（基点破坏平移等价）。
  T6 立方轴向各向异性：SC 拉伸后仍单型 8 叉；BCC 拉伸后 2 型（同 2154 H3）；FCC 拉伸后 >=2 型。
  T7 总结论：单型四叉周期网络在 Bravais 中唯一为 BCC；其他单型为 6/8 叉退化点；
     多原子基点与一般各向异性不自动保单型。
说明：枚举的是 14 种 Bravais 点阵与 2 个基点例子，不是 230 空间群全枚举；度量取各向同性
欧氏（除 T6 对照）；节点 β/质量不在本轮计算（质量桥接见 2149/2152）。
可逆性：T1、T4 判据稳健（晶格对称分类）；T2/T3/T5/T6 依赖所选晶格参数与 2° 聚类容差，判据敏感。
"""
import os
import numpy as np
from itertools import product
from scipy.spatial import Voronoi


def lattice_params(a, b, c, alpha, beta, gamma):
    al, be, ga = np.deg2rad([alpha, beta, gamma])
    ax = np.array([a, 0.0, 0.0])
    bx = np.array([b * np.cos(ga), b * np.sin(ga), 0.0])
    cx = np.array([c * np.cos(be),
                   c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga),
                   c * np.sqrt(max(1 - np.cos(al)**2 - np.cos(be)**2 - np.cos(ga)**2
                                    + 2 * np.cos(al) * np.cos(be) * np.cos(ga), 0.0)) / np.sin(ga)])
    return np.column_stack([ax, bx, cx])


def all_seed_images(A, basis, shifts=(-2, -1, 0, 1, 2)):
    fracs = []
    for i, j, k in product(range(1), repeat=3):
        for b in basis:
            fracs.append([i + b[0], j + b[1], k + b[2]])
    fracs = np.array(fracs, float)
    pts = fracs @ A.T
    imgs = []
    for s in product(shifts, repeat=3):
        imgs.append(pts + (A @ np.array(s, float)))
    return np.vstack(imgs)


def vertex_types(A, basis, box=(0.5, 1.5), tol=2.0, dist_tol=1e-5):
    pts = all_seed_images(A, basis)
    vor = Voronoi(pts)
    Ainv = np.linalg.inv(A)
    rows = []
    for p in vor.vertices:
        f = Ainv @ p
        if not (box[0] - 1e-6 <= f[0] < box[1] - 1e-6 and
                box[0] - 1e-6 <= f[1] < box[1] - 1e-6 and
                box[0] - 1e-6 <= f[2] < box[1] - 1e-6):
            continue
        ds = np.linalg.norm(pts - p, axis=1)
        dmin = ds.min()
        sis = np.where(ds <= dmin + dist_tol * max(1.0, dmin))[0]
        m = len(sis)
        dirs = [(p - pts[si]) / np.linalg.norm(p - pts[si]) for si in sis]
        angs = []
        for ia in range(m):
            for ib in range(ia + 1, m):
                angs.append(np.degrees(np.arccos(np.clip(np.dot(dirs[ia], dirs[ib]), -1.0, 1.0))))
        rows.append((m, np.sort(np.array(angs))))
    bydeg = {}
    for m in sorted(set(r[0] for r in rows)):
        D = [r[1] for r in rows if r[0] == m]
        centers = []
        for d in D:
            if not centers:
                centers.append(d)
            elif min(np.max(np.abs(d - c)) for c in centers) > tol:
                centers.append(d)
        bydeg[m] = len(centers)
    return dict(n=len(rows), ntypes=sum(bydeg.values()), bydeg=bydeg)


def main():
    res = {k: True for k in ["T1", "T2", "T3", "T4", "T5", "T6", "T7"]}
    log = []

    cub = np.eye(3)
    ortho = np.diag([1.0, 1.1, 1.3])
    tetr = np.diag([1.0, 1.0, 1.3])
    mono = lattice_params(1, 1.1, 1.2, 90, 105, 90)
    tric = lattice_params(1, 1.1, 1.2, 80, 75, 85)
    hexa = lattice_params(1, 1, 1.6, 90, 90, 120)
    rhomb = lattice_params(1, 1, 1, 75, 75, 75)

    b1 = [(0, 0, 0)]
    bI = [(0, 0, 0), (0.5, 0.5, 0.5)]
    bF = [(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)]
    bC = [(0, 0, 0), (0.5, 0.5, 0)]
    bHCP = [(0, 0, 0), (2.0 / 3.0, 1.0 / 3.0, 0.5)]
    bDia = [(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5),
            (0.25, 0.25, 0.25), (0.25, 0.75, 0.75), (0.75, 0.25, 0.75), (0.75, 0.75, 0.25)]

    bravais = [
        ("Cubic P (SC)", cub, b1),
        ("Cubic I (BCC)", cub, bI),
        ("Cubic F (FCC)", cub, bF),
        ("Tetragonal P", tetr, b1),
        ("Tetragonal I", tetr, bI),
        ("Orthorhombic P", ortho, b1),
        ("Orthorhombic C", ortho, bC),
        ("Orthorhombic I", ortho, bI),
        ("Orthorhombic F", ortho, bF),
        ("Hexagonal P", hexa, b1),
        ("Rhombohedral P", rhomb, b1),
        ("Monoclinic P", mono, b1),
        ("Monoclinic C", mono, bC),
        ("Triclinic P", tric, b1),
    ]
    rows = {}
    for name, A, b in bravais:
        r = vertex_types(A, b)
        rows[name] = r
        log.append("%s: n=%d types=%d bydeg=%s" % (name, r["n"], r["ntypes"], r["bydeg"]))

    # T1
    r_sc = rows["Cubic P (SC)"]
    r_bcc = rows["Cubic I (BCC)"]
    if not (r_sc["ntypes"] == 1 and list(r_sc["bydeg"].keys()) == [8] and
            r_bcc["ntypes"] == 1 and list(r_bcc["bydeg"].keys()) == [4]):
        res["T1"] = False

    # T2 FCC
    r_fcc = rows["Cubic F (FCC)"]
    if not (r_fcc["ntypes"] == 2 and set(r_fcc["bydeg"].keys()) == {4, 6}):
        res["T2"] = False

    # T3 tetragonal/orthorhombic P
    r_tp = rows["Tetragonal P"]
    r_op = rows["Orthorhombic P"]
    if not (r_tp["ntypes"] == 1 and list(r_tp["bydeg"].keys()) == [8] and
            r_op["ntypes"] == 1 and list(r_op["bydeg"].keys()) == [8]):
        res["T3"] = False

    # T4 14 Bravais table
    single = [name for name, r in rows.items() if r["ntypes"] == 1]
    multi = [name for name, r in rows.items() if r["ntypes"] > 1]
    single_deg = {name: rows[name]["bydeg"] for name in single}
    single4 = [name for name in single if list(rows[name]["bydeg"].keys()) == [4]]
    log.append("T4 Bravais: n=%d 单型=%d 多型=%d 单型度数=%s 唯一单型四叉=%s"
               % (len(rows), len(single), len(multi), single_deg, single4))
    if not (len(rows) == 14 and len(single) == 7 and len(multi) == 7
            and single4 == ["Cubic I (BCC)"]):
        res["T4"] = False

    # T5 basis examples
    r_hcp = vertex_types(hexa, bHCP)
    r_dia = vertex_types(cub, bDia)
    log.append("T5 HCP: n=%d types=%d bydeg=%s; 金刚石: n=%d types=%d bydeg=%s"
               % (r_hcp["n"], r_hcp["ntypes"], r_hcp["bydeg"],
                  r_dia["n"], r_dia["ntypes"], r_dia["bydeg"]))
    if r_hcp["ntypes"] < 2 or r_dia["ntypes"] < 2:
        res["T5"] = False

    # T6 cubic axial anisotropy
    def scaled(A, s):
        return A @ np.diag([1.0, 1.0, s])
    r_sc_a = vertex_types(scaled(cub, 1.2), b1)
    r_bcc_a = vertex_types(scaled(cub, 1.2), bI)
    r_fcc_a = vertex_types(scaled(cub, 1.2), bF)
    log.append("T6 轴向(1,1,1.2): SC types=%d %s; BCC types=%d %s; FCC types=%d %s"
               % (r_sc_a["ntypes"], r_sc_a["bydeg"], r_bcc_a["ntypes"], r_bcc_a["bydeg"],
                  r_fcc_a["ntypes"], r_fcc_a["bydeg"]))
    if not (r_sc_a["ntypes"] == 1 and r_bcc_a["ntypes"] == 2 and r_fcc_a["ntypes"] >= 2):
        res["T6"] = False

    # T7 conclusion
    res["T7"] = all(res[k] for k in ["T1", "T2", "T3", "T4", "T5", "T6"])
    log.append("T7 结论：%s" % ("PASS" if res["T7"] else "FAIL"))

    print("== 第 2156 号 三维周期成核对称类型分类 ==")
    for ln in log:
        print(ln)
    print("== 判据汇总 ==")
    for k in ["T1", "T2", "T3", "T4", "T5", "T6", "T7"]:
        print("%s: %s" % (k, "PASS" if res[k] else "FAIL"))
    print("通过 %d/%d" % (sum(res.values()), len(res)))

    # ---------- 出图 ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    names = [n for n, _, _ in bravais]
    ntypes = [rows[n]["ntypes"] for n in names]
    colors = ["C0" if rows[n]["ntypes"] == 1 else "C3" for n in names]
    ax[0].barh(range(len(names)), ntypes, color=colors)
    ax[0].set_yticks(range(len(names)))
    ax[0].set_yticklabels(names, fontsize=8)
    ax[0].set_xlabel("节点类型数")
    ax[0].set_title("14 种 Bravais：单型(蓝) vs 多型(红)")
    ax[0].invert_yaxis()

    x = np.arange(len(single))
    degs = [list(rows[n]["bydeg"].keys())[0] for n in single]
    ax[1].bar(x, degs, color=["C1" if n == "Cubic I (BCC)" else "C2" for n in single])
    ax[1].set_xticks(x)
    ax[1].set_xticklabels([n.split(" (")[0].replace("Orthorhombic", "Ortho").replace("Monoclinic", "Mono")
                           for n in single], rotation=35, fontsize=7)
    ax[1].set_ylabel("单型晶格的顶点叉数")
    ax[1].set_title("唯一单型四叉：BCC")

    names_t6 = ["SC", "BCC", "FCC"]
    vals = [r_sc["ntypes"], r_bcc["ntypes"], r_fcc["ntypes"],
            r_sc_a["ntypes"], r_bcc_a["ntypes"], r_fcc_a["ntypes"]]
    ax[2].bar(range(6), vals, color=["C0", "C0", "C0", "C1", "C1", "C1"])
    ax[2].set_xticks(range(6))
    ax[2].set_xticklabels(["SC\n各向同性", "BCC\n各向同性", "FCC\n各向同性",
                           "SC\n轴向", "BCC\n轴向", "FCC\n轴向"], fontsize=7)
    ax[2].set_ylabel("节点类型数")
    ax[2].set_title("立方晶格：各向异性分裂类型")
    fig.tight_layout()
    fig.savefig(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "images", "p2156_bravais_classes.png"), dpi=150)
    print("图已存 images/p2156_bravais_classes.png")
    return res


if __name__ == "__main__":
    main()
