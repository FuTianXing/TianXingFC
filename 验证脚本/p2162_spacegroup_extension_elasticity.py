# -*- coding: utf-8 -*-
"""第 2162 号：非点式/多原子基点结晶结构扩展与显式位错线张力对照。

前一优先（体积约束三维干泡沫求解器）经两轮预检（第 2161 号）仍不可靠；本轮执行第二优先：
  一、把第 2156 号的 14 种 Bravais 点阵扩到 10 个多原子基点/非点式结构（CsCl、NaCl、
      zincblende、wurtzite、perovskite、fluorite、A15、rutile、beta-Sn、HCP），
      用同一三维 Voronoi 顶点描述子分类（2° 容差），看是否出现 BCC 之外的单型四叉候选。
  二、显式位错线张力对照：周期盒内比较 BCC 周期网络（16 胞）与 3 个 Poisson 随机网络
      （16 胞）的位错线总长度（$E_{\\rm line}\\propto\\sum L$）与边长变异系数 CV。
判据（先于实现定稿，2026-12-26）：
  Q1 CsCl 与 BCC 同构：单型、4 叉（types=1、bydeg={4:1}）。
  Q2 10 个结构：单型仅 CsCl(4 叉) 与 NaCl(8 叉)，其余 8 个结构类型数 >=2。
  Q3 非点式/多原子基点结构（zincblende、wurtzite、perovskite、fluorite、A15、rutile、
     beta-Sn、HCP）全部类型数 >=2（不因高对称空间群而自动单型）。
  Q4 Q1 至 Q3 合取：扩到 10 结构后单型 4 叉仍只有 BCC 类。
  Q5 线张力对照：BCC 边长 CV<1e-6；3 个 Poisson 随机网络边长 CV 均 >0.5。
  Q6 总边长密度比（随机/BCC）在 [1.02,1.30]（线张力只给 O(10%) 选择，不是单型机制）。
  Q7 结论合取：单型 4 叉仍只有 BCC 类；显式线张力只给约 10% 偏好，无法弥补点分散 10^6 级缺口。
可逆性：Q1 至 Q4 判据稳健（结构坐标与 Voronoi 类型分类）；Q5、Q6 对随机实现与格点尺寸敏感。
"""
import os
import itertools
import numpy as np
from scipy.spatial import Voronoi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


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
    fracs = np.array(basis, float)
    pts = fracs @ A.T
    imgs = [pts + (A @ np.array(s, float)) for s in itertools.product(shifts, repeat=3)]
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
            if not centers or min(np.max(np.abs(d - c)) for c in centers) > tol:
                centers.append(d)
        bydeg[m] = len(centers)
    return dict(n=len(rows), ntypes=sum(bydeg.values()), bydeg=bydeg)


def bcc_seeds(L=1.0, n=2):
    a = L / n
    pts = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                pts.append((i * a, j * a, k * a))
                pts.append((i * a + a / 2, j * a + a / 2, k * a + a / 2))
    return np.array(pts)


def edge_stats(seeds, L=1.0):
    reps = np.array(list(itertools.product((-L, 0.0, L), repeat=3)))
    pts = (seeds[None, :, :] + reps[:, None, :]).reshape(-1, 3)
    vor = Voronoi(pts)
    seen = set()
    lengths = []
    for vts in vor.ridge_vertices:
        if -1 in vts or len(vts) < 3:
            continue
        P = vor.vertices[vts]
        c = P.mean(0)
        if not (0 <= c[0] < L and 0 <= c[1] < L and 0 <= c[2] < L):
            continue
        u, s, vt = np.linalg.svd(P - c)
        ang = np.arctan2((P - c) @ vt[1], (P - c) @ vt[0])
        Q = P[np.argsort(ang)]
        m = len(Q)
        for i in range(m):
            a = Q[i] % L
            b = Q[(i + 1) % m] % L
            d = (b - a + L / 2) % L - L / 2
            ln = float(np.linalg.norm(d))
            if ln < 1e-9:
                continue
            mid = (a + d / 2) % L
            key = tuple(np.round(mid, 3))
            if key in seen:
                continue
            seen.add(key); lengths.append(ln)
    arr = np.array(lengths)
    return dict(nedge=len(arr), total=float(arr.sum()), mean=float(arr.mean()),
                cv=float(arr.std() / arr.mean()) if len(arr) else 0.0)


def main():
    res = {k: True for k in ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7"]}
    log = []

    cube = lattice_params(1, 1, 1, 90, 90, 90)
    tet = lattice_params(1, 1, 0.64, 90, 90, 90)
    hexa = lattice_params(1, 1, 1.6, 90, 90, 120)

    def fcc():
        return [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0)]

    structs = {
        "CsCl": (cube, [(0, 0, 0), (.5, .5, .5)]),
        "NaCl": (cube, fcc() + [(.5, 0, 0), (0, .5, 0), (0, 0, .5), (.5, .5, .5)]),
        "zincblende": (cube, fcc() + [(.25, .25, .25), (.25, .75, .75), (.75, .25, .75), (.75, .75, .25)]),
        "wurtzite": (hexa, [(0, 0, 0), (1 / 3, 2 / 3, .5), (0, 0, .375), (1 / 3, 2 / 3, .875)]),
        "perovskite": (cube, [(0, 0, 0), (.5, .5, .5), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)]),
        "fluorite": (cube, fcc() + [(.25, .25, .25), (.75, .75, .25), (.75, .25, .75), (.25, .75, .75),
                                    (.75, .75, .75), (.25, .25, .75), (.25, .75, .25), (.75, .25, .25)]),
        "A15": (cube, [(0, 0, 0), (.5, .5, .5), (.25, 0, .5), (.75, 0, .5), (.5, .25, 0),
                       (.5, .75, 0), (0, .5, .25), (0, .5, .75)]),
        "rutile": (tet, [(0, 0, 0), (.5, .5, .5), (.305, .305, 0), (.695, .695, 0),
                         (.805, .195, .5), (.195, .805, .5)]),
        "betaSn": (lattice_params(1, 1, 0.55, 90, 90, 90),
                   [(0, 0, 0), (.5, .5, .5), (0, .5, .25), (.5, 0, .75)]),
        "HCP": (hexa, [(0, 0, 0), (2 / 3, 1 / 3, .5)]),
    }

    results = {}
    for name, (A, basis) in structs.items():
        results[name] = vertex_types(A, basis)
        log.append("%s: n=%d types=%d bydeg=%s" %
                   (name, results[name]["n"], results[name]["ntypes"], results[name]["bydeg"]))

    # Q1 CsCl
    r = results["CsCl"]
    if not (r["ntypes"] == 1 and list(r["bydeg"].keys()) == [4]):
        res["Q1"] = False

    # Q2 single-type count
    singles = {k: v for k, v in results.items() if v["ntypes"] == 1}
    log.append("Q2 单型结构: %s" % {k: v["bydeg"] for k, v in singles.items()})
    if not (set(singles.keys()) == {"CsCl", "NaCl"} and results["NaCl"]["bydeg"] == {8: 1}):
        res["Q2"] = False

    # Q3 non-symmorphic / multi-atom basis all multi-type
    nonsym = ["zincblende", "wurtzite", "perovskite", "fluorite", "A15", "rutile", "betaSn", "HCP"]
    bad = [k for k in nonsym if results[k]["ntypes"] < 2]
    log.append("Q3 非单型检查: 多型=%d/%d 例外=%s" % (len(nonsym) - len(bad), len(nonsym), bad))
    if bad:
        res["Q3"] = False

    res["Q4"] = bool(res["Q1"] and res["Q2"] and res["Q3"])

    # Q5/Q6 线张力对照
    sb = bcc_seeds(1.0, 2)
    st_b = edge_stats(sb, 1.0)
    rng = np.random.default_rng(7)
    st_r_list = [edge_stats(rng.uniform(0, 1, (16, 3)), 1.0) for _ in range(3)]
    ratios = [s["total"] / st_b["total"] for s in st_r_list]
    log.append("BCC: nedge=%d total=%.4f mean=%.4f CV=%.4f" %
               (st_b["nedge"], st_b["total"], st_b["mean"], st_b["cv"]))
    for i, s in enumerate(st_r_list):
        log.append("Poisson %d: nedge=%d total=%.4f CV=%.4f ratio_r/B=%.3f" %
                   (i, s["nedge"], s["total"], s["cv"], ratios[i]))
    if not (st_b["cv"] < 1e-6 and all(s["cv"] > 0.5 for s in st_r_list)):
        res["Q5"] = False
    if not all(1.02 <= x <= 1.30 for x in ratios):
        res["Q6"] = False

    res["Q7"] = bool(res["Q4"] and res["Q5"] and res["Q6"])

    print("== 判据 ==")
    for k in ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7"]:
        print("%s: %s" % (k, "PASS" if res[k] else "FAIL"))
    print("== 日志 ==")
    for s in log:
        print(s)
    print("通过 %d/%d" % (sum(1 for v in res.values() if v), len(res)))

    # 图
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
        names = list(results.keys())
        nt = [results[k]["ntypes"] for k in names]
        col = ["tab:green" if n == 1 else "tab:red" for n in nt]
        ax[0].bar(range(len(names)), nt, color=col)
        ax[0].set_xticks(range(len(names))); ax[0].set_xticklabels(names, rotation=40, fontsize=7)
        ax[0].set_title("10 结构顶点类型数（绿单型/红多型）", fontsize=9)
        ax[1].bar([0] + [i + 1 for i in range(3)],
                  [st_b["cv"]] + [s["cv"] for s in st_r_list],
                  color=["tab:green", "tab:orange", "tab:orange", "tab:orange"])
        ax[1].set_xticks([0, 1, 2, 3]); ax[1].set_xticklabels(["BCC", "Pois1", "Pois2", "Pois3"], fontsize=8)
        ax[1].set_title("位错边长变异系数 CV", fontsize=9)
        ax[2].bar([0, 1], [1.0, np.mean(ratios)], color=["tab:green", "tab:orange"])
        ax[2].set_xticks([0, 1]); ax[2].set_xticklabels(["BCC", "Poisson 均值"], fontsize=8)
        ax[2].set_ylim(0, 1.5)
        ax[2].set_title("总位错线长（相对 BCC）", fontsize=9)
        fig.suptitle("第2162号：多原子基点/非点式结构扩展与位错线张力对照", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(ROOT, "images", "p2162_spacegroup_elasticity.png"), dpi=150)
        print("图已存 images/p2162_spacegroup_elasticity.png")
    except Exception as e:
        print("图略:", e)
    return res


if __name__ == "__main__":
    r = main()
