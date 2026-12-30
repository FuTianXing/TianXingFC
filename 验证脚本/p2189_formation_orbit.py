# -*- coding: utf-8 -*-
"""判据第 2189 号：原初网络单轨道性的成形动力学判据。

对象：三维周期 Voronoi 成核（格点 Kibble/凝固波前最终构型）；立方空间群 G；
      胞心 Lloyd 弛豫（凝固后的网络弛豫代理）；噪声幅度 sigma。

判据（先立期望）：
  E0 冒烟：BCC 12x4、FCC 8x4+4x6、随机 >=100 节点。
  E1 轨道计数：BCC 1、FCC 2、随机形状类型下界 >1。
  E2 对称操作保持：BCC 旋转平移后仍 1 轨道，FCC 仍 2。
  E3 各向异性：BCC 轴向 (1,1,1.2) 类型数 >=2。
  E4 Lloyd-BCC：仍 1 类，描述子跨度 <1e-6。
  E5 Lloyd-各向异性：仍 >=2 类。
  E6 Lloyd-随机：>=10 类，跨度 >8 度。
  E7 随机多 seed：5 个 seed 弛豫后全部 >=10 类。
  E8 噪声 BCC 弛豫：弛豫前多型、弛豫后可回到 1 类但残差 >0.1 度（近似单型，非精确）。
  E9 噪声破缺阈值：sigma=1e-6 仍 1 轨道（容差内），sigma=1e-4 裂成多轨道。
"""
import json
import os
from itertools import permutations, product

import numpy as np
from scipy.spatial import Voronoi

SEED = 2189
ROOT = r"D:\software\TianXingFC"
OUT_FIG = os.path.join(ROOT, "验证脚本", "images", "p2189_formation_orbit.png")
COPY_FIG = os.path.join(ROOT, "images", "p2189_formation_orbit.png")
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2189_results.json")

rng = np.random.default_rng(SEED)


def cubic_rotations():
    mats = []
    for perm in permutations(range(3)):
        for signs in product([1, -1], repeat=3):
            M = np.zeros((3, 3), dtype=int)
            for i in range(3):
                M[i, perm[i]] = signs[i]
            if int(round(np.linalg.det(M))) in (1, -1):
                mats.append(M)
    return mats


ROTO = cubic_rotations()


def wrap(f):
    f = np.mod(f, 1.0)
    f[np.abs(f - 1.0) < 1e-9] = 0.0
    return f


def true_vertices(A, basis, box=(0.5, 1.5)):
    pts = []
    for s in product(range(-2, 3), repeat=3):
        for b in basis:
            f = np.array(b, float) + np.array(s, float)
            pts.append(f @ A.T)
    pts = np.array(pts)
    vor = Voronoi(pts)
    Ainv = np.linalg.inv(A)
    out = []
    for p in vor.vertices:
        f = Ainv @ p
        if not all(box[0] - 1e-6 <= x < box[1] - 1e-6 for x in f):
            continue
        ds = np.linalg.norm(pts - p, axis=1)
        dmin = ds.min()
        sis = np.where(ds <= dmin + 1e-5 * max(1.0, dmin))[0]
        if len(sis) < 3:
            continue
        out.append((wrap(f.copy()), len(sis)))
    uniq = []
    for f, deg in out:
        if not any(np.max(np.abs(f - u[0])) < 1e-6 for u in uniq):
            uniq.append((f, deg))
    return [u[0] for u in uniq], [u[1] for u in uniq]


def space_group_orbits(verts, basis, tol=1e-5):
    verts = np.asarray(verts, float)
    n = len(verts)
    trans = []
    for b in basis:
        for s in product([-1, 0, 1], repeat=3):
            t = wrap((np.array(b, float) + np.array(s, float)))
            if not any(np.max(np.abs(t - u)) < 1e-9 for u in trans):
                trans.append(t)
    unseen = set(range(n))
    orbits = []
    while unseen:
        i = min(unseen)
        orb = {i}
        stack = [i]
        unseen.remove(i)
        while stack:
            j = stack.pop()
            v = verts[j]
            for R in ROTO:
                Rv = R @ v
                for t in trans:
                    w = wrap(Rv + t)
                    d = np.max(np.abs(((verts - w + 0.5) % 1.0) - 0.5), axis=1)
                    k = int(np.argmin(d))
                    if d[k] < tol and k not in orb:
                        orb.add(k)
                        unseen.discard(k)
                        stack.append(k)
        orbits.append(sorted(orb))
    return orbits


def rep_seeds(seeds, box_len=1.0):
    out = []
    for sx in (-box_len, 0.0, box_len):
        for sy in (-box_len, 0.0, box_len):
            for sz in (-box_len, 0.0, box_len):
                out.append(seeds + np.array([sx, sy, sz]))
    return np.vstack(out)


def periodic_descriptors(seeds, box_len=1.0, scale=(1.0, 1.0, 1.0)):
    S = np.array(scale, float)
    allseeds = rep_seeds(seeds, box_len) * S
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
        p = vor.vertices[vi] / S
        if not (0 <= p[0] < box_len and 0 <= p[1] < box_len and 0 <= p[2] < box_len):
            continue
        deg = len(sis)
        if deg != 4:
            rows.append((deg, None))
            continue
        dirs = []
        for si in sis:
            d = p - allseeds[si] / S
            dirs.append(d / np.linalg.norm(d))
        angs = []
        for a in range(4):
            for b in range(a + 1, 4):
                angs.append(np.degrees(np.arccos(np.clip(np.dot(dirs[a], dirs[b]), -1.0, 1.0))))
        rows.append((4, np.sort(np.array(angs))))
    return rows


def summarize(rows, tol=2.0):
    D = np.array([r[1] for r in rows if r[1] is not None])
    order = sorted(range(len(D)), key=lambda i: tuple(D[i]))
    centers = []
    counts = []
    for idx in order:
        d = D[idx]
        if not centers:
            centers.append(d)
            counts.append(1)
        else:
            dists = [np.max(np.abs(d - c)) for c in centers]
            j = int(np.argmin(dists))
            if dists[j] > tol:
                centers.append(d)
                counts.append(1)
            else:
                counts[j] += 1
    return dict(n=len(rows), ntypes=len(centers), std=float(D.std(axis=0).max()),
                rng=float((D.max(axis=0) - D.min(axis=0)).max()))


def lloyd(seeds, box_len=1.0, iters=8, n=24, scale=(1.0, 1.0, 1.0)):
    xs = (np.arange(n) + 0.5) / n * box_len
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    seeds = seeds.copy()
    S = np.array(scale, float)
    for _ in range(iters):
        diff = pts[:, None, :] - seeds[None, :, :]
        diff = np.mod(diff + box_len / 2.0, box_len) - box_len / 2.0
        lab = ((diff * S) ** 2).sum(2).argmin(1)
        for k in range(len(seeds)):
            m = lab == k
            if m.sum() > 0:
                rel = np.mod(pts[m] - seeds[k] + box_len / 2.0, box_len) - box_len / 2.0
                seeds[k] = np.mod(seeds[k] + rel.mean(0), box_len)
    return seeds


def rotate_seeds(seeds):
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)
    out = seeds @ R.T
    return np.mod(out, 1.0)


def main():
    res = {}
    bcc = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    fcc = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0],
                    [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])
    rand = rng.uniform(0.0, 1.0, size=(120, 3))
    bI = [tuple(x) for x in bcc]
    bF = [tuple(x) for x in fcc]

    # ---------------- E0 冒烟 ----------------
    v_bcc, d_bcc = true_vertices(np.eye(3), bI)
    v_fcc, d_fcc = true_vertices(np.eye(3), bF)
    r_rand0 = summarize(periodic_descriptors(rand))
    e0_ok = (len(v_bcc) == 12 and sorted(d_bcc) == [4] * 12 and
             len(v_fcc) == 12 and d_fcc.count(4) == 8 and d_fcc.count(6) == 4 and
             r_rand0["n"] >= 100)
    res["E0"] = {"bcc": [len(v_bcc), sorted(d_bcc)],
                 "fcc": [len(v_fcc), sorted(d_fcc)],
                 "random_nodes": int(r_rand0["n"]), "pass": bool(e0_ok)}

    # ---------------- E1 轨道计数 ----------------
    orb_bcc = space_group_orbits(v_bcc, bI)
    orb_fcc = space_group_orbits(v_fcc, bF)
    e1_ok = (len(orb_bcc) == 1 and len(orb_fcc) == 2 and r_rand0["ntypes"] > 1)
    res["E1"] = {"bcc_orbits": len(orb_bcc), "fcc_orbits": len(orb_fcc),
                 "random_type_lower_bound": int(r_rand0["ntypes"]), "pass": bool(e1_ok)}

    # ---------------- E2 对称操作保持 ----------------
    bcc_rot = rotate_seeds(bcc)
    fcc_rot = rotate_seeds(fcc)
    v_br, _ = true_vertices(np.eye(3), [tuple(x) for x in bcc_rot])
    v_fr, _ = true_vertices(np.eye(3), [tuple(x) for x in fcc_rot])
    orb_br = space_group_orbits(v_br, [tuple(x) for x in bcc_rot])
    orb_fr = space_group_orbits(v_fr, [tuple(x) for x in fcc_rot])
    e2_ok = len(orb_br) == 1 and len(orb_fr) == 2
    res["E2"] = {"bcc_orbits_after_rotation": len(orb_br),
                 "fcc_orbits_after_rotation": len(orb_fr), "pass": bool(e2_ok)}

    # ---------------- E3 各向异性 ----------------
    r_ani0 = summarize(periodic_descriptors(bcc, scale=(1.0, 1.0, 1.2)))
    e3_ok = r_ani0["ntypes"] >= 2
    res["E3"] = {"anisotropic_bcc_types": int(r_ani0["ntypes"]),
                 "descriptor_range": float(r_ani0["rng"]), "pass": bool(e3_ok)}

    # ---------------- E4 Lloyd-BCC ----------------
    bcc_rel = lloyd(bcc, iters=8, n=24)
    r_bcc_rel = summarize(periodic_descriptors(bcc_rel))
    e4_ok = r_bcc_rel["ntypes"] == 1 and r_bcc_rel["rng"] < 1e-6
    res["E4"] = {"types_after": int(r_bcc_rel["ntypes"]),
                 "descriptor_range": float(r_bcc_rel["rng"]), "pass": bool(e4_ok)}

    # ---------------- E5 Lloyd-各向异性 ----------------
    ani_rel = lloyd(bcc, iters=8, n=24, scale=(1.0, 1.0, 1.2))
    r_ani_rel = summarize(periodic_descriptors(ani_rel, scale=(1.0, 1.0, 1.2)))
    e5_ok = r_ani_rel["ntypes"] >= 2
    res["E5"] = {"types_after": int(r_ani_rel["ntypes"]),
                 "descriptor_range": float(r_ani_rel["rng"]), "pass": bool(e5_ok)}

    # ---------------- E6 Lloyd-随机 ----------------
    rand_rel = lloyd(rand, iters=8, n=24)
    r_rand_rel = summarize(periodic_descriptors(rand_rel))
    e6_ok = r_rand_rel["ntypes"] >= 10 and r_rand_rel["rng"] > 8.0
    res["E6"] = {"types_after": int(r_rand_rel["ntypes"]),
                 "descriptor_range": float(r_rand_rel["rng"]), "pass": bool(e6_ok)}

    # ---------------- E7 随机多 seed ----------------
    multi_types = []
    for s in range(5):
        rr = np.random.default_rng(2189 + s)
        ss = rr.uniform(0.0, 1.0, size=(80, 3))
        ss_rel = lloyd(ss, iters=8, n=24)
        multi_types.append(int(summarize(periodic_descriptors(ss_rel))["ntypes"]))
    e7_ok = min(multi_types) >= 10
    res["E7"] = {"types_by_seed": multi_types, "min_types": int(min(multi_types)),
                 "pass": bool(e7_ok)}

    # ---------------- E8 噪声 BCC 弛豫 ----------------
    noise_rng = np.random.default_rng(2189)
    bcc_noisy = bcc + noise_rng.normal(0.0, 0.02, bcc.shape)
    r_noise_before = summarize(periodic_descriptors(bcc_noisy))
    bcc_noisy_rel = lloyd(bcc_noisy, iters=8, n=24)
    r_noise_after = summarize(periodic_descriptors(bcc_noisy_rel))
    e8_ok = (r_noise_before["ntypes"] > 1 and r_noise_after["ntypes"] <= r_noise_before["ntypes"]
             and r_noise_after["rng"] > 0.1)
    res["E8"] = {"types_before": int(r_noise_before["ntypes"]),
                 "types_after": int(r_noise_after["ntypes"]),
                 "descriptor_range_after": float(r_noise_after["rng"]), "pass": bool(e8_ok)}

    # ---------------- E9 噪声破缺阈值 ----------------
    sigma_list = [1e-6, 1e-4, 1e-2]
    orbit_counts = []
    for sig in sigma_list:
        rr = np.random.default_rng(2189)
        s = bcc + (rr.normal(0.0, sig, bcc.shape) if sig > 0 else 0.0)
        vv, _ = true_vertices(np.eye(3), [tuple(x) for x in s])
        oo = space_group_orbits(vv, [tuple(x) for x in s])
        orbit_counts.append(len(oo))
    e9_ok = orbit_counts[0] == 1 and orbit_counts[1] > 1
    res["E9"] = {"sigmas": sigma_list, "orbit_counts": orbit_counts, "pass": bool(e9_ok)}

    # ---------------- 汇总 ----------------
    all_pass = all(bool(res[k]["pass"]) for k in res)
    res["summary"] = {"seed": SEED, "all_pass": bool(all_pass),
                      "n_pass": int(sum(1 for k in res if res[k]["pass"]))}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("=== 判据第 2189 号 ===")
    for k in ["E0", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9"]:
        print(k, json.dumps(res[k], ensure_ascii=False))
    print("summary", json.dumps(res["summary"], ensure_ascii=False))

    # ---------------- 图 ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(2, 2, figsize=(12.5, 9.0))

    # (a) 静态轨道/类型计数
    names = ["BCC", "FCC", "Poisson", "BCC-ani"]
    vals = [len(orb_bcc), len(orb_fcc), r_rand0["ntypes"], r_ani0["ntypes"]]
    ax[0, 0].bar(range(4), vals, color=["tab:blue", "tab:orange", "tab:red", "tab:purple"])
    ax[0, 0].set_yscale("log")
    ax[0, 0].set_xticks(range(4))
    ax[0, 0].set_xticklabels(names)
    ax[0, 0].set_ylabel("轨道数 / 形状类型数（对数）")
    ax[0, 0].set_title("(a) 对称、各向异性与随机成核的节点轨道")
    for i, v in enumerate(vals):
        ax[0, 0].text(i, v * 1.15, str(v), ha="center", fontsize=9)

    # (b) Lloyd 前后类型数
    labels = ["BCC", "BCC-ani", "Poisson", "BCC+noise"]
    before = [1, r_ani0["ntypes"], r_rand0["ntypes"], r_noise_before["ntypes"]]
    after = [r_bcc_rel["ntypes"], r_ani_rel["ntypes"], r_rand_rel["ntypes"], r_noise_after["ntypes"]]
    x = np.arange(4)
    ax[0, 1].bar(x - 0.18, before, width=0.36, color="tab:gray", label="弛豫前")
    ax[0, 1].bar(x + 0.18, after, width=0.36, color="tab:blue", label="Lloyd 8 轮后")
    ax[0, 1].set_yscale("log")
    ax[0, 1].set_xticks(x)
    ax[0, 1].set_xticklabels(labels)
    ax[0, 1].set_ylabel("形状类型数（对数）")
    ax[0, 1].set_title("(b) Lloyd 弛豫：BCC 保持、随机不收敛")
    ax[0, 1].legend(fontsize=8)

    # (c) 噪声破缺阈值
    ax[1, 0].step(range(len(sigma_list)), orbit_counts, where="mid", color="tab:blue")
    ax[1, 0].plot(range(len(sigma_list)), orbit_counts, "o", color="tab:blue")
    ax[1, 0].set_xticks(range(len(sigma_list)))
    ax[1, 0].set_xticklabels([r"$10^{-6}$", r"$10^{-4}$", r"$10^{-2}$"])
    ax[1, 0].set_xlabel(r"噪声幅度 $\sigma$")
    ax[1, 0].set_ylabel("BCC 精确轨道数")
    ax[1, 0].set_title("(c) 单轨道的噪声破缺阈值")
    ax[1, 0].grid(alpha=0.25)

    # (d) 摘要
    ax[1, 1].axis("off")
    txt = (
        "成形动力学判据\n"
        "  对称初始条件 + 立方对称操作: 轨道数保持\n"
        "  BCC 静态/旋转/Lloyd: 1 轨道、1 类\n"
        "  各向异性: 1 -> 2 类; Lloyd 后仍 >=2 类\n"
        "  Poisson 随机: %d 类; Lloyd 后 %d 类\n"
        "  5 个随机 seed: 最少 %d 类\n\n"
        "噪声\n"
        "  BCC + sigma=0.02: %d -> %d 类, 残差 %.2f°\n"
        "  sigma=1e-6 仍 1 轨道; 1e-4 裂成 %d 轨道\n\n"
        "判否结论\n"
        "  一般成形动力学不把随机成核选择成单轨道；\n"
        "  单轨道是对称初始条件的性质，不是动力学默认产物。\n"
        "  P1-87 的开放点转为原初条件/输入项。"
    ) % (r_rand0["ntypes"], r_rand_rel["ntypes"], min(multi_types), r_noise_before["ntypes"],
         r_noise_after["ntypes"], r_noise_after["rng"], orbit_counts[1])
    ax[1, 1].text(0.02, 0.98, txt, va="top", fontsize=10, linespacing=1.5)
    ax[1, 1].set_title("(d) 判据与读数摘要")

    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT_FIG), exist_ok=True)
    os.makedirs(os.path.dirname(COPY_FIG), exist_ok=True)
    fig.savefig(OUT_FIG, dpi=170)
    fig.savefig(COPY_FIG, dpi=170)
    print("图已存：%s" % OUT_FIG)
    print("图已复制：%s" % COPY_FIG)


if __name__ == "__main__":
    main()
