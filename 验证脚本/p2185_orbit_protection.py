# -*- coding: utf-8 -*-
"""判据第 2185 号：位点削弱分布的对称轨道判据——质量均匀性的对称保护与随机网络判否。

对象：三维周期 Voronoi 节点网络；立方空间群 G（48 个带符号置换旋转 + Bravais 基点平移）；
      beta 为节点上的对称不变函数；Delta_disp 为第 2149 号位点间质量分散度。

判据（先立期望）：
  E0 冒烟：SC/BCC/FCC 的 Voronoi 顶点数与度数复现（SC 1x8、BCC 12x4、FCC 8x4+4x6）。
  E1 轨道计数：SC 1 条、BCC 1 条（12 点）、FCC 2 条（8+4）。
  E2 轨道常数 beta 的分散恒等式：单轨道 0；多轨道与公式逐位一致。
  E3 轨道差下界 Delta >= epsilon/[2(1-beta_min)]；小 epsilon 斜率趋于 1/[2(1-beta_*)]。
  E4 随机网络：BCC 形状 1 类，泊松随机 >=10 类（形状类型数是轨道数下界）。
  E5 噪声破缺：BCC 形状类型数随 sigma 非降，sigma=0.1 时 >1。
  E6 单轨道公共 beta：beta=0/0.3/0.5/0.8 四档均 Delta=0。
  E7 单轨道非对称赋值：同一轨道内随机 beta 使 Delta>1e-2。
  E8 FCC 双轨道对照：等 beta 给 0；不等 beta 给非零并符合公式。
  E9 轨道差阈值与协议稳定：epsilon=1e-9 过 1e-8、1e-7 不过；轨道数对容差稳定。
"""
import json
import os
from itertools import permutations, product

import numpy as np
from scipy.spatial import Voronoi

SEED = 2185
OBS = 1e-8
ROOT = r"D:\software\TianXingFC"
OUT_FIG = os.path.join(ROOT, "验证脚本", "images", "p2185_orbit_protection.png")
COPY_FIG = os.path.join(ROOT, "images", "p2185_orbit_protection.png")
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2185_results.json")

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
    """取常规胞内真实 Voronoi 顶点；用近邻距离与等距种子数给出度数。"""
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
    """顶点在立方空间群（旋转 + 基点平移）下的轨道划分。"""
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


def delta_disp(betas):
    s = np.sqrt(1.0 - np.asarray(betas, float))
    return float((s.max() - s.min()) / s.mean())


def delta_formula(vals, mults):
    s = np.sqrt(1.0 - np.asarray(vals, float))
    return float((s.max() - s.min()) / (np.dot(s, mults) / np.sum(mults)))


def bcc_seeds(n=4):
    pts = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                pts.append((i, j, k))
                pts.append((i + 0.5, j + 0.5, k + 0.5))
    return np.array(pts, float)


def descriptors(seeds, box, scale=(1.0, 1.0, 1.0)):
    S = np.array(scale, float)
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
            rows.append((deg, None))
            continue
        dirs = []
        for si in sis:
            d = p - seeds[si]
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


def main():
    res = {}
    cub = np.eye(3)
    b1 = [(0.0, 0.0, 0.0)]
    bI = [(0.0, 0.0, 0.0), (0.5, 0.5, 0.5)]
    bF = [(0.0, 0.0, 0.0), (0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5)]
    struct = {"SC": (b1,), "BCC": (bI,), "FCC": (bF,)}

    # ---------------- E0 冒烟 ----------------
    verts = {}
    degs = {}
    for name, (b,) in struct.items():
        v, d = true_vertices(cub, b)
        verts[name] = v
        degs[name] = sorted(d)
    e0_ok = (len(verts["SC"]) == 1 and degs["SC"] == [8] and
             len(verts["BCC"]) == 12 and degs["BCC"] == [4] * 12 and
             len(verts["FCC"]) == 12 and degs["FCC"].count(4) == 8 and degs["FCC"].count(6) == 4)
    res["E0"] = {"counts": {k: len(verts[k]) for k in verts},
                 "degrees": {k: degs[k] for k in degs}, "pass": bool(e0_ok)}

    # ---------------- E1 轨道计数 ----------------
    orbits = {name: space_group_orbits(verts[name], struct[name][0]) for name in struct}
    orb_sizes = {name: sorted([len(o) for o in orbits[name]]) for name in orbits}
    e1_ok = (len(orbits["SC"]) == 1 and orb_sizes["SC"] == [1] and
             len(orbits["BCC"]) == 1 and orb_sizes["BCC"] == [12] and
             len(orbits["FCC"]) == 2 and orb_sizes["FCC"] == [4, 8] and
             all(sum(orb_sizes[n]) == len(verts[n]) for n in verts))
    res["E1"] = {"orbit_count": {n: len(orbits[n]) for n in orbits},
                 "orbit_sizes": orb_sizes, "pass": bool(e1_ok)}

    # ---------------- E2 轨道常数 beta 的分散恒等式 ----------------
    e2_dev = 0.0
    for sizes in [[12], [8, 4], [5, 4, 3], [1, 1, 1, 1]]:
        vals = rng.uniform(0.05, 0.55, size=len(sizes))
        betas = []
        for v, m in zip(vals, sizes):
            betas.extend([v] * m)
        got = delta_disp(betas)
        exp = delta_formula(vals, sizes)
        e2_dev = max(e2_dev, abs(got - exp))
    e2_one = delta_disp([0.3] * 12)
    e2_ok = e2_dev < 1e-12 and abs(e2_one) < 1e-12
    res["E2"] = {"max_identity_dev": e2_dev, "one_orbit_delta": e2_one, "pass": bool(e2_ok)}

    # ---------------- E3 下界与小 epsilon 斜率 ----------------
    min_ratio = np.inf
    for _ in range(100):
        m = int(rng.integers(2, 6))
        vals = rng.uniform(0.05, 0.55, size=m)
        sizes = [1] * m
        got = delta_disp(np.repeat(vals, sizes))
        bound = (vals.max() - vals.min()) / (2.0 * (1.0 - vals.min()))
        if bound > 0:
            min_ratio = min(min_ratio, got / bound)
    bstar = 0.3
    eps_list = np.array([1e-6, 1e-5, 1e-4, 1e-3])
    slopes = []
    for eps in eps_list:
        got = delta_disp([bstar - eps / 2.0, bstar + eps / 2.0])
        slopes.append(got / eps)
    expected_slope = 1.0 / (2.0 * (1.0 - bstar))
    slope_dev = max(abs(np.array(slopes) - expected_slope)) / expected_slope
    e3_ok = min_ratio >= 1.0 - 1e-12 and slope_dev < 0.02
    res["E3"] = {"min_delta_over_bound": float(min_ratio),
                 "slopes": [float(x) for x in slopes],
                 "expected_slope": float(expected_slope),
                 "slope_rel_dev": float(slope_dev), "pass": bool(e3_ok)}

    # ---------------- E4 随机网络形状类型下界 ----------------
    s_rand = rng.uniform(0.0, 4.0, size=(120, 3))
    r_bcc = summarize(descriptors(bcc_seeds(4), (0.8, 3.2)))
    r_rand = summarize(descriptors(s_rand, (0.8, 3.2)))
    e4_ok = r_bcc["ntypes"] == 1 and r_rand["ntypes"] >= 10 and r_rand["n"] >= 100
    res["E4"] = {"bcc_types": int(r_bcc["ntypes"]), "random_types": int(r_rand["ntypes"]),
                 "random_nodes": int(r_rand["n"]), "pass": bool(e4_ok)}

    # ---------------- E5 噪声破缺 ----------------
    sigmas = [0.0, 1e-3, 1e-2, 1e-1]
    noise_types = []
    noise_rng = []
    for sig in sigmas:
        rr = np.random.default_rng(SEED)
        s = bcc_seeds(4)
        if sig > 0:
            s = s + rr.normal(0.0, sig, s.shape)
        r = summarize(descriptors(s, (0.8, 3.2)))
        noise_types.append(int(r["ntypes"]))
        noise_rng.append(float(r["rng"]))
    e5_ok = (noise_types == sorted(noise_types) and noise_types[0] == 1 and noise_types[-1] > 1)
    res["E5"] = {"sigmas": sigmas, "types": noise_types,
                 "descriptor_range": noise_rng, "pass": bool(e5_ok)}

    # ---------------- E6 单轨道公共 beta ----------------
    e6_vals = []
    for b in [0.0, 0.3, 0.5, 0.8]:
        e6_vals.append(delta_disp([b] * 12))
    e6_ok = max(e6_vals) < 1e-12
    res["E6"] = {"deltas": e6_vals, "pass": bool(e6_ok)}

    # ---------------- E7 单轨道非对称赋值 ----------------
    betas_rand = rng.uniform(0.2, 0.5, size=12)
    e7_val = delta_disp(betas_rand)
    e7_ok = e7_val > 1e-2
    res["E7"] = {"delta": float(e7_val), "pass": bool(e7_ok)}

    # ---------------- E8 FCC 双轨道对照 ----------------
    e8_equal = delta_disp([0.3] * 8 + [0.3] * 4)
    e8_unequal = delta_disp([0.3] * 8 + [0.5] * 4)
    e8_formula = delta_formula([0.3, 0.5], [8, 4])
    e8_ok = abs(e8_equal) < 1e-12 and abs(e8_unequal - e8_formula) < 1e-12
    res["E8"] = {"equal_beta_delta": float(e8_equal),
                 "unequal_beta_delta": float(e8_unequal),
                 "formula_delta": float(e8_formula), "pass": bool(e8_ok)}

    # ---------------- E9 阈值与协议稳定 ----------------
    e9_low = delta_disp([0.3, 0.3 + 1e-9])
    e9_high = delta_disp([0.3, 0.3 + 1e-7])
    stab = {}
    for tol in [1e-6, 1e-5, 1e-4]:
        stab[str(tol)] = [len(space_group_orbits(verts["BCC"], bI, tol)),
                          len(space_group_orbits(verts["FCC"], bF, tol))]
    e9_ok = (e9_low < OBS and e9_high > OBS and
             all(v == [1, 2] for v in stab.values()))
    res["E9"] = {"delta_eps_1e-9": float(e9_low), "delta_eps_1e-7": float(e9_high),
                 "orbit_counts_by_tol": stab, "pass": bool(e9_ok)}

    # ---------------- 汇总 ----------------
    all_pass = all(bool(res[k]["pass"]) for k in res)
    res["summary"] = {"seed": SEED, "all_pass": bool(all_pass),
                      "n_pass": int(sum(1 for k in res if res[k]["pass"]))}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("=== 判据第 2185 号 ===")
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

    # (a) 轨道/类型计数
    names = ["SC", "BCC", "FCC", "Poisson"]
    vals = [len(orbits["SC"]), len(orbits["BCC"]), len(orbits["FCC"]), r_rand["ntypes"]]
    ax[0, 0].bar(range(4), vals, color=["tab:blue", "tab:blue", "tab:orange", "tab:red"])
    ax[0, 0].set_yscale("log")
    ax[0, 0].set_xticks(range(4))
    ax[0, 0].set_xticklabels(names)
    ax[0, 0].set_ylabel("轨道数 / 形状类型数（对数）")
    ax[0, 0].set_title("(a) 单轨道 vs 多轨道：BCC 一条，FCC 两条，随机多类")
    for i, v in enumerate(vals):
        ax[0, 0].text(i, v * 1.15, str(v), ha="center", fontsize=9)

    # (b) Delta vs epsilon
    eps = np.logspace(-9, -3, 200)
    dd = []
    for e in eps:
        dd.append(delta_disp([bstar - e / 2.0, bstar + e / 2.0]))
    ax[0, 1].loglog(eps, dd, color="tab:blue", label=r"$\Delta_{\rm disp}$（双轨道）")
    ax[0, 1].loglog(eps, eps / (2.0 * (1.0 - bstar)), "--", color="tab:red",
                    label=r"$\epsilon/[2(1-\beta_*)]$")
    ax[0, 1].axhline(OBS, color="k", ls=":", label=r"观测界 $10^{-8}$")
    ax[0, 1].set_xlabel(r"轨道 $\beta$ 极差 $\epsilon$")
    ax[0, 1].set_ylabel(r"$\Delta_{\rm disp}$")
    ax[0, 1].set_title("(b) 轨道差下界与 $10^{-8}$ 阈值")
    ax[0, 1].legend(fontsize=8)
    ax[0, 1].grid(alpha=0.25, which="both")

    # (c) 噪声破缺
    xpos = np.arange(len(sigmas))
    ax[1, 0].plot(xpos, noise_types, "o-", color="tab:blue", label="BCC + 高斯位移")
    ax[1, 0].axhline(r_rand["ntypes"], color="tab:red", ls="--",
                     label="Poisson 随机网络")
    ax[1, 0].set_yscale("log")
    ax[1, 0].set_xticks(xpos)
    ax[1, 0].set_xticklabels(["0", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$"])
    ax[1, 0].set_xlabel(r"位移幅度 $\sigma$")
    ax[1, 0].set_ylabel("形状类型数")
    ax[1, 0].set_title("(c) 单轨道被噪声打散")
    ax[1, 0].legend(fontsize=8)
    ax[1, 0].grid(alpha=0.25, which="both")

    # (d) 摘要
    ax[1, 1].axis("off")
    txt = (
        "对称轨道判据\n"
        "  beta 对称不变 => beta 在每条空间群轨道上为常数\n"
        "  单轨道: Delta_disp = 0 严格成立\n"
        "  多轨道: Delta_disp >= epsilon_beta / [2(1-beta_min)]\n\n"
        "读数\n"
        "  SC: 1 轨道（1 点，8 叉）\n"
        "  BCC: 1 轨道（12 点，4 叉）\n"
        "  FCC: 2 轨道（8 点 4 叉 + 4 点 6 叉）\n"
        "  Poisson 随机: 形状类型 %d 类（轨道数下界）\n\n"
        "噪声\n"
        "  BCC sigma=0: 1 类; sigma=0.1: %d 类\n"
        "  单轨道公共 beta: Delta=0; 同轨道随机 beta: Delta=%.3f\n\n"
        "边界\n"
        "  单轨道是充分条件，不导出原初网络为何单轨道；\n"
        "  多轨道等 beta 也可零分散，但相等属额外输入。"
    ) % (r_rand["ntypes"], noise_types[-1], e7_val)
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
