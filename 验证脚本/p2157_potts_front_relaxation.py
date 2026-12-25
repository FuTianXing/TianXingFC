# -*- coding: utf-8 -*-
"""第 2157 号：三维前沿成核 + 界面能弛豫的 Potts 格点动力学——动力学是否把网络选到 BCC 单型四叉类。

对象：第 2155 号用胞心（Lloyd）弛豫替代界面能弛豫，第 2156 号给出 Bravais 对称类型表（唯一单型
四叉为 BCC）。本轮用真正的界面能动力学（三维 Potts 格点晶粒长大）替换 Lloyd 代理：
  前沿成核：等速（或各向异性度量）前沿的到达时间分区 = 周期最近种子标签场；
  界面能弛豫：三元 Potts 能量 E = sum_{nn}(1 - delta_{s_i,s_j})，格点 Metropolis（6 邻域、T、sweeps）；
  读数：界面能 E、晶粒数、晶胞体积变异系数 CV、每晶粒邻接面数 deg 的分布（单型的必要条件是
  所有胞同面数、同体积）、以及 Potts 前后由晶粒质心重构的 Voronoi 节点类型数（辅助读数）。

判据（先于实现定稿，2026-12-26）：
  K1 实现层：界面能在低温弛豫后下降（E_after < E_before），且标签重命名不改变统计（恒真对照）。
  K2 随机成核初态（各向同性前沿、20 胞）：非单型——deg 取 >=4 个不同值、deg_std>1.0、CV>0.2。
  K3 界面能弛豫（T=0.2、1500 sweeps）后的随机网络不收敛单型：晶粒数>=19、deg 取>=5 个不同值、
     deg_std>1.0、CV 仍>0.2；且能量下降。
  K4 BCC 周期初态（16 胞）：单型——deg 取 1 个值、deg_std=0、CV<0.06。
  K5 BCC 周期初态经低温弛豫（T=0.2，300 与 1500 sweeps）：保持单型——deg 取 1 个值、deg_std=0、
     CV<0.20。
  K6 各向异性前沿（轴向度量 1,1,1.12）：随机初态+弛豫仍多型（deg 取>=4 个值、deg_std>1.0）；
     BCC 初态的连续 Voronoi 节点形状类型数 >=2（各向异性破单型，第 2154 号 H3 同判）。
  K7 高温弛豫（T=0.7、1500 sweeps）：BCC 初态发生粗化并破单型（晶粒数<16 且 deg 不全同）；
     随机初态仍多型（deg 取>=3 个值、deg_std>1.0）。
  K8 结论合取：界面能弛豫在低温下保住对称 BCC 单型（对称不动点），但不把随机成核网络拉入单型；
     高温给粗化且破缺；各向异性不筛单型。

可逆性：K1（能量下降/重命名不变）、K3 至 K7（晶粒数/deg/体积统计）判据稳健；
质心重构节点类型数为辅助读数（格点离散），不入判据。
"""
import os
import numpy as np
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L = 40
Q = 24
T_LOW = 0.2
T_HIGH = 0.7
SWEEPS = 1500
ANISO = (1.0, 1.0, 1.12)


def make_field(seeds, L=L, aniso=(1.0, 1.0, 1.0)):
    """等速（可各向异性）前沿到达分区：周期盒内最近的射线种子。"""
    grid = np.stack(np.meshgrid(np.arange(L), np.arange(L), np.arange(L), indexing="ij"), -1).reshape(-1, 3)
    S = np.array(aniso, float)
    Qn = len(seeds)
    reps = np.array([(i * L, j * L, k * L) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], float)
    S_all = (seeds[None, :, :] + reps[:, None, :]).reshape(-1, 3) * S
    d, idx = cKDTree(S_all).query(grid * S)
    return (idx % Qn).reshape(L, L, L).astype(np.int32)


def nb_index(L=L):
    N = L ** 3
    c = np.arange(N)
    x = c // (L * L); y = (c // L) % L; z = c % L
    return np.stack([
        ((x + 1) % L) * L * L + y * L + z, ((x - 1) % L) * L * L + y * L + z,
        x * L * L + ((y + 1) % L) * L + z, x * L * L + ((y - 1) % L) * L + z,
        x * L * L + y * L + ((z + 1) % L), x * L * L + y * L + ((z - 1) % L)], axis=1)


def potts(lab, nb, T, sweeps, rng):
    """格点 Metropolis：每 sweep 对每个格点尝试一次；新标签取自 6 邻域中出现的标签。"""
    lf = lab.ravel().copy()
    N = len(lf)
    for _ in range(sweeps):
        sel = rng.integers(0, N, size=N)
        cur = lf[sel]
        nbl = lf[nb[sel]]
        pick = nbl[np.arange(N), rng.integers(0, 6, size=N)]
        ch = pick != cur
        if not ch.any():
            continue
        s = sel[ch]; c0 = cur[ch]; p0 = pick[ch]; nb2 = nbl[ch]
        dE = ((c0[:, None] == nb2).sum(1) - (p0[:, None] == nb2).sum(1)).astype(float)
        acc = (dE <= 0) | (rng.random(len(s)) < np.exp(-dE / T))
        lf[s[acc]] = p0[acc]
    return lf.reshape(lab.shape)


def energy(lab, nb):
    lf = lab.ravel()
    return int((lf[nb] != lf[:, None]).sum())


def grain_stats(lab, nb, Qn=Q):
    lf = lab.ravel()
    vol = np.bincount(lf, minlength=Qn)
    alive = np.where(vol > 0)[0]
    lf_nb = lf[nb]
    pairs = set()
    hit = np.where(np.any(lf_nb != lf[:, None], axis=1))[0]
    for i in hit:
        a = lf[i]
        for b in lf_nb[i]:
            if b != a:
                pairs.add((min(int(a), int(b)), max(int(a), int(b))))
    deg = np.zeros(Qn, dtype=int)
    for a, b in pairs:
        deg[a] += 1; deg[b] += 1
    v = vol[alive].astype(float)
    cv = float(v.std() / v.mean()) if len(v) else 0.0
    d = deg[alive]
    return dict(ngrain=int(len(alive)), vol_cv=cv, deg_std=float(d.std()),
                degmin=int(d.min()), degmax=int(d.max()),
                deg_vals=sorted(set(d.tolist())), ndegvals=len(set(d.tolist())))


def periodic_centroid(lab, L=L, Qn=Q):
    pts = []
    for v in range(Qn):
        idx = np.argwhere(lab == v)
        if len(idx) == 0:
            continue
        x0 = idx[0].astype(float)
        d = (idx.astype(float) - x0 + L / 2.0) % L - L / 2.0
        pts.append((x0 + d.mean(0)) % L)
    return np.array(pts)


def node_types_from_seeds(seeds, L=L, tol=2.0, dist_tol=1e-4):
    """辅助读数：由种子作周期 Voronoi，顶点四叉形状描述子（6 夹角）在 2 度容差下的类型数。"""
    from scipy.spatial import Voronoi
    reps = np.array([(i, j, k) for i in (-L, 0, L) for j in (-L, 0, L) for k in (-L, 0, L)], float)
    S = (seeds[None, :, :] + reps[:, None, :]).reshape(-1, 3)
    vor = Voronoi(S)
    D = []
    seen = set()
    for p in vor.vertices:
        if not (0 <= p[0] < L and 0 <= p[1] < L and 0 <= p[2] < L):
            continue
        key = tuple(p.round(4))
        if key in seen:
            continue
        seen.add(key)
        d = np.linalg.norm(S - p, axis=1)
        sis = np.where(d < d.min() + dist_tol)[0]
        if len(sis) != 4:
            continue
        dirs = [(p - S[s]) / np.linalg.norm(p - S[s]) for s in sis]
        ang = sorted(float(np.degrees(np.arccos(np.clip(dirs[a] @ dirs[b], -1, 1))))
                     for a in range(4) for b in range(a + 1, 4))
        D.append(ang)
    D = np.array(D)
    centers = []
    for d in sorted(D.tolist(), key=tuple):
        d = np.array(d)
        if not centers or min(np.max(np.abs(d - c)) for c in centers) > tol:
            centers.append(d)
    return dict(ntypes=len(centers), n4=len(D),
                std=float(D.std(0).max()) if len(D) else 0.0)


def bcc_seeds(L=L):
    a = L / 2.0
    pts = []
    for i in range(2):
        for j in range(2):
            for k in range(2):
                pts.append((i * a, j * a, k * a))
                pts.append((i * a + a / 2, j * a + a / 2, k * a + a / 2))
    return np.array(pts, float)


def main():
    res = {k: True for k in ["K1", "K2", "K3", "K4", "K5", "K6", "K7", "K8"]}
    log = []

    rng = np.random.default_rng(21)
    s_rand = rng.uniform(0, L, (20, 3))
    s_bcc = bcc_seeds()
    nb = nb_index()

    # ---------- 初态场 ----------
    f_rand = make_field(s_rand)
    f_bcc = make_field(s_bcc)
    f_rand_an = make_field(s_rand, aniso=ANISO)
    f_bcc_an = make_field(s_bcc, aniso=ANISO)

    g_rand0 = grain_stats(f_rand, nb)
    g_bcc0 = grain_stats(f_bcc, nb)
    E_rand0 = energy(f_rand, nb)
    E_bcc0 = energy(f_bcc, nb)
    log.append("K2 随机初态: ngrain=%d deg_vals=%s deg_std=%.2f CV=%.3f" %
               (g_rand0["ngrain"], g_rand0["deg_vals"], g_rand0["deg_std"], g_rand0["vol_cv"]))
    if not (g_rand0["ndegvals"] >= 4 and g_rand0["deg_std"] > 1.0 and g_rand0["vol_cv"] > 0.2):
        res["K2"] = False
    log.append("K4 BCC 初态: ngrain=%d deg_vals=%s deg_std=%.2f CV=%.3f" %
               (g_bcc0["ngrain"], g_bcc0["deg_vals"], g_bcc0["deg_std"], g_bcc0["vol_cv"]))
    if not (g_bcc0["ndegvals"] == 1 and g_bcc0["deg_std"] == 0.0 and g_bcc0["vol_cv"] < 0.06):
        res["K4"] = False

    # ---------- K1 能量下降 + 重命名不变 ----------
    f_rand_p = potts(f_rand, nb, T_LOW, SWEEPS, np.random.default_rng(99))
    E_rand1 = energy(f_rand_p, nb)
    # 标签重命名后统计完全相同
    perm = np.random.default_rng(5).permutation(Q)
    f_rand_ren = perm[f_rand]
    g_ren = grain_stats(f_rand_ren, nb)
    g_ren_same = (g_ren["ngrain"] == g_rand0["ngrain"]
                  and np.isclose(g_ren["deg_std"], g_rand0["deg_std"])
                  and g_ren["deg_vals"] == g_rand0["deg_vals"]
                  and np.isclose(g_ren["vol_cv"], g_rand0["vol_cv"]))
    log.append("K1 能量: rand E %d -> %d (%.1f%%); 重命名不变=%s" %
               (E_rand0, E_rand1, 100.0 * (E_rand1 - E_rand0) / E_rand0, g_ren_same))
    if not (E_rand1 < E_rand0 and g_ren_same):
        res["K1"] = False

    # ---------- K3 随机网络经低温弛豫 ----------
    g_rand1 = grain_stats(f_rand_p, nb)
    log.append("K3 随机弛豫后: ngrain=%d deg_vals=%s deg_std=%.2f CV=%.3f" %
               (g_rand1["ngrain"], g_rand1["deg_vals"], g_rand1["deg_std"], g_rand1["vol_cv"]))
    if not (g_rand1["ngrain"] >= 19 and g_rand1["ndegvals"] >= 5 and g_rand1["deg_std"] > 1.0
            and g_rand1["vol_cv"] > 0.2 and E_rand1 < E_rand0):
        res["K3"] = False

    # ---------- K5 BCC 低温弛豫 300 / 1500 ----------
    f_bcc_300 = potts(f_bcc, nb, T_LOW, 300, np.random.default_rng(101))
    g_bcc_300 = grain_stats(f_bcc_300, nb)
    f_bcc_1500 = potts(f_bcc, nb, T_LOW, SWEEPS, np.random.default_rng(102))
    g_bcc_1500 = grain_stats(f_bcc_1500, nb)
    log.append("K5 BCC T=%.1f 300: ngrain=%d deg_vals=%s deg_std=%.2f CV=%.3f" %
               (T_LOW, g_bcc_300["ngrain"], g_bcc_300["deg_vals"], g_bcc_300["deg_std"], g_bcc_300["vol_cv"]))
    log.append("K5 BCC T=%.1f 1500: ngrain=%d deg_vals=%s deg_std=%.2f CV=%.3f" %
               (T_LOW, g_bcc_1500["ngrain"], g_bcc_1500["deg_vals"], g_bcc_1500["deg_std"], g_bcc_1500["vol_cv"]))
    if not (g_bcc_300["ndegvals"] == 1 and g_bcc_300["deg_std"] == 0.0 and g_bcc_300["vol_cv"] < 0.20
            and g_bcc_1500["ndegvals"] == 1 and g_bcc_1500["deg_std"] == 0.0
            and g_bcc_1500["vol_cv"] < 0.20):
        res["K5"] = False

    # ---------- K6 各向异性 ----------
    g_rand_an0 = grain_stats(f_rand_an, nb)
    f_rand_an1 = potts(f_rand_an, nb, T_LOW, SWEEPS, np.random.default_rng(103))
    g_rand_an1 = grain_stats(f_rand_an1, nb)
    g_bcc_an0 = grain_stats(f_bcc_an, nb)
    f_bcc_an1 = potts(f_bcc_an, nb, T_LOW, SWEEPS, np.random.default_rng(104))
    g_bcc_an1 = grain_stats(f_bcc_an1, nb)
    log.append("K6 各向异性随机初/弛豫: %s | %s" %
               ((g_rand_an0["ndegvals"], round(g_rand_an0["deg_std"], 2)),
                (g_rand_an1["ndegvals"], round(g_rand_an1["deg_std"], 2))))
    log.append("K6 各向异性 BCC 初/弛豫(on-lattice): %s | %s" %
               ((g_bcc_an0["ndegvals"], round(g_bcc_an0["deg_std"], 2)),
                (g_bcc_an1["ndegvals"], round(g_bcc_an1["deg_std"], 2))))
    # 各向异性 BCC 的节点形状（连续 Voronoi 描述子，复用第 2154 号 H3 的实现）
    from p2154_3d_nucleation_nodes import bcc_seeds as bcc54, vertex_descriptors, summarize as s54, type_spread
    r_an_geom = s54(vertex_descriptors(bcc54(4), (0.8, 3.2), ANISO))
    log.append("K6 各向异性 BCC 连续节点形状: ntypes=%d 类型间差=%.2f°" %
               (r_an_geom["ntypes"], type_spread(r_an_geom["centers"])))
    if not (g_rand_an0["ndegvals"] >= 4 and g_rand_an0["deg_std"] > 1.0
            and g_rand_an1["ndegvals"] >= 4 and g_rand_an1["deg_std"] > 1.0
            and r_an_geom["ntypes"] >= 2):
        res["K6"] = False

    # ---------- K7 高温 ----------
    f_bcc_hi = potts(f_bcc, nb, T_HIGH, SWEEPS, np.random.default_rng(105))
    g_bcc_hi = grain_stats(f_bcc_hi, nb)
    f_rand_hi = potts(f_rand, nb, T_HIGH, SWEEPS, np.random.default_rng(106))
    g_rand_hi = grain_stats(f_rand_hi, nb)
    log.append("K7 高温 T=%.1f BCC: ngrain=%d deg_vals=%s deg_std=%.2f" %
               (T_HIGH, g_bcc_hi["ngrain"], g_bcc_hi["deg_vals"], g_bcc_hi["deg_std"]))
    log.append("K7 高温 T=%.1f 随机: ngrain=%d deg_vals=%s deg_std=%.2f" %
               (T_HIGH, g_rand_hi["ngrain"], g_rand_hi["deg_vals"], g_rand_hi["deg_std"]))
    if not (g_bcc_hi["ngrain"] < 16 and g_bcc_hi["ndegvals"] >= 2
            and g_rand_hi["ndegvals"] >= 3 and g_rand_hi["deg_std"] > 1.0):
        res["K7"] = False

    # ---------- 辅助读数：质心重构节点类型 ----------
    aux = {}
    for tag, lab in [("rand0", f_rand), ("rand_relax", f_rand_p), ("bcc0", f_bcc),
                     ("bcc_relax", f_bcc_1500), ("bcc_hi", f_bcc_hi)]:
        c = periodic_centroid(lab)
        nt = node_types_from_seeds(c)
        aux[tag] = nt["ntypes"]
        log.append("辅助 节点类型(%s): ntypes=%d n4=%d std=%.2f" % (tag, nt["ntypes"], nt["n4"], nt["std"]))

    res["K8"] = all(res[k] for k in ["K1", "K2", "K3", "K4", "K5", "K6", "K7"])

    print("== 判据 ==")
    for k in ["K1", "K2", "K3", "K4", "K5", "K6", "K7", "K8"]:
        print("%s: %s" % (k, "PASS" if res[k] else "FAIL"))
    print("== 日志 ==")
    for s in log:
        print(s)

    # ---------- 图 ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
        plt.rcParams["axes.unicode_minus"] = False

        fig, ax = plt.subplots(2, 3, figsize=(15, 8.6))
        mid = L // 2
        panels = [("随机初态", f_rand), ("随机 T=%.1f 1500步" % T_LOW, f_rand_p),
                  ("BCC 初态", f_bcc), ("BCC T=%.1f 1500步" % T_LOW, f_bcc_1500),
                  ("BCC T=%.1f 1500步" % T_HIGH, f_bcc_hi), ("各向异性 BCC T=%.1f" % T_LOW, f_bcc_an1)]
        for a, (t, lab) in zip(ax.ravel(), panels):
            a.imshow(lab[:, :, mid], origin="lower", cmap="tab20", interpolation="nearest")
            a.set_title(t, fontsize=10)
            a.set_xticks([]); a.set_yticks([])
        fig.suptitle("第2157号：三维Potts前沿成核+界面能弛豫（z=中剖面标签场）", fontsize=12)
        fig.tight_layout()
        fig.savefig(os.path.join(ROOT, "images", "p2157_potts_relaxation.png"), dpi=150)
        print("图已存 images/p2157_potts_relaxation.png")
    except Exception as e:
        print("图略:", e)

    return res


if __name__ == "__main__":
    r = main()
    n = sum(1 for v in r.values() if v)
    print("通过 %d/%d" % (n, len(r)))
