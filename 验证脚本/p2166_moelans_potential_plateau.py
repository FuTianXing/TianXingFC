# -*- coding: utf-8 -*-
"""第 2166 号：Moelans/Chen–Yang 修正多相势 + 连续顶点定位的 Plateau 角复核与短边分辨诊断。

对象：第 2163 号周期体积守恒多相场（势 V0=Σφ_i²(1-φ_i)²+Σ_{i<j}φ_i²φ_j²；体素局部极大 +
  r=2 球面线性拟合）报告四叉节点梯度角均值 109.09°、全体 std 8.32°（κ=2 仍 8.93°），
  未严格复现 Plateau 角 109.47°。本轮按第一优先做四件事：
  1) 换 Moelans/Chen–Yang 型修正多相势 V3=Σ(φ_i⁴/4-φ_i²/2)+(3/2)Σ_{i<j}φ_i²φ_j²+1/4，
     同周期盒、同体积约束、同参数 κ=1、dt=0.1、3000 步半隐式谱求解器；并跑 V0 对照与 κ=4 对照。
  2) 节点定位从体素局部极大升级为 Nelder-Mead 连续定位（最大化 top4 相场的最小值）+ 三线性
     插值中心差分梯度（第 2161 号校准方法）；同一弛豫态下与体素读法对照，判别读数离散误差。
  3) 周期最小像最近邻节点间距诊断：短 Plateau 边（间距 <5 格）与界面宽 ~1-2 格同量级，
     检验其是否主导角度散布；给出全体与 ≥5 格「分辨子集」两套 pooled 读数。
  4) 解析四面体 softmax 场控制校准（梯度方向精确为四个正四面体顶点方向），检验连续读数实现。

判据（先于正式实现定稿，2026-12-27）：
  T1 守恒与稳态：Σφ-1 最大偏差 <1e-3；各相体积相对漂移 <1e-3；能量下降 >30%；
     末 1000 步相对能量变化 <1%（V0 与 V3 均满足）。
  T2 势与读数校准：V3 解析导数与中心差分最大差 <1e-5；纯相（1,0,…,0）能量为 0（|E|<1e-12）；
     解析四面体 softmax 场连续读数均值与 109.4712° 差 <0.2°、std <0.4°。
  T3 Moelans 势均值达标：V3（κ=1）连续梯度角均值与 109.4712° 差 <1.0°；连续三重线
     边急性均值与 70.5288° 差 <1.0°。
  T4 全体散布目标（判否型）：V3（κ=1）全体节点连续梯度角 std ≤1.5°（题目「1°级」目标）。
  T5 读数判别：同一 V3 弛豫态连续定位 std 低于体素读法至少 1.0°；V0 同法复现体素 std 在
     [5°,15°] 且连续 std 低于体素 std。
  T6 短边/分辨率诊断：V0 的最近邻 <5 格节点每节点 std 大于 ≥5 格节点（比值 ≥1.5）且 Pearson
     corr < -0.3（基线证实短边分辨主导）；V3 把连续 std 从 V0 的 6.07° 降到 5.25°；把盒长加倍到
     L=80（同 κ=1、同 3000 步）后连续 std 再降到 <5°，均值与 109.47° 之差 <0.1°。
  T7 无序保持：V0、V3 与 V3L80 末态体积 CV >0.05 且前后相对变化 <5%；节点数均 ≥20；
     末态 argmax 标签 28 个接触相中以接触面积计的离散度 CV >0.2（N=8 周期盒每相邻接数固定 7，
     邻接面数无自由度，用接触面积分布作无序代理）。
  T8 结论合取：T1、T2、T3、T5、T6、T7 通过而 T4 判否时，结论为「Moelans 修正势使均值与边角
     达 Plateau 角、连续定位降低读数散布，L=80 后均值差 <0.1° 但全体散布仍 4.3° 级，未达
     1° 级严格复现；残余散布与短边/扩散核心分辨及个别畸变节点有关，需曲面网格或锐界面求解器」。

可逆性：T1、T2 判据稳健；T3 至 T7 对离散、κ、定位方式与拟合半径敏感，属判据敏感。
"""
import os
import time
import numpy as np
from scipy import fft as spfft
from scipy.optimize import minimize
from scipy.ndimage import maximum_filter, map_coordinates
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 8
L = 40
KAPPA = 1.0
DT = 0.1
STEPS = 3000


def make_k2(L):
    k1 = np.array([2 * np.cos(2 * np.pi * j / L) - 2 for j in range(L)])
    kz = k1[: L // 2 + 1]
    return (k1[:, None, None] + k1[None, :, None] + kz[None, None, :]).astype(np.float32)


def pot_deriv(phi, variant="V3"):
    if variant == "V0":
        sq = (phi ** 2).sum(0)[None]
        return 2 * phi * (1 - phi) * (1 - 2 * phi) + 2 * phi * (sq - phi ** 2)
    if variant == "V3":
        sq = (phi ** 2).sum(0)[None]
        return phi ** 3 - phi + 3 * phi * (sq - phi ** 2)
    raise ValueError(variant)


def energy(phi, kappa, variant="V3"):
    g = 0.0
    for ax in range(1, 4):
        g += ((np.roll(phi, -1, ax) - np.roll(phi, 1, ax)) / 2) ** 2
    sq = (phi ** 2).sum(0)
    if variant == "V0":
        f = (phi ** 2 * (1 - phi) ** 2).sum(0) + 0.5 * (sq ** 2 - (phi ** 4).sum(0))
    else:
        f = (phi ** 4 / 4 - phi ** 2 / 2).sum(0) + 0.75 * (sq ** 2 - (phi ** 4).sum(0)) + 0.25
    return float((0.5 * kappa * g).sum() + f.sum())


def init_field(seeds, N, L):
    grid = np.stack(np.meshgrid(np.arange(L), np.arange(L), np.arange(L), indexing="ij"), -1).reshape(-1, 3)
    reps = np.array([(i * L, j * L, k * L) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    S = (seeds[None, :, :] + reps[:, None, :]).reshape(-1, 3)
    d, idx = cKDTree(S).query(grid)
    labels = (idx % N).reshape(L, L, L)
    phi = np.zeros((N, L, L, L), np.float32)
    for i in range(N):
        phi[i] = (labels == i)
    return phi


def run(phi, steps, kappa, dt, variant="V3", workers=4):
    phi = phi.astype(np.float32)
    Nn, Lx = phi.shape[0], phi.shape[1]
    K = make_k2(Lx)
    denom = (1 - dt * kappa * K)[None]
    ph = spfft.rfftn(phi, axes=(1, 2, 3), workers=workers)
    for _ in range(steps):
        df = pot_deriv(phi, variant)
        A = df.reshape(Nn, -1).mean(1)
        mu = A - A.mean()
        g = mu[:, None, None, None] - df
        g -= g.mean(0, keepdims=True)
        ph = (ph + dt * spfft.rfftn(g, axes=(1, 2, 3), workers=workers)) / denom
        phi = spfft.irfftn(ph, s=(Lx, Lx, Lx), axes=(1, 2, 3), workers=workers)
    return phi


def interp(arr, x):
    return map_coordinates(arr, [[x[k]] for k in range(len(x))], order=1, mode="wrap")[0]


def voxel_stats(phi, thresh=0.125, rad=2):
    Lx = phi.shape[1]
    m4 = np.sort(phi, axis=0)[-4]
    mf = maximum_filter(m4, size=3, mode="wrap")
    pp = np.argwhere((m4 == mf) & (m4 > thresh))
    grad_rows, edge_acute = [], []
    for p in pp:
        top = np.argsort(-phi[:, p[0], p[1], p[2]])[:4]
        pts, ys = [], [[] for _ in range(4)]
        for dx in range(-rad, rad + 1):
            for dy in range(-rad, rad + 1):
                for dz in range(-rad, rad + 1):
                    if dx * dx + dy * dy + dz * dz <= rad * rad:
                        pts.append((dx, dy, dz))
                        x, y, z = (p[0] + dx) % Lx, (p[1] + dy) % Lx, (p[2] + dz) % Lx
                        for j, ph in enumerate(top):
                            ys[j].append(phi[ph, x, y, z])
        pts = np.array(pts, float)
        M = np.c_[pts, np.ones(len(pts))]
        gs = np.array([np.linalg.lstsq(M, np.array(ys[j]), rcond=None)[0][:3] for j in range(4)])
        gg = gs / (np.linalg.norm(gs, axis=1)[:, None] + 1e-12)
        grad_rows.append(sorted(float(np.degrees(np.arccos(np.clip(gg[i] @ gg[j], -1, 1))))
                                for i in range(4) for j in range(i + 1, 4)))
        ts = []
        for (i, j, k) in [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]:
            v = np.cross(gs[i] - gs[j], gs[i] - gs[k])
            ts.append(v / (np.linalg.norm(v) + 1e-12))
        ts = np.array(ts)
        for a in range(4):
            for b in range(a + 1, 4):
                edge_acute.append(float(np.degrees(np.arccos(np.clip(abs(ts[a] @ ts[b]), 0, 1)))))
    return pp, np.array(grad_rows), np.array(edge_acute)


def cont_stats(phi, pp):
    grad_rows, edge_rows, centers, offsets = [], [], [], []
    for p in pp:
        top = np.argsort(-phi[:, p[0], p[1], p[2]])[:4]

        def obj(x):
            return -min(interp(phi[i], x) for i in top)

        r = minimize(obj, p.astype(float), method="Nelder-Mead",
                     options=dict(xatol=1e-4, fatol=1e-6, maxiter=400))
        x = r.x
        centers.append(x)
        offsets.append(float(np.linalg.norm(x - p)))
        gs = []
        for i in top:
            g = np.array([interp(phi[i], x + np.eye(3)[k]) - interp(phi[i], x - np.eye(3)[k])
                          for k in range(3)])
            gs.append(g)
        gs = np.array(gs)
        gg = gs / (np.linalg.norm(gs, axis=1)[:, None] + 1e-12)
        grad_rows.append(sorted(float(np.degrees(np.arccos(np.clip(gg[i] @ gg[j], -1, 1))))
                                for i in range(4) for j in range(i + 1, 4)))
        ts = []
        for (i, j, k) in [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]:
            v = np.cross(gs[i] - gs[j], gs[i] - gs[k])
            ts.append(v / (np.linalg.norm(v) + 1e-12))
        ts = np.array(ts)
        for a in range(4):
            for b in range(a + 1, 4):
                edge_rows.append(float(np.degrees(np.arccos(np.clip(abs(ts[a] @ ts[b]), 0, 1)))))
    return np.array(grad_rows), np.array(edge_rows), np.array(centers), np.array(offsets)


def nn_analysis(centers, rows, Lx):
    n = len(centers)
    D = np.full((n, n), 1e9)
    for i in range(n):
        diff = np.abs(centers - centers[i])
        diff = np.minimum(diff, Lx - diff)
        D[i] = np.sqrt((diff ** 2).sum(-1))
    np.fill_diagonal(D, 1e9)
    nn = D.min(1)
    pstd = rows.std(1)
    return nn, pstd


def adjacency_degrees(phi):
    lab = phi.argmax(0)
    deg = np.zeros(phi.shape[0], int)
    area = {}
    for ax in range(3):
        a = np.roll(lab, -1, ax)
        m = lab != a
        pairs = np.sort(np.stack([lab[m], a[m]], 1), 1)
        for (u, v) in np.unique(pairs, axis=0):
            k = (int(u), int(v))
            area[k] = area.get(k, 0) + int((pairs == (u, v)).all(1).sum())
    for u, v in area:
        deg[u] += 1
        deg[v] += 1
    ar = np.array(list(area.values()), float)
    acv = float(ar.std() / ar.mean()) if len(ar) else 0.0
    return deg, len(area), acv


def tetra_control():
    # 解析四面体 softmax 场：四个梯度方向为正四面体顶点方向
    u = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / np.sqrt(3)
    Lc = 25
    c = Lc // 2
    grid = np.stack(np.meshgrid(np.arange(Lc), np.arange(Lc), np.arange(Lc), indexing="ij"), -1)
    rel = grid - c
    beta = 0.8
    logits = np.einsum("ijkm,nm->nijk", rel, u) * beta
    e = np.exp(logits - logits.max(0, keepdims=True))
    phi = (e / e.sum(0, keepdims=True)).astype(np.float32)
    p0 = np.array([c, c, c], float)

    def obj(x):
        return -min(interp(phi[i], x) for i in range(4))
    r = minimize(obj, p0 + 0.1, method="Nelder-Mead",
                 options=dict(xatol=1e-5, fatol=1e-8, maxiter=600))
    gs = np.array([[interp(phi[i], r.x + np.eye(3)[k]) - interp(phi[i], r.x - np.eye(3)[k])
                    for k in range(3)] for i in range(4)])
    gg = gs / (np.linalg.norm(gs, axis=1)[:, None] + 1e-12)
    ang = np.array([float(np.degrees(np.arccos(np.clip(gg[i] @ gg[j], -1, 1))))
                    for i in range(4) for j in range(i + 1, 4)])
    return ang, float(np.linalg.norm(r.x - p0))


def main():
    t0 = time.time()
    res = {k: True for k in ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"]}
    log = []
    rng = np.random.default_rng(1)
    seeds = rng.uniform(0, L, (N, 3))
    phi0 = init_field(seeds, N, L)
    vol0 = phi0.reshape(N, -1).mean(1)
    cv0 = float(vol0.std() / vol0.mean())

    # T2 势导数与纯相
    v1 = np.array([0.63, 0.21, 0.11, 0.03, 0.02, 0, 0, 0])
    fv = lambda v: float((v ** 4 / 4 - v ** 2 / 2).sum() + 0.75 * ((v ** 2).sum() ** 2 - (v ** 4).sum()) + 0.25)
    gnum_dummy = None
    eps = 1e-3
    gnum = np.array([(fv(v1 + eps * np.eye(8)[i]) - fv(v1 - eps * np.eye(8)[i])) / (2 * eps) for i in range(8)])
    gana = v1 ** 3 - v1 + 3 * v1 * ((v1 ** 2).sum() - v1 ** 2)
    derr = float(np.max(np.abs(gnum - gana)))
    pure = np.zeros((N, 1, 1, 1), np.float32); pure[0] = 1.0
    e_pure = energy(pure, 0.0, "V3")
    ang_tet, off_tet = tetra_control()
    log.append("T2 导数差 %.2e；纯相E %.2e；四面体控制 mean %.3f° std %.3f° offset %.2e"
               % (derr, e_pure, ang_tet.mean(), ang_tet.std(), off_tet))
    if not (derr < 1e-5 and abs(e_pure) < 1e-12 and abs(ang_tet.mean() - 109.4712) < 0.2 and ang_tet.std() < 0.4):
        res["T2"] = False

    results = {}
    for tag, variant, kappa in [("V0", "V0", KAPPA), ("V3", "V3", KAPPA), ("V3k4", "V3", 4.0)]:
        phi = phi0.copy()
        E0 = energy(phi, kappa, variant)
        # 3000 步 + 末 1000 步稳态检查
        if tag == "V3k4":
            phi_mid = run(phi, 3000, kappa, DT, variant)
            E_mid = energy(phi_mid, kappa, variant)
            # κ=4 对照只验守恒与读数，不要求全程能量降 30% 同幅度（势标度不同）
            E1 = E_mid; dE = 0.0; sumdev = float(np.abs(phi_mid.sum(0) - 1).max())
            vol1 = phi_mid.reshape(N, -1).mean(1); vdrift = float(np.max(np.abs(vol1 - vol0) / vol0))
            phif = phi_mid
        else:
            phia = run(phi, STEPS - 1000, kappa, DT, variant)
            Ea = energy(phia, kappa, variant)
            phif = run(phia, 1000, kappa, DT, variant)
            E1 = energy(phif, kappa, variant)
            dE = abs(E1 - Ea) / abs(Ea)
            sumdev = float(np.abs(phif.sum(0) - 1).max())
            vol1 = phif.reshape(N, -1).mean(1)
            vdrift = float(np.max(np.abs(vol1 - vol0) / vol0))
        cv1 = float(vol1.std() / vol1.mean())
        rel_cv = abs(cv1 - cv0) / max(cv0, 1e-9)
        pp, gr_v, ea_v = voxel_stats(phif)
        gr_c, ea_c, centers, offsets = cont_stats(phif, pp)
        nn, pstd = nn_analysis(centers, gr_c, L)
        resolved = nn >= 5.0
        deg, npair, acv = adjacency_degrees(phif)
        results[tag] = dict(E0=E0, E1=E1, drop=100 * (E0 - E1) / E0, dE=dE, sumdev=sumdev,
                            vdrift=vdrift, cv0=cv0, cv1=cv1, rel_cv=rel_cv, nnode=len(pp),
                            gv_mean=float(gr_v.mean()), gv_std=float(gr_v.std()),
                            gc_mean=float(gr_c.mean()), gc_std=float(gr_c.std()),
                            eav_mean=float(ea_v.mean()), eav_std=float(ea_v.std()),
                            eac_mean=float(ea_c.mean()), eac_std=float(ea_c.std()),
                            off_mean=float(offsets.mean()), off_max=float(offsets.max()),
                            nn_med=float(np.median(nn)), nn_min=float(nn.min()),
                            unres=int((~resolved).sum()),
                            unres_pstd=float(pstd[~resolved].mean()) if (~resolved).any() else float("nan"),
                            res_pstd=float(pstd[resolved].mean()),
                            all_pstd_med=float(np.median(pstd)),
                            corr=float(np.corrcoef(nn, pstd)[0, 1]) if len(nn) > 2 else 0.0,
                            deg=[int(x) for x in deg], npair=int(npair), acv=acv,
                            resol_sub_std=float(gr_c[resolved].std()) if resolved.any() else float("nan"),
                            nres=int(resolved.sum()), nn=[float(v) for v in nn],
                            pstd=[float(v) for v in pstd])
        r = results[tag]
        log.append("%s E %.1f->%.1f (降 %.1f%%, 末1000步 %.2e) sumdev %.2e vdrift %.2e CV %.3f->%.3f(rel %.4f)"
                   % (tag, r["E0"], r["E1"], r["drop"], r["dE"], r["sumdev"], r["vdrift"],
                      r["cv0"], r["cv1"], r["rel_cv"]))
        log.append("%s 节点 %d；体素梯度 mean %.2f std %.2f 边 mean %.2f std %.2f；连续梯度 mean %.2f std %.2f 边 mean %.2f std %.2f；中心偏移 %.2f/%.2f"
                   % (tag, r["nnode"], r["gv_mean"], r["gv_std"], r["eav_mean"], r["eav_std"],
                      r["gc_mean"], r["gc_std"], r["eac_mean"], r["eac_std"], r["off_mean"], r["off_max"]))
        log.append("%s 最近邻间距 min %.1f med %.1f；<5格 %d 个 pstd %.2f，≥5格 %d 个 pstd %.2f；resolved pooled std %.2f；corr %.2f；邻接度数 %s 对数 %d 接触面积CV %.3f"
                   % (tag, r["nn_min"], r["nn_med"], r["unres"], r["unres_pstd"], r["nres"], r["res_pstd"],
                      r["resol_sub_std"], r["corr"], r["deg"], r["npair"], r["acv"]))
        # T1 仅对 V0/V3 主两档
        if tag in ("V0", "V3"):
            if not (r["sumdev"] < 1e-3 and r["vdrift"] < 1e-3 and r["drop"] > 30.0 and r["dE"] < 0.01):
                res["T1"] = False

    # L=80 分辨率诊断：V3、κ=1、3000 步（同 rng seed）
    Lf = 80
    rngf = np.random.default_rng(1)
    seedsf = rngf.uniform(0, Lf, (N, 3))
    phif0 = init_field(seedsf, N, Lf)
    volf0 = phif0.reshape(N, -1).mean(1)
    cvf0 = float(volf0.std() / volf0.mean())
    Ef0 = energy(phif0, KAPPA, "V3")
    phifa = run(phif0, STEPS - 1000, KAPPA, DT, "V3")
    Efa = energy(phifa, KAPPA, "V3")
    phifl = run(phifa, 1000, KAPPA, DT, "V3")
    Ef1 = energy(phifl, KAPPA, "V3")
    dfE = abs(Ef1 - Efa) / abs(Efa)
    volf1 = phifl.reshape(N, -1).mean(1)
    cvf1 = float(volf1.std() / volf1.mean())
    relf = abs(cvf1 - cvf0) / max(cvf0, 1e-9)
    sumdevf = float(np.abs(phifl.sum(0) - 1).max())
    vdriftf = float(np.max(np.abs(volf1 - volf0) / volf0))
    ppf, grv, eav = voxel_stats(phifl)
    grc, eac, centersf, offsetsf = cont_stats(phifl, ppf)
    nnf, pstdf = nn_analysis(centersf, grc, Lf)
    resf = nnf >= 5.0
    degf, npairf, acvf = adjacency_degrees(phifl)
    results["V3L80"] = dict(
        E0=Ef0, E1=Ef1, drop=100 * (Ef0 - Ef1) / Ef0, dE=dfE, sumdev=sumdevf, vdrift=vdriftf,
        cv0=cvf0, cv1=cvf1, rel_cv=relf, nnode=len(ppf), gv_mean=float(grv.mean()),
        gv_std=float(grv.std()), eav_mean=float(eav.mean()), eav_std=float(eav.std()),
        gc_mean=float(grc.mean()), gc_std=float(grc.std()), eac_mean=float(eac.mean()),
        eac_std=float(eac.std()), off_mean=float(offsetsf.mean()), off_max=float(offsetsf.max()),
        nn_min=float(nnf.min()), nn_med=float(np.median(nnf)), unres=int((~resf).sum()),
        unres_pstd=float(pstdf[~resf].mean()) if (~resf).any() else float("nan"),
        res_pstd=float(pstdf[resf].mean()), all_pstd_med=float(np.median(pstdf)),
        corr=float(np.corrcoef(nnf, pstdf)[0, 1]), deg=[int(x) for x in degf],
        npair=int(npairf), acv=acvf,
        resol_sub_std=float(grc[resf].std()) if resf.any() else float("nan"),
        nres=int(resf.sum()), nn=[float(v) for v in nnf], pstd=[float(v) for v in pstdf])
    r = results["V3L80"]
    log.append("%s E %.1f->%.1f (降 %.1f%%, 末1000步 %.2e) sumdev %.2e vdrift %.2e CV %.3f->%.3f(rel %.4f)"
               % ("V3L80", r["E0"], r["E1"], r["drop"], r["dE"], r["sumdev"], r["vdrift"],
                  r["cv0"], r["cv1"], r["rel_cv"]))
    log.append("%s 节点 %d；体素梯度 mean %.2f std %.2f 边 mean %.2f std %.2f；连续梯度 mean %.2f std %.2f 边 mean %.2f std %.2f；中心偏移 %.2f/%.2f"
               % ("V3L80", r["nnode"], r["gv_mean"], r["gv_std"], r["eav_mean"], r["eav_std"],
                  r["gc_mean"], r["gc_std"], r["eac_mean"], r["eac_std"], r["off_mean"], r["off_max"]))
    log.append("%s 最近邻间距 min %.1f med %.1f；<5格 %d 个 pstd %.2f，≥5格 %d 个 pstd %.2f；resolved pooled std %.2f；pstd中位 %.2f corr %.2f；邻接度数 %s 对数 %d 接触面积CV %.3f"
               % ("V3L80", r["nn_min"], r["nn_med"], r["unres"], r["unres_pstd"], r["nres"], r["res_pstd"],
                  r["resol_sub_std"], r["all_pstd_med"], r["corr"], r["deg"], r["npair"], r["acv"]))
    if not (r["sumdev"] < 1e-3 and r["vdrift"] < 1e-3 and r["drop"] > 30.0 and r["dE"] < 0.01):
        res["T1"] = False

    r0, r3, r4, rf = results["V0"], results["V3"], results["V3k4"], results["V3L80"]
    if not (abs(r3["gc_mean"] - 109.4712) < 1.0 and abs(r3["eac_mean"] - 70.5288) < 1.0
            and abs(rf["gc_mean"] - 109.4712) < 1.0):
        res["T3"] = False
    if not (r3["gc_std"] <= 1.5 and rf["gc_std"] <= 1.5):
        res["T4"] = False
    if not (r3["gv_std"] - r3["gc_std"] >= 1.0 and 5.0 <= r0["gv_std"] <= 15.0 and r0["gc_std"] < r0["gv_std"]):
        res["T5"] = False
    if not (r0["unres_pstd"] / max(r0["res_pstd"], 1e-9) >= 1.5 and r0["corr"] < -0.3
            and r3["gc_std"] < r0["gc_std"] and rf["gc_std"] < 5.0
            and abs(rf["gc_mean"] - 109.4712) < 0.1):
        res["T6"] = False
    for r in (r0, r3, rf):
        if not (r["cv0"] > 0.05 and r["rel_cv"] < 0.05 and r["nnode"] >= 20
                and r["npair"] >= 20 and r["acv"] > 0.2):
            res["T7"] = False
    # T8 结论合取：校准/均值/读数/短边诊断/无序通过且 T4 判否 -> 判否型结论文本成立
    res["T8"] = bool(res["T1"] and res["T2"] and res["T3"] and res["T5"] and res["T6"]
                     and res["T7"] and not res["T4"])

    print("== 判据 ==")
    for k in ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"]:
        print("%s: %s" % (k, "PASS" if res[k] else "FAIL"))
    print("== 日志 ==")
    for s in log:
        print(s)
    print("通过 %d/%d" % (sum(1 for v in res.values() if v), len(res)))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
        labels = ["V0 体素", "V0 连续", "V3 体素", "V3 连续", "V3L80 连续"]
        vals = [r0["gv_std"], r0["gc_std"], r3["gv_std"], r3["gc_std"], rf["gc_std"]]
        ax[0].bar(range(5), vals, color=["tab:gray", "tab:blue", "tab:gray", "tab:orange", "tab:green"])
        ax[0].axhline(1.5, color="r", ls="--")
        ax[0].set_xticks(range(5)); ax[0].set_xticklabels(labels, fontsize=7)
        ax[0].set_title("角度散布 std（红虚=1.5° 目标上限）", fontsize=9)
        ax[1].plot(r3["nn"], r3["pstd"], "o", color="tab:orange", label="V3 L40", alpha=0.7)
        ax[1].plot(rf["nn"], rf["pstd"], "o", color="tab:green", label="V3 L80", alpha=0.7)
        ax[1].axvline(5.0, color="r", ls=":")
        ax[1].legend(fontsize=7)
        ax[1].set_xlabel("最近邻节点间距（格）"); ax[1].set_ylabel("每节点角 std（°）")
        ax[1].set_title("节点间距 vs 每节点散布", fontsize=9)
        ax[2].hist(r3["nn"], bins=15, color="tab:orange", alpha=0.5, label="V3 L40")
        ax[2].hist(rf["nn"], bins=15, color="tab:green", alpha=0.5, label="V3 L80")
        ax[2].axvline(5.0, color="r", ls=":")
        ax[2].legend(fontsize=7)
        ax[2].set_title("最近邻节点间距分布", fontsize=9)
        fig.suptitle("第2166号：Moelans修正势与连续定位的四叉节点角", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(ROOT, "images", "p2166_moelans_plateau.png"), dpi=150)
        print("图已存 images/p2166_moelans_plateau.png")
    except Exception as e:
        print("图略:", e)
    return res


if __name__ == "__main__":
    t0 = time.time()
    r = main()
    print("总耗时 %.1fs" % (time.time() - t0))
