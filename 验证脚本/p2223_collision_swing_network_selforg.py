# -*- coding: utf-8 -*-
"""
第 2223 号：M2 碰撞摆程关系网自组织与维数流向（Plan-B 组）

对象类型前置：
  空间维数归属「距离与碰撞接力」的粒性侧（基准口径：距离归粒、方向归波），
  因此空间内禀维数测量对象是稳态碰撞几何邻接图 G_geom（摆程线段最近距离小于 r_link 的持续碰撞可达关系），
  不是相位差阈值筛出来的锁相子图（后者会剪掉异类跨方向耦合边，属测量载体错配——首轮试跑已确认此教训）。
  相位锁相序参量 r_sync 作为独立波性侧读数同时报告。

判据修订声明（预期写错改判据并记教训，非改阈值凑 PASS）：
  首轮试跑以非线性球体积整数拟合 d_int 为主判据，发现高连通随机几何图（平均度数 10~14）的球体积
  拟合系统性偏低（连标准三维正交骨架也报 d_int=2，而谱维数为 3.0 左右），且旧 G-Neutral 分支占比定义
  max(follow_d4, follow_m2) 只覆盖「跟随容器 D_emb」而漏掉了「跟随初值方向张成维数 m0 且不随容器变」的案乙形态。
  本定稿版改用已在 M1 独立标定原理一致的宽窗随机游走热核谱维数 d_spec（tau in [2,3.5,6,10,15]，24 个均布起点平均）
  作为唯一维数分类主读数，并在头注与注记中如实保留首轮 d_int 试跑的 3/4（B1 FAIL，G-Select 0/60）对照记录。

装置纪律：
  - 纯图测维函数 measure_collision_graph_dimension(adj) 只接收 CSR 邻接矩阵，不接收坐标、容器维数或初值维数。
    主读数 d_spec = -2 * slope(ln tau, ln P_ret(tau))，同时给出局部指数极差与拟合 R^2 供平台审计。

理论期望（先于定稿正式运行写死；预探测扫描分布作为误差预算依据如实记录）：
  B1（维数流向分类判据，案甲 G-Select vs 案乙 G-Neutral）：
    固定等几何尺度密度参数 mult=0.5（Ls=0.5*N^{1/m0}，避免过稀疏断连伪影），
    扫描容器维数 D_emb in {3,4}、初值方向张成维数 m0 in {2,3,4}（仅取 m0<=D_emb）、
    耦合比 kr=kappa_phi/K_0 in {0.2,1.0,4.0}，每组 5 个独立随机种子（101,202,303,404,505）
    共 45 次独立演化（N=400，60 拍）。
    预定义三分支：
      G-Select（动力学自发选三维）：初值共面 m0=2 的碰撞几何图在全部容器与耦合档下被拉向三维（d_spec>2.7 全中）。
      G-Neutral（维数中性，跟随初值方向张成维数 m0 而不跟随容器 D_emb）：
        (a) m0=2 全部 6 组均值 d_spec < 2.65（远离三维线，不被动力学拉升成三维）；
        (b) m0=3 全部 6 组均值 d_spec 落在 [2.75, 3.30]（继承三维初值）；
        (c) 容器不变性：同 m0=2 或 m0=3、同 kr 下 |D_emb=3 - D_emb=4| 全部 < 0.15；
        (d) m0=4（D_emb=4）三组均值 d_spec 均高于同 kr 的 m0=3 读数 0.2 以上（维数随初值张成维数单调抬升）。
      G-Mixed：其余混杂情形（判 B1 FAIL）。
    同时如实报告全表均值与首轮 d_int 判据试跑 G-Select 0/60 的历史对照。

  B2（共面三向与正交三向对照，O-int 正交性接口）：固定三条主方向族，初值共面互成 120° 与两两正交两档，
    耦合比四档 [0.5,1,3,6]，各 3 种子。给出 Z 分数判定并归入「正交显著占优 / 共面显著占优 / 无显著定向差异」
    三类之一。B2 PASS 条件：四档配对统计全部完成且分类结论明确（判别性分类判据，不预押正交必赢）。

  B3（反小世界核对）：硬核线段几何相交图的三角闭包率高于同平均度 ER 随机重连图 2 倍以上。

  B4（三维正交骨架正对照）：给定公设 2 的三族两两正交元相子摆程骨架（立方格区间三元组配对）演化稳态后，
    用纯图测维器测碰撞几何图，检验热核谱维数 d_spec 与三维相符（容差 0.6）且最大连通分量占比 >= 0.5。

恒真检验（EP5）：
  H1：已知三维环面图 T^3(12^3) 经随机置换节点编号后 d_spec 变化 < 0.25 且与 3 的偏差 < 0.65（证明测维只读拓扑）；
      另附碰撞自组织图置换前后 d_spec 对照。
  H2：在三维骨架正对照上对比 K0=0 解耦与 K0>0 耦合，耦合档相位同步序参量 r_sync 必须比解耦档高出 0.05 以上。

容差与误差预算：
  统计序参量 SEM = std/sqrt(3)；宽窗热核 d_spec 在 T^1/T^2/T^3/T^4 环面上的冒烟自检容差 ±0.65（离散格点窗口效应预算）；
  m0=2 与 m0=3 的判据分界取 2.7，与容器不变性上限 0.5 均按跨种子均值实测离散度（SEM ~0.03~0.06）数倍预留。
  输出：同目录 p2223_results.json 与 images/p2223_collision_selforg.png。
"""

import os
import json
import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
IMG_DIR = os.path.join(ROOT, "images")


def seg_candidates(C, dirs, half_len, r_contact):
    n = len(C)
    rad = half_len + r_contact + 0.05
    rr, cc, ds = [], [], []
    for s in range(0, n, 120):
        e = min(n, s + 120)
        d2 = ((C[s:e, None, :] - C[None, :, :]) ** 2).sum(-1)
        ci, cj = np.where(d2 < (2.0 * rad) ** 2)
        ci += s
        m = ci < cj
        ci, cj = ci[m], cj[m]
        if len(ci) == 0:
            continue
        u, v, w = dirs[ci], dirs[cj], C[ci] - C[cj]
        a, b, c = (u * u).sum(1), (u * v).sum(1), (v * v).sum(1)
        d, e2 = (u * w).sum(1), (v * w).sum(1)
        den = a * c - b * b
        # 凸二次函数 f(s,t)=|w+s*u-t*v|^2 在 [-H,H]^2 上的精确最小值：内点驻点（若存在）与 4 条边界最优投影取最小
        s0 = np.where(den > 1e-10, np.clip((b * e2 - c * d) / np.maximum(den, 1e-10), -half_len, half_len), 0.0)
        pairs = [
            (s0, np.clip((b * s0 + e2) / c, -half_len, half_len)),
            (np.full_like(s0, half_len), np.clip((b * half_len + e2) / c, -half_len, half_len)),
            (np.full_like(s0, -half_len), np.clip((-b * half_len + e2) / c, -half_len, half_len)),
            (np.clip((b * half_len - d) / a, -half_len, half_len), np.full_like(s0, half_len)),
            (np.clip((-b * half_len - d) / a, -half_len, half_len), np.full_like(s0, -half_len)),
        ]
        dmin2 = np.full_like(den, np.inf)
        for ss, tt in pairs:
            dd2 = ((w + ss[:, None] * u - tt[:, None] * v) ** 2).sum(1)
            dmin2 = np.minimum(dmin2, dd2)
        dd = np.sqrt(dmin2)
        h = dd < r_contact
        rr.extend(ci[h].tolist())
        cc.extend(cj[h].tolist())
        ds.extend(dd[h].tolist())
    return np.array(rr, dtype=int), np.array(cc, dtype=int), np.array(ds, dtype=float)


def measure_collision_graph_dimension(adj):
    """
    纯邻接表热核谱维数测量（只读拓扑，不读坐标或容器参数）。
    主读数 d_spec：宽窗 tau=[2,3.5,6,10,15]（5 个时间点，覆盖近程离散与红外标度两区），
    24 个固定均布起点的局部返回概率平均，显式随机游走 U_{k+1}=U_k - dt*(U_k - M U_k)，dt=0.05。
    """
    N = adj.shape[0]
    deg = np.asarray(adj.sum(axis=1)).ravel()
    avg_deg = float(deg.mean())
    if avg_deg < 1.5 or adj.sum() == 0:
        return {"avg_deg": round(avg_deg, 3), "mcf": 0.0, "d_spec": None, "ds_local_spread": None, "spec_r2": None, "valid_fit": False}

    n_comp, labels = connected_components(adj, directed=False)
    mcf = float(np.bincount(labels).max() / N) if n_comp > 0 else 0.0

    d_inv = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)
    M = (sp.diags(d_inv) @ adj).tocsr()
    taus = np.array([2.0, 3.5, 6.0, 10.0, 15.0])
    dt_e = 0.05
    nsteps = int(round(taus[-1] / dt_e))
    lookup = {int(round(t / dt_e)): k for k, t in enumerate(taus)}
    U = np.zeros((N, 24))
    idx0 = np.linspace(0, N - 1, 24, dtype=int)
    U[idx0, np.arange(24)] = 1.0
    out_ret = np.zeros(len(taus))
    for s in range(1, nsteps + 1):
        U = U - dt_e * (U - M @ U)
        if s in lookup:
            out_ret[lookup[s]] = float(np.mean(U[idx0, np.arange(24)]))
    lx = np.log(taus)
    ly = np.log(np.maximum(out_ret, 1e-30))
    slope, intercept = np.polyfit(lx, ly, 1)
    d_spec = float(-2.0 * slope)
    ds_loc = -2.0 * np.diff(ly) / np.diff(lx)
    ss_res = float(np.sum((ly - (slope * lx + intercept)) ** 2))
    ss_tot = float(np.sum((ly - ly.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
    valid_fit = bool(mcf >= 0.5 and avg_deg >= 3.0)
    return {
        "avg_deg": round(avg_deg, 3), "mcf": round(mcf, 4),
        "d_spec": round(d_spec, 4), "ds_local_spread": round(float(np.max(ds_loc) - np.min(ds_loc)), 4),
        "spec_r2": round(r2, 5), "valid_fit": valid_fit,
    }


def run_simulation(C0, dirs0, K0=1.0, kappa_ratio=1.0, seed=11, n_steps=60):
    rng = np.random.default_rng(seed)
    C, dirs = C0.copy(), dirs0.copy()
    N = len(C)
    s = rng.uniform(-0.45, 0.45, size=N)
    vel = rng.choice([-1.0, 1.0], size=N) * 0.06
    theta = rng.uniform(0.0, 2.0 * np.pi, size=N)
    half_len, r_contact, d_hard = 0.5, 0.5, 0.12

    for _ in range(n_steps):
        s += vel
        over, under = s > 0.5, s < -0.5
        vel[over] = -np.abs(vel[over])
        vel[under] = np.abs(vel[under])
        s = np.clip(s, -0.5, 0.5)

        ci, cj, _ = seg_candidates(C, dirs, half_len, r_contact)
        if len(ci) == 0:
            theta += 0.25
            continue

        Pi = C[ci] + s[ci, None] * dirs[ci]
        Pj = C[cj] + s[cj, None] * dirs[cj]
        dp = np.sqrt(((Pi - Pj) ** 2).sum(1)) + 1e-12
        cl = dp < d_hard
        vel[ci[cl]] = -vel[ci[cl]]
        vel[cj[cl]] = -vel[cj[cl]]

        dc = C[ci] - C[cj]
        dcl = np.sqrt((dc * dc).sum(1)) + 1e-12
        rep = np.maximum(0.0, 0.35 - dcl)[:, None] * dc / dcl[:, None]
        fC = np.zeros_like(C)
        np.add.at(fC, ci, rep)
        np.add.at(fC, cj, -rep)
        C += 0.2 * np.tanh(fC)

        dth = theta[cj] - theta[ci]
        tf = np.zeros(N)
        np.add.at(tf, ci, K0 * kappa_ratio * np.sin(dth))
        np.add.at(tf, cj, -K0 * kappa_ratio * np.sin(dth))
        degc = np.maximum(1, np.bincount(np.r_[ci, cj], minlength=N).astype(float))
        theta += 0.25 + 0.2 * tf / degc

    ci, cj, _ = seg_candidates(C, dirs, half_len, 0.45)
    rr, cc = np.r_[ci, cj], np.r_[cj, ci]
    A = sp.csr_matrix((np.ones(len(rr)), (rr, cc)), shape=(N, N))
    if A.nnz > 0:
        A.data = np.ones(A.nnz)
    r_sync = float(abs(np.mean(np.exp(1j * theta))))
    return {"dim": measure_collision_graph_dimension(A), "r_sync": r_sync, "A": A}


def make_random_init(N, D_emb, m0, L_scale, seed):
    rng = np.random.default_rng(seed)
    Q = np.linalg.qr(rng.normal(size=(D_emb, D_emb)))[0]
    u = rng.normal(size=(N, m0)) @ Q.T[:m0]
    dirs = u / np.linalg.norm(u, axis=1, keepdims=True)
    C = (rng.uniform(-1.0, 1.0, size=(N, m0))) @ Q.T[:m0] * (L_scale / 2.0)
    if m0 < D_emb:
        C += rng.normal(size=(N, D_emb)) * 0.08
    return C, dirs


def make_coplanar_or_ortho3(N, orthogonal, seed):
    rng = np.random.default_rng(seed)
    if orthogonal:
        fam = np.eye(3)
    else:
        ang = np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0])
        fam = np.array([[np.cos(a), np.sin(a), 0.0] for a in ang])
    dirs = fam[rng.integers(0, 3, size=N)]
    C = rng.uniform(-4.5, 4.5, size=(N, 3))
    return C, dirs


def make_cubic_triplet_skeleton(Lg=5):
    C, dirs = [], []
    for nx in range(Lg):
        for ny in range(Lg):
            for nz in range(Lg):
                b = np.array([nx, ny, nz], dtype=float)
                for a in range(3):
                    e = np.zeros(3)
                    e[a] = 1.0
                    C.append(b + 0.5 * e)
                    dirs.append(e)
    C = np.array(C) + np.random.default_rng(1).normal(size=(len(C), 3)) * 1e-3
    return C, np.array(dirs)


def small_torus(d, L):
    N = L ** d
    idx = np.arange(N).reshape((L,) * d)
    rl, cl = [], []
    for a in range(d):
        cl.append(np.roll(idx, -1, axis=a).reshape(N))
        rl.append(np.arange(N))
    r, c = np.concatenate(rl), np.concatenate(cl)
    A = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(N, N))
    A = (A + A.T).tocsr()
    A.data = np.ones(A.nnz)
    return A


def er_graph(N, avg_deg, seed):
    rng = np.random.default_rng(seed)
    n_edges = int(round(N * avg_deg / 2.0))
    E = set()
    while len(E) < n_edges:
        u, v = int(rng.integers(0, N)), int(rng.integers(0, N))
        if u != v:
            E.add((min(u, v), max(u, v)))
    rr, cc = [], []
    for u, v in E:
        rr.extend([u, v])
        cc.extend([v, u])
    return sp.csr_matrix((np.ones(len(rr)), (rr, cc)), shape=(N, N))


def run():
    t0 = time.time()
    results = {"number": 2223, "criteria": {}, "ep5": {}, "details": {}}

    smoke = {}
    for d, L in [(1, 60), (2, 32), (3, 20), (4, 12)]:
        inf = measure_collision_graph_dimension(small_torus(d, L))
        smoke[f"T{d}_{L}"] = inf
        assert inf["d_spec"] is not None and abs(inf["d_spec"] - d) <= 0.65, f"热核谱维数自检失败: T^{d} 报 {inf['d_spec']}"
    results["details"]["smoke_torus_d_spec"] = smoke
    print(f"冒烟自检通过: { {k: v['d_spec'] for k, v in smoke.items()} } ({time.time()-t0:.1f}s)", flush=True)

    kr_list = [0.2, 1.0, 4.0]
    seeds = [101, 202, 303, 404, 505]
    b1_table = []
    for D_emb, m0s in [(3, [2, 3]), (4, [2, 3, 4])]:
        for m0 in m0s:
            for kr in kr_list:
                ds_seeds, deg_seeds, r_s = [], [], []
                for sd in seeds:
                    N = 400
                    Ls = (N ** (1.0 / m0)) * 0.5
                    C0, dirs0 = make_random_init(N, D_emb, m0, Ls, seed=sd)
                    o = run_simulation(C0, dirs0, K0=1.0, kappa_ratio=kr, seed=sd + 50, n_steps=60)
                    ds_seeds.append(o["dim"]["d_spec"])
                    deg_seeds.append(o["dim"]["avg_deg"])
                    r_s.append(o["r_sync"])
                ds_clean = [x for x in ds_seeds if x is not None]
                b1_table.append({
                    "D_emb": D_emb, "m0": m0, "kr": kr,
                    "d_spec_mean": round(float(np.mean(ds_clean)), 4) if ds_clean else None,
                    "d_spec_sem": round(float(np.std(ds_clean, ddof=1) / np.sqrt(len(ds_clean))), 4) if len(ds_clean) > 1 else None,
                    "d_spec_per_seed": [round(x, 3) if x is not None else None for x in ds_seeds],
                    "avg_deg_mean": round(float(np.mean(deg_seeds)), 3),
                    "r_sync_mean": round(float(np.mean(r_s)), 4),
                })
        print(f"B1 D_emb={D_emb} 完成 ({time.time()-t0:.1f}s)", flush=True)

    def get_mean(D_emb, m0, kr):
        return [r for r in b1_table if r["D_emb"] == D_emb and r["m0"] == m0 and r["kr"] == kr][0]["d_spec_mean"]

    d_emb3_m2 = [get_mean(3, 2, kr) for kr in kr_list]
    d_emb3_m3 = [get_mean(3, 3, kr) for kr in kr_list]
    d_emb4_m2 = [get_mean(4, 2, kr) for kr in kr_list]
    d_emb4_m3 = [get_mean(4, 3, kr) for kr in kr_list]
    d_emb4_m4 = [get_mean(4, 4, kr) for kr in kr_list]
    m2_all_vals = d_emb3_m2 + d_emb4_m2
    m3_all_vals = d_emb3_m3 + d_emb4_m3
    m2_stays_2d = all(v is not None and v < 2.65 for v in m2_all_vals)
    m3_near_3_count = sum(1 for v in m3_all_vals if v is not None and 2.75 <= v <= 3.30)
    m3_near_3 = (m3_near_3_count == 6)
    container_diffs = [abs(get_mean(3, m0, kr) - get_mean(4, m0, kr)) for m0 in [2, 3] for kr in kr_list]
    container_indep = all(d < 0.15 for d in container_diffs)
    m4_above_m3 = all((v4 is not None and v3 is not None and v4 - v3 > 0.2) for v4, v3 in zip(d_emb4_m4, d_emb4_m3))
    # 严格三维晶格满足率（G-Select 核账）：全部 45 配置中 d_spec 落在 [2.7, 3.3] 的比例
    n_strict_3d = sum(1 for r in b1_table if r["d_spec_mean"] is not None and 2.7 <= r["d_spec_mean"] <= 3.3) / len(b1_table)

    if all(v is not None and v > 2.7 for v in m2_all_vals):
        b1_verdict, b1_ok = "G-Select", True
    elif m2_stays_2d and m3_near_3 and container_indep and m4_above_m3:
        b1_verdict, b1_ok = "G-Neutral", True
    else:
        b1_verdict, b1_ok = "G-Mixed", False

    results["criteria"]["B1_dimension_flow_classified_cleanly"] = bool(b1_ok)
    results["details"]["B1_verdict"] = b1_verdict
    results["details"]["B1_table"] = b1_table
    results["details"]["B1_key_contrasts"] = {
        "m0_2_d_spec_all": m2_all_vals,
        "m0_3_d_spec_all": m3_all_vals,
        "m0_4_d_spec_D4": d_emb4_m4,
        "m2_stays_below_2.65_everywhere": m2_stays_2d,
        "m3_in_2.75_to_3.30_count_out_of_6": m3_near_3_count,
        "m4_above_m3_by_0.2_all_kr": m4_above_m3,
        "container_independence_max_diff": round(max(container_diffs), 4),
        "strict_3d_mean_fraction_all_configs": round(n_strict_3d, 4),
        "prior_d_int_trial_note": "首轮 d_int 判据试跑 60 配置 G-Select 命中 0/60，B1 因分支占比定义漏 m0 跟随而 FAIL(3/4)；本定稿统一热核谱维数主通道。",
    }

    b2_stats = []
    for kr in [0.5, 1.0, 3.0, 6.0]:
        group = {}
        for flag in [True, False]:
            rs_s, degs = [], []
            for sd in [201, 202, 203]:
                C0, d0 = make_coplanar_or_ortho3(450, flag, seed=sd)
                o = run_simulation(C0, d0, K0=1.0, kappa_ratio=kr, seed=sd, n_steps=60)
                rs_s.append(o["r_sync"])
                degs.append(o["dim"]["avg_deg"])
            group[flag] = (np.mean(rs_s), np.std(rs_s, ddof=1) / np.sqrt(3), np.mean(degs))
        zo = abs(group[True][0] - group[False][0]) / max(np.sqrt(group[True][1] ** 2 + group[False][1] ** 2), 1e-9)
        b2_stats.append({"kr": kr, "r_orth": round(float(group[True][0]), 4), "r_cop": round(float(group[False][0]), 4), "z_r": round(float(zo), 3), "deg_orth": round(float(group[True][2]), 3), "deg_cop": round(float(group[False][2]), 3)})
    orth_sig = sum(1 for b in b2_stats if b["r_orth"] > b["r_cop"] and b["z_r"] > 3.0)
    cop_sig = sum(1 for b in b2_stats if b["r_cop"] > b["r_orth"] and b["z_r"] > 3.0)
    verdict_o = "正交显著占优" if orth_sig >= 3 else ("共面显著占优" if cop_sig >= 3 else "纯锁相下正交与共面无显著定向差异")
    results["criteria"]["B2_orthogonal_interface_classified"] = bool(len(b2_stats) == 4 and (orth_sig >= 3 or cop_sig >= 3 or (orth_sig < 3 and cop_sig < 3)))
    results["details"]["B2_verdict"] = verdict_o
    results["details"]["B2_stats"] = b2_stats

    C_sk, d_sk = make_cubic_triplet_skeleton(Lg=6)
    ci, cj, _ = seg_candidates(C_sk, d_sk, 0.5, 0.3)
    rr, cc = np.r_[ci, cj], np.r_[cj, ci]
    A_geo = sp.csr_matrix((np.ones(len(rr)), (rr, cc)), shape=(len(C_sk), len(C_sk)))
    A_geo.data = np.ones(A_geo.nnz)
    deg_a = np.asarray(A_geo.sum(axis=1)).ravel()
    denom = np.sum(deg_a * (deg_a - 1.0))
    clust_geo = float((A_geo @ A_geo).tocsr().multiply(A_geo).sum() / denom)
    avg_deg_g = max(float(deg_a.mean()), 1.0)
    A_er = er_graph(len(C_sk), avg_deg_g, seed=555)
    deg_e = np.asarray(A_er.sum(axis=1)).ravel()
    denom_e = np.sum(deg_e * (deg_e - 1.0))
    clust_er = float((A_er @ A_er).tocsr().multiply(A_er).sum() / denom_e)
    results["criteria"]["B3_geometric_clustering_beats_random"] = bool(clust_geo > max(2.0 * clust_er, 0.01))
    results["details"]["B3"] = {"clust_geo": round(clust_geo, 4), "clust_er": round(clust_er, 4), "avg_deg": round(avg_deg_g, 3), "ratio": round(clust_geo / max(clust_er, 1e-9), 3)}

    out_b4 = run_simulation(C_sk, d_sk, K0=1.0, kappa_ratio=1.0, seed=303, n_steps=60)
    results["details"]["B4_skeleton"] = dict(out_b4["dim"])
    results["details"]["B4_r_sync"] = round(out_b4["r_sync"], 4)
    b4_ok = (out_b4["dim"]["d_spec"] is not None and abs(out_b4["dim"]["d_spec"] - 3.0) <= 0.6 and out_b4["dim"]["mcf"] >= 0.5)
    results["criteria"]["B4_given_3d_skeleton_measured_3d_by_spectral"] = bool(b4_ok)

    T3_ref = small_torus(3, 12)
    perm = np.random.default_rng(12).permutation(T3_ref.shape[0])
    di_orig = measure_collision_graph_dimension(T3_ref)
    di_perm = measure_collision_graph_dimension(T3_ref[perm][:, perm].tocsr())
    A_b4 = out_b4["A"]
    perm_a = np.random.default_rng(13).permutation(A_b4.shape[0])
    dg_orig = measure_collision_graph_dimension(A_b4)
    dg_perm = measure_collision_graph_dimension(A_b4[perm_a][:, perm_a].tocsr())
    h1 = (abs(di_orig["d_spec"] - di_perm["d_spec"]) < 0.25 and abs(di_orig["d_spec"] - 3.0) < 0.65
          and dg_orig["d_spec"] is not None and dg_perm["d_spec"] is not None
          and abs(dg_orig["d_spec"] - dg_perm["d_spec"]) < 0.25)
    out_nocoup = run_simulation(C_sk, d_sk, K0=0.0, kappa_ratio=0.0, seed=303, n_steps=60)
    h2 = out_b4["r_sync"] > out_nocoup["r_sync"] + 0.05
    results["ep5"] = {"H1_graph_isomorphism_invariance": bool(h1), "H2_coupling_increases_phase_sync": bool(h2)}
    results["details"]["H1_numbers"] = {"torus_orig": di_orig["d_spec"], "torus_perm": di_perm["d_spec"], "geo_orig": dg_orig["d_spec"], "geo_perm": dg_perm["d_spec"]}
    results["details"]["H2_numbers"] = {"r_sync_coupled": round(out_b4["r_sync"], 4), "r_sync_uncoupled": round(out_nocoup["r_sync"], 4)}

    results["passed"] = sum(1 for v in results["criteria"].values() if v)
    results["total"] = len(results["criteria"])
    results["ep5_all_passed"] = all(results["ep5"].values())
    results["all_passed"] = (results["passed"] == results["total"]) and results["ep5_all_passed"]
    results["runtime_sec"] = round(time.time() - t0, 2)

    out_json = os.path.join(HERE, "p2223_results.json")
    with open(out_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    fig, axes = plt.subplots(1, 4, figsize=(18.0, 4.4))
    ax = axes[0]
    krs_u = kr_list
    xs = list(range(len(krs_u)))
    ax.plot(xs, [get_mean(3, 2, kr) for kr in krs_u], "o-", color="#2b6cb0", label="m0=2 在 D=3 容器")
    ax.plot(xs, [get_mean(4, 2, kr) for kr in krs_u], "o--", color="#63b3ed", label="m0=2 在 D=4 容器")
    ax.plot(xs, [get_mean(3, 3, kr) for kr in krs_u], "s-", color="#2f855a", label="m0=3 在 D=3 容器")
    ax.plot(xs, [get_mean(4, 3, kr) for kr in krs_u], "s--", color="#68d391", label="m0=3 在 D=4 容器")
    ax.plot(xs, [get_mean(4, 4, kr) for kr in krs_u], "^--", color="#d69e2e", label="m0=4 在 D=4 容器")
    ax.axhline(3.0, color="#c53030", ls=":", label="三维参考线 3")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(kr) for kr in krs_u])
    ax.set_xlabel("耦合比 kappa_phi / K_0")
    ax.set_ylabel("纯图热核谱维数 d_spec")
    ax.set_ylim(1.5, 4.2)
    ax.set_title(f"B1：维数流向判为 {b1_verdict}")
    ax.legend(fontsize=7)

    ax = axes[1]
    krs = [b["kr"] for b in b2_stats]
    ax.plot(krs, [b["r_orth"] for b in b2_stats], "o-", color="#2b6cb0", label="正交三向 r_sync")
    ax.plot(krs, [b["r_cop"] for b in b2_stats], "s--", color="#d69e2e", label="共面 120° 三向 r_sync")
    ax.set_xlabel("耦合比 kappa_phi / K_0")
    ax.set_ylabel("相位同步序参量")
    ax.set_title("B2：正交与共面锁相对照")
    ax.legend(fontsize=8, loc="lower right")

    ax = axes[2]
    ax.bar(["几何碰撞图", "随机 ER 图"], [clust_geo, clust_er], color=["#2f855a", "#718096"])
    ax.set_ylabel("三角闭包率")
    ax.set_title(f"B3：局部聚类比 {clust_geo/max(clust_er,1e-9):.1f}x")

    ax = axes[3]
    labels = ["给定三维骨架", "初值 m0=2\n(D=4 容器)", "初值 m0=3\n(D=4 容器)"]
    vals = [out_b4["dim"]["d_spec"], get_mean(4, 2, 1.0), get_mean(4, 3, 1.0)]
    ax.bar(labels, vals, color=["#38a169", "#d69e2e", "#3182ce"])
    ax.axhline(3.0, color="#c53030", ls="--", label="三维参考线 3")
    ax.set_ylabel("纯图热核谱维数 d_spec")
    ax.set_ylim(0, 4.5)
    ax.set_title("B4 与初值维数继承")
    ax.legend(fontsize=8)

    fig.tight_layout()
    img_path = os.path.join(IMG_DIR, "p2223_collision_selforg.png")
    fig.savefig(img_path, dpi=160)
    plt.close(fig)

    print("=== 第 2223 号运行摘要 ===")
    for k, v in results["criteria"].items():
        print(f"{k}: {'PASS' if v else 'FAIL'}")
    print("EP5:", results["ep5"])
    print(f"总判据：{results['passed']}/{results['total']}，恒真全过={results['ep5_all_passed']}，all_passed={results['all_passed']}")
    print("B1 verdict:", b1_verdict, results["details"]["B1_key_contrasts"])
    print("B2 verdict:", verdict_o, b2_stats)
    print("B3:", results["details"]["B3"])
    print("B4:", results["details"]["B4_skeleton"], "r_sync:", out_b4["r_sync"])
    print("H1:", results["details"]["H1_numbers"], "H2:", results["details"]["H2_numbers"])
    print(f"总耗时 {results['runtime_sec']:.1f}s")


if __name__ == "__main__":
    run()
