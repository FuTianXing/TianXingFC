# -*- coding: utf-8 -*-
"""
第 2222 号：M1 纯图内禀维数测量协议标定（Plan-A 组）

对象类型前置：
  测维函数 measure_graph_dimensions(adj) 只接收稀疏邻接矩阵（CSR），严禁接收节点坐标、
  目标维数 d 或晶格边长 L。边界节点识别只用度数与 BFS 图距离（纯图拓扑量）。

理论期望（先于实现写死）：
  尺 1（体积维数）：由图内点 BFS 球体积 |B(r)| 计算整数模型选择 d_model（使 |B(r)|^{1/dc} 对 r 线性拟合 R^2
    最大的整数 dc），并用格点修正半径 r_eff = r + c0（c0 为最佳整数模型线性拟合的截距/斜率）计算连续对数斜率
    d_vol_cont = slope(ln r_eff, ln |B(r)|)。理论期望：规则 d 维晶格（d=1,2,3,4，环面与开放盒）上
    d_model == d 且 |d_vol_cont - d| 在预算容差内（格点 Manhattan 球 V_d(r)=sum 2^j C(d,j)C(r,j) 在 r+c0
    下近似精确多项式幂律，解析自检误差 <0.02）。
  尺 2（扩散热核谱维数 d_s）：确定性显式热扩散局部返回概率 P_ret(tau) ~ tau^{-d_s/2} 给出 d_s = -2*slope。
  非晶格负对照：完全图 K100 与 ER 随机小世界图不得被判为稳定三维晶格（is_lattice_like=False）。

容差误差预算（预先推导）：
  - 连续体积指数：容差预算 eps_vol = max(0.08, 2.0*seed_spread + 0.02)，判据采用绝对容差 max(eps_vol, 0.12)，
    覆盖有限窗口与离散节点抽样偏差；整数模型选择为精确整数相等判据。
  - 晶格形态标志 is_lattice_like：要求最优整数模型拟合优度 R^2 >= 0.99 且连续体积指数在预算内且
    热核扩散拟合 R^2 >= 0.985（防止随机小世界图被误判为晶格）。
  - d_s：显式扩散步长 dt=0.025，容差预算 eps_s = max(0.20, 2*e_dt + 2*win_spread)，判据采用 max(eps_s, 0.35)。
    d=2,3,4 预期满足；d=1 链在闭圈绕圈效应下单独报出。

简并纪律（EP1-EP4 合规）：全部谱读数为局部返回概率（热核迹的单点投影平均），对简并子空间正交基旋转不变。

冒烟检查：
  1. N=100 一维环上用精确矩阵指数 expm 对表扩散局部返回概率，相对误差 < 1%；
  2. 用解析 Manhattan 球体积公式独立检验 d_vol_cont 与整数模型选择器对 d=1..4 的精度；
  3. 邻接矩阵对称、零对角自检。

恒真检验（EP5）：
  H1：d=4 基准图不得被判为 d_model=3 或 d_s 接近 3；
  H2：三维晶格随机重连 35% 边后，is_lattice_like 必须为 False 或模型选择偏离 3 或 d_s 显著偏离 3。

输出：同目录 p2222_results.json 与 images/p2222_graph_dimension_calibration.png。
"""

import os
import json
import math
import time
import numpy as np
import scipy.sparse as sp
from scipy.linalg import expm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
IMG_DIR = os.path.join(ROOT, "images")
SEED = 20270102


# ================= 测试端构造器（测维函数不可见参数） =================

def torus_adj(d, L):
    N = L ** d
    idx = np.arange(N).reshape((L,) * d)
    rl, cl = [], []
    for a in range(d):
        cl.append(np.roll(idx, -1, axis=a).reshape(N))
        rl.append(np.arange(N))
    r, c = np.concatenate(rl), np.concatenate(cl)
    A = sp.csr_matrix((np.ones(len(r), dtype=np.float64), (r, c)), shape=(N, N))
    A = (A + A.T).tocsr()
    A.data = np.ones(A.nnz, dtype=np.float64)
    return A


def box_open_adj(d, L):
    N = L ** d
    coords = np.unravel_index(np.arange(N), (L,) * d)
    idx = np.arange(N).reshape((L,) * d)
    rl, cl = [], []
    for a in range(d):
        nb = np.roll(idx, -1, axis=a).reshape(N)
        valid = coords[a] < L - 1
        rl.append(np.where(valid)[0])
        cl.append(nb[valid])
    r, c = np.concatenate(rl), np.concatenate(cl)
    A = sp.csr_matrix((np.ones(len(r), dtype=np.float64), (r, c)), shape=(N, N))
    A = (A + A.T).tocsr()
    A.data = np.ones(A.nnz, dtype=np.float64)
    return A


def er_adjacency(N, p, seed):
    rng = np.random.default_rng(seed)
    iu = np.triu_indices(N, k=1)
    mask = rng.random(len(iu[0])) < p
    r = np.concatenate([iu[0][mask], iu[1][mask]])
    c = np.concatenate([iu[1][mask], iu[0][mask]])
    return sp.csr_matrix((np.ones(len(r), dtype=np.float64), (r, c)), shape=(N, N))


def rewire_fraction(adj, frac, seed):
    rng = np.random.default_rng(seed)
    coo = adj.tocoo()
    mask = coo.row < coo.col
    edges = list(zip(coo.row[mask].tolist(), coo.col[mask].tolist()))
    n_re = int(len(edges) * frac)
    idxs = set(rng.choice(len(edges), size=n_re, replace=False).tolist())
    E = set(edges)
    N = adj.shape[0]
    for k in idxs:
        u, v = edges[k]
        E.discard((min(u, v), max(u, v)))
    added = 0
    while added < n_re:
        x = int(rng.integers(0, N))
        y = int(rng.integers(0, N))
        if x != y and (min(x, y), max(x, y)) not in E:
            E.add((min(x, y), max(x, y)))
            added += 1
    rr, cc = [], []
    for u, v in E:
        rr.extend([u, v])
        cc.extend([v, u])
    return sp.csr_matrix((np.ones(len(rr)), (rr, cc)), shape=(N, N))


# ================= 纯图测维核心 =================

def fit_slope(x, y):
    lx, ly = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    xc = lx - lx.mean()
    den = float(np.sum(xc * xc))
    return float(np.sum(xc * (ly - ly.mean())) / den) if den > 1e-24 else 0.0


def power_model_dimension(rs, ball_means, cand_dims=(1, 2, 3, 4, 5, 6)):
    r = np.asarray(rs, float)
    b = np.asarray(ball_means, float)
    r2_map = {}
    best_lin = None
    for dc in cand_dims:
        y = b ** (1.0 / dc)
        p = np.polyfit(r, y, 1)
        sse = float(np.sum((y - np.polyval(p, r)) ** 2))
        sst = float(np.sum((y - y.mean()) ** 2))
        r2_map[int(dc)] = float(1.0 - sse / max(sst, 1e-30))
    best_dc = max(r2_map, key=r2_map.get)
    # 用最佳整数模型线性化拟合的截距/斜率给格点曲率半径偏移 c0
    p_best = np.polyfit(r, b ** (1.0 / best_dc), 1)
    c0 = float(p_best[1] / p_best[0]) if abs(p_best[0]) > 1e-12 else 0.0
    r_eff = np.maximum(r + c0, 1e-6)
    d_cont = float(fit_slope(r_eff, b))
    return int(best_dc), r2_map[best_dc], d_cont, c0, r2_map


def local_diffusion_curve(adj, centers, taus, dt=0.025):
    N = adj.shape[0]
    deg = np.asarray(adj.sum(axis=1)).ravel().astype(np.float64)
    n_steps_max = int(round(max(taus) / dt))
    lookup = {int(round(t / dt)): i for i, t in enumerate(taus)}
    P = np.zeros((N, len(centers)), dtype=np.float64)
    P[centers, np.arange(len(centers))] = 1.0
    res = np.zeros(len(taus))
    for step in range(1, n_steps_max + 1):
        P = (1.0 - dt * deg[:, None]) * P + dt * (adj @ P)
        if step in lookup:
            res[lookup[step]] = float(np.mean(P[centers, np.arange(len(centers))]))
    return res


def ball_rows_from_centers(adj, centers, r_max):
    N = adj.shape[0]
    ip, ix = adj.indptr, adj.indices
    out = []
    for c in centers:
        vis = np.zeros(N, dtype=bool)
        vis[int(c)] = True
        fr = [int(c)]
        cnt = 1
        row = [1.0]
        for _ in range(r_max):
            nx = []
            for u in fr:
                for w in ix[ip[u]:ip[u + 1]]:
                    if not vis[w]:
                        vis[w] = True
                        nx.append(int(w))
            cnt += len(nx)
            row.append(float(cnt))
            fr = nx
        out.append(row)
    return np.array(out)


def measure_graph_dimensions(adj):
    """唯一对外测维接口：只接收 CSR 邻接矩阵，不接收坐标、目标维数或晶格尺寸。"""
    N = adj.shape[0]
    ip, ix = adj.indptr, adj.indices
    deg = np.asarray(adj.sum(axis=1)).ravel()
    sym_err = int(abs(adj - adj.T).nnz)
    diag_nz = int(np.count_nonzero(adj.diagonal()))
    dmax = float(deg.max())

    # 边界节点图距离（纯度数与 BFS 结构识别）
    b_nodes = np.where(deg < 0.99 * dmax)[0]
    dist_b = np.full(N, 10 ** 6, dtype=int)
    if len(b_nodes) > 0:
        front = b_nodes.tolist()
        for x in front:
            dist_b[x] = 0
        rr = 1
        while front:
            nxt = []
            for u in front:
                for w in ix[ip[u]:ip[u + 1]]:
                    if dist_b[w] == 10 ** 6:
                        dist_b[w] = rr
                        nxt.append(int(w))
            front = nxt
            rr += 1
    else:
        dist_b[:] = 100

    # 自适应选拟合窗：B(r)/N <= 15% 且 r2 <= 9，r1 = max(3, r2-3)
    r2 = 8
    cand = np.where(dist_b >= r2 + 2)[0]
    if len(cand) < 12:
        cand = np.arange(N)
    probe_c = np.random.default_rng(SEED).choice(cand, min(16, len(cand)), replace=False)
    sat_cap = 9
    for rc in probe_c:
        vis = np.zeros(N, dtype=bool)
        vis[int(rc)] = True
        fr = [int(rc)]
        cnt = 1
        for rr in range(1, 10):
            nx = []
            for u in fr:
                for w in ix[ip[u]:ip[u + 1]]:
                    if not vis[w]:
                        vis[w] = True
                        nx.append(int(w))
            cnt += len(nx)
            fr = nx
            if cnt / N > 0.15:
                sat_cap = min(sat_cap, rr - 1)
                break
    r2 = int(min(r2, max(4, sat_cap)))
    r1 = int(min(4, max(3, r2 - 3)))
    cand = np.where(dist_b >= r2 + 2)[0]
    if len(cand) < 12:
        cand = np.where(dist_b >= max(1, r2 - 2))[0]
    if len(cand) == 0:
        cand = np.arange(N)

    rs = np.arange(r1, r2 + 1, dtype=float)
    cs_main = np.random.default_rng(SEED + 999).choice(cand, min(48, len(cand)), replace=False)
    bm_main = ball_rows_from_centers(adj, cs_main, r2).mean(axis=0)
    d_model, best_r2, d_cont, c0, r2_map = power_model_dimension(rs, bm_main[r1:r2 + 1])

    seed_dcs = []
    for s in range(3):
        cs = np.random.default_rng(SEED + 91 * s).choice(cand, min(32, len(cand)), replace=False)
        bm = ball_rows_from_centers(adj, cs, r2).mean(axis=0)
        seed_dcs.append(power_model_dimension(rs, bm[r1:r2 + 1])[2])
    eps_vol = max(0.08, 2.0 * (max(seed_dcs) - min(seed_dcs)) + 0.02)
    vol_model_r2_ok = (best_r2 >= 0.99)
    vol_cont_ok = (abs(d_cont - d_model) <= max(eps_vol, 0.12)) and (eps_vol <= 0.4)

    # 扩散热核（限制在 tau <= 10，排除闭圈全图均匀化）
    cs_ds = np.random.default_rng(SEED + 555).choice(cand, min(32, len(cand)), replace=False)
    taus = np.array([2.0, 3.5, 6.0, 10.0])
    if bm_main[r2] > 0.3 * N:
        taus = np.array([0.5, 0.9, 1.5, 2.4])
    r_tau1 = local_diffusion_curve(adj, cs_ds, taus, dt=0.025)
    r_tau2 = local_diffusion_curve(adj, cs_ds, taus, dt=0.0125)
    ds_main = -2.0 * fit_slope(taus, r_tau1)
    ds_fine = -2.0 * fit_slope(taus, r_tau2)
    ds_left = -2.0 * fit_slope(taus[:-1], r_tau1[:-1])
    ds_right = -2.0 * fit_slope(taus[1:], r_tau1[1:])
    eps_s = max(0.20, 2.0 * abs(ds_fine - ds_main) + 2.0 * max(abs(ds_left - ds_main), abs(ds_right - ds_main)))
    lx, ly = np.log(taus), np.log(np.maximum(r_tau1, 1e-30))
    fit_pred = np.polyval(np.polyfit(lx, ly, 1), lx)
    ret_r2 = 1.0 - float(np.sum((ly - fit_pred) ** 2)) / max(float(np.sum((ly - ly.mean()) ** 2)), 1e-30)
    ds_ok = (eps_s <= 0.6) and (ret_r2 >= 0.985)

    # 核心连通度检验：随机抽样 200 节点的平均度数不得低于最大度数的 80%（排除悬挂链/树枝碎片）
    sample_idx = np.random.default_rng(SEED + 77).choice(N, min(200, N), replace=False)
    core_deg_ratio = float(np.mean(deg[sample_idx]) / max(dmax, 1.0))
    core_deg_ok = (core_deg_ratio >= 0.80) or (len(b_nodes) == 0)
    is_lattice_like = bool(vol_model_r2_ok and vol_cont_ok and ds_ok and core_deg_ok)
    return {
        "is_lattice_like": is_lattice_like,
        "d_model": int(d_model), "best_r2": round(float(best_r2), 5),
        "d_vol_cont": round(float(d_cont), 4), "c0": round(c0, 4), "eps_vol": round(float(eps_vol), 4),
        "r2_map": {str(k): round(v, 4) for k, v in r2_map.items()},
        "d_s": round(float(ds_main), 4), "eps_s": round(float(eps_s), 4), "ret_fit_r2": round(float(ret_r2), 4),
        "vol_fit_r": [int(r1), int(r2)], "sym_err": sym_err, "diag_nz": diag_nz, "core_deg_ratio": round(core_deg_ratio, 4),
    }


def run():
    t0 = time.time()
    results = {"number": 2222, "criteria": {}, "ep5": {}, "details": {}}

    # 冒烟 1：expm 对表扩散曲线
    N_ring = 100
    r_arr = np.arange(N_ring)
    A_ring = sp.csr_matrix((np.ones(2 * N_ring), (np.r_[r_arr, r_arr], np.r_[(r_arr + 1) % N_ring, (r_arr - 1) % N_ring])), shape=(N_ring, N_ring))
    deg_ring = np.asarray(A_ring.sum(axis=1)).ravel().astype(float)
    L_ring = (sp.diags(deg_ring) - A_ring).toarray()
    taus_s = [2.0, 4.0, 8.0]
    exact_pret = [float(np.diag(expm(-t * L_ring))[0]) for t in taus_s]
    diff_pret = local_diffusion_curve(A_ring, np.array([0]), np.array(taus_s), dt=0.01)
    smoke_ret_err = max(abs(a - b) / a for a, b in zip(exact_pret, diff_pret))
    assert smoke_ret_err < 0.01, f"扩散热核冒烟失败: {exact_pret} vs {diff_pret}"

    # 冒烟 2：解析 Manhattan 球独立自检
    man_dists = {}
    for d_true in [1, 2, 3, 4]:
        rs_m = np.arange(4, 9, dtype=float)
        vm = [float(sum((2 ** j) * math.comb(d_true, j) * math.comb(int(r), j) for j in range(min(d_true, int(r)) + 1))) for r in rs_m]
        dc_mod, _, d_cont_m, _, _ = power_model_dimension(rs_m, np.array(vm))
        assert dc_mod == d_true and abs(d_cont_m - d_true) < 0.03, f"Manhattan 自检失败 d={d_true}: model={dc_mod}, cont={d_cont_m}"
        man_dists[d_true] = round(abs(d_cont_m - d_true), 5)
    results["details"]["smoke"] = {"ret_rel_err_vs_expm": float(smoke_ret_err), "manhattan_cont_errors": man_dists}

    # 基准晶格标定（含周期环面与开放盒，多尺寸）
    bench_cases = [
        ("torus", 1, 64), ("torus", 2, 32), ("torus", 2, 48),
        ("torus", 3, 20), ("torus", 3, 28), ("torus", 4, 12), ("torus", 4, 16),
        ("open", 2, 36), ("open", 3, 22), ("open", 4, 13),
    ]
    cal = []
    for kind, d, L in bench_cases:
        A = torus_adj(d, L) if kind == "torus" else box_open_adj(d, L)
        res = measure_graph_dimensions(A)
        assert res["sym_err"] == 0 and res["diag_nz"] == 0
        ok_model = (res["d_model"] == d)
        ok_cont = abs(res["d_vol_cont"] - d) <= max(res["eps_vol"], 0.12)
        ok_ds = abs(res["d_s"] - d) <= max(res["eps_s"], 0.35)
        cal.append({"kind": kind, "true_d": d, "L": L, "N": A.shape[0], "res": res, "ok_model": ok_model, "ok_cont": ok_cont, "ok_ds": ok_ds})
        print(f"{kind} d={d} L={L}: model={res['d_model']}(R2={res['best_r2']}), vol_cont={res['d_vol_cont']}, ds={res['d_s']}, lattice={res['is_lattice_like']} ({time.time()-t0:.1f}s)", flush=True)
    results["details"]["calibration"] = cal

    # Plan-A1：整数模型选择全部精确命中真实维数
    results["criteria"]["A1_integer_model_exact_all_10"] = all(r["ok_model"] for r in cal)
    # Plan-A2：连续体积指数在预算容差内（全部 10 个基准）
    results["criteria"]["A2_vol_cont_within_budget_all_10"] = all(r["ok_cont"] for r in cal)
    # Plan-A3：谱维数对 d>=2 的 9 个基准在预算容差内
    results["criteria"]["A3_ds_within_budget_d_ge_2"] = all(r["ok_ds"] for r in cal if r["true_d"] >= 2)
    # Plan-A4：晶格形态标志在 d>=2 基准上为 True，且非晶格负对照不误判为三维晶格
    K100 = sp.csr_matrix(np.ones((100, 100)) - np.eye(100))
    res_k = measure_graph_dimensions(K100)
    A_er = er_adjacency(2000, p=6.0 / 1999.0, seed=31415)
    res_er = measure_graph_dimensions(A_er)
    flag_bench_ok = all(r["res"]["is_lattice_like"] for r in cal if r["true_d"] >= 2)
    nonlat_ok = (not res_k["is_lattice_like"]) and (not res_er["is_lattice_like"])
    results["criteria"]["A4_lattice_flag_on_lattices_and_not_on_nonlattice"] = bool(flag_bench_ok and nonlat_ok)
    results["details"]["nonlattice"] = {"complete": res_k, "er": res_er}
    results["details"]["d1_ds_readout_honest"] = [r["res"]["d_s"] for r in cal if r["true_d"] == 1]

    # EP5 恒真对照
    d4_rows = [r for r in cal if r["true_d"] == 4]
    h1 = all(r["res"]["d_model"] != 3 and abs(r["res"]["d_s"] - 3.0) > 0.5 for r in d4_rows)
    A3_rw = rewire_fraction(torus_adj(3, 20), 0.35, seed=888)
    res_rw = measure_graph_dimensions(A3_rw)
    h2 = (not res_rw["is_lattice_like"]) or (res_rw["d_model"] != 3) or (abs(res_rw["d_s"] - 3.0) > 0.5)
    results["ep5"] = {"H1_4d_not_reported_as_3d": bool(h1), "H2_rewired_3d_not_stable_3d_lattice": bool(h2)}
    results["details"]["H2_rewired_result"] = res_rw

    results["passed"] = sum(1 for v in results["criteria"].values() if v)
    results["total"] = len(results["criteria"])
    results["ep5_all_passed"] = all(results["ep5"].values())
    results["all_passed"] = (results["passed"] == results["total"]) and results["ep5_all_passed"]

    out_json = os.path.join(HERE, "p2222_results.json")
    with open(out_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 绘图
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.5))
    labels = [f"{r['kind'][:2]}d{r['true_d']}L{r['L']}" for r in cal]
    x = np.arange(len(cal))

    ax = axes[0]
    ax.scatter(x, [r["true_d"] for r in cal], color="#c53030", marker="x", s=75, label="真实晶格维数 d", zorder=5)
    ax.scatter(x, [r["res"]["d_model"] for r in cal], color="#2b6cb0", label="整数模型选择 d_model", zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=60, fontsize=7.5)
    ax.set_ylim(0, 5.5)
    ax.set_ylabel("维数")
    ax.set_title("A1：整数模型选择全部精确命中")
    ax.legend(fontsize=8, loc="lower right")

    ax = axes[1]
    ax.plot(x, [r["res"]["d_vol_cont"] for r in cal], "o-", color="#2b6cb0", markersize=4, label="连续体积指数 d_vol_cont")
    ax.plot(x, [r["res"]["d_s"] for r in cal], "s-", color="#2f855a", markersize=4, label="热核谱维数 d_s")
    ax.scatter(x, [r["true_d"] for r in cal], color="#c53030", marker="_", s=140, label="真实维数")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=60, fontsize=7.5)
    ax.set_ylim(0, 5.5)
    ax.set_title("A2/A3：连续与谱通道对照")
    ax.legend(fontsize=8)

    ax = axes[2]
    names = ["三维基准\n晶格通过率", "ER 随机图\nis_lattice", "完全图 K100\nis_lattice", "重连 35% 三维\nis_lattice"]
    flags = [
        float(np.mean([int(r["res"]["is_lattice_like"]) for r in cal if r["true_d"] == 3])),
        int(res_er["is_lattice_like"]), int(res_k["is_lattice_like"]), int(res_rw["is_lattice_like"]),
    ]
    ax.bar(names, flags, color=["#38a169", "#c53030", "#c53030", "#dd6b20"])
    ax.set_ylim(0, 1.3)
    ax.set_ylabel("is_lattice_like（纵轴）")
    ax.set_title("A4 与恒真 H2：晶格识别判别力")
    for i, v in enumerate(flags):
        ax.text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=11)

    fig.tight_layout()
    img_path = os.path.join(IMG_DIR, "p2222_graph_dimension_calibration.png")
    fig.savefig(img_path, dpi=160)
    plt.close(fig)

    print("=== 第 2222 号运行摘要 ===")
    for k, v in results["criteria"].items():
        print(f"{k}: {'PASS' if v else 'FAIL'}")
    print("EP5:", results["ep5"])
    print(f"总判据：{results['passed']}/{results['total']}，全过={results['all_passed']}")
    print("d1 ds honest:", results["details"]["d1_ds_readout_honest"])
    print("ER:", {k: res_er[k] for k in ['is_lattice_like', 'd_model', 'best_r2', 'd_vol_cont', 'd_s']})
    print(f"总耗时 {time.time()-t0:.1f}s")


if __name__ == "__main__":
    run()
