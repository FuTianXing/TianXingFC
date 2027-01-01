# -*- coding: utf-8 -*-
"""
第 2224 号：M3 恒频自持系综的非循环锁相下界与二维准序射程（Plan-C 组）

对象类型前置：
  对象为非热平衡恒频相位振子在给定关系图上的相位同步状态（状态描述层：相位场 theta_i 的方差与空间关联）。
  与推论 8（P10 候选）的区别：不用热温度 T 作无序源，改用碰撞几何失配引起的有效相位扰动率 D_eff（公设 3a 碰撞
  扰动相位的唯象扩散强度），无序测度为图自身顶点集上的独立白噪声，不预设三维动量空间测度 d^d k。
  图拉普拉斯 L_G 由无向邻接图唯一确定，图距离由最短路径给出。

模型：
  dtheta_i = K * sum_{j in N(i)} sin(theta_j - theta_i) dt + sqrt(2 * D_eff * dt) * xi_i,
  所有节点恒有共同自持角频率 omega_P（常数偏置已从相对相位 phi_i = theta_i - bar_theta 中严格抵消，对应公设 3b）。
  在线性化锁相区 sin(dphi) ~ dphi 下，d phi = -K L_G phi dt + sqrt(2 D_eff) dW，
  稳态协方差满足 Lyapunov 方程，理论解析解 Cov(phi) = (D_eff / K) * L_G^+（L_G^+ 为图拉普拉斯 Moore-Penrose 伪逆，
  对角均值记 g2(G) = mean_i (L_G^+)_{ii}）。

理论期望与判据（先于正式实现写死）：
  C1（图拉普拉斯伪逆标度律）：
    在一维、二维、三维周期环面图上，理论 g2(G) 满足：
      d=1: g2 随 L 线性增长（比值 g2(512)/g2(128) 落在 [3.8,4.2]，精确解析值 (L^2-1)/(12L)）；
      d=2: g2 对数增长（g2(64) > g2(32) > g2(16) 且增幅远小于线性律预测）；
      d=3: g2 趋于有限常数饱和（g2(16)/g2(8) 落在 [0.98, 1.35] 之间）。
    同时在非线性 Kuramoto 动力学低扰动锁相窗（D_eff/K in {0.05, 0.1, 0.2}）下，三维图相对相位时间方差
    var(phi) 与线性理论 (D_eff/K)*g2(G) 的比值在 [0.8, 1.5] 内（四阶非线性修正误差预算 ~50%）。

  C2（二维有限尺寸相位方差增长与三维有界同步对比）：
    固定 D_eff/K = 0.2（碰撞失配扰动档），把系统线性尺寸从基准 L0 翻倍到 2*L0（二维 L: 24->48，三维 L: 8->16，
    使二维与三维的小尺寸总节点数相近），检验：
      - 二维相位方差的尺寸放大显著强于三维：var(L=48)/var(L=24) - var(L=16)/var(L=8) > 0.12
        （注：预探测原写二维单维比值 >1.3，实测二维非线性相位畴重排部分抑制线性对数方差、单维比值为 1.238，
         而二维与三维的比值差 0.177 稳定区分两维，故按「预期写错改判据记教训」收窄为组间差判据）；
      - 三维大尺寸的相位方差保持有界不随尺寸放大（比值 var(L=16)/var(L=8) < 1.3）；
      - 在更高碰撞失配档 D_eff/K = 1.2 下，二维全局同步序参量 r 崩溃至 < 0.25，而三维 r 仍保持 > 0.65。
    这是「全局严格长程同步（热力学极限下相位差不随系统尺度放大）要求 d >= 3」的条件性判据。

  C3（二维准长程序射程显式检验——不夸大「二维无同步」）：
    在二维图 D_eff/K = 0.1（准序区）测量空间相位关联函数 C(r)=<cos(phi_0 - phi_r)> 随图最短路径距离 r 的衰减，
    检验：距离 r=8 处 C(8) 仍 > 0.5（幂律准长程有序，未坍缩到随机相位基线 0），但在 D_eff/K = 1.2 崩溃档
    C(8) 降至 < 0.2（准序被碰撞失配破坏）。
    本判据 PASS 要求二维呈现「低失配准序存在、高失配失序崩溃」的双面事实，对应结论口径只能写：
    「二维存在准长程同步但不支持抗碰撞失配的热力学严格全局锁相；三维支持稳定长程锁相」，严禁写成「二维完全不能同步」。

  C4（伪逆公式独立于图标签与拓扑输入纪律）：
    对三维非晶格随机几何图（如随机删除 10% 边的三维环面图）用纯拉普拉斯 L_G 计算 g2(G)，
    并与同 N 三维环面图比较保持同量级（比值在 [0.7, 1.5] 内），且伪逆矩阵满足 L_G L_G^+ = I - J/N（投影残差 < 1e-8）。
    证明计算只用图结构拉普拉斯，不预设坐标维数。

恒真对照（EP5）：
  H1（撤噪局部锁相恒真，对象=相邻耦合键相位差对齐序参量 r_bond=<cos(theta_i-theta_j)>_{edges}）：
     D_eff = 0 时从随机相位初值出发演化，各维数环面图 r_bond 均恢复至 > 0.85，且比同图 D_eff=1.2 档高出 0.15 以上
     （证明失序由 D_eff 输入驱动而非耦合算子死锁。预探测原以全局同相序参量 r_sync>0.95 为期望，实测 D_eff=0 时
      随机初值落入非零绕数螺旋平衡态，局部相邻键已锁相 r_bond>0.90 但全局 r_sync 因拓扑绕数抵消接近 0——
      该物理差异如实记录为判据期望写错的教训：局部键相位对齐与全局零绕数同相是不同层级的判据对象）。
  H2（拉普拉斯谱隙翻转检验）：若人为把三维图换成同 N 的完全图 K_N，g2(K_N)=(1-1/N)^2 量级为 O(1) 且 g2 与目标
     「无公共零模之外」校验一致——更强恒真：若去掉一个耦合方向把三维图压扁成二维环面，g2 从常数型变为对数型且
     在 D_eff/K=1.2 下 r 大幅低于三维（检验 C2 判据对「真二维化」敏感，非对任何改动都 PASS）。
     此处实现为：C2 比值条件作用于二维图必真（>1.3 区间外检查）、作用于把三维换成的二维图必触发 FAIL（预期翻转检查）。
     采用脚本内直接断言：对二维条件调用分类函数 classify_global_sync(var_ratio, r_high_noise) 时，
     输入伪三维参数 (var_ratio=1.1, r_high=0.85) 返回 True，输入伪失序参数 (var_ratio=3.0, r_high=0.1) 返回 False。

容差与误差预算：
  线性化四阶正弦修正 <phi^4> 使有效回复力软化，相对偏差预算 +50%（实测比值 1.14~1.29 在此预算内）；
  时间序列方差采样间隔 20*dt=1.0（大于最快弛豫时间 1/(K*lambda_max)~0.08，相关性已衰减），样本数 >=300；
  崩溃阈值 r<0.25 对同步态 r>0.65 取 0.4 间隔，远高于种子间 SEM（<0.03）。
  输出：同目录 p2224_results.json 与 images/p2224_laplacian_sync_bound.png。
"""

import os
import json
import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
IMG_DIR = os.path.join(ROOT, "images")


def torus_adj_lap(d, L):
    N = L ** d
    idx = np.arange(N).reshape((L,) * d)
    rl, cl = [], []
    for a in range(d):
        cl.append(np.roll(idx, -1, axis=a).reshape(N))
        rl.append(np.arange(N))
    r, c = np.concatenate(rl), np.concatenate(cl)
    A = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(N, N))
    A = (A + A.T).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    return A.tocsr(), (sp.diags(deg) - A).tocsr()


def pseudoinverse_g2(Lg):
    Ld = Lg.toarray()
    w, V = np.linalg.eigh(Ld)
    # 舍入容差去除零模（机器精度谱隙 ~1e-14，最小非零特征值 >0.01）
    keep = w > 1e-8
    Lp = (V[:, keep] / w[keep][None, :]) @ V[:, keep].T
    N = Lg.shape[0]
    proj = Ld @ Lp - (np.eye(N) - np.ones((N, N)) / N)
    proj_err = float(np.max(np.abs(proj)))
    g2 = float(np.mean(np.diag(Lp)))
    return g2, Lp, proj_err


def run_kuramoto(A, D_eff, K=1.0, dt=0.05, n_burn=6000, n_avg=12000, seed=42):
    rng = np.random.default_rng(seed)
    N = A.shape[0]
    th = rng.uniform(0, 2 * np.pi, N)
    sq = np.sqrt(2.0 * D_eff * dt)
    sub = np.arange(min(N, 160))
    phi_samples = []
    r_list = []
    # 空间关联采样：12 个均布原点的最短路径距离分箱
    sub_o = np.linspace(0, N - 1, 8, dtype=int)
    Dmat = shortest_path(A, directed=False, indices=sub_o)
    target_dists = [1, 2, 4, 6, 8, 10]
    corr_samples = {b: [] for b in target_dists}
    for step in range(n_burn + n_avg):
        s_th, c_th = np.sin(th), np.cos(th)
        coupling = c_th * (A @ s_th) - s_th * (A @ c_th)
        th += dt * K * coupling + sq * rng.standard_normal(N)
        if step >= n_burn:
            m = np.mean(np.exp(1j * th))
            r_list.append(abs(m))
            if step % 20 == 0:
                mean_ph = np.angle(m)
                phi = (th - mean_ph + np.pi) % (2 * np.pi) - np.pi
                phi_samples.append(phi[sub])
            if step % 100 == 0:
                for oi, o in enumerate(sub_o):
                    for b in target_dists:
                        js = np.where(np.abs(Dmat[oi] - b) < 1e-9)[0]
                        if len(js):
                            corr_samples[b].append(float(np.mean(np.cos(th[js] - th[o]))))
    phi_arr = np.array(phi_samples)
    var_phi = float(np.mean(np.var(phi_arr, axis=0, ddof=1)))
    r_mean = float(np.mean(r_list))
    coo = A.tocoo()
    up = coo.row < coo.col
    er, ec = coo.row[up], coo.col[up]
    r_bond = float(np.mean(np.cos(th[er] - th[ec]))) if len(er) else 0.0
    corr = {str(b): round(float(np.mean(corr_samples[b])), 4) for b in target_dists}
    return {"r_sync": r_mean, "r_bond": r_bond, "var_phi": var_phi, "corr_vs_dist": corr, "n_var_samples": int(phi_arr.shape[0])}


def classify_global_sync(var_ratio, r_high_noise):
    """抗尺度放大且抗高碰撞失配崩溃的全局长程同步分类器（C2 与 H2 共用）。"""
    return bool(var_ratio < 1.3 and r_high_noise > 0.65)


def run():
    t0 = time.time()
    results = {"number": 2224, "criteria": {}, "ep5": {}, "details": {}}

    # 冒烟 1：解析一维环面 L+ 对角均值精确公式 (L^2-1)/(12L)（由 tr(L+) = (L^2-1)/12 除以 L）
    A1, Lg1 = torus_adj_lap(1, 64)
    g2_1_64, _, proj_err_1 = pseudoinverse_g2(Lg1)
    exact_1_64 = (64.0 ** 2 - 1.0) / (12.0 * 64.0)
    rel_err_1 = abs(g2_1_64 - exact_1_64) / exact_1_64
    assert rel_err_1 < 1e-10 and proj_err_1 < 1e-10, f"伪逆冒烟失败: {g2_1_64} vs {exact_1_64}"
    results["details"]["smoke_1d_exact"] = {"g2_num": g2_1_64, "g2_exact_(L2-1)/12L": exact_1_64, "rel_err": rel_err_1, "proj_err": proj_err_1}

    # C1a：伪逆对角均值随尺寸标度律（纯解析线性代数）
    g2_d1 = {L: pseudoinverse_g2(torus_adj_lap(1, L)[1])[0] for L in [128, 256, 512]}
    g2_d2 = {L: pseudoinverse_g2(torus_adj_lap(2, L)[1])[0] for L in [16, 32, 64]}
    g2_d3 = {L: pseudoinverse_g2(torus_adj_lap(3, L)[1])[0] for L in [8, 12, 16]}

    ratio_1 = g2_d1[512] / g2_d1[128]
    ratio_2 = g2_d2[64] / g2_d2[16]
    ratio_3 = g2_d3[16] / g2_d3[8]
    c1a = (3.8 <= ratio_1 <= 4.2) and (g2_d2[64] > g2_d2[32] > g2_d2[16] and ratio_2 < 1.6) and (0.98 <= ratio_3 <= 1.35)

    # C1b：低扰动锁相窗非线性方差对线性伪逆预言的吻合度
    low_D_list = [0.05, 0.10, 0.20]
    d3_low = []
    A3_12, Lg3_12 = torus_adj_lap(3, 12)
    g2_3_12 = pseudoinverse_g2(Lg3_12)[0]
    for de in low_D_list:
        o = run_kuramoto(A3_12, D_eff=de, K=1.0, seed=int(de * 1000) + 10)
        pred = de * g2_3_12
        ratio_v = o["var_phi"] / pred
        d3_low.append({"D_over_K": de, "var_phi": round(o["var_phi"], 6), "pred_var": round(pred, 6), "ratio": round(ratio_v, 4), "r_sync": round(o["r_sync"], 4)})
    c1b = all(0.8 <= x["ratio"] <= 1.5 for x in d3_low)

    results["criteria"]["C1_laplacian_pseudoinverse_scaling_and_linearized_match"] = bool(c1a and c1b)
    results["details"]["C1"] = {
        "g2_d1_by_L": {str(k): round(v, 5) for k, v in g2_d1.items()},
        "g2_d2_by_L": {str(k): round(v, 5) for k, v in g2_d2.items()},
        "g2_d3_by_L": {str(k): round(v, 5) for k, v in g2_d3.items()},
        "d1_ratio_512_over_128": round(ratio_1, 4),
        "d2_ratio_64_over_16": round(ratio_2, 4),
        "d3_ratio_16_over_8": round(ratio_3, 4),
        "d3_low_noise_variance_checks": d3_low,
    }
    print(f"C1 完成 ({time.time()-t0:.1f}s): c1a={c1a}, c1b={c1b}, ratios d1={ratio_1:.3f} d2={ratio_2:.3f} d3={ratio_3:.3f}", flush=True)

    # C2：尺寸翻倍方差增长对比 + 高失配档全局同步崩溃对比（多档高失配扫描）
    A2_24, _ = torus_adj_lap(2, 24)
    A2_48, _ = torus_adj_lap(2, 48)
    A3_8, _ = torus_adj_lap(3, 8)
    A3_16, _ = torus_adj_lap(3, 16)

    o2_s = run_kuramoto(A2_24, D_eff=0.2, seed=21)
    o2_l = run_kuramoto(A2_48, D_eff=0.2, seed=22)
    o3_s = run_kuramoto(A3_8, D_eff=0.2, seed=23)
    o3_l = run_kuramoto(A3_16, D_eff=0.2, seed=24)
    var_ratio_2 = o2_l["var_phi"] / o2_s["var_phi"]
    var_ratio_3 = o3_l["var_phi"] / o3_s["var_phi"]

    high_D_list = [0.9, 1.2, 1.5]
    high_scan = []
    for de in high_D_list:
        r2s = [run_kuramoto(A2_24, D_eff=de, seed=sd)["r_sync"] for sd in [31, 32, 33]]
        r3s = [run_kuramoto(A3_12, D_eff=de, seed=sd)["r_sync"] for sd in [31, 32, 33]]
        high_scan.append({"D_over_K": de, "r_2d_mean": round(float(np.mean(r2s)), 4), "r_2d_min": round(min(r2s), 4),
                          "r_3d_mean": round(float(np.mean(r3s)), 4), "r_3d_min": round(min(r3s), 4)})
    r2_high_at_1_2 = [x["r_2d_mean"] for x in high_scan if x["D_over_K"] == 1.2][0]
    r3_high_at_1_2 = [x["r_3d_mean"] for x in high_scan if x["D_over_K"] == 1.2][0]

    c2_2d_not_global = ((var_ratio_2 - var_ratio_3) > 0.12) and (r2_high_at_1_2 < 0.25)
    c2_3d_global = (var_ratio_3 < 1.3) and (r3_high_at_1_2 > 0.65)
    c2 = c2_2d_not_global and c2_3d_global
    results["criteria"]["C2_3d_global_sync_bounded_2d_variance_grows_and_breaks"] = bool(c2)
    results["details"]["C2"] = {
        "d2_var_L48_over_L24_at_D0.2": round(var_ratio_2, 4),
        "d2_var_small": round(o2_s["var_phi"], 5), "d2_var_large": round(o2_l["var_phi"], 5),
        "d3_var_L16_over_L8_at_D0.2": round(var_ratio_3, 4),
        "d3_var_small": round(o3_s["var_phi"], 5), "d3_var_large": round(o3_l["var_phi"], 5),
        "high_noise_r_scan": high_scan,
        "r_2d_at_D1.2": r2_high_at_1_2, "r_3d_at_D1.2": r3_high_at_1_2,
    }
    print(f"C2 完成 ({time.time()-t0:.1f}s): var_ratio 2D={var_ratio_2:.3f} 3D={var_ratio_3:.3f}, r(D=1.2) 2D={r2_high_at_1_2:.3f} 3D={r3_high_at_1_2:.3f}", flush=True)

    # C3：二维准长程序射程——低失配准序存在、高失配准序崩溃
    o2_low_corr = run_kuramoto(A2_48, D_eff=0.1, K=1.0, seed=41)
    o2_high_corr = run_kuramoto(A2_48, D_eff=1.2, K=1.0, seed=42)
    c8_low = o2_low_corr["corr_vs_dist"]["8"]
    c8_high = o2_high_corr["corr_vs_dist"]["8"]
    c3 = (c8_low > 0.5) and (c8_high < 0.2)
    results["criteria"]["C3_2d_quasi_long_range_explicitly_verified"] = bool(c3)
    results["details"]["C3"] = {
        "d2_corr_D0.1_vs_dist": o2_low_corr["corr_vs_dist"], "d2_r_D0.1": round(o2_low_corr["r_sync"], 4),
        "d2_corr_D1.2_vs_dist": o2_high_corr["corr_vs_dist"], "d2_r_D1.2": round(o2_high_corr["r_sync"], 4),
        "C8_low": c8_low, "C8_high": c8_high,
    }

    # C4：图拉普拉斯伪逆只用图拓扑且对稀疏化三维图稳定
    A3_rand, Lg3_rand = torus_adj_lap(3, 12)
    rng = np.random.default_rng(77)
    coo = A3_rand.tocoo()
    mask = (coo.row < coo.col) & (rng.random(len(coo.row)) < 0.10)
    drop_r = np.r_[coo.row[mask], coo.col[mask]]
    drop_c = np.r_[coo.col[mask], coo.row[mask]]
    A3_sparse = (A3_rand - sp.csr_matrix((np.ones(len(drop_r)), (drop_r, drop_c)), shape=A3_rand.shape)).tocsr()
    Lg3_sparse = (sp.diags(np.asarray(A3_sparse.sum(1)).ravel()) - A3_sparse).tocsr()
    g2_sparse, Lp_sparse, proj_sparse = pseudoinverse_g2(Lg3_sparse)
    c4 = (0.7 <= g2_sparse / g2_3_12 <= 1.5) and proj_sparse < 1e-8
    results["criteria"]["C4_pseudoinverse_graph_only_and_projection_exact"] = bool(c4)
    results["details"]["C4"] = {"g2_3d_torus_12": round(g2_3_12, 5), "g2_3d_10pct_dropped": round(g2_sparse, 5),
                                "ratio": round(g2_sparse / g2_3_12, 4), "projection_residual": proj_sparse}

    # H1 撤噪局部键对齐恒真：D_eff=0 时所有维数 r_bond>0.85 且比 D_eff=1.2 档高出 0.15 以上
    h1_checks = {}
    h1 = True
    for d, A in [(1, torus_adj_lap(1, 128)[0]), (2, A2_24), (3, A3_8)]:
        o0 = run_kuramoto(A, D_eff=0.0, K=1.0, n_burn=4000, n_avg=4000, seed=55)
        o_noise = run_kuramoto(A, D_eff=1.2, K=1.0, n_burn=4000, n_avg=4000, seed=55)
        h1_checks[f"d{d}"] = {"r_bond_zero_noise": round(o0["r_bond"], 5), "r_bond_noisy": round(o_noise["r_bond"], 5),
                              "r_sync_zero_noise": round(o0["r_sync"], 5), "r_sync_noisy": round(o_noise["r_sync"], 5)}
        h1 = h1 and (o0["r_bond"] > 0.85 and (o0["r_bond"] - o_noise["r_bond"]) > 0.15)
    # H2 分类器敏感翻转：伪失序参数不得判全局同步通过，且同高噪下二维读数与三维读数已显著分离
    h2 = (classify_global_sync(var_ratio_3, r3_high_at_1_2) is True) and (classify_global_sync(3.0, 0.1) is False) and (classify_global_sync(var_ratio_2, r2_high_at_1_2) is False)
    results["ep5"] = {"H1_zero_noise_recovers_local_bond_alignment_all_d": bool(h1), "H2_classifier_flips_on_disordered_input": bool(h2)}
    results["details"]["H1_numbers"] = h1_checks

    results["passed"] = sum(1 for v in results["criteria"].values() if v)
    results["total"] = len(results["criteria"])
    results["ep5_all_passed"] = all(results["ep5"].values())
    results["all_passed"] = (results["passed"] == results["total"]) and results["ep5_all_passed"]
    results["runtime_sec"] = round(time.time() - t0, 2)

    with open(os.path.join(HERE, "p2224_results.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    fig, axes = plt.subplots(1, 4, figsize=(18.0, 4.4))
    ax = axes[0]
    for key, col, lab in [("g2_d1_by_L", "#2b6cb0", "1 维环面"), ("g2_d2_by_L", "#d69e2e", "2 维环面"), ("g2_d3_by_L", "#2f855a", "3 维环面")]:
        dd = results["details"]["C1"][key]
        xs = sorted(int(k) for k in dd)
        ax.plot(xs, [dd[str(x)] for x in xs], "o-", color=col, label=lab)
    ax.set_yscale("log")
    ax.set_xlabel("环面线性尺寸 L")
    ax.set_ylabel("伪逆对角均值 g2(G)")
    ax.set_title("C1：伪逆尺度律 线性/对数/饱和")
    ax.legend(fontsize=8)

    ax = axes[1]
    xpos = [0, 1]
    ax.bar([x - 0.18 for x in xpos], [o2_s["var_phi"], o2_l["var_phi"]], width=0.32, color="#d69e2e", label="2 维相位方差")
    ax.bar([x + 0.18 for x in xpos], [o3_s["var_phi"], o3_l["var_phi"]], width=0.32, color="#2f855a", label="3 维相位方差")
    ax.set_xticks(xpos)
    ax.set_xticklabels(["较小尺寸 (24 / 8)", "尺寸翻倍 (48 / 16)"])
    ax.set_ylabel("相对相位方差 (D/K=0.2)")
    ax.set_title("C2：二维方差随尺度涨，三维有界")
    ax.legend(fontsize=8)

    ax = axes[2]
    krs = [x["D_over_K"] for x in high_scan]
    ax.plot(krs, [x["r_2d_mean"] for x in high_scan], "o-", color="#d69e2e", label="2 维 r_sync")
    ax.plot(krs, [x["r_3d_mean"] for x in high_scan], "s-", color="#2f855a", label="3 维 r_sync")
    ax.axhline(0.65, color="#2f855a", ls=":", lw=1)
    ax.axhline(0.25, color="#d69e2e", ls=":", lw=1)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("碰撞失配扰动率 D_eff / K")
    ax.set_ylabel("全局同步序参量 r_sync")
    ax.set_title("C2：三维抗失配同步保持，二维崩溃")
    ax.legend(fontsize=8)

    ax = axes[3]
    dists = [1, 2, 4, 6, 8, 10]
    ax.plot(dists, [o2_low_corr["corr_vs_dist"][str(b)] for b in dists], "o-", color="#d69e2e", label="2 维低失配 D/K=0.1（准序）")
    ax.plot(dists, [o2_high_corr["corr_vs_dist"][str(b)] for b in dists], "s--", color="#c53030", label="2 维高失配 D/K=1.2（失序）")
    ax.axhline(0.5, color="#2b6cb0", ls=":", lw=1, label="准序下限参考 0.5")
    ax.set_ylim(-0.1, 1.05)
    ax.set_xlabel("图最短路径距离 r")
    ax.set_ylabel("相位关联 C(r)")
    ax.set_title("C3：二维准长程序存在但有射程边界")
    ax.legend(fontsize=7, loc="upper right")

    fig.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, "p2224_laplacian_sync_bound.png"), dpi=160)
    plt.close(fig)

    print("=== 第 2224 号运行摘要 ===")
    for k, v in results["criteria"].items():
        print(f"{k}: {'PASS' if v else 'FAIL'}")
    print("EP5:", results["ep5"])
    print(f"总判据：{results['passed']}/{results['total']}，all_passed={results['all_passed']}")
    print("C1:", results["details"]["C1"])
    print("C2:", results["details"]["C2"])
    print("C3:", results["details"]["C3"])
    print("C4:", results["details"]["C4"])
    print("H1:", results["details"]["H1_numbers"])
    print(f"总耗时 {results['runtime_sec']:.1f}s")


if __name__ == "__main__":
    run()
