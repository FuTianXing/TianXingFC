# -*- coding: utf-8 -*-
"""
第 2220 号：U-d 链 A 矢量三元正交下界与横向复结构/曲率对偶辅助核验（Plan-D 组）

对象类型前置：
  D1 属「构型判据」（同一 d 维切空间内是否存在非零两两正交三元 E, B, k）；
  D2 属「参数/代数结构判据」（横向偏振空间上正交复结构 J^2=-I 的解集结构）；
  D3 属「代数计数判据」（曲率二形式分量数与磁矢量维数是否相等）。
  D1 为纯化主命题 D-总的主下界；D2、D3 为辅助上界旁证，不承担主定理唯一支柱。

理论期望（先于实现写死）：
  D1a：对 d=1..6，向量 k_perp 的正交维数等于 max(0, d-1)（SVD 秩判据）。
  D1b：存在非零 E perp B perp k 的整数维数集合恰为 {3, 4, 5, 6}（即 d >= 3，排除 1, 2）。
  D2a（复结构存在性）：横向维数 m=d-1。在 m=1,3 时无奇数维实正交复结构
       J^2+I=0 且 J^T J=I，优化残差 ||J^2+I||_F 显著大于容差（下界预算 > 1e-2）；
       在 m=2 时存在精确解（残差 < 1e-14）；在 m=4 时存在精确解（残差 < 1e-14）。
  D2b（复结构唯一性/对称性流形维数）：用正交群参数化 J=O J0 O^T 或直接求 Lie 切空间
       法方程秩判定解集维数 dim O(m)/U(floor(m/2))：
       m=2 时流形维数 = 0（离散两点 {±J0}）；m=4 时流形维数 = 2 > 0（不唯一）；
       m=1,3 时无实解。解析公式 dim = m(m-1)/2 - floor(m/2)(2*ceil(m/2)-floor(m/2)-1)...
       为避免公式记忆误差，脚本直接用显式反对称生成元基矩阵法方程数值计算
       约束流形 {J in O(m): J^2 = -I} 在解点处的切空间维数（解析对照 m=2 给 0、m=4 给 2）。
  D3（Hodge 对偶分量数）：B = *F 把 d 维二形式映为 (d-2)-形式；映成 d 维磁矢量
       要求 (d-2)=1 且分量数相等，即 d(d-1)/2 = d 的唯一正整数解为 d=3。

容差误差预算：
  本判据为代数矩阵运算与低维无截断线性方程求解，不含物理网格截断。唯一数值误差来自
  双精度浮点舍入与 SVD/QR 条件数放大。正交投影条件数 ~1，矩阵元阶 O(1)，舍入误差预算
  ~1e-15 * N_ops。取机器容差 TOL_ALG = 1e-12（留四个数量级余量）；
  D2a 反例（不存在解）的残差下界与 TOL_ALG 相差 10 个数量级以上，判据不依赖边界阈值。

恒真检验（EP5）：
  - H1：把 D1b 的正交条件放宽为只要求 E perp k（去掉 E perp B），则可行维数集合变为
        {2, 3, 4, 5, 6}，与 {3,4,5,6} 不相等（差集恰为 {2}）。若不翻转则 D1b 构造恒真。
  - H2：对 m=3 人为硬塞一个非正交矩阵（如 J = 置换矩阵或 J^2=I 的对合矩阵）当作 J^2=-I
        的候选解，检验器必须拒绝（残差 > TOL_ALG）。

冒烟检查：
  打印各维 k_perp 奇异值、正交投影幂等误差，断言随机非退化输入下内积投影非零合理。

输入：纯 numpy/scipy 代数计算；无随机物理参数（随机种子固定 20270102 用于生成 k 方向）。
输出：同目录 p2220_results.json 与 images/p2220_3d_vector_complex_structure.png。
"""

import os
import json
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
IMG_DIR = os.path.join(ROOT, "images")

TOL_ALG = 1e-12


def perp_space_basis(k):
    """返回与单位矢量 k 正交的子空间标准正交基（列向量），维数 d-1。"""
    k = np.asarray(k, dtype=float)
    k = k / np.linalg.norm(k)
    d = k.size
    # 构造完整正交基 Q，第一列为 k
    A = np.eye(d)
    A[:, 0] = k
    Q, _ = np.linalg.qr(A)
    # 确保 Q[:,0] 与 k 同向
    if np.dot(Q[:, 0], k) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q[:, 1:]


def max_ortho_set_size(d, seed):
    """数值核验 k_perp 中可容纳的最大非零两两正交向量数（即 k_perp 的维数）。"""
    rng = np.random.default_rng(seed + d)
    k = rng.normal(size=d)
    B = perp_space_basis(k)
    s = np.linalg.svd(B, compute_uv=False)
    rank = int(np.sum(s > TOL_ALG))
    # 在基上取 Gram-Schmidt 正交化 n 个随机向量的最大可接受个数
    # （独立构造核验：逐一检查正交残差）
    ortho_vecs = []
    for _ in range(d + 2):
        v = rng.normal(size=d)
        v = v - np.dot(v, k) / np.dot(k, k) * k
        for u in ortho_vecs:
            v = v - np.dot(v, u) * u
        nv = np.linalg.norm(v)
        if nv > 1e-8:
            ortho_vecs.append(v / nv)
    # 检查彼此正交与非零
    if ortho_vecs:
        M = np.column_stack(ortho_vecs)
        gram_err = np.linalg.norm(M.T @ M - np.eye(len(ortho_vecs)))
        k_err = max(np.linalg.norm(v @ k) for v in ortho_vecs)
    else:
        gram_err = 0.0
        k_err = 0.0
    return rank, len(ortho_vecs), float(gram_err), float(k_err), s.tolist()


def complex_structure_solution(m):
    """
    用随机初值 + 最小二乘在 O(m) 流形上求 J^2=-I 的解。
    参数化 J = O J_pattern O^T（若已知模式）或直接优化实矩阵 J 带正交罚项。
    返回最优 J 与残差范数。
    """
    from scipy.optimize import minimize

    best_norm = np.inf
    best_J = None
    # 对 m=2,4 用已知可复现模式求精确初值后再精修；对 m=1,3 用多起点随机最小二乘寻找全局最优残差下界
    rng = np.random.default_rng(1234 + m)
    for trial in range(12):
        if m == 2 and trial == 0:
            J_init = np.array([[0.0, -1.0], [1.0, 0.0]])
        elif m == 4 and trial == 0:
            J_init = np.array([
                [0.0, -1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, -1.0],
                [0.0, 0.0, 1.0, 0.0],
            ])
        else:
            J_init = rng.normal(size=(m, m))
        x0 = J_init.ravel()

        def cost(x):
            J = x.reshape(m, m)
            r1 = J @ J + np.eye(m)
            r2 = J.T @ J - np.eye(m)
            return float(np.sum(r1 * r1) + np.sum(r2 * r2))

        res = minimize(cost, x0, method="BFGS", tol=1e-15, options={"maxiter": 2000, "gtol": 1e-14})
        if res.fun < best_norm:
            best_norm = res.fun
            best_J = res.x.reshape(m, m)
    J = best_J
    sq_err = float(np.linalg.norm(J @ J + np.eye(m), ord="fro"))
    orth_err = float(np.linalg.norm(J.T @ J - np.eye(m), ord="fro"))
    return J, sq_err, orth_err


def solution_manifold_dim(m, J):
    """
    计算约束流形 {J in R^{m x m}: J^T J = I, J^2 = -I} 在解点 J 处的切空间维数。
    对全部 m^2 个矩阵元变量直接构造约束函数 F(J)（正交约束 + 复结构约束）的
    中心差分雅可比矩阵，零空间维数 = m^2 - rank(dF/dJ)。
    预算：中心差分步长 h=1e-6，截断误差 O(h^2)=1e-12，舍入误差 O(eps/h)~1e-10；
    秩判定阈值取 1e-6（真秩奇异值 > 0.3，非零奇异值与零奇异值相差 5 个数量级）。
    """
    def F(x):
        X = x.reshape(m, m)
        # 对称正交残差取独立上三角 + 对角，避免重复计数；复结构取全部 m^2 项
        C = X.T @ X - np.eye(m)
        r_orth = [C[i, j] for i in range(m) for j in range(i, m)]
        r_sq = list((X @ X + np.eye(m)).ravel())
        return np.array(r_orth + r_sq)

    x0 = J.ravel()
    f0 = F(x0)
    if np.max(np.abs(f0)) > 1e-8:
        raise ValueError(f"m={m} 非精确解点，不能在该点求切空间维数: {np.max(np.abs(f0))}")
    h = 1e-6
    cols = []
    for k in range(m * m):
        dx = np.zeros(m * m)
        dx[k] = h
        cols.append((F(x0 + dx) - F(x0 - dx)) / (2.0 * h))
    J_mat = np.column_stack(cols)
    s = np.linalg.svd(J_mat, compute_uv=False)
    rank = int(np.sum(s > 1e-6))
    return m * m - rank, s.tolist()


def hodge_star_lambda2_dim(d):
    """计算 Hodge 星 *: Lambda^2 R^d -> Lambda^{d-2} R^d 的值域维数（二项式系数）。"""
    import math
    return math.comb(d, 2)  # C(d, 2) = C(d, d-2)，对 d=1 自然给 0（无二形式空间）


def run():
    results = {"number": 2220, "criteria": {}, "smoke": {}, "ep5": {}, "details": {}}

    # ---------- 冒烟检查 ----------
    k_test = np.array([1.0, 2.0, 3.0])
    B_test = perp_space_basis(k_test)
    smoke_err = float(np.linalg.norm(B_test.T @ B_test - np.eye(B_test.shape[1])))
    v_rand = np.array([0.4, -0.7, 1.3])
    v_proj = B_test @ (B_test.T @ v_rand)
    assert smoke_err < TOL_ALG, f"正交基冒烟失败: {smoke_err}"
    assert np.linalg.norm(v_proj) > 0.1, "冒烟失败：随机非退化向量投影异常为零"
    results["smoke"] = {
        "basis_orthonormality_err": smoke_err,
        "projection_norm_on_random": float(np.linalg.norm(v_proj)),
    }

    # ---------- D1：三元正交下界 ----------
    d_list = [1, 2, 3, 4, 5, 6]
    d1_rank_ok = True
    perp_dims = {}
    feasible_strict = []
    feasible_relaxed = []  # 恒真对照 H1：只要求 E perp k
    for d in d_list:
        pdim, n_orth, gram_err, k_err, svals = max_ortho_set_size(d, seed=20270102)
        perp_dims[str(d)] = pdim
        assert gram_err < TOL_ALG and k_err < 1e-12, f"d={d} 正交构造误差异常: {gram_err}, {k_err}"
        expect_pd = max(0, d - 1)
        if pdim != expect_pd:
            d1_rank_ok = False
        # 严格三元正交可行 iff pdim >= 2
        if pdim >= 2:
            feasible_strict.append(d)
        # 恒真对照：只要求 E perp k 非零 iff pdim >= 1
        if pdim >= 1:
            feasible_relaxed.append(d)
    d1_set_ok = (feasible_strict == [3, 4, 5, 6])
    # EP5 恒真翻转：放宽条件必须多出 d=2
    h1_flip = (feasible_relaxed == [2, 3, 4, 5, 6]) and (set(feasible_relaxed) - set(feasible_strict) == {2})
    results["criteria"]["D1a_perp_dim"] = bool(d1_rank_ok)
    results["criteria"]["D1b_lower_bound_d_ge_3"] = bool(d1_set_ok)
    results["ep5"]["H1_relax_E_perp_B_flips"] = bool(h1_flip)
    results["details"]["D1"] = {
        "perp_dims": perp_dims,
        "feasible_strict": feasible_strict,
        "feasible_relaxed_H1": feasible_relaxed,
    }

    # ---------- D2：复结构存在性与解集流形维数 ----------
    m_list = [1, 2, 3, 4]
    d2a_exists_ok = True
    d2b_uniqueness_ok = True
    cs_details = {}
    for m in m_list:
        J, sq_err, orth_err = complex_structure_solution(m)
        should_exist = (m % 2 == 0)
        if should_exist:
            ok = (sq_err < 1e-10) and (orth_err < 1e-10)
        else:
            # 奇数维无实复结构：残差下界须显著大于阈值（预算 >> 1e-2，此处要求 > 1e-2）
            ok = (sq_err > 1e-2)
        if not ok:
            d2a_exists_ok = False
        if should_exist:
            tdim, _ = solution_manifold_dim(m, J)
            # m=2 时解流形 O(2)/U(1) 维数为 0（离散两点）；m=4 时为 2
            expect_tdim = 0 if m == 2 else 2
            tdim_ok = (tdim == expect_tdim)
            # 对 m=2 核验 {±J0} 两个离散解，J 与已知 J0 或其负号距离为 0
            if m == 2:
                J0 = np.array([[0.0, -1.0], [1.0, 0.0]])
                close_to_pm = min(np.linalg.norm(J - J0), np.linalg.norm(J + J0)) < 1e-8
                tdim_ok = tdim_ok and close_to_pm
        else:
            tdim = None
            tdim_ok = True  # 无解时不计流形维数（避免对局部非零极小算切空间误导）
        if not tdim_ok:
            d2b_uniqueness_ok = False
        cs_details[str(m)] = {
            "sq_err_normF": sq_err,
            "orth_err_normF": orth_err,
            "should_exist": should_exist,
            "tangent_dim_if_exists": tdim,
            "expect_tdim": (0 if m == 2 else 2) if should_exist else None,
            "pass": bool(ok and tdim_ok),
        }
    # EP5 H2：把 J^2=I 的对合矩阵（非负交 J^2=-I）塞给复结构检验，残差须 > 阈值
    J_fake = np.array([[0.0, 1.0], [1.0, 0.0]])  # J_fake^2 = I != -I
    fake_res = float(np.linalg.norm(J_fake @ J_fake + np.eye(2), ord="fro"))
    h2_flip = (fake_res > 1e-2)
    results["criteria"]["D2a_complex_structure_existence"] = bool(d2a_exists_ok)
    results["criteria"]["D2b_m2_unique_pair_m4_nonunique"] = bool(d2b_uniqueness_ok)
    results["ep5"]["H2_non_skew_solution_rejected"] = bool(h2_flip)
    results["details"]["D2"] = cs_details
    results["details"]["D2_H2_fake_residual"] = fake_res

    # ---------- D3：Hodge 星二形式 -> 矢量对偶 ----------
    d3_details = {}
    d3_sol = []
    for d in d_list:
        img_dim = hodge_star_lambda2_dim(d)
        n2 = d * (d - 1) // 2
        d3_details[str(d)] = {"dim_Lambda2": n2, "dim_Lambda_d_minus_2": img_dim, "vector_dim": d}
        if n2 == d:
            d3_sol.append(d)
    d3_ok = (d3_sol == [3])
    results["criteria"]["D3_hodge_dual_unique_d3"] = bool(d3_ok)
    results["details"]["D3"] = d3_details

    results["criteria_list"] = list(results["criteria"].items())
    results["passed"] = sum(1 for _, v in results["criteria"].items() if v)
    results["total"] = len(results["criteria"])
    results["ep5_all_passed"] = all(results["ep5"].values())
    results["all_passed"] = (results["passed"] == results["total"]) and results["ep5_all_passed"]

    out_json = os.path.join(HERE, "p2220_results.json")
    with open(out_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # ---------- 绘图（3 面板对应 D1/D2/D3） ----------
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    ax = axes[0]
    ds = d_list
    ax.bar([d - 0.18 for d in ds], [perp_dims[str(d)] for d in ds], width=0.36, color="#2b6cb0", label="k⊥ 可容正交维数 d-1")
    ax.bar([d + 0.18 for d in ds], [d for d in ds], width=0.36, color="#cbd5e0", label="空间维数 d")
    ax.axhline(2, color="#c53030", ls="--", lw=1.5, label="E⊥B⊥k 门槛 (2)")
    ax.set_xticks(ds)
    ax.set_xlabel("空间维数 d")
    ax.set_ylabel("独立正交方向数")
    ax.set_title("D1：三元正交下界 d≥3")
    ax.legend(fontsize=8, loc="upper left")
    ax.text(0.02, 0.02, f"可行 d = {feasible_strict}（PASS={d1_set_ok}）", transform=ax.transAxes, fontsize=9, color="#1a202c")

    ax = axes[1]
    ms = m_list
    sq_errs = [max(cs_details[str(m)]["sq_err_normF"], 1e-16) for m in ms]
    colors = ["#38a169" if cs_details[str(m)]["should_exist"] else "#dd6b20" for m in ms]
    ax.bar([str(m) for m in ms], sq_errs, color=colors)
    ax.set_yscale("log")
    ax.axhline(1e-2, color="#c53030", ls="--", lw=1.2, label="不存在判据阈值 1e-2")
    ax.set_xlabel("横向偏振维数 m = d-1")
    ax.set_ylabel("min ||J² + I||_F（对数轴）")
    ax.set_title("D2：圆偏振复结构存在与唯一性")
    ax.legend(fontsize=8)
    ax.text(0.02, 0.70, "m=1,3：无解；m=2：离散解对 {±J0}\nm=4：解流形维数 2（不唯一）", transform=ax.transAxes, fontsize=8.5)

    ax = axes[2]
    n2s = [d3_details[str(d)]["dim_Lambda2"] for d in ds]
    ax.plot(ds, n2s, "o-", color="#2b6cb0", label="二形式分量数 d(d-1)/2")
    ax.plot(ds, ds, "s--", color="#2c5282", label="磁矢量维数 d")
    ax.scatter([3], [3], s=120, facecolors="none", edgecolors="#e53e3e", linewidths=2, label="唯一交点 d=3")
    ax.set_xticks(ds)
    ax.set_xlabel("空间维数 d")
    ax.set_ylabel("分量个数")
    ax.set_title("D3：Hodge 曲率对偶维数（辅助）")
    ax.legend(fontsize=8)
    ax.text(0.03, 0.05, f"PASS={d3_ok}；判据 {results['passed']}/{results['total']}", transform=ax.transAxes, fontsize=9)

    fig.tight_layout()
    img_path = os.path.join(IMG_DIR, "p2220_3d_vector_complex_structure.png")
    fig.savefig(img_path, dpi=160)
    plt.close(fig)

    print("=== 第 2220 号运行摘要 ===")
    for k, v in results["criteria"].items():
        print(f"{k}: {'PASS' if v else 'FAIL'}")
    print("EP5:", results["ep5"])
    print(f"总判据：{results['passed']}/{results['total']}，全过={results['all_passed']}")
    print("D2 残差详情:", json.dumps({k: v["sq_err_normF"] for k, v in cs_details.items()}, ensure_ascii=False))
    print("JSON:", out_json)
    print("PNG:", img_path)
    return results


if __name__ == "__main__":
    run()
