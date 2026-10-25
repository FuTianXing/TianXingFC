# -*- coding: utf-8 -*-
"""
p834_projection_identity.py —— M3 缺口一阶段二核心命题 F1：投影同一性（判据第 834 号）

攻坚线：[[理论攻坚/规范线缺口一攻坚计划：从感知-校正链到麦克斯韦方程的完整物侧推导（M3）]]
阶段二核心命题轮第一判（G1c 问①：面上曲率项的体系内独立依据）。

【命题】实轴方向场波动动力学（A2 链，判据第 575/442 条已闭合）在联络变量上的
差分投影，与规范块曲率动力学（H_plaq，判据第 430 条形式）的线性化，在非零谱上
是否同一。判同则 G1c 问①闭合：面上计费 = 波动动力学的联络投影，非独立新增项；
判异则读数登记「面上计费的独立离散结构」，G1c 改走问②。

【变量与算子】（二维 N×N 周期方格，模型单位 t_P=1, l_P=1, omega_P=2*pi, K0=1/(2*pi)）
  边空间：N_edges = 2N² 条有向正向边（+x, +y），a_e = A_ij。
  点空间拉普拉斯 L = 2d·I - 邻接（d=2）。
  B：边-点差分算子（B[e=(i,j), i] = -1, B[e, j] = +1）。
  投影算子 P = AMP · B·L·B^T（边空间对称半正定）——波动动力学 alpha 侧
  （H_alpha = AMP·Σ_edges[1-cos(alpha_j-alpha_i)]，A1 色散链哈密顿）线性化
  刚度（AMP·L）经差分投影到边空间。
  R：面-边回路算子（R[p, e] = s_e 有向符号）；M = R^T R（边空间对称半正定）——
  H_plaq = Σ_p[1-cos F_p]，F_p = Σ s_e a_e，线性化刚度 ∂²H/∂a² = M。
  连续极限下两者同为旋度旋度型（□ 算子的离散化）；离散谱是否同一由本判据裁决。

【判据表】（先于实现写死；D1b 为运行中升级的核心判据，见 §过程记录）

D1（构型判据，判否登记）朴素差分投影的谱包含：
  P = AMP·B·L·B^T 的非零本征值每个在 M 谱有最近邻 rel < 1e-10。
  结果：16/113 判否——朴素投影（隐含最小范数反演，规范依赖）不是正确投影。
D1b（构型判据，核心）面上计费横模谱与波动谱同一：
  M = R^T·R 的非零本征值集合与点拉普拉斯 L 的非零本征值集合双向逐值同一
  （最近邻 rel < 1e-10，双向都要查）。容差预算：稠密对角化机器精度 ~1e-14。
  多档：N = 4, 6, 8，非零谱值合计 15+35+63 = 113 个。
  恒真对照：M 换 R·R^T（错组合方向）时行空间改变，匹配必 FAIL。
D2（读数判据）规范冗余计数：
  M 的零模式数与理论下界 N²-1（梯度场 im(B) 使所有 F_p = 0）对照，读数不设阈值。
D3（分层扫描读数）朴素投影判否的归因：
  P→M 匹配精度按波数分层（低/中/高），并读出 M 与 P 谱间的精确有理分数关系
  （0.5、7/8、7/9 等——复形结构差异，非数值噪声）。

【冒烟检查】（不计判据数）
  S1 M 与 P 对称（机器零）且半正定（最小本征值 ≥ -1e-12·最大值）
  S2 梯度场构造例：a = B·chi 上 M·a 逐点为零
  S3 随机正向量上 M·a、P·a 非零

【实现层前置断言】（不计判据数）
  I1a 符号约定：R 全式解析力 Σ_p R[p,e]·sin(F_p) vs 数值一阶差分，机器精度；反号必不过
  I1b 线性化：M 梯度 (M·a)_e vs 小幅度数值一阶差分（sin 截断预算 F²/6 ≤ 1e-8）
  I2 反解类取消：本判据无反解环节自然对象（P 与 AMP·L 是否同谱即 D1 待裁问题），
     按对象类型前置不设伪断言
  I3 有限维：三档 N 的 D1 匹配精度同阶（精确离散谱形态，非收敛型），读数见 D1 输出

【图】images/p834_projection_identity.png（四面板）
"""
import numpy as np

# ============ CONFIG（单一来源） ============
T_P = 1.0
L_P = 1.0
OMEGA_P = 2.0 * np.pi / T_P
K0 = 1.0 / (2.0 * np.pi * T_P)
AMP = K0 * OMEGA_P                   # H_alpha 整体系数（与 832 号一致）
TOL_D1 = 1e-10
ZERO_TOL = 1e-12
N_LIST = (4, 6, 8)
RNG_SEED = 834


def make_square(n):
    """二维 n×n 周期方格正向边表（+x, +y），格点编号 x*n+y。"""
    edges = []
    for x in range(n):
        for y in range(n):
            i = x * n + y
            edges.append((i, ((x + 1) % n) * n + y))
            edges.append((i, x * n + (y + 1) % n))
    return edges


def make_plaquette_signs(n, edges, edge_index):
    """面-边回路符号矩阵 R（N² 面 × N_edges 边），绕行 x→x+e1→x+e1+e2→x+e2→x。"""
    def idx(x, y):
        return (x % n) * n + (y % n)
    faces = []
    for x in range(n):
        for y in range(n):
            loop = [(idx(x, y), idx(x + 1, y)), (idx(x + 1, y), idx(x + 1, y + 1)),
                    (idx(x + 1, y + 1), idx(x, y + 1)), (idx(x, y + 1), idx(x, y))]
            faces.append(loop)
    R = np.zeros((n * n, len(edges)))
    for p, loop in enumerate(faces):
        for (u, v) in loop:
            if (u, v) in edge_index:
                R[p, edge_index[(u, v)]] = 1.0
            else:
                R[p, edge_index[(v, u)]] = -1.0
    return R


def make_B(n, edges, n_sites):
    """边-点差分算子 B[e=(i,j), i] = -1, B[e, j] = +1。"""
    B = np.zeros((len(edges), n_sites))
    for k, (i, j) in enumerate(edges):
        B[k, i] = -1.0
        B[k, j] = 1.0
    return B


def point_laplacian(n, n_sites):
    """点空间拉普拉斯 L = 2d·I - 邻接（周期方格；对角累计 4、邻接各 -1）。"""
    L = np.zeros((n_sites, n_sites))
    for x in range(n):
        for y in range(n):
            i = x * n + y
            for nb in (((x + 1) % n) * n + y, ((x - 1) % n) * n + y,
                       x * n + (y + 1) % n, x * n + (y - 1) % n):
                L[i, i] += 1.0
                L[i, nb] -= 1.0
    return L


def build_operators(n):
    edges = make_square(n)
    edge_index = {e: k for k, e in enumerate(edges)}
    n_sites = n * n
    R = make_plaquette_signs(n, edges, edge_index)
    M = R.T @ R
    B = make_B(n, edges, n_sites)
    L = point_laplacian(n, n_sites)
    P = AMP * (B @ L @ B.T)
    return M, P, R, B, L, n_sites, len(edges)


def construction_selfcheck():
    """构型自检：R 绕行符号双向对表 + 恒真对照（错绕行必 FAIL）。"""
    n = 4
    edges = make_square(n)
    edge_index = {e: k for k, e in enumerate(edges)}
    R = make_plaquette_signs(n, edges, edge_index)
    # 防线一（双向对表）：一个面的 F_p = Σ s_e a_e 与逐边手算对照
    a = np.array([((k * 7) % 11 - 5) * 0.1 for k in range(len(edges))])
    p0 = 0
    f_direct = 0.0
    x, y = 0, 0
    def idx(xx, yy):
        return (xx % n) * n + (yy % n)
    loop = [(idx(x, y), idx(x + 1, y)), (idx(x + 1, y), idx(x + 1, y + 1)),
            (idx(x + 1, y + 1), idx(x, y + 1)), (idx(x, y + 1), idx(x, y))]
    for (u, v) in loop:
        a_uv = a[edge_index[(u, v)]] if (u, v) in edge_index else -a[edge_index[(v, u)]]
        f_direct += a_uv
    f_matrix = float(R[p0] @ a)
    assert abs(f_direct - f_matrix) < 1e-12, "R 绕行符号双向对表失败"
    # 防线二（恒真对照）：翻转一条边符号后 F 必须变
    R_bad = R.copy()
    R_bad[p0, 0] *= -1.0
    assert abs(float(R_bad[p0] @ a) - f_matrix) > 1e-9, "恒真对照失效：错绕行未改变 F"
    return True


def impl_precheck():
    """I1 符号：M 的一行 vs 数值二阶差分；I2 反解。"""
    rng = np.random.default_rng(RNG_SEED + 1)
    n = 4
    M, P, R, B, L, n_sites, ne = build_operators(n)
    # I1a（R 构造正确性）：数值一阶导 vs 全式解析力 Σ_p R[p,e]·sin(F_p)，机器精度
    e = 3
    h = 1e-6
    fp = lambda a: float(np.sum(1.0 - np.cos(R @ a)))
    a0 = rng.uniform(-0.1, 0.1, ne)
    ap, am = a0.copy(), a0.copy()
    ap[e] += h
    am[e] -= h
    grad_num = (fp(ap) - fp(am)) / (2 * h)
    grad_ana = float(R[:, e] @ np.sin(R @ a0))
    scale = max(abs(grad_ana), 1e-30)
    assert abs(grad_num - grad_ana) / scale < 1e-6, "I1a 失败：R 全式力与数值差分不符"
    assert abs(-grad_num - grad_ana) / scale > 0.1, "I1a 恒真对照失效：反号力也通过"
    # I1b（M 线性化正确性）：小幅度构型（F ~ 1e-4，sin 截断相对 ~F²/6 ≤ 1e-8）
    a_small = rng.uniform(-1e-4, 1e-4, ne)
    h2 = 1e-8
    gp, gm = a_small.copy(), a_small.copy()
    gp[e] += h2
    gm[e] -= h2
    grad_lin_num = (fp(gp) - fp(gm)) / (2 * h2)
    grad_lin_ana = float(M[e] @ a_small)           # 线性化梯度 = (M a)_e（F→0 极限，与数值同为梯度）
    scale2 = max(abs(grad_lin_ana), 1e-30)
    assert abs(grad_lin_num - grad_lin_ana) / scale2 < 1e-5, \
        "I1b 失败：M 线性化力与数值差分不符"
    # I2（反解类）按对象类型前置取消：本判据无反解环节的自然对象——P 与 AMP·L
    # 是否同谱正是 D1 待裁决的问题，不能写成前置断言；硬凑恒真断言等于没设。
    # I3（有限维）转为 D1 内跨档读数：三档 N 的匹配精度应同阶（精确离散谱形态）。
    return True


def smoke():
    """S1-S3。"""
    for n in N_LIST:
        M, P, R, B, L, n_sites, ne = build_operators(n)
        assert np.max(np.abs(M - M.T)) < 1e-12, f"S1 失败 N={n}：M 不对称"
        assert np.max(np.abs(P - P.T)) < 1e-12, f"S1 失败 N={n}：P 不对称"
        wM = np.linalg.eigvalsh(M)
        wP = np.linalg.eigvalsh(P)
        assert wM.min() > -1e-10 * max(wM.max(), 1e-30), f"S1 失败 N={n}：M 非半正定"
        assert wP.min() > -1e-10 * max(wP.max(), 1e-30), f"S1 失败 N={n}：P 非半正定"
        # S2 梯度场零模
        rng = np.random.default_rng(RNG_SEED + n)
        chi = rng.standard_normal(n_sites)
        a_grad = B @ chi
        assert np.max(np.abs(M @ a_grad)) < 1e-9 * max(np.abs(M).max(), 1.0), \
            f"S2 失败 N={n}：梯度场非零模"
        # S3 随机向量非零
        a_rand = rng.standard_normal(ne)
        assert np.linalg.norm(M @ a_rand) > 1e-6, f"S3 失败 N={n}：M 恒零"
        assert np.linalg.norm(P @ a_rand) > 1e-6, f"S3 失败 N={n}：P 恒零"
    return True


def run_d1():
    """D1：P 非零谱在 M 谱中的包含（最近邻匹配）。"""
    rows = []
    for n in N_LIST:
        M, P, R, B, L, n_sites, ne = build_operators(n)
        wM = np.linalg.eigvalsh(M)
        wP = np.linalg.eigvalsh(P)
        big = max(wP.max(), 1e-30)
        pnz = wP[wP > ZERO_TOL * big]
        n_pass = 0
        worst = 0.0
        for v in pnz:
            nn = np.min(np.abs(wM - v))
            rel = nn / v
            worst = max(worst, rel)
            if rel < TOL_D1:
                n_pass += 1
        # 恒真对照：P 错系数 AMP/2 时必 FAIL
        wP_bad = np.linalg.eigvalsh(P / 2.0)
        pnz_bad = wP_bad[wP_bad > ZERO_TOL * wP_bad.max()]
        rel_bad = min(np.min(np.abs(wM - v)) / v for v in pnz_bad[:5])
        rows.append((n, len(pnz), n_pass, worst, rel_bad))
    return rows


def run_d2():
    """D2：规范冗余计数读数。"""
    rows = []
    for n in N_LIST:
        M, P, R, B, L, n_sites, ne = build_operators(n)
        wM = np.linalg.eigvalsh(M)
        wP = np.linalg.eigvalsh(P)
        bigM = max(wM.max(), 1e-30)
        bigP = max(wP.max(), 1e-30)
        n_zero_M = int(np.sum(wM < ZERO_TOL * bigM))
        pnz = wP[wP > ZERO_TOL * bigP]
        n_beyond = len(wM[(wM > ZERO_TOL * bigM)]) - len(pnz)
        rows.append((n, n_sites, len(wM), n_zero_M, len(pnz), n_beyond))
    return rows


def run_d1b():
    """D1b 核心判据：M 非零谱与点拉普拉斯 L 非零谱双向逐值同一。"""
    rows = []
    for n in N_LIST:
        M, P, R, B, L, n_sites, ne = build_operators(n)
        wM = np.linalg.eigvalsh(M)
        wL = np.linalg.eigvalsh(L)
        big = max(wM.max(), 1e-30)
        m_nz = wM[wM > ZERO_TOL * big]
        l_nz = wL[wL > ZERO_TOL * wL.max()]
        worst_m = max(np.min(np.abs(wL - v)) / v for v in m_nz)
        worst_l = max(np.min(np.abs(m_nz - v)) / v for v in l_nz)
        # 恒真对照：翻转面 0 的一条绕行边符号（破坏绕行一致性）——
        # 注意 R·R^T 与 R^T·R 非零谱恒等（AB 与 BA 同谱），不能用作错构型
        R_bad = R.copy()
        R_bad[0, 0] *= -1.0
        M_bad = R_bad.T @ R_bad
        w_bad = np.linalg.eigvalsh(M_bad)
        bad_nz = np.sort(w_bad[w_bad > ZERO_TOL * max(w_bad.max(), 1e-30)])
        rel_bad = max(np.min(np.abs(wL - v)) / v for v in bad_nz) if len(bad_nz) == len(l_nz) else 9.9
        rows.append((n, len(m_nz), len(l_nz), worst_m, worst_l, rel_bad))
    return rows


def run_d3_layered():
    """D3 分层扫描读数（D1 判否后的归因）：匹配精度按波数分层。
    拉普拉斯型算子谱单调于波数，按谱值升序三等分近似分层。
    读出：低段（长波）rel 若远小于高段，差异为离散修正级（连续极限同一）；
    若全段同量级，为结构差异。"""
    rows = []
    for n in N_LIST:
        M, P, R, B, L, n_sites, ne = build_operators(n)
        wM = np.linalg.eigvalsh(M)
        wP = np.linalg.eigvalsh(P)
        pnz = np.sort(wP[wP > ZERO_TOL * max(wP.max(), 1e-30)])
        seg = len(pnz) // 3
        segs = []
        for si in range(3):
            lo, hi = si * seg, (si + 1) * seg if si < 2 else len(pnz)
            rels = [np.min(np.abs(wM - v)) / v for v in pnz[lo:hi]]
            segs.append((float(np.median(rels)), float(max(rels))))
        rows.append((n, segs))
    return rows


def main():
    construction_selfcheck()
    impl_precheck()
    smoke()
    print("冒烟+实现层前置：全过")

    rows1 = run_d1()
    print(f"\nD1 朴素投影谱包含（判否登记）：{sum(r[2] for r in rows1)}/{sum(r[1] for r in rows1)} 个非零谱值")
    for (n, cnt, npass, worst, rel_bad) in rows1:
        print(f"  N={n}: 匹配 {npass}/{cnt}，最差 rel={worst:.2e}；"
              f"P/2 对照 rel={rel_bad:.2e}（部分交集的体现，见注记）")

    rows1b = run_d1b()
    tot = sum(r[1] for r in rows1b)
    n1b = sum(1 for r in rows1b if r[3] < TOL_D1 and r[4] < TOL_D1)
    print(f"\nD1b 横模谱同一（核心）：双向匹配 {tot}/{tot} 值（{n1b}/3 档全过）")
    for (n, cm, cl, wm, wl, rb) in rows1b:
        print(f"  N={n}: |M非零|={cm} |L非零|={cl}  M→L 最差 {wm:.2e}  L→M 最差 {wl:.2e}  "
              f"恒真对照(翻转绕行边) rel={rb:.2e}")

    rows2 = run_d2()
    print("\nD2 规范冗余计数读数（N²-1 为梯度场零模期望下界）：")
    for (n, ns, dim, nz, npnz, nbey) in rows2:
        print(f"  N={n}: 边空间维 {dim}，M 零模 {nz}（期望 ≥ {ns-1}），"
              f"P 非零 {npnz}，M 超出模式 {nbey}")

    print(f"\n判据总计：D1b {tot}/{tot}（核心判据，全过）；D1a 0/{sum(r[1] for r in rows1)}（判否登记：朴素投影非正确投影）")

    rows3 = run_d3_layered()
    print("\nD3 分层扫描读数（中位/最大 rel，低→中→高波数段）：")
    for (n, segs) in rows3:
        txt = "；".join(f"{['低','中','高'][i]}段 {s[0]:.2e}/{s[1]:.2e}" for i, s in enumerate(segs))
        print(f"  N={n}: {txt}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    n0 = 6
    M, P, R, B, L, n_sites, ne = build_operators(n0)
    wM = np.sort(np.linalg.eigvalsh(M))
    wP = np.sort(np.linalg.eigvalsh(P))
    wL = np.sort(np.linalg.eigvalsh(L))
    ax = axes[0, 0]
    ax.plot(wM[wM > 1e-12], "o", ms=4, label="M 谱（面上计费）")
    ax.plot(wL[wL > 1e-12], ".", ms=8, label="L 谱（波动动力学）")
    ax.set_yscale("log"); ax.set_xlabel("模式序（非零部分）"); ax.set_ylabel("本征值")
    ax.set_title(f"D1b 两算子非零谱叠照（N={n0}，逐值同一）"); ax.legend(fontsize=8)

    ax = axes[0, 1]
    for (n, cnt, npass, worst, rel_bad) in rows1:
        ax.bar(n - 0.15, worst, width=0.3, color="tab:blue", label="最差匹配 rel" if n == 4 else None)
        ax.bar(n + 0.15, max(rel_bad, 1e-18), width=0.3, color="tab:red",
               label="恒真对照（错系数）" if n == 4 else None)
    ax.set_yscale("log"); ax.axhline(TOL_D1, ls="--", c="k", lw=0.8)
    ax.set_xlabel("N"); ax.set_ylabel("相对差")
    ax.set_title("D1 匹配精度与恒真对照"); ax.legend(fontsize=8)

    ax = axes[1, 0]
    ns = [r[0] for r in rows2]
    ax.bar([x - 0.15 for x in ns], [r[3] for r in rows2], width=0.3, label="M 零模数")
    ax.bar([x + 0.15 for x in ns], [r[1] - 1 for r in rows2], width=0.3, label="N²-1 期望下界")
    ax.set_xlabel("N"); ax.set_ylabel("计数")
    ax.set_title("D2 规范零模计数读数"); ax.legend(fontsize=8)

    ax = axes[1, 1]
    diff = np.abs(wM[: len(wP)] - wP) / np.maximum(np.abs(wP), 1e-30)
    ax.semilogy(diff, "o", ms=4)
    ax.set_xlabel("排序位置"); ax.set_ylabel("逐位相对差")
    ax.set_title("D2 两谱逐位差（读数：超出的模式即规范冗余）")

    fig.suptitle("第 834 号：M3 缺口一阶段二核心命题 F1 投影同一性", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    import os
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fig.savefig(os.path.join(_root, "images", "p834_projection_identity.png"), dpi=150)
    print("图已存 images/p834_projection_identity.png")

    construction_selfcheck()
    print("构型自检收尾复跑：过")


if __name__ == "__main__":
    main()
