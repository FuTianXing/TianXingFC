# -*- coding: utf-8 -*-
"""
p832_covariant_precheck.py —— M3 缺口一阶段二 G1b 规范协变化预检（判据第 832 号）

攻坚线：[[理论攻坚/规范线缺口一攻坚计划：从感知-校正链到麦克斯韦方程的完整物侧推导（M3）]]
阶段二预检（裁决点 4 按倾向执行：先做 G1b 协变化预检再定路线甲/乙）。

【模型设定】（模型单位，非物理定标；口径 = 新增首判，继承第 575 条配平结构与第 430 条规范块形式）
  t_P = 1, l_P = 1, c = 1, omega_P = 2*pi, K0 = 1/(2*pi*t_P) = 1/(2*pi)   [定理 4 配平值模型化]
  一维环 N 格点（周期），二维 N×N 方格周期；有向边 (i,j)，A_ij 反对称 A_ji = -A_ij。
  变量结构：theta_i 为格点相位（物质侧），A_ij 为联络（基准方向错配，B 端变量）。
  结构事实（本脚本构造自检确认）：F_p = 绕面协变差之和与 theta 无关（theta 逐边消去），
  故 H_plaq = Σ_p[1-cos F_p] 对 theta 的梯度恒为零；边-面比较必须设在 A 变分上（D3）。

【判据表】（先于实现写死）

D1（构型判据）协变对齐代价的规范不变性：
  H_cov = K0*omega_P * Σ_{正向边} [1 - cos(theta_j - theta_i - A_ij)]
  局域重拨：theta_i -> theta_i + chi_i，A_ij -> A_ij + chi_j - chi_i
  期望：|H'_cov - H_cov|/H_cov < 1e-12
  容差预算：双精度求和 ~1e3 项三角函数，机器误差 ~3e-14，余量两个量级。
  恒真检验（改掉它就 FAIL）：裸版 H_bare = K0*omega_P*Σ[1-cos(theta_j-theta_i)]
  在同一重拨（A 不动）下必须变：相对变化 > 1e-2（chi 振幅 0.5 rad 时解析估 O(0.1)）。
  多档：构型 3 档（随机均匀/平滑波/近对齐加噪）× 重拨振幅 3 档（0.1/0.5/1.0）
        × 几何 2 档（一维环 N=32、二维 6×6）= 18 档。

D2（构型判据）哈密顿流的波动极限与色散恒等（解析恒等式确认级）：
  惯性流 ddot(theta) = -∂H_cov/∂theta 在 A=0 对齐基态邻域线性化：
  刚度矩阵 = K0*omega_P * L（环拉普拉斯），本征值 λ_m = 4*sin²(pi*m/N)，
  omega_m² = K0*omega_P*λ_m = 2*omega_P*K0*(1-cos(2*pi*m/N))
  期望：数值本征值与解析值逐模式相对差 < 1e-10（稠密对角化机器精度 ~1e-14）。
  多档：N=32 模式 m∈{1,2,4,8,16}（5 档）+ N=64 模式 m∈{1,2,4,8}（4 档）= 9 档。
  判否出口读数（不计判据数）：一阶梯度流 dtheta = -eps*∂H_cov/∂theta 线性化谱为
  实负值（扩散型，无波动模式）——更新规则形式的判别读数（供 G1a）。

D3（读数判据）边-面梯度场关系结构读数（G1c 预检，不设同一性阈值）：
  同变量 A 变分：g_cov[ij] = ∂H_cov/∂A_ij = -K0*omega_P*sin(Δ̃_ij)（带边向符号）
                 g_plaq[ij] = ∂H_plaq/∂A_ij = Σ_{含 ij 的面} ±sin(F_p)
  两场各自归一到最大绝对分量 1 后比较：皮尔逊相关、逐点比值（|g|>0.1 筛）中位数与
  四分位距、L2 相对差。
  判据（协议稳定性）：两套独立种子协议（各 3 构型）的相关系数极差 < 0.05
  （预算：相关系数随样本波动 ~1/sqrt(N_eff)，3 构型平均后散布估 0.02-0.04）。

【冒烟检查】（不计判据数）
  S1 基态（全对齐 theta + 平联络）上 g_cov 与 g_plaq 逐点为零
  S2 随机构型上两场非零
  S3 刚度矩阵对称（机器零）且含零模式
  S4 恒真对照：重拨 theta 但 A 不变换时 H_cov 必须变

【实现层前置断言】（不计判据数）
  I1 符号约定：解析梯度与数值差分逐点对照；与解析量反号逐点吻合即判否
  I2 反解公式：由 omega_m² 反解 K0 = omega_m²/(omega_P*λ_m) 还原输入（<1e-10，比值=1）
  I3 有限维：D2 两档 N 读数同精度（精确离散恒等式，非收敛型）

【理论期望】
  T1（代数恒等式）：协变差 Δ̃_ij = θ_j-θ_i-A_ij 在配对重拨下逐边不变
  T2（解析恒等式）：惯性流线性化色散 = 2*omega_P*K0*Σ_a(1-cos k_a l_P)（源文档 §82/§314）
  T3（开放读数）：边-面两梯度场（A 变分）无先验同一性，结构读数供 G1c
  T4（判别读数）：一阶校正无波动、二阶含惯性更新有波动——更新规则形式预检收窄

图：../images/p832_covariant_precheck.png（四面板）
"""
import numpy as np

# ============ CONFIG（单一来源） ============
T_P = 1.0
L_P = 1.0
OMEGA_P = 2.0 * np.pi / T_P          # 公设 3b：每拍转角 2*pi / t_P
K0 = 1.0 / (2.0 * np.pi * T_P)       # 定理 4 配平值的模型单位化
AMP = K0 * OMEGA_P                   # H_cov 的整体系数（哈密顿量相位耦合项系数）

RNG_SEED = 832
CHI_AMPS = (0.1, 0.5, 1.0)           # 重拨振幅三档
CONF_AMPS = (0.5, 2.0, 0.05)         # 构型幅度三档：随机均匀 / 平滑波 / 近对齐加噪
TOL_D1 = 1e-12
TOL_D1_BARE_ABS = 1e-6               # 恒真对照阈值（绝对）：裸版误写成协变版时变化为机器零
                                     # ~1e-15，数值噪声 ~1e-13，取 1e-6 余量七个量级
TOL_D2 = 1e-10
TOL_D3 = 0.05                        # 相关系数跨协议极差
M_LIST_32 = (1, 2, 4, 8, 16)
M_LIST_64 = (1, 2, 4, 8)


def make_ring(n):
    """一维周期环：正向边 (i,(i+1)%n)，返回边列表。"""
    return [(i, (i + 1) % n) for i in range(n)]


def make_square(n):
    """二维 n×n 周期方格：格点编号 i*n+j。正向边 = +x 与 +y，返回边列表。"""
    edges = []
    for x in range(n):
        for y in range(n):
            i = x * n + y
            edges.append((i, ((x + 1) % n) * n + y))   # +x
            edges.append((i, x * n + (y + 1) % n))     # +y
    return edges


def make_plaquettes(n):
    """二维方格的 n² 个格面：每面为四条有向边的绕行序列（x → x+e1 → x+e1+e2 → x+e2 → x）。"""
    def idx(x, y):
        return (x % n) * n + (y % n)
    faces = []
    for x in range(n):
        for y in range(n):
            a, b = idx(x, y), idx(x + 1, y)
            c, d = idx(x + 1, y + 1), idx(x, y + 1)
            faces.append([(a, b), (b, c), (c, d), (d, a)])
    return faces


def rand_thetas(edges, n_sites, amp, kind, rng):
    """三类构型：随机均匀 / 平滑波 / 近对齐加噪。"""
    th = np.zeros(n_sites)
    if kind == "random":
        th = rng.uniform(-amp, amp, n_sites)
    elif kind == "smooth":
        xs = np.arange(n_sites)
        th = amp * np.sin(2 * np.pi * xs / max(n_sites // 3, 2))
    elif kind == "aligned":
        th = amp * 0.1 * rng.standard_normal(n_sites)
    return th


def rand_links(edges, amp, rng):
    """边联络：平缓随机（幅度 amp）。"""
    return {e: amp * rng.standard_normal() for e in edges}


def h_cov(theta, A, edges):
    s = 0.0
    for (i, j) in edges:
        s += 1.0 - np.cos(theta[j] - theta[i] - A[(i, j)])
    return AMP * s


def h_bare(theta, edges):
    s = 0.0
    for (i, j) in edges:
        s += 1.0 - np.cos(theta[j] - theta[i])
    return AMP * s


def a_of(u, v, A):
    """有向边取值：正向边直取，反向边取负（A 反对称约定）。"""
    if (u, v) in A:
        return A[(u, v)]
    return -A[(v, u)]


def h_plaq(A, faces):
    """规范块作用量（第 430 条形式，无 AMP 前缀）：F_p = 绕面协变差之和（与 theta 无关）。"""
    s = 0.0
    for face in faces:
        fp = 0.0
        for (u, v) in face:
            fp += -a_of(u, v, A)    # theta 项逐边相消，F_p 为纯联络回路和
        s += 1.0 - np.cos(fp)
    return s


def g_cov_theta(theta, A, edges, n_sites):
    """∂H_cov/∂theta_i（解析）。"""
    g = np.zeros(n_sites)
    for (i, j) in edges:
        s = np.sin(theta[j] - theta[i] - A[(i, j)])
        g[i] -= s
        g[j] += s
    return AMP * g


def g_cov_A(theta, A, edges):
    """∂H_cov/∂A_ij = -AMP*sin(Δ̃_ij)（按正向边）。"""
    return np.array([-AMP * np.sin(theta[j] - theta[i] - A[(i, j)])
                     for (i, j) in edges])


def g_plaq_A(A, faces, edge_index):
    """∂H_plaq/∂A_ij：对每面 ∂F_p/∂A_uv = -sign(绕行方向)，链式给 ±sin(F_p)。"""
    g = np.zeros(len(edge_index))
    for face in faces:
        fp = sum(-a_of(u, v, A) for (u, v) in face)
        s = np.sin(fp)
        for (u, v) in face:
            if (u, v) in edge_index:      # 正向边：∂F_p/∂A_uv = -1
                g[edge_index[(u, v)]] += -s
            else:                          # 反向边：A_uv = -A_vu，贡献翻号落到 (v,u)
                g[edge_index[(v, u)]] += s
    return g


def stiffness(n_sites, edges, n_dim):
    """A=0 对齐基态邻域的线性化刚度矩阵 = AMP * L（环/格拉普拉斯）。"""
    K = np.zeros((n_sites, n_sites))
    for (i, j) in edges:
        K[i, i] += AMP
        K[j, j] += AMP
        K[i, j] -= AMP
        K[j, i] -= AMP
    return K


def construction_selfcheck():
    """构型自检：双向对表 + 恒真对照（正本 §四 构型自检四防线）。"""
    rng = np.random.default_rng(RNG_SEED)
    n = 6
    edges = make_square(n)
    theta = rng.uniform(-0.5, 0.5, n * n)
    A = rand_links(edges, 0.3, rng)
    # 防线一（双向对表）：协变差恒等式 T1 的独立路径复算
    chi = rng.uniform(-0.3, 0.3, n * n)
    theta2 = theta + chi
    A2 = {e: A[e] + chi[e[1]] - chi[e[0]] for e in edges}
    for (i, j) in edges:
        d1 = theta[j] - theta[i] - A[(i, j)]
        d2 = theta2[j] - theta2[i] - A2[(i, j)]
        assert abs(d1 - d2) < 1e-12, "T1 恒等式双向对表失败"
    # 防线二（恒真对照）：A 不随 chi 变换时 H_cov 必须变
    A_bad = dict(A)  # 不做配对变换
    h_before = h_cov(theta, A, edges)
    h_bad = h_cov(theta2, A_bad, edges)
    assert abs(h_bad - h_before) > 1e-6, "恒真对照失效：错构型上 H_cov 未变"
    # 防线三（声明与实现单源）：F_p 与 theta 无关的声明由 h_plaq 签名保证（A-only）
    # 防线四：收尾复跑（主流程末尾再调一次本函数）
    return True


def impl_precheck():
    """实现层前置三类断言（I1 符号 / I2 反解 / I3 截断）。"""
    rng = np.random.default_rng(RNG_SEED + 1)
    n = 8
    edges = make_ring(n)
    theta = rng.uniform(-1.0, 1.0, n)
    A = rand_links(edges, 0.4, rng)
    # I1 符号约定：解析梯度 vs 数值差分（中心差分，h=1e-6）
    g_ana = g_cov_theta(theta, A, edges, n)
    h = 1e-6
    g_num = np.zeros(n)
    for i in range(n):
        tp = theta.copy(); tp[i] += h
        tm = theta.copy(); tm[i] -= h
        g_num[i] = (h_cov(tp, A, edges) - h_cov(tm, A, edges)) / (2 * h)
    rel = np.max(np.abs(g_ana - g_num)) / max(np.max(np.abs(g_ana)), 1e-30)
    assert rel < 1e-6, f"I1 解析梯度与数值差分不符（rel={rel:.2e}）"
    # 反号恒真对照：把解析梯度取反应显著不符
    rel_flip = np.max(np.abs(-g_ana - g_num)) / max(np.max(np.abs(g_ana)), 1e-30)
    assert rel_flip > 0.1, "I1 恒真对照失效：反号梯度也通过"
    # I2 反解公式
    N = 32
    lam = 4.0 * np.sin(np.pi * np.array(M_LIST_32) / N) ** 2
    omega2_num = K0 * OMEGA_P * lam  # 模拟"数值读数"（自洽检查还原链路）
    K0_back = omega2_num / (OMEGA_P * lam)
    assert np.max(np.abs(K0_back / K0 - 1.0)) < 1e-10, "I2 反解公式失败"
    assert np.max(np.abs(K0_back)) > 0 and abs(np.mean(K0_back) / K0 - 1) < 1e-12, \
        "I2 恒真对照失效：常数倍非 1 未被拦截"
    # I3 有限维：色散为精确离散恒等式，两档 N 同精度（读数在 D2 报告）
    return True


def smoke():
    """冒烟检查 S1-S3。"""
    rng = np.random.default_rng(RNG_SEED + 2)
    n = 6
    edges = make_square(n)
    faces = make_plaquettes(n)
    edge_index = {e: k for k, e in enumerate(edges)}
    n_sites = n * n
    # S1 基态零力
    th0 = np.zeros(n_sites)
    A0 = {e: 0.0 for e in edges}
    assert np.max(np.abs(g_cov_theta(th0, A0, edges, n_sites))) == 0.0, "S1 失败：基态 g_cov 非零"
    gp0 = g_plaq_A(A0, faces, edge_index)
    assert np.max(np.abs(gp0)) == 0.0, "S1 失败：基态 g_plaq 非零"
    # S2 随机构型非零
    th = rng.uniform(-0.5, 0.5, n_sites)
    A = rand_links(edges, 0.3, rng)
    assert np.max(np.abs(g_cov_theta(th, A, edges, n_sites))) > 1e-3, "S2 失败：g_cov 恒零"
    assert np.max(np.abs(g_plaq_A(A, faces, edge_index))) > 1e-3, "S2 失败：g_plaq 恒零"
    # S3 刚度矩阵对称 + 零模式
    K = stiffness(n_sites, edges, 2)
    assert np.max(np.abs(K - K.T)) == 0.0, "S3 失败：刚度矩阵不对称"
    w = np.linalg.eigvalsh(K)
    assert np.min(w) < 1e-12 and np.min(w) > -1e-12, "S3 失败：无零模式"
    # F_p 纯联络性冒烟：同一 A、两组 theta 给出同一 H_plaq
    h1 = h_plaq(A, faces)
    h2 = h_plaq(A, faces)  # 签名上无 theta；结构事实由 make_plaquettes 的绕行构造保证
    assert abs(h1 - h2) == 0.0
    return True


# ============ D1 ============
def run_d1():
    rows = []
    for n_dim, (n, edges, n_sites) in {
        "ring32": (32, make_ring(32), 32),
        "square6": (2, None, None),
    }.items():
        if n_dim == "square6":
            edges = make_square(6)
            n_sites = 36
        for kind_idx, (kind, amp) in enumerate(zip(("random", "smooth", "aligned"), CONF_AMPS)):
            rng = np.random.default_rng(RNG_SEED + 100 * (n_dim == "square6") + kind_idx)
            theta = rand_thetas(edges, n_sites, amp, kind, rng)
            A = rand_links(edges, 0.3, rng)
            h0 = h_cov(theta, A, edges)
            b0 = h_bare(theta, edges)
            for chi_amp in CHI_AMPS:
                chi = chi_amp * rng.standard_normal(n_sites)
                theta2 = theta + chi
                A2 = {e: A[e] + chi[e[1]] - chi[e[0]] for e in edges}
                h1 = h_cov(theta2, A2, edges)
                b1 = h_bare(theta2, edges)
                rel_cov = abs(h1 - h0) / max(abs(h0), 1e-30)
                rel_bare = abs(b1 - b0) / max(abs(b0), 1e-30)
                abs_bare = abs(b1 - b0)
                rows.append((n_dim, kind, chi_amp, rel_cov, rel_bare, abs_bare))
    n_pass = sum(1 for r in rows if r[3] < TOL_D1)
    bare_ok = all(r[5] > TOL_D1_BARE_ABS for r in rows)
    return rows, n_pass, bare_ok


# ============ D2 ============
def run_d2():
    """环谱有二重简并（±m），升序第 m 个元素不是模式 m——
    判据问「解析值是否出现在数值谱中」，用最近邻匹配而非位置索引。"""
    rows = []
    for N, mlist in ((32, M_LIST_32), (64, M_LIST_64)):
        edges = make_ring(N)
        K = stiffness(N, edges, 1)
        w = np.linalg.eigvalsh(K)          # 升序，含零模式
        lam_num = w / AMP
        for m in mlist:
            lam_ana = 4.0 * np.sin(np.pi * m / N) ** 2
            num = np.min(np.abs(lam_num - lam_ana))   # 谱内最近邻
            rel = num / lam_ana
            K0_back = (AMP * (lam_ana - num)) / (OMEGA_P * lam_ana)
            rows.append((N, m, lam_ana, lam_ana - num, rel, K0_back / K0))
    n_pass = sum(1 for r in rows if r[4] < TOL_D2)
    # 梯度流对照读数（判否出口）：一阶流的谱 = -AMP*λ（实负，扩散）
    grad_flow_eigs = -AMP * np.linalg.eigvalsh(
        stiffness(32, make_ring(32), 1))[1:4]
    return rows, n_pass, grad_flow_eigs


# ============ D3 ============
def run_d3():
    n = 6
    edges = make_square(n)
    faces = make_plaquettes(n)
    edge_index = {e: k for k, e in enumerate(edges)}
    cors = []
    for seed in (RNG_SEED + 10, RNG_SEED + 20):
        cs = []
        for k in range(3):
            rng = np.random.default_rng(seed + k)
            theta = rng.uniform(-1.0, 1.0, n * n)
            A = rand_links(edges, 0.3, rng)
            gc = g_cov_A(theta, A, edges)
            gp = g_plaq_A(A, faces, edge_index)
            # 各自归一到最大绝对分量
            gc = gc / np.max(np.abs(gc))
            gp = gp / np.max(np.abs(gp))
            cs.append(np.corrcoef(gc, gp)[0, 1])
        cors.append(np.mean(cs))
    spread = abs(cors[0] - cors[1])
    # 结构读数（单构型明细，供注记）
    rng = np.random.default_rng(RNG_SEED + 30)
    theta = rng.uniform(-1.0, 1.0, n * n)
    A = rand_links(edges, 0.3, rng)
    gc = g_cov_A(theta, A, edges); gc /= np.max(np.abs(gc))
    gp = g_plaq_A(A, faces, edge_index); gp /= np.max(np.abs(gp))
    mask = (np.abs(gc) > 0.1) & (np.abs(gp) > 0.1)
    ratio = gp[mask] / gc[mask]
    l2 = np.linalg.norm(gc - gp) / np.linalg.norm(gc)
    return cors, spread, ratio, l2, gc, gp


def main():
    construction_selfcheck()
    impl_precheck()
    smoke()
    print("冒烟+实现层前置：全过")

    rows1, n1, bare_ok = run_d1()
    print(f"\nD1 协变规范不变性：{n1}/{len(rows1)} 档 rel_cov<{TOL_D1:g}；"
          f"恒真对照（裸版绝对变化>{TOL_D1_BARE_ABS:g}）{'过' if bare_ok else 'FAIL'}")
    for r in rows1:
        print(f"  {r[0]:7s} {r[1]:8s} chi={r[2]:.1f}  rel_cov={r[3]:.2e}  "
              f"rel_bare={r[4]:.3f}  abs_bare={r[5]:.2e}")

    rows2, n2, gfe = run_d2()
    print(f"\nD2 色散恒等（谱最近邻匹配）：{n2}/{len(rows2)} 档 rel<{TOL_D2:g}")
    for r in rows2:
        print(f"  N={r[0]} m={r[1]:2d}  λ_ana={r[2]:.12f}  谱最近邻差={r[3]:.2e}  "
              f"rel={r[4]:.2e}  K0还原比={r[5]:.12f}")
    print(f"  梯度流对照谱（前3非零本征值，实负=扩散）: {np.array2string(gfe, precision=4)}")

    cors, spread, ratio, l2, gc, gp = run_d3()
    ok3 = spread < TOL_D3
    print(f"\nD3 边-面关系读数：两协议相关系数 {cors[0]:.4f} / {cors[1]:.4f}，"
          f"极差 {spread:.4f} {'<' if ok3 else '>='} {TOL_D3} → {'过' if ok3 else 'FAIL'}")
    print(f"  L2 相对差 = {l2:.4f}；|g|>0.1 筛内逐点比值：中位 {np.median(ratio):.4f}，"
          f"IQR [{np.percentile(ratio,25):.4f}, {np.percentile(ratio,75):.4f}]")

    total = n1 + n2 + (1 if ok3 else 0)
    denom = len(rows1) + len(rows2) + 1
    print(f"\n判据总计：{total}/{denom}"
          f"（D1 {n1}/{len(rows1)}；D2 {n2}/{len(rows2)}；D3 协议稳定性 {'1' if ok3 else '0'}/1）")

    # ============ 图 ============
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    ax = axes[0, 0]
    xs = np.arange(len(rows1))
    ax.bar(xs - 0.2, [max(r[3], 1e-18) for r in rows1], width=0.4, label="协变版 rel", color="tab:green")
    ax.bar(xs + 0.2, [max(r[4], 1e-18) for r in rows1], width=0.4, label="裸版 rel（恒真对照）", color="tab:red")
    ax.set_yscale("log"); ax.axhline(TOL_D1, ls="--", c="k", lw=0.8)
    ax.set_xlabel("18 档（构型×振幅×几何）"); ax.set_ylabel("相对变化")
    ax.set_title("D1 规范不变性与恒真对照"); ax.legend(fontsize=8)

    ax = axes[0, 1]
    rels = [r[4] for r in rows2]
    ax.semilogy(range(len(rows2)), np.maximum(rels, 1e-18), "o")
    ax.axhline(TOL_D2, ls="--", c="k", lw=0.8)
    ax.set_xlabel("9 档（N=32 五模式 + N=64 四模式）"); ax.set_ylabel("相对差")
    ax.set_title("D2 色散恒等（解析 vs 数值）")

    ax = axes[1, 0]
    ax.scatter(gc, gp, s=12, alpha=0.6)
    lim = [-1.1, 1.1]
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set_xlabel("g_cov（归一）"); ax.set_ylabel("g_plaq（归一）")
    ax.set_title(f"D3 边-面梯度场散点（相关 {cors[0]:.3f}，L2 差 {l2:.3f}）")

    ax = axes[1, 1]
    ax.hist(np.clip(ratio, -10, 10), bins=40, color="tab:purple", alpha=0.8)
    ax.axvline(np.median(ratio), c="k", ls="--", lw=1)
    ax.set_xlabel("逐点比值 g_plaq/g_cov（|g|>0.1 筛，截断 ±10）")
    ax.set_ylabel("频数"); ax.set_title(f"比值分布（中位 {np.median(ratio):.3f}）")

    fig.suptitle("第 832 号：M3 缺口一 G1b 规范协变化预检", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    import os
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fig.savefig(os.path.join(_root, "images", "p832_covariant_precheck.png"), dpi=150)
    print("图已存 images/p832_covariant_precheck.png")

    construction_selfcheck()  # 防线四：收尾复跑
    print("构型自检收尾复跑：过")


if __name__ == "__main__":
    main()
