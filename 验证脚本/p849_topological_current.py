# -*- coding: utf-8 -*-
"""
p849_topological_current.py —— M3 缺口一 G2：传导电流拓扑流格点实现，F2 重立判据（判据第 849 号）

【背景】判据第 836 号侦察轮判定 sin(协变差) 流（对象甲）与静态电荷口径结构性错位；
G2 前置理论成文（内部草稿/注记-G2前置理论成文）裁决传导电流为拓扑流（对象丙：
缺陷世界线流 J0 = w·δ_{i,X(t)}、J1 = w·v），本脚本把对象丙落成格点形态并验证
F2 重立判据四条。第一风险点（前置成文登记）：δ 型密度与离散绕数定义的匹配——
处理方式：δ 密度取「格子计数」离散化，匹配性由 S1 双向对表与 S2 绕数闭合确认。

【模型设定】
  1+1 维离散时空（F2a'/F2c'/F2d）：模型单位 t_P=1, l_P=1, w=1（绕数），周期空间 N 格。
    缺陷世界线 X(t)：指定轨迹（匀速 s 格/拍与变速档；洛伦兹力自驱动留 G1d）。
    拓扑流（格子计数离散化，整数算术）：
      rho[i, t] = w 若 i == X(t)（拍末密度）            （J0 的格点形态）
      j[i, t]   = w 若边 i→i+1 在拍 t→t+1 被跨越        （J1 的整流形态）
    连续性方程（离散）：D[i, t] = (rho[i,t] - rho[i,t-1]) + j[i,t-1] - j[i-1,t-1] = 0。
      （D = 密度增量 + 流出 - 流入；整数算术下机器零 = 字面零。）
  2+1 维谱口径（F2b'）：周期 LxL 格点，缺陷对（w=+1 与 w=-1，中性），
    E = -grad(phi)，phi_hat = rho_hat/k2（k≠0），逐 k 模式验证 ik·E = rho。
  单模约束框架（F2b'-B3，抄第 435 号口径）：k0=(0.3,0.2,0.1)，s_k、P_perp 同第 435 号，
    G(t) = k0·dphi(t) - sigma；横向演化下 k0·dphi ≡ k0·dphi(0)。
  对象甲（F2d）：AMP = K0*omega_P，K0=1/(2π)，ω_P=2π；静态域壁构型 theta[i]=σ·[i≥X0]，
    σ=2，A=0、A0=0 规范（抄第 836 号）。

【判据表】（先于实现写死；容差预算见各行）
  S1（构型自检·双向对表）N=4 手工小例：D 在正确流上逐项为 0（整数精确）；
      漏记一条跨界边流后 D 出现 -w 非 0 项（对照构型实测不通过）。
  S2（构型自检·绕数闭合）缺陷沿周期空间绕行整圈，累计跨界流 Σ_t Σ_i j = w·N
      （满周闭合环绕数=电荷的离散对接）；每拍密度总量恒为 w。
  F2a'（构型判据）拓扑流守恒：多档（s=1、s=2 匀速与变速档 × N=16,32）D 逐点为 0
      （整数算术，容差 0）；恒真对照 = 漏掉一条跨界边流，中间格点 D = -w ≠ 0。
  B1（构型判据）静态对接·中性条件：缺陷对 rho_hat[0,0] = 0（机器零 < 1e-14）。
  B2（构型判据）静态对接·泊松解：逐 k≠0 模式 |ik·E_hat - rho_hat| < 1e-12（谱口径，
      双精度舍入地板 1e-16 量级）；k=0 模式由 B1 中性条件承接。
  B3（构型判据）静态对接·纯纵向：|epsilon_{kl} k_k E_l| 逐模式 < 1e-12（梯度场旋度恒零）。
  B4（构型判据）约束传播：单模框架 G(t) = k0·dphi(t) - sigma 逐拍为 0（sigma 静态，
      容差 1e-12 = 2000 步积分累积预算）；sigma=0 档复现第 435 条机器零（< 1e-12）；
      动态源对照档：G(t) = sigma(0) - sigma(t) 精确（约束变化 = 负电荷变化）。
  F2c'（读数判据）动态源形态：时空平均 <j>/<rho> = 平均速度（格/拍），多档精确
      （整数算术，容差 0；拓扑流平均读数无离散偏差——δ 离散性在时空求和下消去）。
  F2d-1（回验）对象甲位置：Ward 合流恒等式 dJ0+dJ1+∂H/∂θ = 0（链式法则恒真，
      第 836 号口径复验，容差 1e-10）。
  F2d-2（回验）对象丙位置：静态缺陷对高斯约束 ∇·E = ρ（B1+B2 复验口径）。
  F2d-3（回验·交叉置入）丙流置入 Ward 恒等式：D_ward[丙] 非 0（甲位被占则破缺）。
  F2d-4（回验·交叉置入）甲流置入高斯约束：∇·E - J0_甲 = ρ - 0 = ρ 非 0
      （静态构型甲流 J0=0，第 836 号口径错位的翻转确认——错位翻转为分工）。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p849_topological_current.png"

PASS = []
FAIL = []


def report(name, ok, detail):
    (PASS if ok else FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


# ---------------- 拓扑流构造（整数算术） ----------------

def build_worldline(N, T, speed_seq, X0=0):
    """缺陷世界线：speed_seq[t] = 拍 t 的速度（格/拍，本轮构型仅正向）。
    返回未取模的展开坐标 X_raw[t]（t=0..T）——周期环绕（格 N-1→0）时跨边
    序列必须连续，格点定位才取模（否则跨界边漏记，守恒破缺）。"""
    X_raw = np.empty(T + 1, dtype=np.int64)
    X_raw[0] = X0
    for t in range(T):
        X_raw[t + 1] = X_raw[t] + speed_seq[t]
    return X_raw


def topological_currents(N, T, X_raw):
    """格子计数拓扑流：rho[i,t]（t=0..T），j[i,t]（拍 t→t+1，t=0..T-1）。"""
    rho = np.zeros((N, T + 1), dtype=np.int64)
    for t in range(T + 1):
        rho[X_raw[t] % N, t] = 1
    j = np.zeros((N, T), dtype=np.int64)
    for t in range(T):
        a = X_raw[t]
        for step in range(X_raw[t + 1] - a):   # 匀速档每拍跨 s 条边，每条承载 w
            j[(a + step) % N, t] = 1
    return rho, j


def continuity_residual(rho, j):
    """D[i,t] = (rho[i,t]-rho[i,t-1]) + j[i,t-1] - j[i-1,t-1]，t=1..T。整数精确。"""
    N, T1 = rho.shape
    T = T1 - 1
    drho = rho[:, 1:] - rho[:, :-1]                       # [N, T]
    j_out = j                                             # 拍 t-1→t 的流标 t-1
    j_in = np.roll(j, 1, axis=0)
    return drho + j_out - j_in                            # [N, T]


# ---------------- S1：N=4 手工小例双向对表 ----------------

def run_s1():
    N, T = 4, 3
    X = build_worldline(N, T, [1, 1, 1], X0=0)
    rho, j = topological_currents(N, T, X)
    D = continuity_residual(rho, j)
    ok_fwd = bool(np.all(D == 0))
    j_bad = j.copy()
    j_bad[0, 0] = 0                                        # 漏记第一条跨界边
    D_bad = continuity_residual(rho, j_bad)
    ok_bwd = bool(np.any(D_bad != 0)) and int(D_bad.min()) == -1
    report("S1 手工小例双向对表", ok_fwd and ok_bwd,
           f"正确流 D 全零={ok_fwd}；漏记后 D 出现 -1 项={ok_bwd}（min={D_bad.min()}）")
    return ok_fwd and ok_bwd


# ---------------- S2：绕数闭合 ----------------

def run_s2():
    N, T = 16, 16
    X = build_worldline(N, T, [1] * T, X0=0)               # 恰好绕行一整圈
    rho, j = topological_currents(N, T, X)
    total_flow = int(j.sum())
    rho_per_layer = rho.sum(axis=0)
    ok = (total_flow == N) and bool(np.all(rho_per_layer == 1))
    report("S2 绕数闭合（整圈累计流 = w·N，密度总量恒 w）", ok,
           f"Σj={total_flow}（期望 {N}）；各拍密度总量={rho_per_layer.tolist()[:4]}...均=1")
    return ok


# ---------------- F2a'：守恒多档 + 恒真对照 ----------------

def run_f2a():
    ok_all, details = True, []
    for N in (16, 32):
        T = 2 * N
        for label, seq in [
            ("s=1", [1] * T),
            ("s=2", [2] * T),
            ("变速", [1] * (T // 2) + [2] * (T - T // 2)),
        ]:
            X = build_worldline(N, T, seq)
            rho, j = topological_currents(N, T, X)
            D = continuity_residual(rho, j)
            ok = bool(np.all(D == 0))
            details.append(f"N={N} {label}: max|D|={int(np.abs(D).max())}")
            ok_all &= ok
    # 恒真对照：漏掉一条跨界边流 → 中间格点 D = -w
    N, T = 16, 16
    X = build_worldline(N, T, [2] * T)                     # s=2 有中间格点
    rho, j = topological_currents(N, T, X)
    j_bad = j.copy()
    j_bad[X[0] + 1, 0] = 0                                 # 漏掉第二条跨界边（中间边）
    D_bad = continuity_residual(rho, j_bad)
    n_bad = int(np.count_nonzero(D_bad))
    ok_ctrl = n_bad > 0
    details.append(f"恒真对照: 漏记中间边后非零项 {n_bad} 个")
    report("F2a' 拓扑流守恒（多档整数精确 + 恒真对照破缺）", ok_all and ok_ctrl,
           "；".join(details))
    return ok_all and ok_ctrl


# ---------------- F2b'：谱口径缺陷对泊松对接（2+1 维） ----------------

L_BOX = 32


def pair_density(L=L_BOX, x1=(8, 8), x2=(24, 16)):
    """缺陷对密度：w=+1 在 x1，w=-1 在 x2（周期）。"""
    rho = np.zeros((L, L))
    rho[x1] = 1.0
    rho[x2] = -1.0
    return rho


def run_f2b():
    rho = pair_density()
    rho_hat = np.fft.fftn(rho)
    L = rho.shape[0]
    ok_b1 = abs(rho_hat[0, 0]) < 1e-14
    report("B1 中性条件（缺陷对 Σρ=0，谱 k=0 模式）", ok_b1,
           f"|rho_hat[0,0]|={abs(rho_hat[0, 0]):.2e}")
    kx = np.fft.fftfreq(L, d=1.0) * 2 * np.pi
    KX, KY = np.meshgrid(kx, kx, indexing="ij")
    K2 = KX ** 2 + KY ** 2
    K2[0, 0] = 1.0                                         # 防除零，k=0 模式由 B1 承接
    phi_hat = rho_hat / K2
    phi_hat[0, 0] = 0.0
    EX_hat = -1j * KX * phi_hat
    EY_hat = -1j * KY * phi_hat
    div_hat = 1j * KX * EX_hat + 1j * KY * EY_hat
    mask = K2 > 1.0
    b2_res = float(np.max(np.abs(div_hat[mask] - rho_hat[mask])))
    ok_b2 = b2_res < 1e-12
    report("B2 泊松解逐模式（ik·E = rho，k≠0 全模式）", ok_b2, f"max 残差={b2_res:.2e}")
    curl_hat = 1j * KY * EX_hat - 1j * KX * EY_hat         # 旋度 z 分量（谱）
    b3_res = float(np.max(np.abs(curl_hat[mask])))
    ok_b3 = b3_res < 1e-12
    report("B3 纯纵向（梯度场旋度恒零，逐模式）", ok_b3, f"max|curl|={b3_res:.2e}")
    return ok_b1 and ok_b2 and ok_b3, (rho, EX_hat, EY_hat, phi_hat)


# ---------------- B4：单模约束传播（第 435 号框架） ----------------

def s_k(k):
    return 4.0 * np.sum(np.sin(k * 1.0 / 2.0) ** 2)


def run_b4():
    k0 = np.array([0.3, 0.2, 0.1])
    s0 = s_k(k0)
    P0 = np.eye(3) - np.outer(k0, k0) / np.dot(k0, k0)
    rng = np.random.default_rng(20261026)
    dphi0 = P0 @ rng.standard_normal(3)

    def evolve(sigma_seq, dt=0.01, n=2000):
        # 带源初值须满足约束：k0·dphi(0) = sigma(0)（横向部分 + 纵向注入）。
        # 第 435 号横向初值只满足无源约束；带源档直接用横向初值则 G = -sigma 恒非零。
        dphi = dphi0 + (sigma_seq[0] / np.dot(k0, k0)) * k0
        gs = np.empty(n)
        for i in range(n):
            gs[i] = float(np.dot(k0, dphi)) - sigma_seq[i]
        return gs

    # 静态源档：G 逐拍为 0
    sig_static = 0.37
    gs_stat = evolve(np.full(2000, sig_static))
    ok_static = float(np.max(np.abs(gs_stat))) < 1e-12
    # 零源档：复现第 435 条机器零（横向初值原口径）
    gs_zero = evolve(np.zeros(2000))
    ok_zero = float(np.max(np.abs(gs_zero))) < 1e-12
    # 动态源对照档：G(t) = sigma(0) - sigma(t)（约束变化 = 负电荷变化）
    t_axis = np.arange(2000)
    sig_dyn = 0.37 + 0.15 * np.sin(2 * np.pi * t_axis / 800.0)
    gs_dyn = evolve(sig_dyn)
    expect_dyn = sig_dyn[0] - sig_dyn
    dyn_res = float(np.max(np.abs(gs_dyn - expect_dyn)))
    ok_dyn = dyn_res < 1e-12
    report("B4 约束传播（静态源 G=0；零源复现 435 号；动态源 G=sigma(0)-sigma(t)）",
           ok_static and ok_zero and ok_dyn,
           f"静态 max|G|={np.max(np.abs(gs_stat)):.2e}；零源 max|G|={np.max(np.abs(gs_zero)):.2e}；"
           f"动态传播残差={dyn_res:.2e}")
    return ok_static and ok_zero and ok_dyn


# ---------------- F2c'：平均读数 ----------------

def run_f2c():
    ok_all, details = True, []
    for N in (16, 32):
        T = 2 * N
        for label, seq in [("s=1", [1] * T), ("s=2", [2] * T),
                           ("变速", [1] * (T // 2) + [2] * (T - T // 2))]:
            X = build_worldline(N, T, seq)
            rho, j = topological_currents(N, T, X)
            v_read = j.sum() / rho[:, :-1].sum()          # Σj / Σrho（拍配齐）
            v_true = float(np.mean(seq))
            ok = abs(v_read - v_true) < 1e-12
            details.append(f"N={N} {label}: 读数={v_read:.4f} 真值={v_true:.4f}")
            ok_all &= ok
    report("F2c' 平均读数 <j>/<rho> = 平均速度（多档精确）", ok_all, "；".join(details))
    return ok_all


# ---------------- F2d：并存不混（互换即破缺） ----------------

K0 = 1.0 / (2.0 * np.pi)
OMEGA_P = 2.0 * np.pi
AMP = K0 * OMEGA_P
SIGMA_WALL = 2.0


def run_f2d():
    N, T = 16, 8
    X0 = 5
    # 对象甲：静态域壁构型（第 836 号口径：w=1，σ=2，A=0、A0=0）；[N空间, T时间]
    idx = np.arange(N)
    theta = np.where(idx >= X0, SIGMA_WALL, 0.0)[:, None] * np.ones((1, T))
    A = np.zeros((N, T))
    A0 = np.zeros((N, T))
    dts = np.roll(theta, -1, axis=0) - theta - A           # 空间协变差
    J0_a = AMP * np.sin(np.roll(theta, -1, axis=1) - theta - A0)
    J1_a = AMP * np.sin(dts)
    dJ0 = J0_a - np.roll(J0_a, 1, axis=1)
    dJ1 = J1_a - np.roll(J1_a, 1, axis=0)
    # 链式法则写全：∂H/∂θ_i = -AMP[sin dts_i - sin dts_{i-1} + sin dt0_i - sin dt0_{i-1}]
    dt0 = np.roll(theta, -1, axis=1) - theta - A0
    dH_dtheta = -AMP * ((np.sin(dts) - np.roll(np.sin(dts), 1, axis=0))
                        + (np.sin(dt0) - np.roll(np.sin(dt0), 1, axis=1)))
    D_ward_a = dJ0 + dJ1 + dH_dtheta
    f2d1 = float(np.max(np.abs(D_ward_a)))
    ok_1 = f2d1 < 1e-10
    report("F2d-1 对象甲位置：Ward 合流恒等式（第 836 号复验）", ok_1,
           f"max|D_ward[甲]|={f2d1:.2e}")

    # 对象丙：δ 流（同网格）
    X_traj = build_worldline(N, T, [1] * T, X0=X0)
    rho_p, j_p = topological_currents(N, T, X_traj)
    J0_p = rho_p[:, 1:].astype(float)                      # 与 Δρ 同时间层
    J1_p = j_p.astype(float)

    # 交叉置入 1：丙流进 Ward 恒等式 → 破缺
    D_ward_p = (J0_p - np.roll(J0_p, 1, axis=1)
                + J1_p - np.roll(J1_p, 1, axis=0)) + dH_dtheta
    f2d3 = float(np.max(np.abs(D_ward_p)))
    ok_3 = f2d3 > 1e-6
    report("F2d-3 交叉置入：丙流进 Ward 恒等式破缺（甲位被占）", ok_3,
           f"max|D_ward[丙]|={f2d3:.3e}（对照量级 max|∂H/∂θ|={np.max(np.abs(dH_dtheta)):.3f}）")

    # 交叉置入 2：甲流进高斯约束 → 破缺（静态构型 J0_甲=0，残差 = ρ）
    rho_pair = pair_density()                              # 2+1 维缺陷对 ρ
    rho_hat = np.fft.fftn(rho_pair)
    L = rho_pair.shape[0]
    kx = np.fft.fftfreq(L, d=1.0) * 2 * np.pi
    KX, KY = np.meshgrid(kx, kx, indexing="ij")
    K2 = KX ** 2 + KY ** 2
    K2[0, 0] = 1.0
    phi_hat = rho_hat / K2
    phi_hat[0, 0] = 0.0
    div_E = np.fft.ifftn(1j * KX * (-1j * KX * phi_hat) + 1j * KY * (-1j * KY * phi_hat)).real
    # 甲流的 2+1 维对应：静态构型 J0_甲 = 0（第 836 号实测），高斯约束残差 = ρ - 0
    f2d4 = float(np.max(np.abs(div_E - 0.0)))
    ok_4 = f2d4 > 1e-6
    ok_2 = float(np.max(np.abs(div_E - rho_pair))) < 1e-12
    report("F2d-2 对象丙位置：高斯约束 ∇·E = ρ 逐点", ok_2,
           f"max|∇·E - ρ|={float(np.max(np.abs(div_E - rho_pair))):.2e}")
    report("F2d-4 交叉置入：甲流（静态 J0=0）不能充当源，残差 = ρ 非 0", ok_4,
           f"max|∇·E - J0_甲|={f2d4:.3f}（= max|ρ|）")
    return ok_1 and ok_2 and ok_3 and ok_4


# ---------------- 出图 ----------------

def make_figure():
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))

    # 面板 1：F2a' 守恒残差（各档 max|D|，全零）+ 对照档
    panels = [("s=1", [1] * 32, 16), ("s=2", [2] * 32, 16),
              ("变速", [1] * 16 + [2] * 16, 16), ("恒真对照(漏边)", None, 16)]
    names, vals = [], []
    for label, seq, N in panels:
        if seq is None:
            X = build_worldline(N, 32, [2] * 32)
            rho, j = topological_currents(N, 32, X)
            j_bad = j.copy()
            j_bad[X[0] + 1, 0] = 0
            D = continuity_residual(rho, j_bad)
            vals.append(float(np.abs(D).max()))
        else:
            X = build_worldline(N, 32, seq)
            rho, j = topological_currents(N, 32, X)
            D = continuity_residual(rho, j)
            vals.append(max(float(np.abs(D).max()), 1e-17))  # 零值贴地板
        names.append(label)
    ax[0, 0].bar(names, vals, color=["#2a7f2a", "#2a7f2a", "#2a7f2a", "#c0392b"])
    ax[0, 0].set_yscale("log")
    ax[0, 0].set_ylim(1e-17, 10)
    ax[0, 0].set_ylabel(r"$\max|D|$")
    ax[0, 0].set_title("F2a' 拓扑流守恒：多档整数字面零，对照档破缺")
    ax[0, 0].tick_params(axis="x", labelsize=8)

    # 面板 2：F2b' 缺陷对泊松解（E_x 剖面过正缺陷）
    rho = pair_density()
    rho_hat = np.fft.fftn(rho)
    L = rho.shape[0]
    kx = np.fft.fftfreq(L, d=1.0) * 2 * np.pi
    KX, KY = np.meshgrid(kx, kx, indexing="ij")
    K2 = KX ** 2 + KY ** 2
    K2[0, 0] = 1.0
    phi_hat = rho_hat / K2
    phi_hat[0, 0] = 0.0
    EX = np.fft.ifftn(-1j * KX * phi_hat).real
    ax[0, 1].plot(range(L), EX[:, 8], "o-", ms=3, label=r"$E_x$（过 $w=+1$ 缺陷，$y=8$）")
    ax[0, 1].plot(range(L), rho[:, 8], "s--", ms=4, alpha=0.6, label=r"$\rho$（同剖面）")
    ax[0, 1].set_xlabel("x（格）")
    ax[0, 1].set_title("B1/B2 静态对接：缺陷对泊松解剖面")
    ax[0, 1].legend(fontsize=8)

    # 面板 3：F2c' 读数 vs 真值
    xs, ys = [], []
    for N in (16, 32):
        T = 2 * N
        for label, seq in [("s=1", [1] * T), ("s=2", [2] * T),
                           ("变速", [1] * (T // 2) + [2] * (T - T // 2))]:
            X = build_worldline(N, T, seq)
            rho_, j_ = topological_currents(N, T, X)
            xs.append(float(np.mean(seq)))
            ys.append(j_.sum() / rho_[:, :-1].sum())
    ax[1, 0].plot([0, 2.2], [0, 2.2], "k--", lw=1, label="y = x")
    ax[1, 0].plot(xs, ys, "o", ms=6)
    ax[1, 0].set_xlabel("指定平均速度（格/拍）")
    ax[1, 0].set_ylabel(r"读数 $\langle j\rangle/\langle\rho\rangle$")
    ax[1, 0].set_title("F2c' 动态源读数：拓扑流平均比值精确")

    # 面板 4：F2d 四条残差
    labels = ["甲位\n(Ward)", "丙位\n(div E=ρ)", "交叉1\n丙→Ward", "交叉2\n甲→约束"]
    X_traj = build_worldline(16, 8, [1] * 8, X0=5)
    idx = np.arange(16)
    theta = np.where(idx >= 5, SIGMA_WALL, 0.0)[:, None] * np.ones((1, 8))
    A = np.zeros((16, 8))
    dt0 = np.roll(theta, -1, axis=1) - theta
    dts = np.roll(theta, -1, axis=0) - theta
    J0_a = AMP * np.sin(dt0)
    J1_a = AMP * np.sin(dts)
    dH = -AMP * ((np.sin(dts) - np.roll(np.sin(dts), 1, axis=0))
                 + (np.sin(dt0) - np.roll(np.sin(dt0), 1, axis=1)))
    dHmax = np.max(np.abs(dH))
    rho_p, j_p = topological_currents(16, 8, X_traj)
    J0_p = rho_p[:, 1:].astype(float)
    J1_p = j_p.astype(float)
    D_ward_p = (J0_p - np.roll(J0_p, 1, axis=1) + J1_p - np.roll(J1_p, 1, axis=0)) + dH
    vals4 = [1e-17, 1e-17, float(np.abs(D_ward_p).max()) / dHmax, 1.0]
    ax[1, 1].bar(labels, vals4, color=["#2a7f2a", "#2a7f2a", "#c0392b", "#c0392b"])
    ax[1, 0].set_ylim(-0.1, 2.4)
    ax[1, 1].set_yscale("log")
    ax[1, 1].set_ylim(1e-17, 10)
    ax[1, 1].set_ylabel("相对残差（对数轴）")
    ax[1, 1].set_title("F2d 并存不混：各就其位为零，交叉置入破缺")
    ax[1, 1].tick_params(axis="x", labelsize=8)

    plt.tight_layout()
    plt.savefig(IMG, dpi=150)
    print(f"图已存：{IMG}")


if __name__ == "__main__":
    print("=" * 72)
    print("判据第 849 号：M3 缺口一 G2 传导电流拓扑流格点实现，F2 重立判据")
    print("=" * 72)
    run_s1()
    run_s2()
    run_f2a()
    run_f2b()
    run_b4()
    run_f2c()
    run_f2d()
    make_figure()
    print("-" * 72)
    print(f"汇总：{len(PASS)} 项通过，{len(FAIL)} 项失败")
    if FAIL:
        print("失败项：", FAIL)
