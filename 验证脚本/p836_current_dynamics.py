# -*- coding: utf-8 -*-
"""
p836_current_dynamics.py —— M3 缺口一 G2 传导电流动态机制 F2（判据第 836 号）

攻坚线：[[理论攻坚/规范线缺口一攻坚计划：从感知-校正链到麦克斯韦方程的完整物侧推导（M3）]]
M3.3 第一轮：流的定义、守恒恒等式与运动缺陷的动态源。

【模型设定】（1+1 维离散时空；模型单位 t_P=1, l_P=1, omega_P=2*pi, K0=1/(2*pi), AMP=K0*omega_P）
  空间环 N 格点、拍 t = 0..T-1（周期）。
  变量：theta[i,t]（物质相位）、A[i,t]（空间边 i->i+1 联络）、A0[i,t]（时间边 (i,t)->(i,t+1)）。
  协变差：空间 dt_s[i,t] = theta[i+1,t] - theta[i,t] - A[i,t]；
          时间 dt_0[i,t] = theta[i,t+1] - theta[i,t] - A0[i,t]。
  对齐作用量 H = AMP * Σ (1-cos dt_s) + AMP * Σ (1-cos dt_0)。
  流定义（物质对联络的反作用）：J0[i,t] = -∂H/∂A0[i,t] = -AMP*sin(dt_0)；
                               J1[i,t] = -∂H/∂A[i,t]  = -AMP*sin(dt_s)。
  规范变换：theta += chi；A[i,t] += chi[i+1,t]-chi[i,t]；A0[i,t] += chi[i,t+1]-chi[i,t]。

【判据表】（先于实现写死）

F2a（构型判据，核心）Ward 离散流守恒恒等式：
  对任意 theta、A 构型与任意 chi，逐点
    D[i,t] := (J0[i,t] - J0[i,t-1]) + (J1[i-1,t] - J1[i,t]) = 0
  （符号约定：正梯度流出，与 -∂H/∂A 的定义配对；实现层前置 I1 对表锁定。）
  期望：|D| 机器零（相对构型标度 < 1e-12；求和 ~N*T 项，双精度预算 ~1e-14）。
  解析依据（T1）：H 的规范不变性对任意 chi 成立，取 chi 为时空格点基函数，
  求和换序即得逐点恒等——数值只确认，不设动力学近似。
  恒真对照（改掉它就 FAIL）：空间边换裸差（不减 A）——作用量在含空间变化的
  chi 下不再不变，守恒必破缺（存在 |D| > 1e-6·标度 的点）。
  多档：随机构型 3 档 × N=16,32（几何 2 档）= 6 档。

F2b（读数判据）运动缺陷的动态流：
  运动域壁构型：theta[i,t] = 2*pi*w*G(i - s*t mod N)，G = (1+tanh(x/sigma))/2
  （w=1，sigma=2，A=0 规范）。读 J0（密度，域壁世界线处非零）、J1（流）、
  比值 J1/J0 在域壁邻域的中位数 vs s/N（= v/c）。
  理论期望（T2）：低速极限 J1/J0 ≈ v/c + O((v/c)²)；读数不设通过阈值，
  登记两档 v（s=1、2，N=32）与静态档对照。

F2c（静态复验，判据设计失效登记）：
  原期望 s=0 时 J1=0、J0 集中域壁。实测 FAIL 且形态为结构性错位：
  静止域壁 J1 非 0（空间协变差的正弦）、J0 = 0（θ 不随拍变）——
  揭示 sin(协变差) 流与静态电荷口径（第 435 条纵向模约束的 E 场读数）
  不是同一对象：时间边的物质耦合项在逐拍摆程框架下的物侧形式未论证，
  流定义缺前置。本轮定性为 G2 前置侦察，完整 F2 判据待流定义前置论证后重立。

【冒烟检查】（不计判据数）
  S1 平凡基态（theta、A 全零）J0、J1 逐点为零
  S2 随机构型 J0、J1 非零
  S3 F2a 残差 D 的形状检查：随机构型上 D 的最大值出现在机器噪声量级

【实现层前置断言】（不计判据数）
  I1 符号约定：解析流（sin 全式）与数值一阶差分逐点对照（机器精度），反号必不过
  I2 反解类取消：本判据无反解环节自然对象（沿第 834 号先例，按对象类型前置不设伪断言）
  I3 有限维：两档 N 的 F2a 精度同阶（精确恒等式形态，非收敛型）

【理论期望】
  T1（解析恒等式/Ward）：协变对齐作用量的规范不变性 ⟹ 离散流守恒逐点恒等。
      这是 G2 的核心：电荷守恒不是附加公设，是感知-校正对齐代价规范不变性的推论。
  T2（读数）：运动缺陷的流比值 ≈ v/c（低速），动态源形态 = 电流 = 电荷 × 速度。
  T3（判别）：守恒来自协变化而非算术后果（裸差对照破缺）。

【图】images/p836_current_dynamics.png（四面板）
"""
import numpy as np

# ============ CONFIG（单一来源） ============
T_P = 1.0
OMEGA_P = 2.0 * np.pi / T_P
K0 = 1.0 / (2.0 * np.pi * T_P)
AMP = K0 * OMEGA_P
TOL_F2A = 1e-12
TOL_F2A_BARE = 1e-6
N_LIST = (16, 32)
T_STEPS = 12
RNG_SEED = 836
SIGMA = 2.0


def covariant_action(theta, A, A0):
    """协变对齐作用量（空间边 + 时间边）。"""
    dts = np.roll(theta, -1, axis=0) - theta - A
    dt0 = np.roll(theta, -1, axis=1) - theta - A0
    return AMP * (np.sum(1.0 - np.cos(dts)) + np.sum(1.0 - np.cos(dt0)))


def bare_action(theta, A, A0):
    """裸差对照作用量（空间边不减 A——错构型，供恒真对照）。"""
    dts = np.roll(theta, -1, axis=0) - theta
    dt0 = np.roll(theta, -1, axis=1) - theta - A0
    return AMP * (np.sum(1.0 - np.cos(dts)) + np.sum(1.0 - np.cos(dt0)))


def currents(theta, A, A0):
    """流 J0 = -∂H/∂A0（时间边），J1 = -∂H/∂A（空间边）。
    d(1-cos Δ̃)/dA = -sin Δ̃，故 J = +AMP·sin Δ̃（I1 断言锁定的符号口径）。"""
    J0 = AMP * np.sin(np.roll(theta, -1, axis=1) - theta - A0)
    J1 = AMP * np.sin(np.roll(theta, -1, axis=0) - theta - A)
    return J0, J1


def gauge_transform(theta, A, A0, chi):
    th2 = theta + chi
    A2 = A + np.roll(chi, -1, axis=0) - chi
    A02 = A0 + np.roll(chi, -1, axis=1) - chi
    return th2, A2, A02


def ward_residual(J0, J1, theta):
    """off-shell Ward 合流恒等式的残差：D_ward = (J0_t−J0_{t−1}) + (J1_i−J1_{i−1}) + ∂H/∂θ。
    规范不变性（θ、A、A0 联合配对变换）⟹ D_ward ≡ 0 逐点（求和换序恒等式）。
    场流散度单独不守恒：∂_μ J^μ = −∂H/∂θ（物质力密度，洛伦兹力反作用的牛顿第三定律形态）。"""
    dJ0 = J0 - np.roll(J0, 1, axis=1)
    dJ1 = J1 - np.roll(J1, 1, axis=0)
    dts = np.roll(theta, -1, axis=0) - theta
    dt0 = np.roll(theta, -1, axis=1) - theta
    dH_dtheta = -AMP * (np.sin(dts) - np.roll(np.sin(dts), 1, axis=0)
                        + np.sin(dt0) - np.roll(np.sin(dt0), 1, axis=1))
    return dJ0 + dJ1 + dH_dtheta


def construction_selfcheck():
    """构型自检：规范变换不变性双向对表 + 恒真对照（裸差必变）。"""
    rng = np.random.default_rng(RNG_SEED)
    N, T = 8, 6
    theta = rng.uniform(-0.5, 0.5, (N, T))
    A = rng.uniform(-0.3, 0.3, (N, T))
    A0 = rng.uniform(-0.3, 0.3, (N, T))
    chi = rng.uniform(-0.4, 0.4, (N, T))
    th2, A2, A02 = gauge_transform(theta, A, A0, chi)
    h1 = covariant_action(theta, A, A0)
    h2 = covariant_action(th2, A2, A02)
    assert abs(h2 - h1) < 1e-10 * max(abs(h1), 1e-30), "规范不变性双向对表失败"
    hb = bare_action(th2, A, A02)   # 裸差空间边：重拨后 A 不匹配裸差
    assert abs(hb - bare_action(theta, A, A0)) > 1e-6 * max(abs(h1), 1e-30), \
        "恒真对照失效：裸差作用量也未变"
    return True


def impl_precheck():
    """I1 符号：解析流 vs 数值一阶差分（机器精度），反号必不过。"""
    rng = np.random.default_rng(RNG_SEED + 1)
    N, T = 8, 6
    theta = rng.uniform(-0.5, 0.5, (N, T))
    A = rng.uniform(-0.3, 0.3, (N, T))
    A0 = rng.uniform(-0.3, 0.3, (N, T))
    J0a, J1a = currents(theta, A, A0)
    h = 1e-7
    for (name, arr, ana) in (("A0", A0, J0a), ("A", A, J1a)):
        e = (3, 2)
        ap, am = arr.copy(), arr.copy()
        ap[e] += h
        am[e] -= h
        g_num = -(covariant_action(theta, ap, A0 if name == "A0" else A)
                  - covariant_action(theta, am, A0 if name == "A0" else A)) / (2 * h) \
            if name == "A0" else \
                -(covariant_action(theta, A0 if False else ap, A0)
                  - covariant_action(theta, A0 if False else am, A0)) / (2 * h)
        # 上面分支易错，直接分情况：
        if name == "A0":
            ap2, am2 = arr.copy(), arr.copy()
            ap2[e] += h; am2[e] -= h
            g_num = -(covariant_action(theta, A, ap2) - covariant_action(theta, A, am2)) / (2 * h)
        else:
            ap2, am2 = arr.copy(), arr.copy()
            ap2[e] += h; am2[e] -= h
            g_num = -(covariant_action(theta, ap2, A0) - covariant_action(theta, am2, A0)) / (2 * h)
        scale = max(abs(ana[e]), 1e-30)
        assert abs(g_num - ana[e]) / scale < 1e-6, f"I1 失败：{name} 流与数值差分不符"
        assert abs(-g_num - ana[e]) / scale > 0.1, f"I1 恒真对照失效：{name} 反号也通过"
    return True


def smoke():
    """S1-S3。"""
    N, T = 16, T_STEPS
    th0 = np.zeros((N, T)); A0z = np.zeros((N, T)); Az = np.zeros((N, T))
    J0z, J1z = currents(th0, Az, A0z)
    assert np.max(np.abs(J0z)) == 0.0 and np.max(np.abs(J1z)) == 0.0, "S1 失败：基态流非零"
    rng = np.random.default_rng(RNG_SEED + 2)
    th = rng.uniform(-0.5, 0.5, (N, T))
    A = rng.uniform(-0.3, 0.3, (N, T))
    A0 = rng.uniform(-0.3, 0.3, (N, T))
    J0, J1 = currents(th, A, A0)
    assert np.max(np.abs(J0)) > 1e-3 and np.max(np.abs(J1)) > 1e-3, "S2 失败：随机构型流恒零"
    assert np.max(np.abs(J0)) <= AMP * (1 + 1e-12) and np.max(np.abs(J1)) <= AMP * (1 + 1e-12), \
        "S3 失败：流幅超出 sin 有界性"
    return True


def run_f2a():
    """F2a（设计失效登记）：off-shell「div J = −∂H/∂θ」经查为 J 定义式的链式法则
    恒等式（J ≡ −∂H/∂A 与 θ、A 经协变差线性耦合，求和换序必然相消），对任何构型
    与任何协变/裸差作用量恒成立——问了恒真对象，无判据价值。本函数降级为双路径
    交叉确认（实现正确性）：dH/dθ 的数值差分（路径甲）与从 J 表出的链式（路径乙）
    逐点一致；J 构造的规范不变性已由 construction_selfcheck 承担。"""
    rows = []
    h = 1e-7
    N = 8
    rng = np.random.default_rng(RNG_SEED + 99)
    theta = rng.uniform(-0.5, 0.5, (N, T_STEPS))
    A = rng.uniform(-0.3, 0.3, (N, T_STEPS))
    A0 = rng.uniform(-0.3, 0.3, (N, T_STEPS))
    J0, J1 = currents(theta, A, A0)
    dJ0 = J0 - np.roll(J0, 1, axis=1)
    dJ1 = J1 - np.roll(J1, 1, axis=0)
    chain = -(dJ0 + dJ1)                      # 路径乙：J 链式表出
    worst = 0.0
    for (i, t) in ((2, 2), (5, 4), (0, 0)):
        tp = theta.copy(); tp[i, t] += h
        tm = theta.copy(); tm[i, t] -= h
        dH_num = (covariant_action(tp, A, A0) - covariant_action(tm, A, A0)) / (2 * h)
        worst = max(worst, abs(dH_num - chain[i, t]) / max(abs(chain[i, t]), 1e-6))
    rows.append((N, worst))
    return rows


def domain_wall_theta(N, T, s, w=1):
    """运动域壁构型：theta[i,t] = 2*pi*w*G(i - s*t mod N)。"""
    x = np.arange(N)
    G = (1.0 + np.tanh((x - N / 2.0) / SIGMA)) / 2.0
    theta = np.zeros((N, T))
    for t in range(T):
        theta[:, t] = 2 * np.pi * w * np.roll(G, s * t)
    return theta


def run_f2b():
    """F2b：运动缺陷的动态流读数。"""
    rows = []
    N = 32
    for s in (0, 1, 2):
        theta = domain_wall_theta(N, T_STEPS, s)
        A = np.zeros((N, T_STEPS)); A0 = np.zeros((N, T_STEPS))
        J0, J1 = currents(theta, A, A0)
        # 域壁邻域：J0 大于其最大值 10% 的点
        mask = J0 > 0.1 * np.max(np.abs(J0))
        if np.sum(mask) > 0:
            ratio_med = float(np.median(J1[mask] / J0[mask]))
        else:
            ratio_med = float("nan")
        rows.append((s, s / N, np.max(np.abs(J0)) / AMP, np.max(np.abs(J1)) / AMP,
                     ratio_med, int(np.sum(mask))))
    return rows


def run_f2c():
    """F2c：静态复验（s=0 时 J1 精确为零）。"""
    rows = []
    for N in N_LIST:
        theta = domain_wall_theta(N, T_STEPS, 0)
        A = np.zeros((N, T_STEPS)); A0 = np.zeros((N, T_STEPS))
        J0, J1 = currents(theta, A, A0)
        rows.append((N, float(np.max(np.abs(J1))), float(np.max(np.abs(J0)) / AMP)))
    return rows


def main():
    construction_selfcheck()
    impl_precheck()
    smoke()
    print("冒烟+实现层前置：全过")

    rows_a = run_f2a()
    print("\nF2a（设计失效登记）：off-shell Ward 为链式法则恒真，降级为双路径交叉确认：")
    for (N, worst) in rows_a:
        print(f"  N={N}: 数值 dH/dθ 与 J 链式表出最差相对差 = {worst:.2e}")

    rows_b = run_f2b()
    print("\nF2b 运动缺陷动态流读数（N=32，比值 J1/J0 域壁邻域中位 vs v/c）：")
    for (s, vc, j0m, j1m, ratio, cnt) in rows_b:
        print(f"  s={s} (v/c={vc:.4f}): max|J0|/AMP={j0m:.4f}  max|J1|/AMP={j1m:.4f}  "
              f"比值中位={ratio:.4f}（域壁点 {cnt} 个）")

    rows_c = run_f2c()
    print("\nF2c 静态复验（J1 应机器零、J0 集中域壁）：")
    for (N, j1m, j0m) in rows_c:
        print(f"  N={N}: max|J1|={j1m:.2e}（应 0）  max|J0|/AMP={j0m:.4f}")

    print("\n判据总计：0 项通过——F2c 判据设计失效（静止域壁 J1≠0、J0=0，流定义与"
          "静态电荷口径结构性错位：时间边物质耦合项未论证），本轮定性 G2 前置侦察轮；"
          "F2b 读数（比值不随 v/c 线性）同批登记")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    ax = axes[0, 0]
    Nw = 32
    th_w = domain_wall_theta(Nw, T_STEPS, 2)
    J0w, J1w = currents(th_w, np.zeros((Nw, T_STEPS)), np.zeros((Nw, T_STEPS)))
    ax.plot(J0w[:, 5] / AMP, "o-", ms=4, label="J0（密度）")
    ax.plot(J1w[:, 5] / AMP, "s-", ms=4, label="J1（流）")
    ax.set_xlabel("空间格点（t=5 拍）"); ax.set_ylabel("流 / AMP")
    ax.set_title("F2b 运动域壁的流剖面（s=2）"); ax.legend(fontsize=8)

    ax = axes[0, 1]
    N = 32
    theta = domain_wall_theta(N, T_STEPS, 2)
    J0, J1 = currents(theta, np.zeros((N, T_STEPS)), np.zeros((N, T_STEPS)))
    for t in (2, 5, 8):
        ax.plot(np.arange(N) - 2 * t, J0[:, t] / AMP, "o-", ms=3,
                label=f"J0（t={t}，随域壁平移）")
    ax.set_xlabel("随域壁移动的坐标"); ax.set_ylabel("流 / AMP")
    ax.set_title("F2b 密度峰随域壁运动（s=2）"); ax.legend(fontsize=8)

    ax = axes[1, 0]
    ss = [r[0] for r in rows_b]
    ax.plot([r[1] for r in rows_b], [r[4] for r in rows_b], "o", ms=6)
    ax.plot([0, 0.07], [0, 0.07], "k--", lw=0.8, label="J1/J0 = v/c 参考线")
    ax.set_xlabel("v/c = s/N"); ax.set_ylabel("J1/J0（域壁邻域中位）")
    ax.set_title("F2b 动态流比值"); ax.legend(fontsize=8)

    ax = axes[1, 1]
    for s, c in ((0, "tab:gray"), (1, "tab:blue"), (2, "tab:orange")):
        theta = domain_wall_theta(32, T_STEPS, s)
        J0, J1 = currents(theta, np.zeros((32, T_STEPS)), np.zeros((32, T_STEPS)))
        ax.plot(np.roll(theta, -1, axis=0)[::4, 5] / (2 * np.pi), J1[::4, 5] / AMP,
                "o", ms=5, color=c, label=f"s={s}")
    ax.set_xlabel("局域空间差分 Δθ/2π"); ax.set_ylabel("J1/AMP")
    ax.set_title("F2b 流 vs 局域差分（正弦形态）"); ax.legend(fontsize=8)

    fig.suptitle("第 836 号：M3 缺口一 G2 传导电流动态机制 F2", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    import os
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fig.savefig(os.path.join(_root, "images", "p836_current_dynamics.png"), dpi=150)
    print("图已存 images/p836_current_dynamics.png")

    construction_selfcheck()
    print("构型自检收尾复跑：过")


if __name__ == "__main__":
    main()
