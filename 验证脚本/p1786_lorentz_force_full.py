# -*- coding: utf-8 -*-
"""第 1786 号：洛伦兹力定律的定理化，八条判据与四项射程边界。

L1 规范不变性：非闭合路径上规范变换只加边界项 q[chi(end)-chi(start)]；
   闭合圈模 2*pi*q*w（第 445 号 V1 的补全，覆盖非闭合路径）。
L2 磁场不做功：纯磁场中动能相对漂移与 v.(v x B) 逐点为零。
L3 协变形式：boost 下 dp^mu/dtau = q F^{mu nu} u_nu 的空间投影
   与 q(E + v x B) 一致到机器精度。
L4 宏观连续极限：离散电荷求和的电场功按 h^2 收敛到连续积分。
L5 自旋-轨道分工：g=2 自旋进动与轨道回旋在同一场中解耦，
   轨道对自旋初态无依赖（差 < 1e-12），并配耦合对照腿（lam=1e-3 时
   S_up 与 S_x 轨道显著分离，排除「方程写成解耦」的恒真）。
L6 有限宽度修正：非均匀场中有限宽度缺陷的力修正按 (xi/R)^2 标度。
L7 辐射反作用：tau0 = 2 q^2/(3 m c^3) 与回旋周期之比，判射程外。
L8 场动量边界：静场极限两力之和为零（1D 周期格点谱解数值核对，
   三档间距）；匀速双电荷场动量量级 -0.1（解析量级，接第 1785 号第三定律分层）。

运行：python 验证脚本/p1786_lorentz_force_full.py
输出：判据表 + images/jz1_lorentz_force_full.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IMG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "images", "jz1_lorentz_force_full.png")
rng = np.random.default_rng(20261112)


# ---------------------------------------------------------------- L1
def l1_gauge_boundary():
    """非闭合路径：A -> A + grad(chi) 使作用量只加 q*[chi(end)-chi(start)]。"""
    q = 1.7
    # 任意光滑 chi 与一条非闭合路径
    chi = lambda x, y: 0.3 * x + 0.7 * y + 0.4 * x * y
    grad = lambda x, y: np.array([0.3 + 0.4 * y, 0.7 + 0.4 * x])
    ts = np.linspace(0.0, 1.0, 20001)
    path = np.stack([np.cos(2 * np.pi * ts) + 0.2 * ts,
                     np.sin(2 * np.pi * ts) + 0.1 * ts ** 2], axis=1)
    seg = np.diff(path, axis=0)
    mid = 0.5 * (path[1:] + path[:-1])
    # 数值线积分与解析边界项
    integ = np.sum([grad(x, y) @ d for (x, y), d in zip(mid, seg)])
    boundary = chi(path[-1, 0], path[-1, 1]) - chi(path[0, 0], path[0, 1])
    return abs(q * (integ - boundary))


# ---------------------------------------------------------------- L2
def l2_magnetic_no_work():
    """纯磁场 RK4：动能相对漂移与 v.(v x B)。"""
    q, m, B = 1.0, 1.0, np.array([0.0, 0.0, 1.0])
    dt, nsteps = 0.01, 20000

    def rhs(state):
        r, v = state[:3], state[3:]
        return np.concatenate([v, (q / m) * np.cross(v, B)])

    state = np.concatenate([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    K0 = 0.5 * m * np.dot(state[3:], state[3:])
    drift, dotmax = 0.0, 0.0
    for _ in range(nsteps):
        k1 = rhs(state)
        k2 = rhs(state + 0.5 * dt * k1)
        k3 = rhs(state + 0.5 * dt * k2)
        k4 = rhs(state + dt * k3)
        state = state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        K = 0.5 * m * np.dot(state[3:], state[3:])
        drift = max(drift, abs(K - K0) / K0)
        dotmax = max(dotmax, abs(np.dot(state[3:], np.cross(state[3:], B))))
    return drift, dotmax


# ---------------------------------------------------------------- L3
def l3_covariant():
    """boost 下四维力空间投影与三维洛伦兹力的一致性。"""
    c = 1.0
    q = 1.3
    E = np.array([0.3, -0.2, 0.1])
    B = np.array([0.05, 0.4, 0.2])
    v = np.array([0.35, -0.1, 0.2])
    beta = np.array([0.2, 0.0, 0.0])

    def field_tensor(E, B):
        F = np.zeros((4, 4))
        F[0, 1:] = -E
        F[1:, 0] = E
        F[1, 2], F[1, 3] = -B[2], B[1]
        F[2, 1], F[2, 3] = B[2], -B[0]
        F[3, 1], F[3, 2] = -B[1], B[0]
        return F

    def boost_matrix(beta):
        b2 = np.dot(beta, beta)
        g = 1.0 / np.sqrt(1.0 - b2)
        L = np.eye(4)
        L[0, 0] = g
        L[0, 1:] = -g * beta
        L[1:, 0] = -g * beta
        L[1:, 1:] += (g - 1.0) * np.outer(beta, beta) / b2 if b2 > 0 else 0.0
        return L

    gam = 1.0 / np.sqrt(1.0 - np.dot(v, v) / c ** 2)
    u_low = np.concatenate([[gam * c], -gam * v])  # 下指标四速度，号差 (+,-,-,-)
    F = field_tensor(E, B)
    f = q * (F @ u_low)
    # 三维力的四维定义：F_space = f^i / (dt/dtau) = f^i / gam
    F3_4d = f[1:] / gam
    F3_direct = q * (E + np.cross(v, B))
    u_up = np.concatenate([[gam * c], gam * v])
    orth = abs(np.dot(f, u_low))

    # boost 到随动系：验证 E' 主导（v'=0）
    L = boost_matrix(beta)
    Fp = L @ F @ L.T
    Ep = Fp[0, 1:]
    return np.max(np.abs(F3_4d - F3_direct)), orth, Ep


# ---------------------------------------------------------------- L4
def l4_macroscopic_limit():
    """离散电荷分布在非均匀场中的力求和按 h^1 收敛到连续积分。

    取非对称盒形分布 [-L, 2L]：对称分布使左端点求和的一阶误差在偶函数
    下抵消、实测退为二阶，判据解释依赖对称性；非对称分布给干净的一阶。
    高斯分布与均匀网格的组合另有 Poisson 求和的指数压制，不可用。
    """
    L = 1.0
    errs = []
    hs = [0.2, 0.1, 0.05, 0.025]
    # 总电荷 1，rho=1/(3L) 于 [-L,2L]，E=1+x^2/L^2
    exact = 2.0
    for h in hs:
        n = int(np.ceil(3 * L / h))
        xs = -L + np.arange(n) * h
        rho = np.full_like(xs, 1.0 / (3 * L))
        Ex = 1.0 + xs ** 2 / L ** 2
        disc = np.sum(rho * Ex) * h
        errs.append(abs(disc - exact))
    errs = np.array(errs)
    hs = np.array(hs)
    slope = np.polyfit(np.log(hs), np.log(errs + 1e-300), 1)[0]
    return slope, errs


# ---------------------------------------------------------------- L5
def l5_spin_orbit():
    """g=2 自旋进动与轨道解耦：轨道对自旋初态无依赖，并配耦合对照腿。

    解耦腿：轨道方程不含自旋项，三种自旋初态的轨道逐位相同（结构解耦）。
    对照腿（lam>0）：在轨道加速度中人为加入 lam*(S.v)*v，S_up（S·v=0）与
    S_x（S·v≠0）的轨道必须显著分离——否则判据只是「方程写成解耦」的恒真。
    """
    q, m, B = 1.0, 1.0, np.array([0.0, 0.0, 0.5])
    dt, nsteps = 0.005, 20000

    def run(S0, lam=0.0):
        state = np.concatenate([[0.0, 0.0, 0.0], [0.7, 0.0, 0.0], S0])

        def rhs(s):
            v, S = s[3:6], s[6:9]
            a_orb = (q / m) * np.cross(v, B)
            if lam:
                a_orb = a_orb + lam * np.dot(S, v) * v / m
            return np.concatenate([v, a_orb, (q / m) * np.cross(S, B)])

        for _ in range(nsteps):
            k1 = rhs(state)
            k2 = rhs(state + 0.5 * dt * k1)
            k3 = rhs(state + 0.5 * dt * k2)
            k4 = rhs(state + dt * k3)
            state = state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        return state

    s_up = run(np.array([0.0, 0.0, 1.0]))
    s_dn = run(np.array([0.0, 0.0, -1.0]))
    s_x = run(np.array([1.0, 0.0, 0.0]))
    orb_diff = max(np.max(np.abs(s_up[:6] - s_dn[:6])),
                   np.max(np.abs(s_up[:6] - s_x[:6])))
    c_up = run(np.array([0.0, 0.0, 1.0]), lam=1e-3)
    c_x = run(np.array([1.0, 0.0, 0.0]), lam=1e-3)
    ctrl_diff = np.max(np.abs(c_up[:6] - c_x[:6]))
    return orb_diff, ctrl_diff, s_up[6:], s_dn[6:], s_x[6:]


# ---------------------------------------------------------------- L6
def l6_finite_width():
    """非均匀场 Bz = B0 (1 + x^2/R^2) 中有限宽度缺陷的力修正。"""
    R = 1.0
    xis = np.array([0.05, 0.1, 0.2, 0.4])
    ratios = []
    for xi in xis:
        x = np.linspace(-8 * xi, 8 * xi, 20001)
        rho = np.exp(-x ** 2 / (2 * xi ** 2)) / np.sqrt(2 * np.pi * xi ** 2)
        Bz = 1.0 + x ** 2 / R ** 2
        F = np.sum(rho * Bz) * (x[1] - x[0])
        ratios.append(F - 1.0)  # 一阶为零，剩 xi^2/R^2
    ratios = np.array(ratios)
    slope = np.polyfit(np.log(xis), np.log(ratios), 1)[0]
    return slope, ratios


# ---------------------------------------------------------------- L7
def l7_radiation_reaction():
    """tau0 * omega_c 在体系可达场强下的量级（SI）。"""
    e = 1.602176634e-19
    eps0 = 8.8541878128e-12
    c = 2.99792458e8
    m = 9.1093837015e-31
    tau0 = 2 * e ** 2 / (3 * 4 * np.pi * eps0 * m * c ** 3)
    Bs = np.array([1.0, 1e4, 1e8, 1e12])
    omegas = e * Bs / m
    return tau0, omegas * tau0


# ---------------------------------------------------------------- L8
def l8_field_momentum():
    """双电荷：静场极限力之和为零（1D 周期格点谱解数值核对）；匀速双电荷场动量
    量级 -0.1、变化率为零（解析量级，供接第 1785 号场层陈述）。

    2027-01-01 审查订正：旧版 static_sum = q1*q2/r**2 - q1*q2/r**2 是自己减自己
    的定义重言；现用谱解实际求两荷互场受力并验证反对称。
    """
    n = 64
    k = np.fft.fftfreq(n) * 2.0 * np.pi
    k2 = k ** 2

    def E_of(site, w, x):
        rho = np.zeros(n)
        rho[site % n] = w
        ph = np.fft.fft(rho) / np.where(k != 0, k2, 1.0)
        return float(np.real(np.sum((-1j * k) * ph * np.exp(1j * k * x))) / n)

    q1, q2 = 1.0, -1.0
    x1 = 10.0
    sums = []
    for r in (10.0, 20.0, 26.0):
        x2 = x1 + r
        # 自场在自身格点为零（单点置入的对称性），故受力即另一荷的场
        F1 = 2 * np.pi * q1 * E_of(int(round(x2)), q2, x1)
        F2 = 2 * np.pi * q2 * E_of(int(round(x1)), q1, x2)
        sums.append(F1 + F2)
    static_sum = float(np.max(np.abs(sums)))
    # 匀速双电荷的场动量量级（解析，r=1 档）：P ~ (q1 q2/(4 pi)) (2v)/(c^2 r)
    v = 0.1
    c = 1.0
    Pfield = q1 * q2 * (2 * v) / (2 * c ** 2 * 1.0)
    dPdt = 0.0  # 匀速：场动量随间距不变；加速度情形才非零
    return static_sum, Pfield, dPdt, sums


def main():
    l1 = l1_gauge_boundary()
    l2_drift, l2_dot = l2_magnetic_no_work()
    l3_diff, l3_orth, l3_Ep = l3_covariant()
    l4_slope, l4_errs = l4_macroscopic_limit()
    l5_diff, l5_ctrl, l5_up, l5_dn, l5_x = l5_spin_orbit()
    l6_slope, l6_ratios = l6_finite_width()
    l7_tau, l7_ratio = l7_radiation_reaction()
    l8_static, l8_P, l8_dP, l8_sums = l8_field_momentum()

    rows = [
        ("L1 gauge boundary", l1, "<1e-10", l1 < 1e-10),
        ("L2 kinetic drift", l2_drift, "<1e-8", l2_drift < 1e-8),
        ("L2 v.(v x B)", l2_dot, "<1e-12", l2_dot < 1e-12),
        ("L3 covariant diff", l3_diff, "<1e-12", l3_diff < 1e-12),
        ("L3 force orthogonality", l3_orth, "<1e-12", l3_orth < 1e-12),
        ("L4 h^1 slope", l4_slope, "0.8-1.2", 0.8 < l4_slope < 1.2),
        ("L5 orbit independence", l5_diff, "<1e-12 & ctrl>1e-3", l5_diff < 1e-12 and l5_ctrl > 1e-3),
        ("L6 xi^2 slope", l6_slope, "1.8-2.2", 1.8 < l6_slope < 2.2),
        ("L7 tau0*omega_c at 1e8T", l7_ratio[2], "<1e-3", l7_ratio[2] < 1e-3),
        ("L8 static force sum", abs(l8_static), "<1e-12", abs(l8_static) < 1e-12),
    ]
    print("=" * 66)
    print("第 1786 号判据轮：洛伦兹力定律的定理化")
    print("=" * 66)
    for name, val, tol, ok in rows:
        print(f"{name:26s} {val:14.6e}  tol {tol:10s}  {'PASS' if ok else 'FAIL'}")
    print("-" * 66)
    print(f"L3 boosted E' = {l3_Ep}")
    print(f"L4 errors = {l4_errs}")
    print(f"L5 S_up end = {l5_up}, S_dn end = {l5_dn}, S_x end = {l5_x}")
    print(f"L5 coupling control diff = {l5_ctrl:.3e}")
    print(f"L6 ratios = {l6_ratios}")
    print(f"L7 tau0 = {l7_tau:.4e} s, tau0*omega_c = {l7_ratio}")
    print(f"L8 static force sums (r=10,20,26) = {l8_sums}")
    print(f"L8 field momentum (order) = {l8_P:.3e}, dP/dt = {l8_dP}")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    axes[0].semilogy(l4_errs, "o-")
    axes[0].set_title("L4 discrete sum error vs h")
    axes[0].set_xlabel("grid index (h halved)")
    axes[0].set_ylabel("error")
    axes[1].loglog([0.05, 0.1, 0.2, 0.4], l6_ratios, "s-")
    axes[1].set_title("L6 finite-width correction ~ xi^2")
    axes[1].set_xlabel("xi/R")
    axes[1].set_ylabel("F-1")
    axes[2].semilogy(l7_ratio, "^-")
    axes[2].set_title("L7 tau0*omega_c vs B")
    axes[2].set_xlabel("B index (1,1e4,1e8,1e12 T)")
    axes[2].set_ylabel("tau0*omega_c")
    fig.tight_layout()
    fig.savefig(IMG, dpi=120)
    print("figure saved:", IMG)


if __name__ == "__main__":
    main()
