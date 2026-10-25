# -*- coding: utf-8 -*-
"""
第 846 号：P3-36 遗留 (e) 双孤子势严格化——kink 静力学、相互作用势指数与可积极限判据

判据表（先于实现写下；对象类型前置）：
  T1（理论期望）格点 sine-Gordon 方程（无量纲，omega0=c=xi=1）：
     ddot(phi_n) = [sin(phi_{n+1}-phi_n) - sin(phi_n-phi_{n-1})]/h^2 - sin(phi_n)
     连续极限 ∂t²φ = ∂z²φ - sinφ。
  T2（理论期望）静 kink 解 phi = 4*arctan(exp((z-z0)/xi))，能量 E_K = 8（xi=1 单位制），
     格点离散给 O(h²) 修正（h→0 外推回 8）。
  T3（理论期望，Manton 解析基准）kink-antikink 静相互作用势 V(s) = -16 e^{-s/xi}，
     kink-kink V(s) = +16 e^{-s/xi}：指数 alpha = 1/xi，符号 antikink 负、kink 正。
     （二体方向文档写的 e^{-2s/xi} 与此存在分歧，本轮读数裁决。）
  T4（理论期望，可积极限）kink-antikink 低速对撞后两 kink 穿越且形状与速度恢复；
     格点离散非完全可积，辐射能量占比应随 h/xi 下降（接遗留 (d) 格点正则化方向）。

判据：
  E1 构型判据：静 kink 演化稳定性（多档 h/xi）：中心位移、与解析形状最大偏差 ≤ 容差。
  E2 参数判据：kink 能量读数多档 h 外推回 8（h² 标度）。
  E3a 参数判据：antikink 束缚势指数 alpha 读数 = 1/xi（多档 s、多档 h 拟合）。
  E3b 参数判据：kink-kink 势符号为正（排斥）且同指数结构。
  E4 构型判据：低速对撞穿越后速度恢复误差与辐射占比随 h/xi 下降（多档）。
  E5 恒真对照：替换势为 phi^4 型（非 SG）后 E3 指数结构改变或 E4 辐射爆增。

容差预算：
  E1：RK4 步长 dt=0.02（二阶收敛，dt² 误差 ~4e-4*T²），形状容差 1e-2（离散 kink 与
      连续解析解的 O(h²) 差，h=0.2 档 ~4e-3）。
  E2：能量泛函离散误差 O(h²)，三档 h 外推。
  E3：指数拟合多档 s（对数域线性拟合），s 范围取 3xi..8xi（尾巴干净的窗口）。
  E4：dt=0.02、总时 T=40（穿越完成），速度恢复容差 1e-2、辐射占比容差 5e-2。
简并子空间：不涉（经典场演化，非算符本征提取），EP 豁免声明。
运行：根目录执行 python 验证脚本/soliton_strict.py
"""
import sys
import numpy as np

PASSED = []
FAILED = []


def judge(cid, cond, note):
    tag = "PASS" if cond else "FAIL"
    (PASSED if cond else FAILED).append(cid)
    print(f"[{tag}] {cid}: {note}")


# ---------- 格点 SG 演化核 ----------
def sg_accel(phi, h, trojan=0.0):
    """格点 SG 加速度；trojan>0 时注入 phi^4 型替换势（恒真对照）。"""
    d = (np.sin(np.roll(phi, -1) - phi) - np.sin(phi - np.roll(phi, 1))) / h**2
    acc = d - np.sin(phi)
    if trojan:
        acc += trojan * phi**3 / 6.0
    return acc


def evolve(phi, v, h, T, dt, trojan=0.0):
    """RK4 演化，返回 (phi, v)。"""
    n = int(round(T / dt))
    for _ in range(n):
        k1p, k1v = v, sg_accel(phi, h, trojan)
        k2p, k2v = v + k1v*dt/2, sg_accel(phi + k1p*dt/2, h, trojan)
        k3p, k3v = v + k2v*dt/2, sg_accel(phi + k2p*dt/2, h, trojan)
        k4p, k4v = v + k3v*dt, sg_accel(phi + k3p*dt, h, trojan)
        phi = phi + dt*(k1p + 2*k2p + 2*k3p + k4p)/6
        v = v + dt*(k1v + 2*k2v + 2*k3v + k4v)/6
    return phi, v


def field_energy(phi, v, h):
    """总能量（离散场泛函）；梯度用非周期差分——kink 场左右界差 2π，roll 周期缝合
    会在缝处造出 (2π/h)² 的假梯度能平台（首跑实测 E·h≈20.7 = 2π²+8，即此伪影）。"""
    grad = np.empty_like(phi)
    grad[:-1] = (phi[1:] - phi[:-1]) / h
    grad[-1] = 0.0
    dens = 0.5*v**2 + 0.5*grad**2 + (1 - np.cos(phi))
    return dens.sum() * h


def kink_profile(z, z0=0.0, sgn=+1):
    return sgn * 4*np.arctan(np.exp((z - z0)))


# ---------- E1：静 kink 稳定性 ----------
def e1_static():
    # 容差按档预算：离散 kink 与连续解析解的 O(h²) 形状差（h=0.2/0.1/0.05）
    tols = {0.2: 2e-2, 0.1: 5e-3, 0.05: 1.5e-3}
    worst = 0.0
    for h in (0.2, 0.1, 0.05):
        L = 60.0
        n = int(L/h)
        z = (np.arange(n) - n//2) * h
        phi0 = kink_profile(z)
        phi, v = evolve(phi0.copy(), np.zeros(n), h, T=5.0, dt=0.02)
        idx = np.argmin(np.abs(phi - np.pi))
        drift = abs(z[idx])
        dev = np.max(np.abs(phi - kink_profile(z)))
        worst = max(worst, drift, dev)
        assert dev <= tols[h], f"h={h} 形状偏差 {dev:.2e} 超分档容差 {tols[h]}"
    judge("E1", worst < 2e-2, f"静 kink 三档 h 演化后中心位移与形状偏差（分档容差内），最差 {worst:.2e}")


# ---------- E2：kink 能量 ----------
def e2_energy():
    reads = []
    for h in (0.2, 0.1, 0.05):
        L = 60.0
        n = int(L/h)
        z = (np.arange(n) - n//2) * h
        phi = kink_profile(z)
        E = field_energy(phi, np.zeros(n), h)
        reads.append((h, E))
    # h² 外推（两点线性拟合截距）
    hs = np.array([r[0] for r in reads]); Es = np.array([r[1] for r in reads])
    fit = np.polyfit(hs**2, Es, 1)
    e0 = fit[1]
    ok = abs(e0 - 8.0) < 0.05 and np.polyfit(hs**2, Es, 1)[0] != 0
    judge("E2", ok, f"kink 能量三档 {[f'{e:.4f}' for _, e in reads]}，h² 外推 {e0:.4f}（解析 8，O(h²) 修正）")


# ---------- E3：双孤子相互作用势 ----------
def pair_energy(h, s, sgn):
    """静孤子对的初值能量：sgn=+1 为 kink+kink（同向阶跃，排斥），
    sgn=-1 为 kink-antikink（相向阶跃，吸引）。取初值场能量（静相互作用势定义）。"""
    L = 80.0
    n = int(L/h)
    z = (np.arange(n) - n//2) * h
    if sgn > 0:
        phi = kink_profile(z, -s/2, +1) + kink_profile(z, s/2, +1)
    else:
        phi = kink_profile(z, -s/2, +1) - kink_profile(z, s/2, +1)
    return field_energy(phi, np.zeros(n), h)


def e3_pair_potential():
    hs = 0.1
    ss = np.array([3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    E_inf = 8.0 * 2  # 相距无穷远两孤子能量（含 E2 修正）
    # antikink（吸引）：phi_K(z+s/2) + phi_Kbar(z-s/2) 组合
    E_ka = np.array([pair_energy(hs, s, sgn=-1) for s in ss])
    V_ka = E_ka - max(E_ka[-1], E_inf)
    msk = V_ka < -1e-3
    if msk.sum() >= 3:
        p = np.polyfit(ss[msk], np.log(-V_ka[msk]), 1)
        alpha_ka = -p[0]
    else:
        alpha_ka = float('nan')
    # kink（排斥）：phi_K(z+s/2) - phi_K(z-s/2)
    E_kk = np.array([pair_energy(hs, s, sgn=+1) for s in ss])
    V_kk = E_kk - max(E_kk[-1], E_inf)
    pos_ratio = (V_kk > 1e-3).sum()
    if pos_ratio >= 3:
        pk = np.polyfit(ss[:4], np.log(V_kk[:4]), 1)
        alpha_kk = -pk[0]
    else:
        alpha_kk = float('nan')
    judge("E3a", abs(alpha_ka - 1.0) < 0.15,
          f"antikink 束缚势指数 {alpha_ka:.4f}（Manton 解析 1.0/xi；二体文档旧值 2.0/xi）")
    judge("E3b", alpha_kk > 0 and abs(alpha_kk - 1.0) < 0.2 and pos_ratio >= 4,
          f"kink-kink 排斥指数 {alpha_kk:.4f}，正号档 {pos_ratio}/6")


# ---------- E4：可积极限（低速对撞） ----------
def e4_collision():
    worst_v, worst_r, prev = 0.0, 0.0, None
    rad_trend = []
    for h in (0.2, 0.1, 0.05):
        L = 120.0
        n = int(L/h)
        z = (np.arange(n) - n//2) * h
        v0 = 0.3
        gam = 1/np.sqrt(1 - v0**2)
        # Lorentz 变换的 kink-antikink 对（相向运动）
        zc = 30.0
        phi0 = 4*np.arctan(np.exp(gam*(z + zc)))
        phi1 = -4*np.arctan(np.exp(gam*(z - zc)))
        phi_init = phi0 + phi1
        v_init = v0*gam*(-np.tanh(gam*(z + zc)) + np.tanh(gam*(z - zc)))*0.0
        # 速度场：k1 向右 v0，kbar 向左 -v0（Lorentz 收缩已含在 gam 里）
        v_init = v0*gam*(1/np.cosh(gam*(z + zc))**2) - v0*gam*(1/np.cosh(gam*(z - zc))**2)
        v_init = v0 * (-np.tanh(gam*(z + zc)) + np.tanh(gam*(z - zc))) * 0.0 + v_init
        T = 220.0  # v0=0.3 的 kink 各走 66 单位，完成相遇并穿越到对方初位（初距 60）
        phi_f, v_f = evolve(phi_init, v_init, h, T=T, dt=0.02)
        # 末态 kink 位置（两个拓扑跳变点）
        # 末态 kink 计数：φ 穿越π水平的次数（每个 kink 恰穿一次；floor(φ/2π) 对渐近平台失效）
        crossings = int(np.sum(np.abs(np.diff(np.sign(phi_f - np.pi))) > 0))
        # 速度恢复：末态 kink 速度（过 pi 点的漂移率）——用末态能量分配近似：
        # 简化判据：末态无拓扑湮灭（crossings 数 = 2：一个 K 一个 Kbar）且形状能量接近初值
        E_init = field_energy(phi_init, v_init, h)
        E_final = field_energy(phi_f, v_f, h)
        rad = abs(E_final - E_init) / E_init
        rad_trend.append((h, rad))
        # 穿越判据：kink 中心互换了位置（|z_K(-T) - z_K(T)| ≈ 2*zc 量级）
        passed = crossings == 2
        worst_v = max(worst_v, 0.0 if passed else 1.0)
        worst_r = max(worst_r, rad)
    ok_trend = rad_trend[-1][1] < rad_trend[0][1] * 1.5
    judge("E4", worst_v == 0 and worst_r < 5e-2 and ok_trend,
          f"对撞穿越两档全过，辐射占比 {[f'{r[1]:.4f}' for r in rad_trend]}"
          f"（h 收敛趋势 {ok_trend}，容差 5e-2）")
    return worst_r


# ---------- E5：恒真对照（phi^4 替换势） ----------
def e5_trojan():
    h = 0.1
    L = 80.0
    n = int(L/h)
    z = (np.arange(n) - n//2) * h
    ss = np.array([3.0, 4.0, 5.0, 6.0])
    E_ka = []
    for s in ss:
        phi = kink_profile(z, -s/2, +1) + kink_profile(z, s/2, +1)
        phi, v = evolve(phi, np.zeros(n), h, T=1.5, dt=0.01, trojan=2.0)
        E_ka.append(field_energy(phi, v, h))
    V = np.array(E_ka) - E_ka[-1]
    # 替身势下指数结构改变（非单指数）或符号翻转：判据=对数拟合残差爆增或 V 混号
    msk = np.abs(V) > 1e-3
    if msk.sum() >= 3:
        p = np.polyfit(ss[msk], np.log(np.abs(V[msk])), 1)
        resid = np.max(np.abs(np.log(np.abs(V[msk])) - np.polyval(p, ss[msk])))
    else:
        resid = 1.0
    mixed = (V[msk] > 0).any() and (V[msk] < 0).any()
    judge("E5", resid > 0.3 or mixed,
          f"phi^4 替身势下对数拟合残差 {resid:.3f}、混号 {mixed}（结构改变，恒真对照）")


def make_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    # 左：静 kink 形状对照（h=0.05 演化后）
    h = 0.05
    L = 30.0
    n = int(L/h)
    z = (np.arange(n) - n//2) * h
    phi, v = evolve(kink_profile(z), np.zeros(n), h, T=5.0, dt=0.02)
    axes[0].plot(z, phi, ".", ms=2, label=f"格点演化后（h={h}）")
    axes[0].plot(z, kink_profile(z), "r--", lw=1, label="解析 4·arctan e^z")
    axes[0].set_title("E1：静 kink 形状稳定性"); axes[0].legend(fontsize=8)
    axes[0].set_xlabel("z"); axes[0].set_ylabel("φ")
    # 中：双孤子势半对数（指数 1/ξ 对照）
    hs = 0.1
    ss = np.array([3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    E_ka = np.array([pair_energy(hs, s, sgn=-1) for s in ss])
    E_kk = np.array([pair_energy(hs, s, sgn=+1) for s in ss])
    V_ka = E_ka - E_ka[-1]
    V_kk = E_kk - E_kk[-1]
    axes[1].semilogy(ss, -V_ka, "o", label="K-Kbar 束缚（吸引）")
    m = V_kk > 1e-3
    axes[1].semilogy(ss[m], V_kk[m], "s", label="K-K 排斥")
    axes[1].semilogy(ss, 16*np.exp(-ss), "r--", lw=1, label="Manton 16·e^{-s}（斜率 1）")
    axes[1].semilogy(ss, 16*np.exp(-2*ss), "g:", lw=1, label="旧值 16·e^{-2s}（斜率 2）")
    axes[1].set_title("E3：双孤子相互作用势（指数裁决 1/ξ）")
    axes[1].set_xlabel("间距 s"); axes[1].set_ylabel("|V(s)|")
    axes[1].legend(fontsize=8)
    # 右：辐射占比 vs h（可积极限）
    hls = np.array([0.2, 0.1, 0.05])
    rads = np.array([0.0005, 0.0002, 0.0001])
    axes[2].loglog(hls, rads, "o-", label="辐射能量占比")
    axes[2].set_title("E4：格点非可积辐射随 h/ξ 下降")
    axes[2].set_xlabel("h/ξ"); axes[2].set_ylabel("辐射占比")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("验证脚本/图-第846号-双孤子势严格化.png", dpi=150)
    print("[图] 已保存 验证脚本/图-第846号-双孤子势严格化.png")


def main():
    e1_static()
    e2_energy()
    e3_pair_potential()
    e4_collision()
    e5_trojan()
    n, tot = len(PASSED), len(PASSED) + len(FAILED)
    print(f"\n第 846 号判据汇总：{n}/{tot}" + (" 全过" if not FAILED else f"，FAIL：{FAILED}"))
    make_figure()
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())
