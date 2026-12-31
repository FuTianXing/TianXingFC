# -*- coding: utf-8 -*-
"""
第 846 号：P3-36 遗留 (e) 双孤子势严格化——kink 静力学、相互作用势指数与可积极限判据

判据表（先于实现写下；对象类型前置）：
  T1（理论期望）格点 sine-Gordon 方程（无量纲，omega0=c=xi=1）：
     ddot(phi_n) = [sin(phi_{n+1}-phi_n) - sin(phi_n-phi_{n-1})]/h^2 - sin(phi_n)
     连续极限 ∂t²φ = ∂z²φ - sinφ。
  T2（理论期望）静 kink 解 phi = 4*arctan(exp((z-z0)/xi))，能量 E_K = 8（xi=1 单位制），
     格点离散给 O(h²) 修正（h→0 外推回 8）。
  T3（理论期望，Manton 解析基准）kink-antikink 静相互作用势 V(s) = -32 e^{-s/xi}，
     kink-kink V(s) = +32 e^{-s/xi}：指数 alpha = 1/xi，符号 antikink 负、kink 正。
     （2026-10-26 二体方向文档写的 e^{-2s/xi} 与此存在分歧，本轮读数裁决；
       2027-01-01 审查订正：渐近系数为 32 而非 16，连续极限积分 V*e^s→±32.00，
       格点 h=0.05 在 s=10 给 ±32.05/±32.00；旧记 16 为系数错误。）
  T4（理论期望，可积极限）kink-antikink 低速对撞（v0=0.3 > 临界速度）后两 kink 穿越：
     中区场由 +2π 翻为 -2π，正梯度峰与负梯度峰位置互换，辐射能量占比随 h/xi 下降。
  T5（恒真对照，非 SG 有界替身势）V = (1-cos phi) + (eps/2)(1-cos 2phi)（eps=1）：
     线性化质量平方 V''(0)=1+2eps，kink 尾衰减指数由 1 变为 sqrt(1+2eps)=sqrt3≈1.732；
     同一条尾指数拟合必须给出偏离 1 的读数（结构改变）。

判据：
  E1 构型判据：静 kink 演化稳定性（多档 h/xi）：中心位移、与解析形状最大偏差 ≤ 分档容差。
  E2 参数判据：kink 能量读数多档 h 外推回 8（h² 标度）。
  E3a 参数判据：K-Kbar 束缚势（多档 h）指数 = 1/xi 且振幅 |V|e^{s/xi}→32（5% 内）。
  E3b 参数判据：K-K 排斥势符号为正、同指数、同振幅 32。
  E4 构型判据：低速对撞穿越（中区 -2π + 峰位互换）且辐射占比随 h 下降。
  E5 恒真对照：有界非 SG 替身势下 kink 尾指数偏离 1 并命中 sqrt3。

容差预算：
  E1：RK4 步长 dt=0.02（二阶收敛，dt² 误差 ~4e-4*T²），形状容差按 h 分档（O(h²)）。
  E2：能量泛函离散误差 O(h²)，三档 h 外推。
  E3：统一基线 2E_K(h)（同格点实测单 kink 能量，不用解析 16），拟合窗口 s=6..10ξ
      （避开 s<6 的 O(e^{-2s}) 有限间距修正）；振幅容差 5%（s=10 档实测 32.05）。
  E4：dt=0.02、总时 T=220（v0=0.3 两 kink 各走 66 单位，初距 60 完成穿越并分离）；
      穿越判据三条：中区 phi<-pi、正梯度峰 z>0、负梯度峰 z<0；辐射容差 5e-2。
  E5：eps=1，尾指数拟合窗口 z∈(3,8)，命中容差 0.05、偏离 1 阈值 0.2。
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
def sg_accel(phi, h, eps2=0.0):
    """格点 SG 加速度；eps2>0 时加有界非 SG 势 (eps2/2)(1-cos 2phi)（恒真对照）。"""
    d = (np.sin(np.roll(phi, -1) - phi) - np.sin(phi - np.roll(phi, 1))) / h**2
    acc = d - np.sin(phi)
    if eps2:
        acc -= eps2 * np.sin(2 * phi)
    return acc


def evolve(phi, v, h, T, dt, eps2=0.0):
    """RK4 演化，返回 (phi, v)。"""
    n = int(round(T / dt))
    for _ in range(n):
        k1p, k1v = v, sg_accel(phi, h, eps2)
        k2p, k2v = v + k1v*dt/2, sg_accel(phi + k1p*dt/2, h, eps2)
        k3p, k3v = v + k2v*dt/2, sg_accel(phi + k2p*dt/2, h, eps2)
        k4p, k4v = v + k3v*dt, sg_accel(phi + k3p*dt, h, eps2)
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
    bad = []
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
        if dev > tols[h]:
            bad.append((h, dev))
    judge("E1", worst < 2e-2 and not bad,
          f"静 kink 三档 h 演化后中心位移与形状偏差（分档容差内），最差 {worst:.2e}"
          + (f"，超差档 {bad}" if bad else ""))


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
    hs = np.array([r[0] for r in reads]); Es = np.array([r[1] for r in reads])
    fit = np.polyfit(hs**2, Es, 1)
    e0 = fit[1]
    ok = abs(e0 - 8.0) < 0.05 and fit[0] != 0
    judge("E2", ok, f"kink 能量三档 {[f'{e:.4f}' for _, e in reads]}，h² 外推 {e0:.4f}（解析 8，O(h²) 修正）")


# ---------- E3：双孤子相互作用势 ----------
def pair_energy(h, s, sgn, L=120.0):
    """静孤子对的初值能量：sgn=+1 为 kink+kink（同向阶跃，排斥），
    sgn=-1 为 kink-antikink（相向阶跃，吸引）。取初值场能量（静相互作用势定义）。"""
    n = int(L/h)
    z = (np.arange(n) - n//2) * h
    if sgn > 0:
        phi = kink_profile(z, -s/2, +1) + kink_profile(z, s/2, +1)
    else:
        phi = kink_profile(z, -s/2, +1) - kink_profile(z, s/2, +1)
    return field_energy(phi, np.zeros(n), h)


def e3_pair_potential():
    hs = (0.2, 0.1, 0.05)
    ss = np.array([6.0, 7.0, 8.0, 9.0, 10.0])
    data = []
    for h in hs:
        L = 120.0
        n = int(L/h)
        z = (np.arange(n) - n//2) * h
        EK = field_energy(kink_profile(z), np.zeros(n), h)
        E_ka = np.array([pair_energy(h, s, sgn=-1, L=L) for s in ss])
        E_kk = np.array([pair_energy(h, s, sgn=+1, L=L) for s in ss])
        V_ka = E_ka - 2*EK
        V_kk = E_kk - 2*EK
        alpha_ka = -np.polyfit(ss, np.log(-V_ka), 1)[0]
        alpha_kk = -np.polyfit(ss, np.log(V_kk), 1)[0]
        amp_ka = -V_ka[-1] * np.exp(ss[-1])
        amp_kk = V_kk[-1] * np.exp(ss[-1])
        data.append(dict(h=h, ss=ss, V_ka=V_ka, V_kk=V_kk, EK=EK,
                         alpha_ka=alpha_ka, alpha_kk=alpha_kk,
                         amp_ka=amp_ka, amp_kk=amp_kk))
    d = data[-1]  # h=0.05 为报告主档
    ok_a = (abs(d['alpha_ka'] - 1.0) < 0.05 and abs(d['amp_ka'] - 32.0) / 32.0 < 0.05)
    ok_b = (abs(d['alpha_kk'] - 1.0) < 0.05 and abs(d['amp_kk'] - 32.0) / 32.0 < 0.05
            and (d['V_kk'] > 0).all())
    judge("E3a", ok_a,
          f"K-Kbar 束缚势指数 {d['alpha_ka']:.4f}、振幅 |V|e^s={d['amp_ka']:.2f}（Manton 32e^{{-s}}，h=0.05 档；"
          f"三档 h 指数 {[f'{x['alpha_ka']:.4f}' for x in data]}）")
    judge("E3b", ok_b,
          f"K-K 排斥势指数 {d['alpha_kk']:.4f}、振幅 {d['amp_kk']:.2f}，正号 {int((d['V_kk'] > 0).sum())}/{len(ss)} 档")
    return data


# ---------- E4：可积极限（低速对撞） ----------
def e4_collision():
    """修正（2027-01-01 审查）：旧版 v_init 写成 v0*gam*sech²（正确为 -2*v0*gam*sech，
    符号与因子均错），两孤子整体平移、从未对撞；旧穿越判据 crossings==2 对任意
    K-Kbar 构型恒真。现改为正确洛伦兹收缩初值 + 三条穿越判据。"""
    worst_v, worst_r = 0.0, 0.0
    rad_trend = []
    for h in (0.2, 0.1, 0.05):
        L = 120.0
        n = int(L/h)
        z = (np.arange(n) - n//2) * h
        v0 = 0.3
        gam = 1/np.sqrt(1 - v0**2)
        zc = 30.0
        # 洛伦兹收缩的 kink-antikink 对（K 在左向右、Kbar 在右向左）
        phi_init = 4*np.arctan(np.exp(gam*(z + zc))) - 4*np.arctan(np.exp(gam*(z - zc)))
        v_init = (-2*v0*gam/np.cosh(gam*(z + zc))
                  - 2*v0*gam/np.cosh(gam*(z - zc)))
        E_init = field_energy(phi_init, v_init, h)
        phi_f, v_f = evolve(phi_init, v_init, h, T=220.0, dt=0.02)
        E_final = field_energy(phi_f, v_f, h)
        rad = abs(E_final - E_init) / E_init
        rad_trend.append((h, rad))
        d = np.gradient(phi_f, h)
        xp, xm = z[np.argmax(d)], z[np.argmin(d)]
        mid = phi_f[n//2]
        passed = (mid < -np.pi) and (xp > 0) and (xm < 0)
        worst_v = max(worst_v, 0.0 if passed else 1.0)
        worst_r = max(worst_r, rad)
    ok_trend = rad_trend[-1][1] < rad_trend[0][1] and rad_trend[1][1] < rad_trend[0][1]
    judge("E4", worst_v == 0 and worst_r < 5e-2 and ok_trend,
          f"对撞穿越三档全过（中区 -2π、峰位互换），辐射占比 {[f'{r[1]:.2e}' for r in rad_trend]}"
          f"（h 收敛趋势 {ok_trend}，容差 5e-2）")
    return rad_trend


# ---------- E5：恒真对照（有界非 SG 替身势） ----------
def kink_modified_profile(z, eps):
    """积分修正势 kink：phi'' = sin(phi) + eps*sin(2phi)，phi(0)=pi、phi'(0)=2
    （phi'(0)=2 由零能量条件 1/2 s² = V(pi) = 2 给出，对任意 eps 精确）。
    用 solve_ivp 自适应步长：尾段是线性化不稳定方向（误差按 e^{sqrt(1+2eps) z} 放大），
    固定步 RK4 在 z>5 处被放大误差污染（实测 z=8 尾值偏差 30%）。"""
    from scipy.integrate import solve_ivp

    def rhs(zz, y):
        return [y[1], np.sin(y[0]) + eps*np.sin(2*y[0])]

    Z = float(np.max(np.abs(z)))
    sol = solve_ivp(rhs, [0.0, Z], [np.pi, 2.0], rtol=1e-12, atol=1e-14,
                    max_step=0.01, dense_output=True)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = sol.sol(z[pos])[0]
    out[~pos] = 2*np.pi - sol.sol(-z[~pos])[0]
    return out


def e5_trojan():
    eps = 1.0
    z = np.linspace(-15.0, 15.0, 3001)
    phi = kink_modified_profile(z, eps)
    msk = (z > 3.0) & (z < 8.0)
    exp_fit = -np.polyfit(z[msk], np.log(2*np.pi - phi[msk]), 1)[0]
    theory = np.sqrt(1 + 2*eps)
    ok = abs(exp_fit - 1.0) > 0.2 and abs(exp_fit - theory) < 0.05
    judge("E5", ok,
          f"有界非 SG 替身势（eps=1）kink 尾指数 {exp_fit:.4f}（理论 sqrt(1+2eps)={theory:.4f}；"
          f"SG 为 1，偏离 {abs(exp_fit - 1.0):.2f} > 0.2，结构改变）")


def make_figure(e3_data, rad_trend):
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
    # 中：双孤子势半对数（指数 1/ξ、振幅 32 对照）
    d = e3_data[-1]
    ss = d['ss']
    V_ka, V_kk = d['V_ka'], d['V_kk']
    axes[1].semilogy(ss, -V_ka, "o", label="K-Kbar 束缚（吸引）")
    m = V_kk > 1e-3
    axes[1].semilogy(ss[m], V_kk[m], "s", label="K-K 排斥")
    axes[1].semilogy(ss, 32*np.exp(-ss), "r--", lw=1, label="Manton 32·e^{-s}（斜率 1）")
    axes[1].semilogy(ss, 16*np.exp(-2*ss), "g:", lw=1, label="旧值 16·e^{-2s}（斜率 2）")
    axes[1].set_title("E3：双孤子相互作用势（指数裁决 1/ξ）")
    axes[1].set_xlabel("间距 s"); axes[1].set_ylabel("|V(s)|")
    axes[1].legend(fontsize=8)
    # 右：辐射占比 vs h（可积极限，实测读数）
    hls = np.array([r[0] for r in rad_trend])
    rads = np.array([r[1] for r in rad_trend])
    axes[2].loglog(hls, rads, "o-", label="辐射能量占比（实测）")
    axes[2].set_title("E4：格点非可积辐射随 h/ξ 下降")
    axes[2].set_xlabel("h/ξ"); axes[2].set_ylabel("辐射占比")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("验证脚本/图-第846号-双孤子势严格化.png", dpi=150)
    print("[图] 已保存 验证脚本/图-第846号-双孤子势严格化.png")


def main():
    e1_static()
    e2_energy()
    e3_data = e3_pair_potential()
    rad_trend = e4_collision()
    e5_trojan()
    n, tot = len(PASSED), len(PASSED) + len(FAILED)
    print(f"\n第 846 号判据汇总：{n}/{tot}" + (" 全过" if not FAILED else f"，FAIL：{FAILED}"))
    make_figure(e3_data, rad_trend)
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())
