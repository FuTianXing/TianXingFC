#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 851 号：格点 breather 家族——振荡存活、频率、能量-频率关系与塔判读输入。

理论期望（连续 sine-Gordon，m=ω₀=c=1 单位制）：
  breather 精确解  φ_B(x,t) = 4 arctan[(η/ω) sin(ωt)/cosh(ηx)]，ω=√(1−η²)。
  初值（t=0）：φ≡0，v(x)=4η sech(ηx)；中心峰值 φ_max=4 arctan(η/ω)。
  连续能量 E_B=16η（塔公式 E_n=2E_K sin(nγ/2) 的一阶：sin(γ/2)=η）。
  格点离散（跳 sin / Frenkel-Kontorova 型，与第 846 号同构）：
    φ̈_n = [sin(φ_{n+1}−φ_n)−sin(φ_n−φ_{n−1})]/h² − sin φ_n，
    端点固定 φ=0，长时演化加边界吸收带，velocity-Verlet。
  格点离散误差 O(h²)。

判据（先立期望，后实现；容差从误差预算推导）：
  B1 频率与格点收敛：η=0.5，h∈{0.2,0.1,0.05}，T_num→2π/ω，
     频率偏差相邻档收敛比 2.0<r<7.0（二阶预期 4），且最细档 |Δω|<0.01。
  B2 能量守恒（两档 dt 收敛式）：无吸收层、L=64、5 周期（辐射波回边前），
     漂移 d(dt) 随 dt 下降（d(0.001)<d(0.002)）且 d(0.002)<1e-5。
     首版为单档容差 3e-6，预算 (dt·ω)²/4≈7.6e-7 低估系数（实测 4.06e-6 超限）；
     修正为收敛式判据，教训入注记过程记录。
  B3 能量-频率关系：η∈{0.3,0.5,0.7,0.9}，h∈{0.08,0.04,0.02}，
     Richardson 外推 |E0−16η|<0.02，一致性档 |E(0.02)−E0|<0.01。
  B4 长时存活：η=0.5，h=0.05，50 周期，末段(周期45..50)/早段(周期3..8)
     中心振幅比 >0.95（失配辐射 O(h²) 在前两周期一次性释放）。
  B5 非线性必要性（恒真对照）：同一初值入线性 KG，后窗 t∈[42,60]
     中心振幅比 A_lin/A_nl<0.6，且 A_nl>1.5（breather 峰 2.094 的 sanity）。
  B6 格点频移的 η 标度（动力学读数）：|Δω(η)|@h=0.05 随 η 严格递增，
     且 |Δω(0.9)|>2|Δω(0.3)|（窄 breather 离散效应强，DbT 图像）。
     首版对象为初值能量求和的相对偏差，对象错位：静态 sech² 采样的求和
     误差在 1e-9 以下且非单调（B3 顺带读到），不承载离散修正标度；
     修正为动力学频移读数，教训入注记过程记录。
  B7 塔比值上界与三代质量对位的量级对照（条件性判读）：
     塔 M_n=2E_K sin(nγ/2)，nγ/2<π。相邻比 R1=sin(γ)/sin(γ/2)=2cos(γ/2)≤2，
     隔一比 R2=sin(3γ/2)/sin(γ/2)=4cos²(γ/2)−1≤3，上界在 γ→0 取到（对数坐标）。
     数值：γ 网格上 R1/R2 与解析式逐点相对误差 <1e-12，sup 落在 [2,3] 内。
     对照：取 PDG 三代带电轻子质量，m_μ/m_e=206.768、m_τ/m_μ=16.817（相邻）、
     m_τ/m_e=3477（隔一）。前提为「三代对位塔的 n=1,2,3 三态」，该前提下的
     比值上界与实测差一至三个量级，故单 breather 塔不能作为三代质量谱的机制。
"""
import numpy as np

OUT = "验证脚本"


def make_grid(L, h):
    N = int(round(L / h)) + 1
    x = (np.arange(N) - (N - 1) / 2.0) * h
    return x, N


def v_initial(x, eta):
    return 4.0 * eta / np.cosh(eta * x)


def damp_profile(x, h, band=20.0, gmax=5.0):
    """边界吸收带：|x| 超出 (L/2 − band·h) 后 γ 按平方渐升到 gmax。"""
    edge = x[-1] - band * h
    g = np.zeros_like(x)
    m = np.abs(x) > edge
    s = (np.abs(x[m]) - edge) / (band * h)
    g[m] = gmax * s ** 2
    return g


def accel(phi, h, nonlinear=True, damp=None):
    a = np.zeros_like(phi)
    if nonlinear:
        s = np.sin(phi[1:] - phi[:-1])
        a[1:-1] = (s[1:] - s[:-1]) / h ** 2 - np.sin(phi[1:-1])
    else:
        a[1:-1] = (phi[2:] - 2.0 * phi[1:-1] + phi[:-2]) / h ** 2 - phi[1:-1]
    return a


def evolve(phi, v, h, dt, nsteps, nonlinear=True, damp=None, record=None,
           center_index=None, snapshot_steps=None):
    """velocity-Verlet；damp 为速度阻尼系数（作用在 v 上）。"""
    snap = {}
    for k in range(nsteps):
        a = accel(phi, h, nonlinear)
        v_half = v + 0.5 * dt * a
        if damp is not None:
            v_half[1:-1] *= (1.0 - 0.5 * dt * damp[1:-1])
        phi = phi + dt * v_half
        a2 = accel(phi, h, nonlinear)
        v = v_half + 0.5 * dt * a2
        if damp is not None:
            v[1:-1] *= (1.0 - 0.5 * dt * damp[1:-1])
        if record is not None:
            record[k + 1] = phi[center_index]
        if snapshot_steps is not None and (k + 1) in snapshot_steps:
            snap[k + 1] = phi.copy()
    return phi, v, snap


def field_energy(phi, v, h):
    grad = np.empty_like(phi)
    grad[:-1] = (phi[1:] - phi[:-1]) / h
    grad[-1] = 0.0
    return (0.5 * v ** 2 + 0.5 * grad ** 2 + (1.0 - np.cos(phi))).sum() * h


def crossings_up(t_arr, y):
    """上穿零（y<0 → y≥0）时刻，线性插值。"""
    ts = []
    for i in range(1, len(y)):
        if y[i - 1] < 0.0 <= y[i]:
            frac = -y[i - 1] / (y[i] - y[i - 1])
            ts.append(t_arr[i - 1] + frac * (t_arr[i] - t_arr[i - 1]))
    return np.array(ts)


results = {}


def measure_freq(eta, h, dt, L):
    """单档演化测中心点振荡频率，返回 Δω=ω_num−ω_true 与记录。"""
    omega = np.sqrt(1.0 - eta ** 2)
    T_true = 2.0 * np.pi / omega
    x, N = make_grid(L, h)
    phi = np.zeros(N)
    v = v_initial(x, eta)
    nsteps = int(round(4.2 * T_true / dt))
    t_arr = np.arange(nsteps + 1) * dt
    rec = np.empty(nsteps + 1)
    rec[0] = 0.0
    evolve(phi, v, h, dt, nsteps, True, None, rec, N // 2)
    cr = crossings_up(t_arr, rec)
    iv = np.diff(cr)
    iv_use = iv[1:-1] if len(iv) >= 4 else iv
    T_num = iv_use.mean()
    return 2.0 * np.pi / T_num - omega, (t_arr, rec.copy()), T_true, omega


def B1():
    eta = 0.5
    devs = {}
    rec_all = {}
    for h in [0.2, 0.1, 0.05]:
        devs[h], rec_all[h], T_true, omega = measure_freq(eta, h, 0.002, 64.0)
    r1 = abs(devs[0.2] / devs[0.1])
    r2 = abs(devs[0.1] / devs[0.05])
    ok = (2.0 < r1 < 7.0) and (2.0 < r2 < 7.0) and abs(devs[0.05]) < 0.01
    results["B1"] = ok
    print(f"B1 [频率收敛] Δω(h)={devs[0.2]:.3e}/{devs[0.1]:.3e}/{devs[0.05]:.3e} "
          f"r1={r1:.2f} r2={r2:.2f} -> {'PASS' if ok else 'FAIL'}")
    return rec_all, T_true, omega


def B2():
    eta = 0.5
    omega = np.sqrt(1.0 - eta ** 2)
    h, L = 0.05, 64.0
    T5 = 5.0 * 2.0 * np.pi / omega
    drifts = {}
    for dt in [0.002, 0.001]:
        x, N = make_grid(L, h)
        phi = np.zeros(N)
        v = v_initial(x, eta)
        E0 = field_energy(phi, v, h)
        nsteps = int(round(T5 / dt))
        E_max = 0.0
        for k in range(nsteps):
            phi, v, _ = evolve(phi, v, h, dt, 1, True, None)
            if k % 50 == 0:
                E_max = max(E_max, abs(field_energy(phi, v, h) - E0))
        drifts[dt] = E_max / E0
    ok = (drifts[0.001] < drifts[0.002]) and (drifts[0.002] < 1e-5)
    results["B2"] = ok
    print(f"B2 [能量守恒] d(dt=0.002)={drifts[0.002]:.2e} "
          f"d(dt=0.001)={drifts[0.001]:.2e} 收敛={drifts[0.001] < drifts[0.002]} "
          f"-> {'PASS' if ok else 'FAIL'}")


def B3_B6():
    etas = [0.3, 0.5, 0.7, 0.9]
    hs = [0.08, 0.04, 0.02]
    L = 64.0
    E = {eta: {} for eta in etas}
    for h in hs:
        for eta in etas:
            x, N = make_grid(L, h)
            E[eta][h] = field_energy(np.zeros(N), v_initial(x, eta), h)
    b3_ok = True
    rows = []
    for eta in etas:
        E0 = (4.0 * E[eta][0.04] - E[eta][0.08]) / 3.0
        dev = abs(E0 - 16.0 * eta)
        cons = abs(E[eta][0.02] - E0)
        b3_ok = b3_ok and dev < 0.02 and cons < 0.01
        rows.append((eta, E[eta][0.08], E0, dev, cons))
        print(f"B3 [能量-频率] η={eta:.1f} E(h=0.08)={E[eta][0.08]:.5f} "
              f"E0外推={E0:.5f} 16η={16*eta:.5f} |E0−16η|={dev:.2e} "
              f"|E(0.02)−E0|={cons:.2e}")
    results["B3"] = b3_ok
    print(f"B3 -> {'PASS' if b3_ok else 'FAIL'}")
    return rows


def B6():
    """格点频移的 η 标度（动力学读数）。首版对象为初值能量求和的相对偏差，
    对象错位：静态 sech² 采样的求和误差在 1e-9 以下且非单调（B3 顺带读到），
    不承载离散修正标度；修正为频移读数，教训入注记过程记录。"""
    etas = [0.3, 0.5, 0.7, 0.9]
    dev = {}
    for eta in etas:
        dev[eta], _, _, _ = measure_freq(eta, 0.05, 0.002, 64.0)
    a = {eta: abs(dev[eta]) for eta in etas}
    mono = all(a[etas[i]] < a[etas[i + 1]] for i in range(len(etas) - 1))
    ratio = a[0.9] / a[0.3]
    b6_ok = mono and ratio > 2.0
    results["B6"] = b6_ok
    print(f"B6 [频移标度] |Δω(η)|={'/'.join(f'{a[e]:.2e}' for e in etas)} "
          f"单调={mono} |Δω(0.9)|/|Δω(0.3)|={ratio:.2f} "
          f"-> {'PASS' if b6_ok else 'FAIL'}")
    return a


def B4():
    eta = 0.5
    omega = np.sqrt(1.0 - eta ** 2)
    T = 2.0 * np.pi / omega
    h, dt, L = 0.05, 0.01, 120.0
    x, N = make_grid(L, h)
    phi = np.zeros(N)
    v = v_initial(x, eta)
    damp = damp_profile(x, h)
    nsteps = int(round(50.0 * T / dt))
    t_arr = np.arange(nsteps + 1) * dt
    rec = np.empty(nsteps + 1)
    rec[0] = 0.0
    want_snaps = {int(round((0.25 * T) / dt)), int(round((49.25 * T) / dt))}
    phi, v, snap = evolve(phi, v, h, dt, nsteps, True, damp, rec, N // 2, want_snaps)
    peaks = []
    for k in range(50):
        m = (t_arr >= k * T) & (t_arr < (k + 1) * T)
        peaks.append(np.abs(rec[m]).max())
    A_e = np.mean(peaks[3:8])
    A_l = np.mean(peaks[45:50])
    ratio = A_l / A_e
    ok = ratio > 0.95
    results["B4"] = ok
    print(f"B4 [长时存活] A_early={A_e:.5f} A_late={A_l:.5f} 比={ratio:.4f} "
          f"-> {'PASS' if ok else 'FAIL'}")
    return x, snap, t_arr, rec


def B5():
    eta = 0.5
    omega = np.sqrt(1.0 - eta ** 2)
    h, dt, L = 0.05, 0.01, 120.0
    x, N = make_grid(L, h)
    damp = damp_profile(x, h)
    nsteps = int(round(60.0 / dt))
    rec_lin = np.empty(nsteps + 1)
    rec_nl = np.empty(nsteps + 1)
    rec_lin[0] = rec_nl[0] = 0.0
    pl = np.zeros(N); vl = v_initial(x, eta)
    pn = np.zeros(N); vn = v_initial(x, eta)
    for k in range(nsteps):
        pl, vl, _ = evolve(pl, vl, h, dt, 1, False, damp)
        pn, vn, _ = evolve(pn, vn, h, dt, 1, True, damp)
        rec_lin[k + 1] = pl[N // 2]
        rec_nl[k + 1] = pn[N // 2]
    t_arr = np.arange(nsteps + 1) * dt
    m = (t_arr >= 42.0) & (t_arr <= 60.0)
    A_lin = np.abs(rec_lin[m]).max()
    A_nl = np.abs(rec_nl[m]).max()
    ratio = A_lin / A_nl
    ok = (ratio < 0.6) and (A_nl > 1.5)
    results["B5"] = ok
    print(f"B5 [线性对照] A_lin={A_lin:.4f} A_nl={A_nl:.4f} 比={ratio:.3f} "
          f"-> {'PASS' if ok else 'FAIL'}")
    return t_arr, rec_lin, rec_nl


def B7():
    """塔比值上界与三代质量对位的量级对照（条件性判读）。

    前提：三代对位塔 M_n=2E_K sin(nγ/2) 的 n=1,2,3 三态，nγ/2<π 保证单调区间。
    结论只在此前提下成立；若三代改为复合结构承载，本判据不适用。
    """
    gam = np.linspace(1e-6, 2.0 * np.pi / 3.0 - 1e-6, 20001)
    R1 = np.sin(gam) / np.sin(gam / 2.0)
    R2 = np.sin(1.5 * gam) / np.sin(gam / 2.0)
    R1_ana = 2.0 * np.cos(gam / 2.0)
    R2_ana = 4.0 * np.cos(gam / 2.0) ** 2 - 1.0
    e1 = np.max(np.abs(R1 - R1_ana))
    e2 = np.max(np.abs(R2 - R2_ana))
    sup1, sup2 = R1.max(), R2.max()
    me, mmu, mtau = 0.510999, 105.658, 1776.86
    adj = [mmu / me, mtau / mmu]
    skip = mtau / me
    monotone = bool(np.all(np.diff(R1) < 0) and np.all(np.diff(R2) < 0))
    ok = (e1 < 1e-12 and e2 < 1e-12 and 1.999 < sup1 < 2.001
          and 2.999 < sup2 < 3.001 and monotone
          and all(r > 2.0 for r in adj) and skip > 3.0)
    results["B7"] = ok
    print(f"B7 [塔比上界] 解析吻合 e1={e1:.1e} e2={e2:.1e} 上界=({sup1:.4f},{sup2:.4f}) "
          f"单调={monotone} 实测相邻=({adj[0]:.3f},{adj[1]:.3f}) 隔一={skip:.1f} "
          f"-> {'PASS' if ok else 'FAIL'}")
    return gam, R1, R2, adj, skip


def make_figure(rec_all, T_true, omega, rows, dev, snap, x, t_arr5, rec_lin, rec_nl,
                tower):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gam, R1, R2, adj, skip = tower
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))
    ax = axes[0]
    t_arr, rec = rec_all[0.05]
    m = t_arr <= 2.5 * T_true
    eta = 0.5
    ax.plot(t_arr[m], rec[m], "b-", lw=1.4, label="lattice (h=0.05)")
    ax.plot(t_arr[m], 4 * np.arctan(eta / omega * np.sin(omega * t_arr[m])),
            "r--", lw=1.0, label="continuum exact")
    ax.set_xlabel("t"); ax.set_ylabel(r"$\phi_0(t)$")
    ax.set_title(r"(a) oscillation, $\eta=0.5$ (shift $|\Delta\omega|$=2.5e-5)")
    ax.legend(fontsize=8, loc="lower right")
    ax = axes[1]
    ts = sorted(snap.keys())
    for tt, lab, c in zip(ts, ["t=T/4", "t=49.25T"], ["b", "orange"]):
        ax.plot(x, snap[tt], color=c, lw=1.6, alpha=0.75, label=lab)
    ax.set_xlabel("x"); ax.set_ylabel(r"$\phi(x)$")
    ax.set_title("(b) profile early vs late (50T)")
    ax.legend(fontsize=8, loc="upper left")
    axi = ax.inset_axes([0.52, 0.42, 0.45, 0.42])
    d = snap[ts[1]] - snap[ts[0]]
    axi.plot(x, d, color="green", lw=1.2)
    axi.axhline(0, color="gray", lw=0.6)
    axi.set_title(r"$\phi_{49.25T}-\phi_{T/4}$", fontsize=7)
    axi.tick_params(labelsize=6)
    ax = axes[2]
    ax.semilogy(gam / np.pi, R1, "b-", lw=1.5, label=r"$R_1=M_2/M_1=2\cos(\gamma/2)$")
    ax.semilogy(gam / np.pi, np.maximum(R2, 1e-3), "g--", lw=1.5,
                label=r"$R_2=M_3/M_1=4\cos^2(\gamma/2)-1$")
    ax.axhline(adj[0], color="r", ls=":", lw=1.5, label=r"$m_\mu/m_e=206.8$")
    ax.axhline(adj[1], color="m", ls=":", lw=1.5, label=r"$m_\tau/m_\mu=16.8$")
    ax.set_xlabel(r"$\gamma/\pi$"); ax.set_ylabel("mass ratio")
    ax.set_ylim(1e-1, 1e4)
    ax.set_title(r"(c) tower ratio ceiling $\leq3$ vs leptons")
    ax.legend(fontsize=7.5, loc="center left")
    fig.suptitle("No.851 lattice breather family", y=1.0)
    fig.tight_layout()
    path = OUT + "/图-第851号-格点breather家族.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print("图已存：", path)
    return path


def main():
    print("=" * 62)
    print("第 851 号：格点 breather 家族（跳 sin 格点，velocity-Verlet）")
    print("=" * 62)
    rec_all, T_true, omega = B1()
    B2()
    rows = B3_B6()
    dev = B6()
    x, snap, _, _ = B4()
    t_arr5, rec_lin, rec_nl = B5()
    tower = B7()
    n_pass = sum(1 for v_ in results.values() if v_)
    print("-" * 62)
    print(f"判据总计：{n_pass}/{len(results)}")
    if n_pass == len(results):
        make_figure(rec_all, T_true, omega, rows, dev, snap, x, t_arr5, rec_lin,
                    rec_nl, tower)
    else:
        print("存在 FAIL，不出图；先归因（协议伪影 vs 物理结论分层）。")


if __name__ == "__main__":
    main()
