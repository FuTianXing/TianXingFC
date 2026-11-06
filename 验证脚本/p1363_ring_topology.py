# -*- coding: utf-8 -*-
"""
p1363_ring_topology.py
第 1363 号判据：环上拓扑与非阿贝尔
T1 标量通道的拓扑障碍（周期势写不出恒定力）
T2 同步平移在环上失效（k 量子化 -> 分布冻结）
T3 Bloch 振荡（速度周期与位移有界）
T4 恒定电动势下能量不增长（不做功的拓扑版）
T5 通量的物理性（能谱周期与半量子变形）
T6 持续电流（周期、零点、奇对称）
T7 绕环的能量匹配条件（F*L < 4J）
T8 非阿贝尔路径有序（Wilson loop 与谱）

单位：l_P = t_P = hbar = 1；J = 1/(2m)；带 omega(k) = 2J(1-cos k)
约定：Peierls 相位 e^{-iA} 作用在右跃迁
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HBAR = 1.0
RES = {}


def rel(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = float(np.max(np.abs(a - b)))
    s = max(float(np.max(np.abs(b))), 1e-300)
    return d / s


def absmax(a):
    return float(np.max(np.abs(np.asarray(a, dtype=float))))


def rec(key, **kw):
    RES[key] = kw
    print("[" + key + "] " + " ".join(
        "%s=%s" % (k, ("%.6e" % v) if isinstance(v, float) else v)
        for k, v in kw.items()))


# ---------------------------------------------------------------- 基础算符
def hop(psi, A, J):
    """紧束缚跃迁项（含 Peierls 相位）。"""
    ph = np.exp(-1j * A)
    return -J * (ph * np.roll(psi, -1) + np.conj(ph) * np.roll(psi, 1))


def vel_exp(psi, A, J):
    """速度期望：2J Im sum conj(psi_n) e^{-iA} psi_{n+1}。"""
    ph = np.exp(-1j * A)
    s = np.sum(np.conj(psi) * ph * np.roll(psi, -1))
    return float(2.0 * J * np.imag(s))


def energy_exp(psi, A, J, V=None):
    """H(A) 的期望（不含 hbar 因子）。"""
    e = float(np.real(np.sum(np.conj(psi) * hop(psi, A, J))))
    if V is not None:
        e += float(np.real(np.sum(np.abs(psi) ** 2 * V)))
    return e


def evolve(psi0, A_of_t, J, dt, nsteps, every=1, V=None):
    """RK4，H 显含时（A(t) 用中点值）。返回 [(t, psi)] 采样。"""
    psi = np.asarray(psi0, dtype=complex).copy()
    t = 0.0
    out = [(0.0, psi.copy())]
    for s in range(nsteps):
        Am = A_of_t(t + 0.5 * dt)

        def Hp(p):
            o = hop(p, Am, J)
            if V is not None:
                o = o + V * p
            return o

        k1 = -1j * Hp(psi)
        k2 = -1j * Hp(psi + 0.5 * dt * k1)
        k3 = -1j * Hp(psi + 0.5 * dt * k2)
        k4 = -1j * Hp(psi + dt * k3)
        psi = psi + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t += dt
        if (s + 1) % every == 0:
            out.append((t, psi.copy()))
    return out


def packet_ring(N, x0, k0, sigma):
    n = np.arange(N)
    dn = n - x0
    dn = (dn + N / 2.0) % N - N / 2.0
    psi = np.exp(-0.5 * (dn / sigma) ** 2) * np.exp(1j * k0 * n)
    return psi / np.linalg.norm(psi)


def kspec(psi):
    """返回 (k_j, |psi~(k)|^2)，k_j 在 [-pi, pi)。"""
    N = len(psi)
    ft = np.fft.fftshift(np.fft.fft(psi)) / np.sqrt(N)
    k = 2.0 * np.pi * (np.arange(N) - N // 2) / N
    return k, np.abs(ft) ** 2


def unwrap_phase(psi, N):
    """波包质心的展开相位（单位：圈）。"""
    n = np.arange(N)
    z = np.sum(np.abs(psi) ** 2 * np.exp(2j * np.pi * n / N))
    return float(np.angle(z) / (2.0 * np.pi))


def total_winding(phases):
    ph = np.asarray(phases, dtype=float)
    return float(np.sum(np.diff(ph)))


# ---------------------------------------------------------------- T1
def t1(N=256, F=0.3):
    """周期标量势的梯度场在环上恒为零均值；恒定力的最小二乘拟合残差为 F*sqrt(N)。"""
    D = np.zeros((N, N))
    for n in range(N):
        D[n, (n + 1) % N] += 0.5
        D[n, (n - 1) % N] -= 0.5
    f_const = F * np.ones(N)
    Vc, *_ = np.linalg.lstsq(D, f_const, rcond=None)
    res_const = float(np.linalg.norm(D @ Vc - f_const))
    an_const = F * np.sqrt(N)

    m = np.arange(N)
    f_zm = F * np.cos(2.0 * np.pi * m / N)
    Vz, *_ = np.linalg.lstsq(D, f_zm, rcond=None)
    res_zm = float(np.linalg.norm(D @ Vz - f_zm))
    nz_zm = float(np.linalg.norm(f_zm))

    # 缝合：V = -F(n - N/2) 在环上跳跃 FL
    V_seam = -F * (m - N / 2.0)
    jump = float(abs(V_seam[0] - V_seam[-1]))

    rec("T1", res_const_rel=res_const / an_const,
        res_zm_rel=res_zm / nz_zm, jump_over_FL=jump / (F * N),
        eff_const=res_const / an_const, eff_zm=res_zm / nz_zm,
        note="恒定力拟合效率0，零均值力拟合效率1", F=F, N=N)
    return dict(res_const=res_const, an_const=an_const, res_zm=res_zm,
                nz_zm=nz_zm, jump=jump, FL=F * N)


# ---------------------------------------------------------------- T2 / T3 / T4
def t234(N=256, m=1.0, F=0.1, dt=0.01, nT=2.0, sigma=10.0, Nbox=1024):
    """环上均匀 A(t) 与开盒 V=-Fx 的对照。"""
    J = 1.0 / (2.0 * m)
    TB = 2.0 * np.pi / F
    T = nT * TB
    nsteps = int(round(T / dt))
    every = max(1, nsteps // 1200)

    # --- 环：均匀含时矢势 ---
    psi0 = packet_ring(N, N // 2, 0.0, sigma)
    A_of_t = lambda t: -F * t
    traj = evolve(psi0, A_of_t, J, dt, nsteps, every=every)
    t_arr = np.array([r[0] for r in traj])

    k0, p0 = kspec(traj[0][1])
    dk_ring = 0.0
    v_ring = []
    e_ring = []
    for (t, p) in traj:
        _, pk = kspec(p)
        dk_ring = max(dk_ring, absmax(pk - p0))
        A = -F * t
        v_ring.append(vel_exp(p, A, J))
        e_ring.append(energy_exp(p, A, J))
    v_ring = np.array(v_ring)
    e_ring = np.array(e_ring)

    # 解析：v = 2J sin(k0 + Ft)，E = -2J cos(k0+Ft)（energy_exp 不含常数项）
    v_an = 2.0 * J * np.sin(0.0 + F * t_arr)
    e_an = -2.0 * J * np.cos(0.0 + F * t_arr)
    dv = absmax(v_ring - v_an) / max(absmax(v_an), 1e-30)
    de = absmax(e_ring - e_an) / max(absmax(e_an), 1e-30)

    # 位移有界：峰峰对 2/(mF)
    n_arr = np.arange(N)
    x_ring = []
    for (t, p) in traj:
        w = np.abs(p) ** 2
        xr = np.sum(w * (n_arr - N // 2))
        x_ring.append(float(xr))
    x_ring = np.array(x_ring)
    pp = float(x_ring.max() - x_ring.min())
    pp_an = 2.0 / (m * F)

    # 周期：v 的零穿越间隔（半周期）
    sgn = np.sign(v_ring)
    zc = []
    for i in range(1, len(v_ring)):
        if sgn[i] != 0 and sgn[i - 1] != 0 and sgn[i] != sgn[i - 1]:
            zc.append(0.5 * (t_arr[i] + t_arr[i - 1]))
    half_period = float(np.mean(np.diff(zc))) if len(zc) > 2 else float("nan")
    half_an = np.pi / F

    # --- 开盒：V = -F x，时长取 Ft = 1.0（避免 k 折叠与相位回绕）---
    nbox = np.arange(Nbox)
    xbox = nbox - Nbox // 2
    V = -F * xbox
    T_open = 1.0 / F
    dtb = dt * 0.5
    nb = int(round(T_open / dtb))
    psi_b = packet_ring(Nbox, Nbox // 2, 0.0, 20.0)
    traj_b = evolve(psi_b, lambda t: 0.0, J, dtb, nb,
                    every=max(1, nb // 60), V=V)
    kb, pb0 = kspec(traj_b[0][1])
    kb0 = float(np.sum(kb * pb0))
    kbT = kb0
    xb_T = 0.0
    xb_hist = []
    e_b = []
    for (t, p) in traj_b:
        _, pk = kspec(p)
        kbT = float(np.sum(kb * pk))
        w = np.abs(p) ** 2
        xb_T = float(np.sum(w * xbox))
        xb_hist.append(xb_T)
        e_b.append(energy_exp(p, 0.0, J, V=None))
    Ftx = F * traj_b[-1][0]
    dk_open = abs(kbT - (kb0 + Ftx))
    e_b = np.array(e_b)
    e_growth = float(e_b[-1] - e_b[0])
    de_open = float(abs(e_growth - F * (xb_T - xb_hist[0])))

    rec("T2", freeze_ring=dk_ring, shift_open=dk_open,
        target=Ftx, note="环上k分布冻结；开盒中心平移Ft")
    rec("T3", v_err=dv, period_rel=rel(half_period, half_an),
        pp_rel=rel(pp, pp_an), pp=pp, pp_an=pp_an,
        note="Bloch振荡：速度解析、半周期pi/F、位移峰峰2/(mF)")
    rec("T4", e_err_ring=de, e_ring_pp=float(e_ring.max() - e_ring.min()),
        e_band=4.0 * J, e_growth_open=e_growth, de_open=de_open,
        note="环上能量振荡有界；开盒动能增长且对 F*dx 守恒")
    return dict(t=t_arr, v=v_ring, v_an=v_an, e=e_ring, e_an=e_an,
                x=x_ring, dk_ring=dk_ring, dv=dv, half_period=half_period,
                half_an=half_an, pp=pp, pp_an=pp_an, dk_open=dk_open,
                e_b=e_b, e_growth=e_growth, de_open=de_open)


# ---------------------------------------------------------------- T5
def t5(Ns=(128, 256, 512), m=1.0,
       phis=(0.0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi)):
    """通量的物理性：能谱在 2pi 通量下重排复原；半量子处变形，变形幅度
    随 N 以 2 sin(pi/2N) ~ pi/N 收缩（连续极限下变形消失，通量只在离散环上可读）。"""
    J = 1.0 / (2.0 * m)
    N = Ns[0]
    j = np.arange(N)

    def spec(Phi, Nn=N):
        A = Phi / Nn
        jj = np.arange(Nn)
        return np.sort(2.0 * J * (1.0 - np.cos(2.0 * np.pi * jj / Nn - A)))

    s0 = spec(0.0)
    s2 = spec(2.0 * np.pi)
    sp = spec(np.pi)
    per = absmax(s2 - s0) / (4.0 * J)
    half = absmax(sp - s0) / (4.0 * J)
    an_half = absmax(np.cos(2.0 * np.pi * j / N) -
                     np.cos(2.0 * np.pi * j / N - np.pi / N)) / 2.0
    scaling = []
    for Nn in Ns:
        jj = np.arange(Nn)
        a0 = np.sort(2.0 * J * (1.0 - np.cos(2.0 * np.pi * jj / Nn)))
        ap = np.sort(2.0 * J * (1.0 - np.cos(2.0 * np.pi * jj / Nn - np.pi / Nn)))
        scaling.append(dict(N=Nn, d=absmax(ap - a0),
                            an=2.0 * J * 2.0 * np.sin(np.pi / (2.0 * Nn))))
    scale_rel = max(abs(s["d"] - s["an"]) / s["an"] for s in scaling)
    rec("T5", period_rel=per, halfquant_rel=rel(half, an_half),
        halfquant=half, halfquant_an=an_half, scale_rel=scale_rel,
        scaling=[(s["N"], float(s["d"])) for s in scaling],
        note="2pi通量重排复原；半量子变形按 2sin(pi/2N) 随 N 收缩")
    return dict(spectra=[spec(p) for p in phis], per=per,
                half=half, an_half=an_half, scaling=scaling)


# ---------------------------------------------------------------- T6
def t6(Ns=(256, 512, 1024), m=1.0, nphi=201):
    """持续电流。核心读数是 1/N 标度：单带半满的 I(pi/2) 正比于 1/N，
    故热力学极限的持续电流为零；I(0)=0、周期 2pi、奇对称是结构读数。
    读数避开 Phi=pi 的能隙闭合简并点。"""
    J = 1.0 / (2.0 * m)

    def current(Phi, N):
        j = np.arange(N)
        k = 2.0 * np.pi * j / N
        A = Phi / N
        th = (k - A + np.pi) % (2.0 * np.pi) - np.pi
        v = 2.0 * J * np.sin(th)
        occ = np.abs(th) <= 0.5 * np.pi + 1e-12
        return float(np.sum(v[occ]) / N)

    N = Ns[0]
    phis = np.linspace(0.0, 2.0 * np.pi, nphi)
    cur = np.array([current(p, N) for p in phis])
    I0 = current(0.0, N)
    Iq = current(0.5 * np.pi, N)
    I3q = current(1.5 * np.pi, N)
    scale = [float(Nn * current(0.5 * np.pi, Nn)) for Nn in Ns]
    per = abs(current(2.0 * np.pi, N) - I0) / max(abs(Iq), 1e-30)
    odd_rel = rel(I3q, -Iq)
    scale_rel = max(abs(s - 0.5) for s in scale) / 0.5
    rec("T6", I0=I0, Iq=Iq, scale=scale, scale_rel=scale_rel,
        odd_rel=odd_rel, period_rel=per,
        Imax=float(cur.max()), Imin=float(cur.min()),
        note="I(0)=0、周期2pi、奇对称；N*I(pi/2)=0.5 即 1/N 标度")
    return dict(phis=phis, cur=cur, I0=I0, Iq=Iq, scale=scale,
                odd_rel=odd_rel, period_rel=per, scale_rel=scale_rel)


# ---------------------------------------------------------------- T7
def t7(N=256, Fs=(0.005, 0.02), Js=(0.5, 1.0), dt=0.05):
    """环上恒定力的位移上界 = min(4J/F, L)：
    Bloch 幅度与周长取小，两者都不会放过粒子的持续加速。"""
    m_arr = np.arange(N)
    out = {}
    for J in Js:
        for F in Fs:
            V = -F * m_arr
            # 初态远离缝合（缝合在 n=N-1 -> 0），否则波包横跨势跳变被撕裂
            psi0 = packet_ring(N, N // 4, 0.0, 8.0)
            T = 1.05 * np.pi / F
            nsteps = int(round(T / dt))
            every = max(1, nsteps // 400)
            traj = evolve(psi0, lambda t: 0.0, J, dt, nsteps, every=every, V=V)
            ph = np.array([unwrap_phase(p, N) for (t, p) in traj])
            # 相位单位是圈：先乘 2pi 再 unwrap（np.unwrap 的折回恒按 2pi）
            ph_u = np.unwrap(2.0 * np.pi * ph) / (2.0 * np.pi)
            wmax = float(np.max(ph_u - ph_u[0]))
            # 位移取两界之小：Bloch 幅度 4J/F，与起点到缝合的距离 L-x0
            pred = min(4.0 * J / F, 0.75 * N) / N
            out[(J, F)] = dict(wmax=wmax, pred=pred,
                               rel=abs(wmax - pred) / pred)
            print("T7 J=%.2f F=%.4f maxwind=%.3f pred=%.3f rel=%.2e"
                  % (J, F, wmax, pred, out[(J, F)]["rel"]))
    # 未饱和（4J/F < L-x0）：位移定量等于 4J/F；饱和（4J/F > L-x0）：质心停在
    # 缝合前的带内（波包前端先反射并把质心推回，故不到几何边界 L）
    ok = True
    for (J, F), d in out.items():
        if 4.0 * J / F < 0.75 * N:
            ok = ok and (d["rel"] < 5e-2)
        else:
            ok = ok and (0.60 <= d["wmax"] <= 0.78)
    RES["T7"] = {"pass": bool(ok),
                 "detail": {"J%.2f_F%.4f" % (J, F): round(d["wmax"], 4)
                            for (J, F), d in out.items()},
                 "pred": {"J%.2f_F%.4f" % (J, F): round(d["pred"], 4)
                          for (J, F), d in out.items()},
                 "max_rel": max(d["rel"] for d in out.values())}
    print("[T7] pass=%s max_rel=%.2e" % (ok, RES["T7"]["max_rel"]))
    return out


# ---------------------------------------------------------------- T8
def t8(N=64, m=1.0, angles=(np.pi / 256, np.pi / 128, np.pi / 64)):
    """非阿贝尔：均匀相位完全退化（谱与方向无关、等于两套 AB 谱的并）；
    分段非均匀后谱仍对顺序不变（Wilson loop 相似），差别只在 Wilson loop 的相位。"""
    J = 1.0 / (2.0 * m)
    s1 = np.array([[0, 1], [1, 0]], complex)
    s2 = np.array([[0, -1j], [1j, 0]], complex)
    s3 = np.array([[1, 0], [0, -1]], complex)
    smap = {1: s1, 2: s2, 3: s3}

    def uni(A, sig):
        return np.cos(A) * np.eye(2) - 1j * np.sin(A) * smap[sig]

    def build(a_list):
        Hm = np.zeros((2 * N, 2 * N), complex)
        for n in range(N):
            ang, sig = a_list[n % len(a_list)]
            U = uni(ang, sig)
            i1 = ((n + 1) % N) * 2
            i0 = n * 2
            Hm[i1:i1 + 2, i0:i0 + 2] += -J * U
            Hm[i0:i0 + 2, i1:i1 + 2] += -J * U.conj().T
        return 0.5 * (Hm + Hm.conj().T)

    def wilson(a_list):
        W = np.eye(2, dtype=complex)
        for spec in reversed(a_list):
            ang, sig = spec
            W = W @ uni(ang, sig)
        return W

    # --- T8a/T8b：均匀相位的方向无关性与等于两套 AB 谱的并 ---
    A0 = 0.1
    E1 = np.sort(np.linalg.eigvalsh(build([(A0, 1)])))
    E3 = np.sort(np.linalg.eigvalsh(build([(A0, 3)])))
    E2 = np.sort(np.linalg.eigvalsh(build([(A0, 2)])))
    kk = 2.0 * np.pi * np.arange(N) / N
    ab = np.sort(np.concatenate([-2.0 * J * np.cos(kk - A0),
                                 -2.0 * J * np.cos(kk + A0)]))
    dev_dir = max(absmax(E1 - E3), absmax(E2 - E3)) / (4.0 * J)
    dev_ab = absmax(E3 - ab) / (4.0 * J)

    # --- T8c/T8d：分段交换顺序 ---
    rows = []
    for a in angles:
        half = N // 2
        segA = [(a, 1)] * half + [(a, 2)] * half
        segB = [(a, 2)] * half + [(a, 1)] * half
        WA = wilson(segA)
        WB = wilson(segB)
        wdiff = float(np.linalg.norm(WA - WB, "fro"))
        theta = half * a
        an_w = 2.0 * np.sqrt(2.0) * np.sin(theta) ** 2
        imA = float(np.imag(WA[0, 0]))
        imB = float(np.imag(WB[0, 0]))
        EA = np.sort(np.linalg.eigvalsh(build(segA)))
        EB = np.sort(np.linalg.eigvalsh(build(segB)))
        specdiff = absmax(EA - EB) / (4.0 * J)
        rows.append(dict(a=float(a), theta=float(theta), w=wdiff, w_an=an_w,
                         w_rel=rel(wdiff, an_w), spec=specdiff,
                         imA=imA, imB=imB, im_dev=abs(imA - np.sin(theta) ** 2)))
        print("T8 a=%.5f theta=%.4f |W-W'|=%.6f an=%.6f spec=%.3e im=%+.4f/%+.4f"
              % (a, theta, wdiff, an_w, specdiff, imA, imB))
    rec("T8", dev_dir=dev_dir, dev_ab=dev_ab,
        order_spec_max=max(r["spec"] for r in rows),
        w_max_rel=max(r["w_rel"] for r in rows),
        im_max_dev=max(r["im_dev"] for r in rows),
        note="均匀非阿贝尔退化；分段后谱不变、Wilson loop 相位敏感")
    return dict(E1=E1, E3=E3, E2=E2, ab=ab, dev_dir=dev_dir, dev_ab=dev_ab,
                rows=rows)


# ---------------------------------------------------------------- 出图
def figures(d234, d5, d6, d8):
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.6))
    a = ax[0]
    t = d234["t"]
    a.plot(t, d234["v"], "b-", lw=1.4, label="lattice")
    a.plot(t, d234["v_an"], "r--", lw=1.0, label="analytic")
    a.set_xlabel("t")
    a.set_ylabel("v(t)")
    a.set_title("T3 Bloch oscillation")
    a.legend(fontsize=8)

    a = ax[1]
    a.plot(t, d234["e"], "b-", lw=1.2, label="ring: E(A)")
    a.plot(t, d234["e_an"], "r--", lw=0.9)
    a.set_xlabel("t")
    a.set_ylabel("E")
    a.set_title("T4 bounded energy")
    a.legend(fontsize=8)

    a = ax[2]
    a.plot(d234["t"], d234["x"], "b-", lw=1.2)
    a.set_xlabel("t")
    a.set_ylabel("<x>")
    a.set_title("T3 bounded displacement")

    fig.tight_layout()
    fig.savefig("images/p1363_bloch.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.6))
    a = ax[0]
    m0 = d6["phis"] > 1e-9
    a.plot(d6["phis"][m0], d6["cur"][m0], "b-", lw=1.6, label="Phi>0")
    a.plot([0.0], [d6["I0"]], "ko", ms=6, mfc="none", label="Phi=0 (exact 0)")
    a.axhline(0, color="k", lw=0.5)
    a.set_xlabel("Phi")
    a.set_ylabel(r"$I(\Phi)$")
    a.set_title("T6 persistent current, O(1/N)")
    a.legend(fontsize=7)

    a = ax[1]
    inv = [1.0 / s["N"] for s in d5["scaling"]]
    dd = [s["d"] for s in d5["scaling"]]
    aa = [s["an"] for s in d5["scaling"]]
    a.plot(inv, dd, "bo", ms=7, label="numerical")
    a.plot(inv, aa, "r-", lw=1.2, label=r"$2\sin(\pi/2N)$")
    a.set_xlabel("1/N")
    a.set_ylabel(r"$\max\vert E_j(\pi)-E_j(0)\vert$")
    a.set_title("T5 half-quantum deformation")
    a.legend(fontsize=8)

    a = ax[2]
    th = [r["theta"] for r in d8["rows"]]
    ww = [r["w"] for r in d8["rows"]]
    wa = [r["w_an"] for r in d8["rows"]]
    a.plot(th, ww, "bo", ms=7, label="numerical")
    a.plot(th, wa, "r-", lw=1.2, label="2sqrt2 sin^2 theta")
    a.set_xlabel("theta")
    a.set_ylabel("||W-W'||")
    a.set_title("T8 path ordering")
    a.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig("images/p1363_current_nab.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    print("=" * 60)
    d1 = t1()
    d234 = t234()
    d5 = t5()
    d6 = t6()
    d7 = t7()
    d8 = t8()
    figures(d234, d5, d6, d8)

    # 判语
    p = RES
    ok = {}
    ok["T1"] = (p["T1"]["res_zm_rel"] < 1e-12) and (p["T1"]["eff_const"] > 0.999)
    ok["T2"] = (p["T2"]["freeze_ring"] < 1e-10) and (p["T2"]["shift_open"] < 2e-3)
    ok["T3"] = (p["T3"]["v_err"] < 5e-3) and (p["T3"]["period_rel"] < 5e-3) \
        and (p["T3"]["pp_rel"] < 5e-2)
    ok["T4"] = (p["T4"]["e_err_ring"] < 5e-2) and (p["T4"]["e_growth_open"] > 0.2) \
        and (p["T4"]["de_open"] < 1e-2)
    ok["T5"] = (p["T5"]["period_rel"] < 1e-12) and (p["T5"]["halfquant_rel"] < 1e-10)
    ok["T6"] = (abs(p["T6"]["I0"]) < 1e-12) and (p["T6"]["odd_rel"] < 1e-8) \
        and (p["T6"]["period_rel"] < 1e-8) and (p["T6"]["scale_rel"] < 2e-2)
    ok["T7"] = bool(p["T7"]["pass"])
    ok["T8"] = (p["T8"]["dev_dir"] < 1e-12) and (p["T8"]["dev_ab"] < 1e-12) \
        and (p["T8"]["order_spec_max"] < 1e-12) \
        and (p["T8"]["w_max_rel"] < 1e-9) and (p["T8"]["im_max_dev"] < 1e-12)

    print("-" * 60)
    n_ok = 0
    for k in ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"]:
        print("%s: %s" % (k, "PASS" if ok[k] else "FAIL"))
        n_ok += int(ok[k])
    print("TOTAL %d/8" % n_ok)

    RES["summary"] = {"pass": ok, "count": "%d/8" % n_ok}
    os.makedirs("_tools", exist_ok=True)
    with open("_tools/_p1363_results.json", "w", encoding="utf-8") as f:
        json.dump(RES, f, ensure_ascii=False, indent=1, default=str)
    print("saved _tools/_p1363_results.json")


if __name__ == "__main__":
    main()
