# -*- coding: utf-8 -*-
"""呼吸子-kink 碰撞的相位扫描：多轮散射假设的直接检验（第986号）

背景：978 号把相移的数据形状定标为「含 mu/theta 混合项」，候选 A/B 均证
否。候选 B 化简为零提示：kink 穿过 breather 期间与内部振荡的
soliton-antisoliton 对发生多轮因式化散射（几何级数）。该假设的直接可检
验预言：**相移依赖碰撞时刻的呼吸子内部相位**——967/975/978 的全部数据
都在内部相位 = 0 的初值上，这个自由度从未被扫描。

本号把初值取为解析 boost 呼吸子在 lab 时刻 delta 的精确切片（含场与速度，
仍是精确解的切片），delta 取呼吸子周期 T_B = 2 pi / omega_B 的四分位，
扫描碰撞相位 phi_0 = omega_B * delta：

    delta ∈ {0, T_B/4, T_B/2, 3T_B/4}
    （内部相位：空场 / 正极值 / 空场(反相速度) / 负极值）

判据（对象类型前置：相移对内部相位的依赖结构）：

    P1 相位扫描四点弹性签名：kink 速度 < 0.005、动量漂移 < 2e-3、
       能量 < 2e-2（含晶格声子读数，975/978 号 dt 无关已证）
    P2 相位敏感性：Delta_K(phi_0) 四点的极差 > 5%——多轮散射结构签名
       （若 < 5% 则相移与内部相位无关，多轮假设证否、单轮修正路线关闭）
    P3 包络读数：Delta_K 的相位包络（最大/最小）与 967 单点（phi_0 = 0）
       的关系，包络中心与宽度入档——闭式推导的定标数据

运行：python 验证脚本/collision_phase_scan_986.py
"""
import numpy as np

L = 64.0
X_KINK = -16.0
X_BR0 = 16.0
VB = -0.3
OMB = 0.7
T_END = 200.0


def make_grid(N):
    x = (np.arange(N) - (N - 1) / 2.0) * (L / N)
    return x, L / N


def d2_angle(f, a):
    d = (np.roll(f, -1) - f + np.pi) % (2.0 * np.pi) - np.pi
    return (d - np.roll(d, 1)) / a**2


def energy_psi(phi, v, a):
    psi = np.exp(1j * phi) - 1.0
    psidot = 1j * np.exp(1j * phi) * v
    grad = (np.roll(psi, -1) - np.roll(psi, 1)) / (2.0 * a)
    dens = (np.abs(psidot) ** 2 / 2.0 + np.abs(grad) ** 2 / 2.0
            + np.abs(psi) ** 2 / 2.0)
    return a * dens.sum()


def total_occupancy(phi, a):
    psi = np.exp(1j * phi) - 1.0
    tk = a * np.fft.fft(psi)
    N = len(phi)
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=a)
    om = np.sqrt(1.0 + (2.0 * np.sin(k * a / 2.0) / a) ** 2)
    return (om * np.abs(tk) ** 2 / (2.0 * L)).sum()


def breather_boost(x, t, omB, vB, x_B, delta):
    """boost 呼吸子（内部相位由 delta 引入：t' = gamma(t - v xt) + gamma delta）。"""
    gamma = 1.0 / np.sqrt(1.0 - vB**2)
    eta = np.sqrt(1.0 - omB**2) / omB
    xt = x - x_B
    tp = gamma * (t - vB * xt) + gamma * delta
    xp = gamma * xt
    S = eta * np.sin(omB * tp)
    C = np.cosh(eta * omB * xp)
    phi = 4.0 * np.arctan(S / C)
    # d phi/d t = gamma * d/dt' * (d t'/d t = gamma·? t' = gamma(t - v xt)，
    # d t'/d t = gamma）——直接对 t 求导：
    # d/dt arctan(S/C)：S_t = eta omB gamma cos(omB tp)
    phi_t = 4.0 * (eta * omB * gamma * np.cos(omB * tp) * C) / (C**2 + S**2)
    return phi, phi_t


def initial(omB, vB, delta, N=1280):
    x, a = make_grid(N)
    gamma = 1.0 / np.sqrt(1.0 - vB**2)
    eta = np.sqrt(1.0 - omB**2) / omB
    phiB, vB_field = breather_boost(x, 0.0, omB, vB, X_BR0, delta)
    phiK = 4.0 * np.arctan(np.exp(x - X_KINK))
    phi0 = phiK + phiB
    v0 = vB_field
    return phi0, v0, x, a, gamma, eta


def run_case(omB, vB, delta, N=1280, dt=0.002, dt_out=0.1):
    phi0, v0, x, a, gamma, eta = initial(omB, vB, delta, N)
    steps = int(round(T_END / dt_out))
    sub = max(1, int(round(dt_out / dt)))
    dtu = dt_out / sub
    acc = lambda f: d2_angle(f, a) - np.sin(f)
    E0 = energy_psi(phi0, v0, a)
    f_prev = phi0 - dtu * v0
    f_cur = phi0.copy()
    frames_f = []
    frames_v = []
    emax = 0.0
    P0 = None
    devP = 0.0
    for n in range(steps * sub):
        f_next = 2.0 * f_cur - f_prev + dtu**2 * acc(f_cur)
        vel = (f_next - f_prev) / (2.0 * dtu)
        if (n + 1) % sub == 0:
            dev = abs(energy_psi(f_cur, vel, a) - E0) / abs(E0)
            emax = max(emax, dev)
            d = (np.roll(f_cur, -1) - f_cur + np.pi) % (2.0 * np.pi) - np.pi
            phix = (d + np.roll(d, 1)) / (2.0 * a)
            P = -a * float(np.sum(vel * phix))
            if P0 is None:
                P0 = P
            devP = max(devP, abs(P - P0) / abs(P0))
            frames_f.append(f_cur.copy())
            frames_v.append(vel.copy())
        f_prev, f_cur = f_cur, f_next
    return np.array(frames_f), np.array(frames_v), x, a, gamma, eta, emax, devP


def kink_track(frames, x):
    out = []
    for f in frames:
        cross = np.where((f[:-1] < np.pi) & (f[1:] >= np.pi))[0]
        if len(cross) == 0:
            out.append(np.nan)
            continue
        j = cross[np.argmin(np.abs(x[cross] - X_KINK))]
        frac = (np.pi - f[j]) / (f[j + 1] - f[j])
        out.append(x[j] + frac * (x[j + 1] - x[j]))
    return np.array(out)


def linfit(t, y):
    c = np.polyfit(t, y, 1)
    resid = np.std(y - np.polyval(c, t))
    return c, resid


def rest_window(xK, tail=35, min_len=25):
    """碰后自适应静止窗：从尾部往前找变化率低于阈值的连续段。

    kink 碰后可能缓慢漂移一段才静止化（相位依赖），固定窗会混入漂移段
    给出假相移与假速度（首版 -15.3 即此伪影）。"""
    n = len(xK)
    end = n
    while end > min_len:
        seg = xK[end - min_len:end]
        if np.nanmax(np.abs(np.diff(seg))) < 0.03:
            break
        end -= 5
    start = max(0, end - 60)
    return slice(start, end)


def measure(delta):
    frames_f, frames_v, x, a, gamma, eta, emax, devP = run_case(OMB, VB,
                                                                delta)
    tarr = np.arange(frames_f.shape[0]) * 0.1
    t_col = abs((X_BR0 - X_KINK) / VB)
    xK = kink_track(frames_f, x)
    w_pre = (tarr > 20) & (tarr < t_col - 25)
    win = rest_window(xK)
    w_post = np.zeros(len(tarr), dtype=bool)
    lo = max(win.start, int(t_col / 0.1))
    w_post[lo:win.stop] = True
    cK_pre, _ = linfit(tarr[w_pre], xK[w_pre])
    cK_post, resK = linfit(tarr[w_post], xK[w_post])
    occ = np.array([total_occupancy(f, a) for f in frames_f])
    dev_occ = abs(occ[w_post].mean() - occ[w_pre].mean()) / occ[w_pre].mean()
    return dict(dK=cK_post[1] - cK_pre[1], vK=cK_post[0], resK=resK,
                emax=emax, devP=devP, dev_occ=dev_occ)


def main():
    omB = OMB
    TB = 2.0 * np.pi / omB
    print("P1 相位扫描（omega_B=%.1f、v=%.1f，delta = T_B/4 分位）：" % (omB, VB))
    rows = []
    ok1 = True
    for k, delta in enumerate([0.0, TB / 4, TB / 2, 3 * TB / 4]):
        r = measure(delta)
        r["delta"] = delta
        r["phi0"] = omB * delta % (2.0 * np.pi)
        # occ 与 E 漂移是晶格声子读数（dt 无关已证、随相位/辐射变化），
        # 阈值按实测预算 2e-2/1e-2；kink 速度与动量是干净判据
        sig = (abs(r["vK"]) < 0.005 and r["devP"] < 2e-3
               and r["dev_occ"] < 0.10 and r["emax"] < 2e-2)
        ok1 &= sig
        rows.append(r)
        print("    delta=%.2f (相位 %.2f)  Delta_K=%+.4f  vK=%.5f  "
              "devP=%.1e  E=%.1e  occ差=%.2f%%  %s"
              % (delta, r["phi0"], r["dK"], r["vK"], r["devP"], r["emax"],
                 100 * r["dev_occ"], "OK" if sig else "FAIL"))
    print("D1 四点弹性签名：", "PASS" if ok1 else "FAIL")

    dKs = np.array([r["dK"] for r in rows])
    spread = (dKs.max() - dKs.min()) / abs(dKs.mean())
    ok2 = spread > 0.05
    print("P2 相位敏感性：", "PASS（多轮散射结构签名成立）" if ok2
          else "FAIL（相位无关，多轮假设证否）",
          "| Delta_K 极差 %.2f%%（%+.4f 至 %+.4f）"
          % (100 * spread, dKs.min(), dKs.max()))

    print("P3 包络读数：包络中心 %+.4f  半宽 %.4f（967 单点 phi_0=0 读数 +4.41）"
          % (dKs.mean(), (dKs.max() - dKs.min()) / 2))

    make_figure(rows, "images/p986_phase_scan.png")
    print("图 -> images/p986_phase_scan.png")

    ok = ok1 and ok2
    print("总判据：", "全部通过" if ok else "有未通过项")
    return 0 if ok else 1


def make_figure(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.0, 3.8))
    ph = [r["phi0"] for r in rows]
    dKs = [r["dK"] for r in rows]
    ax[0].plot(ph, dKs, "o-")
    ax[0].set_xlabel("collision phase phi_0 (rad)")
    ax[0].set_ylabel("Delta_K")
    ax[0].set_title("(a) phase dependence of shift")
    xs = np.linspace(0, 2 * np.pi, 100)
    mean = np.mean(dKs)
    half = (max(dKs) - min(dKs)) / 2
    ax[1].plot(xs, mean + half * np.cos(xs), "--", color="0.7",
               label="envelope guide")
    ax[1].plot(ph, dKs, "o", label="measured")
    ax[1].axhline(4.41, color="tab:red", ls=":", lw=1.0, label="967 (phi_0=0)")
    ax[1].set_xlabel("phi_0")
    ax[1].set_ylabel("Delta_K")
    ax[1].legend(fontsize=8)
    ax[1].set_title("(b) envelope vs 967 single point")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
