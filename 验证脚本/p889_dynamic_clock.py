#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""第 889 号：PB-4 动态半关——自撑的时域维持与运动钟率。

第 885 号交付跨帧静态核（源按尘系变换则记录场精确收缩；lab 直算能量公式
残差 1.80 v^2）。本轮做动态半关：把自撑不动点 boost 后放进时域演化，
三臂并置：
  臂 A（搬运阱）：阱按洛伦兹收缩像随态平移 V(x,t)=V*(gamma(x-vt))——
      动理学对照，检验色散侧维持运动自撑态的能力；
  臂 B（自生成阱）：阱每步由态自己生成 V=root(poisson(kappa T00(psi)))——
      诚实的自撑动力学，lab 直算源的非协变性（1.80 v^2）由此进入；
  臂 C（自由对照）：V=0——防恒真，无阱必弥散。

判据：
  D1 臂 A 刚性平移：质心速度 = v（相对误差 < 2%）。
  D2 臂 A 宽度后段稳定：末四分之一宽度漂移 < 2%（初态失配的弛豫
     单列，不算自撑失败——boost 态非本征态，弛豫必然存在）。
  D3 臂 A 运动钟率：中心相位推进率 = omega_b/gamma（相对误差 < 3%，
     预算来自 boost 态与本征态的宽差 1.2% 加色散修正）。
  D4 臂 B 自撑维持：末四分之一宽度漂移 < 5%；钟率偏差随 v 增大并
     按 v^2 走（lab 直算源的非协变性进入动力学），v=0.1 档偏差 < 5%。
  D5 防恒真：臂 C 宽度增长 > 20%（无阱必弥散，判据能分清）。
  D6 步长收敛：dt 减半，臂 A 钟率变化 < 1e-3（相对）。

可逆性等级：判据敏感（动态维持依赖源口径与演化步长，换实现重验）。
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for _name in ("Microsoft YaHei", "SimHei"):
    try:
        font_manager.findfont(_name, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_name]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

N = 2048
X = np.arange(N) - N // 2
K = 2.0 * np.pi * np.fft.fftfreq(N)
OM = np.sqrt(1.0 + 4.0 * np.sin(K / 2.0) ** 2)
K2 = K * K
K2[0] = 1.0
KAPPA = 2.0e-4
OMEGA_BG = 1.0
PHASE_POS = np.exp(1j * K * N / 2.0)


def poisson_field(src, kappa=KAPPA):
    s = src - src.mean()
    that = 4.0 * np.pi * kappa * np.fft.fft(s) / K2
    that[0] = 0.0
    return np.real(np.fft.ifft(that))


def root_well(theta):
    return OMEGA_BG * (np.sqrt(1.0 - 2.0 * theta) - 1.0)


def t00_density(psi, V):
    dpsi = np.gradient(np.real(psi)) + 1j * np.gradient(np.imag(psi))
    w = np.abs(psi) ** 2
    return 0.5 * np.abs(dpsi) ** 2 + w + V * w


def ground_state(V, dtau=0.05, steps=4000, psi0=None, stol=1e-8, block=60):
    if psi0 is None:
        psi0 = np.ones(N, dtype=complex)
    psi = psi0.astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    psi_mark = psi.copy()
    e_list = []
    done = False
    for n in range(steps):
        psi = np.exp(-V * dtau * 0.5) * psi
        psi = np.fft.ifft(np.exp(-OM * dtau) * np.fft.fft(psi))
        psi = np.exp(-V * dtau * 0.5) * psi
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        if n >= block and np.linalg.norm(psi - psi_mark) < stol:
            done = True
            break
        psi_mark = psi.copy()
        kin = float(np.sum(OM * np.abs(np.fft.fft(psi)) ** 2) / N)
        pot = float(np.sum(V * np.abs(psi) ** 2))
        e_list.append(kin + pot)
    return psi, float(e_list[-1]), np.asarray(e_list), done


def width_of(psi):
    w = np.abs(psi) ** 2
    xc = float(np.sum(X * w))
    return float(np.sqrt(np.sum((X - xc / max(np.sum(w), 1e-300)) ** 2 * w)))


def com_of(psi):
    w = np.abs(psi) ** 2
    return float(np.sum(X * w) / np.sum(w))


def gamma_of_v(v):
    p = v / np.sqrt(1.0 - v * v)
    return np.sqrt(1.0 + p * p)


def shift_periodic(f, s):
    """数组按 s（可为小数）周期平移。"""
    if abs(s) < 1e-12:
        return f.copy()
    idx = (X - s + N / 2.0) % N
    i0 = np.floor(idx).astype(int) % N
    fr = idx - np.floor(idx)
    return f[i0] * (1.0 - fr) + f[(i0 + 1) % N] * fr


def boost_state(psi_star, v):
    P = np.fft.fft(psi_star) * PHASE_POS
    K_asc = np.fft.fftshift(K)
    P_asc = np.fft.fftshift(P)
    p_q = 2.0 * np.sin(K / 2.0)
    om_q = np.sqrt(1.0 + p_q ** 2)
    g = gamma_of_v(v)
    k_inv = 2.0 * np.arcsin(np.clip(g * (p_q - v * om_q) / 2.0, -1.0, 1.0))
    A = np.interp(k_inv, K_asc, np.real(P_asc)) + 1j * np.interp(k_inv, K_asc, np.imag(P_asc))
    psi_v = np.fft.ifft(A * np.conj(PHASE_POS))
    psi_v /= np.sqrt(np.sum(np.abs(psi_v) ** 2))
    return psi_v


def sample_contracted(f, v):
    g = gamma_of_v(v)
    F = np.fft.fft(f) * PHASE_POS
    K_asc = np.fft.fftshift(K)
    F_asc = np.fft.fftshift(F)
    F_c = np.interp(K_asc / g, K_asc, F_asc) / g
    return np.real(np.fft.ifft(np.fft.ifftshift(F_c) * np.conj(PHASE_POS)))


def phase_at_com(series, coms):
    z = []
    for psi, xc in zip(series, coms):
        i = int(round(xc)) + N // 2
        i = max(1, min(N - 2, i))
        frac = xc - (i - N // 2)
        a, b, c = psi[i - 1], psi[i], psi[i + 1]
        z.append(a * (0.5 * frac * (frac - 1)) + b * (1 - frac * frac)
                 + c * (0.5 * frac * (frac + 1)))
    return np.asarray(z)


def rate_of(ts, z):
    ph = np.unwrap(np.angle(z))
    A = np.vstack([np.ones_like(ts), ts]).T
    coef, _, _, _ = np.linalg.lstsq(A, ph, rcond=None)
    return float(-coef[1]), float(np.std(ph - A @ coef))


def evolve(psi0, V_mode, v=0.0, dt=0.01, n_t=20000, well=None):
    """实时演化。V_mode: 'carried'（阱随态平移）、'self'（阱每步自生成）、'free'。"""
    V0 = well
    series, coms, ts, ws = [], [], [], []
    psi = psi0.copy()
    for n in range(1, n_t + 1):
        t = n * dt
        if V_mode == "carried":
            Vt = shift_periodic(well, v * t)
        elif V_mode == "self":
            Vt = root_well(poisson_field(t00_density(psi, well)))
        else:
            Vt = np.zeros(N)
        psi = np.exp(-1j * Vt * dt * 0.5) * psi
        psi = np.fft.ifft(np.exp(-1j * OM * dt) * np.fft.fft(psi))
        psi = np.exp(-1j * Vt * dt * 0.5) * psi
        if n % 10 == 0:
            series.append(psi.copy())
            coms.append(com_of(psi))
            ts.append(t)
            ws.append(width_of(psi))
    return np.asarray(series), np.asarray(coms), np.asarray(ts), np.asarray(ws)


def main():
    print("== 静止不动点（复用第 876 号链） ==")
    p0 = np.exp(-0.5 * (X / 8.0) ** 2)
    p0 /= np.linalg.norm(p0)
    psi = p0.copy()
    V_prev = np.zeros(N)
    for n in range(600):
        psi1, e, V_new, _ = None, None, None, None
        src = t00_density(psi, V_prev)
        theta = poisson_field(src)
        V_new = root_well(theta)
        psi1, e, _, _ = ground_state(V_new, dtau=0.05, steps=3000)
        psi1 /= np.sqrt(np.sum(np.abs(psi1) ** 2))
        res = float(np.sqrt(np.sum(np.abs(psi1 - psi) ** 2)))
        psi = (0.7) * psi + 0.3 * psi1
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        V_prev = V_new
        if res < 1e-8:
            break
    psi_s, e_s, V_s, th_s = None, None, None, None
    src = t00_density(psi, V_prev)
    th_s = poisson_field(src)
    V_s = root_well(th_s)
    psi_s, e_s, _, _ = ground_state(V_s, dtau=0.05, steps=3000)
    psi_s /= np.sqrt(np.sum(np.abs(psi_s) ** 2))
    W0 = width_of(psi_s)
    print("  omega_b=%.6f  W=%.2f  theta_max=%.4f" % (e_s, W0, np.max(np.abs(th_s))))

    dt, n_t = 0.01, 20000
    print("\n== D5 防恒真：自由对照 ==")
    psi_v = boost_state(psi_s, 0.30)
    _, coms_c, ts_c, ws_c = evolve(psi_v, "free", v=0.30, dt=dt, n_t=n_t)
    grow = ws_c[-1] / ws_c[len(ws_c) // 2] - 1.0
    d5 = grow > 0.20
    print("  自由臂宽度增长 %.1f%%（>20%%）-> %s" % (100 * grow, "PASS" if d5 else "FAIL"))

    print("\n== 三臂动态（v=0.10/0.20/0.30） ==")
    rows = []
    for v in (0.10, 0.20, 0.30):
        g = gamma_of_v(v)
        psi_v = boost_state(psi_s, v)
        well_c = sample_contracted(V_s, v)
        out = {}
        for arm in ("carried", "self"):
            if arm == "carried":
                sr, cm, ts, ws = evolve(psi_v, "carried", v=v, dt=dt, n_t=n_t, well=well_c)
            else:
                sr, cm, ts, ws = evolve(psi_v, "self", v=v, dt=dt, n_t=n_t, well=V_s)
            half = len(ts) // 2
            vel = float(np.polyfit(ts[half:], cm[half:], 1)[0])
            w_drift = ws[-1] / ws[half] - 1.0
            z = phase_at_com(sr[half:], cm[half:])
            rate, resid = rate_of(ts[half:], z)
            pred = e_s / g
            dev = rate / pred - 1.0
            w_late = ws[-1] / ws[-max(len(ws) // 4, 1)] - 1.0
            out[arm] = dict(vel=vel, w_drift=w_drift, w_late=w_late, rate=rate, dev=dev)
            print("  v=%.2f %-7s 质心速度=%.4f（v=%.2f）  宽漂移=%+.3f%%  钟率=%.5f  "
                  "omega_b/gamma=%.5f  偏差=%+.3f%%"
                  % (v, arm, vel, v, 100 * w_drift, rate, pred, 100 * dev))
        rows.append((v, out))

    print("\n== 判据 ==")
    d1 = all(abs(r[1]["carried"]["vel"] / r[0] - 1.0) < 0.02 for r in rows)
    print("  D1 臂A 刚性平移（速度误差<2%%）-> %s" % ("PASS" if d1 else "FAIL"))
    d2 = all(abs(r[1]["carried"]["w_late"]) < 0.02 for r in rows)
    print("  D2 臂A 宽度后段稳定（末四分之一漂移<2%%；初段失配弛豫单列）-> %s"
          % ("PASS" if d2 else "FAIL"))
    d3 = all(abs(r[1]["carried"]["dev"]) < 0.03 for r in rows)
    print("  D3 臂A 运动钟率（偏差<3%%）-> %s" % ("PASS" if d3 else "FAIL"))
    dev_b = {r[0]: r[1]["self"]["dev"] for r in rows}
    wd_b = all(abs(r[1]["self"]["w_late"]) < 0.05 for r in rows)
    d4 = wd_b and abs(dev_b[0.10]) < 0.05
    print("  D4 臂B 自撑维持与钟率（末四分之一宽漂移<5%%，v=0.1 偏差<5%%）-> %s"
          % ("PASS" if d4 else "FAIL"))
    print("  臂B 偏差读数：v=0.10: %+.3f%%  0.20: %+.3f%%  0.30: %+.3f%%"
          % (100 * dev_b[0.10], 100 * dev_b[0.20], 100 * dev_b[0.30]))
    print("  臂B 末段宽漂移：v=0.10: %+.3f%%  0.20: %+.3f%%  0.30: %+.3f%%"
          % (100 * [r[1]["self"]["w_late"] for r in rows if r[0] == 0.10][0],
             100 * [r[1]["self"]["w_late"] for r in rows if r[0] == 0.20][0],
             100 * [r[1]["self"]["w_late"] for r in rows if r[0] == 0.30][0]))
    v_a = np.array([r[0] for r in rows])
    dev_a = np.array([abs(dev_b[r[0]]) for r in rows])
    coef = float(np.polyfit(v_a ** 2, dev_a, 1)[0])
    print("  臂B 偏差的 v^2 拟合系数 %.3f（lab 直算源非协变性的动力学度量）" % coef)

    print("\n== D6 步长收敛（臂A，v=0.20，dt 减半） ==")
    v = 0.20
    g = gamma_of_v(v)
    psi_v = boost_state(psi_s, v)
    well_c = sample_contracted(V_s, v)
    sr, cm, ts, ws = evolve(psi_v, "carried", v=v, dt=dt / 2, n_t=n_t * 2, well=well_c)
    half = len(ts) // 2
    z = phase_at_com(sr[half:], cm[half:])
    rate_h, _ = rate_of(ts[half:], z)
    rate_ref = [r[1]["carried"]["rate"] for r in rows if r[0] == v][0]
    d6 = abs(rate_h - rate_ref) / abs(rate_ref) < 1e-3
    print("  dt=0.005 钟率 %.6f vs dt=0.010 %.6f（相对差 %.2e）-> %s"
          % (rate_h, rate_ref, abs(rate_h - rate_ref) / abs(rate_ref), "PASS" if d6 else "FAIL"))

    res = dict(D1=d1, D2=d2, D3=d3, D4=d4, D5=d5, D6=d6)
    print("\n== 判据汇总 ==")
    for k in res:
        print("  %-3s %s" % (k, "PASS" if res[k] else "FAIL"))
    print("  通过 %d/%d" % (sum(res.values()), len(res)))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    ax = axes[0]
    for v, out in rows:
        ax.plot(v, out["carried"]["dev"] * 100, "s", color="tab:blue",
                label="臂A 搬运阱" if v == 0.10 else None)
        ax.plot(v, out["self"]["dev"] * 100, "d", color="crimson",
                label="臂B 自生成阱" if v == 0.10 else None)
    vs_f = np.linspace(0.05, 0.32, 30)
    ax.plot(vs_f, 100 * coef * vs_f ** 2, "--", color="crimson",
            label=r"臂B $%.2f v^2$ 拟合" % coef)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("v")
    ax.set_ylabel("钟率偏差 (%)")
    ax.set_title(r"运动钟率对 $\omega_b/\gamma$ 的偏差")
    ax.legend(fontsize=8)
    ax = axes[1]
    for v, out in rows:
        pass
    sr, cm, ts, ws = evolve(psi_v, "self", v=0.30, dt=dt, n_t=n_t, well=V_s)
    ax.plot(ts, ws, label="臂B 自生成阱（v=0.30）")
    ax.plot(ts_c, ws_c, ":", label="自由对照")
    ax.set_xlabel("t")
    ax.set_ylabel("宽度")
    ax.set_title("自撑维持 vs 自由弥散")
    ax.legend(fontsize=8)
    ax = axes[2]
    m = slice(N // 2 - 60, N // 2 + 60)
    psi_v = boost_state(psi_s, 0.30)
    well_c = sample_contracted(V_s, 0.30)
    sr2, cm2, ts2, ws2 = evolve(psi_v, "carried", v=0.30, dt=dt, n_t=n_t // 2, well=well_c)
    ax.plot(X[m], np.abs(psi_v[m]) ** 2, label="t=0")
    ax.plot(X[m], np.abs(sr2[-1][m]) ** 2, "--", label="t=末端（平移后叠加）")
    ax.set_title("臂A 末态与初态")
    ax.legend(fontsize=8)
    fig.tight_layout()
    outdir = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images"))
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "p889_dynamic_clock.png")
    fig.savefig(path, dpi=130)
    print("\n图已存：" + path)
    return res


if __name__ == "__main__":
    main()
