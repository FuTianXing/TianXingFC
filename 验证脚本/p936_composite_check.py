# -*- coding: utf-8 -*-
"""第 936 号：复合律口径定量核对——阱深标度、e_ct 标度与加法分解。

背景（第 934 号）：残道 0.36 v^2 主体是阱深基准差——自生阱随运动
gamma^2 加深，钟的静止基准更低（引力钟率分量候选）。本轮定量核对
（判据设计见
内部草稿/判据设计-复合律口径定量核对：阱深标度、ect标度与加法分解（第936号）.md）：
  M1 各档自生阱 V_c(v) 静态生成残差（903 号 C0 口径）；
  M2 theta_max 对 gamma^2 标度核对（阱深经 root_well 非线性换算）；
  M3 加法分解逐档：total(B', e_s 基准) = floor(CT, e_ct 基准) + depth(校准)；
  M4 depth(v) = e_ct(v)/e_s - 1 的 v^2 系数 kappa ∈ [0.30, 0.42]
     （v=0.20 档先验 0.357）。

理论期望（先于实现写下）：
  theta_max ∝ gamma^2（T00 的 gamma^2 增强）；depth 为 -kappa v^2 形态；
  加法分解逐档精确（两分量皆 O(v^2)，乘法交叉项在 v^4 阶）。
  复合律对接判读：P1-63 取丙式两因子相乘，v^2 阶退化为加法——自撑阱
  的「井深分量 + 运动分量」加法分解是复合律在最小模型内的动力学实例。

协议声明：e_ct(v) 为 V_c(v) 静止放置的 ground_state 钟率；total 用
B' 逐步重生臂（e_s 基准）、floor 用 CT 搬运臂（e_ct(v) 基准）；度量
口径沿 903 至 934 号。可逆性等级：M1 至 M3 判据稳健；M4 判据敏感。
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
WIN = 25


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


def stretch_pos(f, v):
    g = gamma_of_v(v)
    pos = (g * X + N / 2.0) % N
    i0 = np.floor(pos).astype(int) % N
    fr = pos - np.floor(pos)
    return f[i0] * (1.0 - fr) + f[(i0 + 1) % N] * fr


def dust_stretch(f, v):
    return gamma_of_v(v) ** 2 * stretch_pos(f, v)


def spec_relres(f_exp, f_act, qmin=0.05):
    F_e = np.fft.fft(f_exp) * PHASE_POS
    F_a = np.fft.fft(f_act) * PHASE_POS
    m = np.abs(K) >= qmin
    num = np.sqrt(np.sum(np.abs(F_a[m] - F_e[m]) ** 2))
    den = np.sqrt(np.sum(np.abs(F_e[m]) ** 2))
    return float(num / max(den, 1e-300))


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


def covariant_source(psi, v, V_rest):
    g = gamma_of_v(v)
    xc = com_of(psi)
    psi_c = shift_periodic(psi, -xc)
    psi_r = boost_state(psi_c, -v)
    t00_r = t00_density(psi_r, V_rest)
    t00_l = dust_stretch(t00_r, v)
    return shift_periodic(t00_l, xc)


def evolve(psi0, V_mode, v=0.0, dt=0.01, n_t=20000, well=None, well_c=None):
    """V_mode: 'carried'、'self_cov'（逐步重生，e_s 基准）、
    'carried_gen'（搬运 V_c(v)，e_ct 基准）。"""
    series, coms, ts, ws = [], [], [], []
    psi = psi0.copy()
    for n in range(1, n_t + 1):
        t = n * dt
        if V_mode == "carried":
            Vt = shift_periodic(well, v * t)
        elif V_mode == "self_cov":
            src = covariant_source(psi, v, well)
            Vt = root_well(poisson_field(src))
        elif V_mode == "carried_gen":
            Vt = shift_periodic(well_c, v * t)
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


def fit_coeff(vs, devs):
    x = np.asarray(vs) ** 2
    A = np.vstack([np.ones_like(x), x]).T
    coef, _, _, _ = np.linalg.lstsq(A, np.asarray(devs), rcond=None)
    resid = np.asarray(devs) - A @ coef
    s = float(np.sqrt(np.sum(resid ** 2) / max(len(x) - 2, 1)))
    se = float(s / np.sqrt(np.sum((x - x.mean()) ** 2)))
    return float(coef[1]), float(coef[0]), se


def main():
    print("== 静止不动点（复用第 876 至 934 号链） ==")
    p0 = np.exp(-0.5 * (X / 8.0) ** 2)
    p0 /= np.linalg.norm(p0)
    psi = p0.copy()
    V_prev = np.zeros(N)
    for n in range(600):
        src = t00_density(psi, V_prev)
        V_new = root_well(poisson_field(src))
        psi1, e, _, _ = ground_state(V_new, dtau=0.05, steps=3000)
        psi1 /= np.sqrt(np.sum(np.abs(psi1) ** 2))
        res = float(np.sqrt(np.sum(np.abs(psi1 - psi) ** 2)))
        psi = 0.7 * psi + 0.3 * psi1
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        V_prev = V_new
        if res < 1e-8:
            break
    src = t00_density(psi, V_prev)
    th_s = poisson_field(src)
    V_s = root_well(th_s)
    psi_s, e_s, _, _ = ground_state(V_s, dtau=0.05, steps=3000)
    psi_s /= np.sqrt(np.sum(np.abs(psi_s) ** 2))
    print("  omega_b=%.6f" % e_s)

    vs = (0.10, 0.20, 0.30)
    print("\n== M1/M2 各档自生阱静态生成与阱深标度 ==")
    th_max_ratio = []
    depth_ratio = []
    e_ct = []
    m1 = True
    for v in vs:
        psi_bp = boost_state(psi_s, v)
        src_c = covariant_source(psi_bp, v, V_s)
        th_c = poisson_field(src_c)
        r_chain = spec_relres(sample_contracted(th_s, v), th_c)
        m1 = m1 and (r_chain <= 5e-3)
        g = gamma_of_v(v)
        tm_ratio = float(np.max(np.abs(th_c)) / np.max(np.abs(th_s)))
        th_max_ratio.append(tm_ratio)
        V_c = root_well(th_c)
        dr = float(np.abs(V_c.min()) / np.abs(V_s.min()))
        depth_ratio.append(dr)
        _, e_c, _, _ = ground_state(V_c, dtau=0.05, steps=3000)
        e_ct.append(e_c)
        print("  v=%.2f  链残差 %.3e  theta比 %.5f（gamma^2=%.5f，偏 %+.2f%%）  "
              "阱深比 %.5f  e_ct=%.6f（depth=%+.5f）"
              % (v, r_chain, tm_ratio, g * g,
                 100 * (tm_ratio / (g * g) - 1), dr, e_c, e_c / e_s - 1))
    print("  M1 -> %s" % ("PASS" if m1 else "FAIL"))
    th_dev = max(abs(r / (g * g) - 1.0) for r, g in
                 zip(th_max_ratio, (gamma_of_v(v) for v in vs)))
    m2 = th_dev <= 0.05
    print("  M2 theta 标度对 gamma^2 最大偏差 %.2f%%（<=5%%）-> %s"
          % (100 * th_dev, "PASS" if m2 else "FAIL"))

    print("\n== M3/M4 动态与加法分解 ==")
    dt, n_t = 0.01, 20000
    total = []
    floor = []
    for v in vs:
        g = gamma_of_v(v)
        psi_v = boost_state(psi_s, v)
        sr, cm, ts, ws = evolve(psi_v, V_mode="self_cov", v=v, dt=dt,
                                n_t=n_t, well=V_s)
        half = len(ts) // 2
        z = phase_at_com(sr[half:], cm[half:])
        rate, _ = rate_of(ts[half:], z)
        total.append(rate / (e_s / g) - 1.0)
        sr, cm, ts, ws = evolve(psi_v, V_mode="carried_gen", v=v, dt=dt,
                                n_t=n_t, well=V_s,
                                well_c=root_well(poisson_field(
                                    covariant_source(psi_v, v, V_s))))
        half = len(ts) // 2
        z = phase_at_com(sr[half:], cm[half:])
        rate, _ = rate_of(ts[half:], z)
        floor.append(rate / (e_ct[vs.index(v)] / g) - 1.0)
    depth = [e_ct[i] / e_s - 1.0 for i in range(3)]
    m3 = True
    print("  v     total(B')   floor(CT)   depth(校准)   和     差")
    for i, v in enumerate(vs):
        s = floor[i] + depth[i]
        diff = total[i] - s
        ok = abs(diff) <= 3 * 0.005
        m3 = m3 and ok
        print("  %.2f  %+.5f  %+.5f  %+.5f  %+.5f  %+.5f %s"
              % (v, total[i], floor[i], depth[i], s, diff,
                 "PASS" if ok else "FAIL"))
    print("  M3 加法分解逐档 -> %s" % ("PASS" if m3 else "FAIL"))
    k_ct, _, se_ct = fit_coeff(vs, total)
    k_fl, _, se_fl = fit_coeff(vs, floor)
    k_dp, _, se_dp = fit_coeff(vs, [-d for d in depth])
    m4 = 0.30 <= k_dp <= 0.42
    print("  M4 depth 系数：total %.4f = floor %.4f + depth %.4f"
          % (abs(k_ct), abs(k_fl), k_dp))
    print("  （930 号 CT 单档先验 0.357；kappa ∈ [0.30, 0.42]）-> %s"
          % ("PASS" if m4 else "FAIL"))

    print("\n== 复合律对接判读（不设阈） ==")
    print("  合成读数 %.4f v^2（e_s 统一基准）= 运动分量 %.4f（搬运地板）"
          % (abs(k_ct), abs(k_fl)))
    print("  + 井深分量 %.4f（阱深基准差）——P1-63 取丙式两因子相乘，" % k_dp)
    print("  v^2 阶退化为加法：自撑阱的井里的钟自动实现两因子合成。")
    print("  阱深标度 theta ∝ gamma^2（偏差 %.2f%%）为 gamma^2 加深的实现层。" % (100 * th_dev))

    print("\n== 判据汇总 ==")
    print("  M1=%s  M2=%s  M3=%s  M4=%s"
          % ("PASS" if m1 else "FAIL", "PASS" if m2 else "FAIL",
             "PASS" if m3 else "FAIL", "PASS" if m4 else "FAIL"))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axes[0]
    v2 = [v * v for v in vs]
    ax.plot(v2, [abs(t) for t in total], "^-", color="#c9313d",
            label="total（$B'$，$e_s$ 基准）", ms=6)
    ax.plot(v2, [abs(f) for f in floor], "s-", color="#555555",
            label="floor（CT，$e_{ct}$ 基准）", ms=6)
    ax.plot(v2, [abs(d) for d in depth], "D-", color="#1f6feb",
            label="depth（校准轮阱深基准差）", ms=6)
    ax.set_xlabel(r"$v^2$")
    ax.set_ylabel(r"$v^2$ 偏差系数读数（$|$dev$|$）")
    ax.set_title("加法分解：total = floor + depth（逐档）")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax = axes[1]
    gg2 = [gamma_of_v(v) ** 2 for v in vs]
    ax.plot(gg2, th_max_ratio, "o-", color="#2da44e", ms=6,
            label=r"$\theta_{\max}$ 比（实测）")
    ax.plot([1.0, gg2[-1]], [1.0, gg2[-1]], "--", color="#999999",
            label=r"$\gamma^2$ 标度")
    ax.set_xlabel(r"$\gamma^2$")
    ax.set_ylabel(r"$\theta_{\max}(v)/\theta_{\max}(0)$")
    ax.set_title("阱深标度对 $\\gamma^2$（M2）")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join("images", "p936_composite_check.png")
    fig.savefig(out, dpi=150)
    print("\n图已出：%s" % out)


if __name__ == "__main__":
    main()
