# -*- coding: utf-8 -*-
"""第 927 号：残道钉流形判别——供源输入钉在 boost 不动点流形上的单因素隔离。

背景（第 911 号）：残道 0.36 v^2 的候选收窄到两支——谱重映射对非本征态
的本征系统差（态偏离 boost 不动点流形），或演化器静止色散经自洽环路的
渗入。本轮把「态的非本征性」做成可开关实验（判据设计见
内部草稿/判据设计-残道钉流形判别：供源输入钉在boost不动点流形上的单因素隔离（第927号）.md）：
  臂 A   搬运阱（地板复现）；
  臂 B'  真实态供源（911 号基线复现 0.638）；
  臂 BP  钉源臂：每步供源输入替换为严格 boost 不动点（质心用实测质心
         跟随），T00、尘系搬运、泊松、根式链照旧作用于钉态；演化步仍
         作用于真实态——钳制只作用于供源支路，不作用于演化支路。

波粒互补对照：粒侧密度供源支路用理想协变态（严格 boost 形），波侧相位
演化支路保持真实态；塌缩与否各指一层。

理论期望（先于实现写下）：
  903 号 C0 已证源链对严格 boost 输入干净（掩膜 1.7e-3），911 号探针
  显示真实态对同一流形距离 0.14 至 0.17——嫌疑集中在「重映射作用于
  非本征态」。倾向塌缩分支：钉源后残道消失（塌到搬运地板）。若不塌缩，
  候选一排除，残道在演化器或阱-演化干涉的 v 依赖。

判据（J1 至 J4）：
  J1 钳制分辨力（构造对表）：钉制输入的谱完整性——boost_state(psi_s,v)
     对 psi_s 的往返还原掩膜残差 <= 5e-3；恒真对照：基线臂供源输入
     （真实态）对同一流形的相位对齐距离 >= 0.05（911 号探针量级），
     两输入可区分，否则判据恒真、设计失效。
  J2 防错归因：c_A ∈ [0.20, 0.36]、c_B' ∈ [0.55, 0.75]。
  J3 判别主判据：|c_BP - c_A| <= 0.05 且逐档 |dev_BP - dev_A| <= 1.0%
     → 候选一证实（重映射本征层）；|c_BP - c_B'| <= 0.05 → 候选一
     排除（残道在演化器或阱-演化干涉）；介于两者 → 部分承载，份额由
     (c_B' - c_BP)/(c_B' - c_A) 估计。
  J4 维持：钉源臂真实态末段宽漂移 <= 5%。

协议声明：钳制每步（dt=0.01），可逆性敏感项；钉制只动供源不动演化；
度量口径（掩膜谱、相位对齐距离、后半窗、拟合）逐字沿 903/911 号。
可逆性等级：J1/J2 判据稳健；J3/J4 判据敏感。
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


def phase_distance(psi, psi_ref):
    ov = float(np.abs(np.vdot(psi, psi_ref)))
    return float(np.sqrt(max(2.0 - 2.0 * ov, 0.0)))


def evolve(psi0, V_mode, v=0.0, dt=0.01, n_t=20000, well=None, well_psi=None):
    """V_mode: 'carried'、'self_cov'（真实态供源，911 号基线）、
    'self_cov_pin'（供源输入钉在 boost 不动点流形上，本轮新臂）。"""
    series, coms, ts, ws = [], [], [], []
    psi = psi0.copy()
    for n in range(1, n_t + 1):
        t = n * dt
        if V_mode == "carried":
            Vt = shift_periodic(well, v * t)
        elif V_mode == "self_cov":
            src = covariant_source(psi, v, well)
            Vt = root_well(poisson_field(src))
        elif V_mode == "self_cov_pin":
            psi_src = shift_periodic(boost_state(well_psi, v), com_of(psi))
            src = covariant_source(psi_src, v, well)
            Vt = root_well(poisson_field(src))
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
    return float(coef[1]), se


def main():
    print("== 静止不动点（复用第 876/903/911 号链） ==")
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
    W0 = width_of(psi_s)
    print("  omega_b=%.6f  W=%.2f  theta_max=%.4f" % (e_s, W0, np.max(np.abs(th_s))))

    print("\n== J1 钳制分辨力（构造对表，静态 v=0.20） ==")
    v0 = 0.20
    psi_v0 = boost_state(psi_s, v0)
    psi_r = boost_state(psi_v0, -v0)
    r_round = spec_relres(psi_s, psi_r)
    psi_real_probe = boost_state(shift_periodic(psi_v0, 0.3), v0)
    psi_real_probe = psi_real_probe * np.exp(1j * 0.1 * np.sin(K * 3))
    psi_real_probe /= np.sqrt(np.sum(np.abs(psi_real_probe) ** 2))
    psi_real_c = shift_periodic(psi_real_probe, -com_of(psi_real_probe))
    psi_real_r = boost_state(psi_real_c, -v0)
    d_real = phase_distance(psi_real_r, psi_s)
    j1 = (r_round <= 5e-3) and (d_real >= 0.05)
    print("  钉制输入往返还原 %.3e（<=5e-3）" % r_round)
    print("  恒真对照：受扰真实态还原后距离 %.3f（须 >=0.05）-> %s"
          % (d_real, "PASS" if d_real >= 0.05 else "FAIL"))
    print("  J1 -> %s" % ("PASS" if j1 else "FAIL"))

    dt, n_t = 0.01, 20000
    arms = (
        ("A", dict(V_mode="carried")),
        ("Bp", dict(V_mode="self_cov")),
        ("BP", dict(V_mode="self_cov_pin")),
    )
    vs = (0.10, 0.20, 0.30)
    devs = {name: [] for name, _ in arms}
    wlates = {name: [] for name, _ in arms}
    probes = {name: [] for name, _ in arms}
    print("\n== 三臂动态（v=0.10/0.20/0.30；BP 钉源臂） ==")
    for v in vs:
        g = gamma_of_v(v)
        psi_v = boost_state(psi_s, v)
        for name, kw in arms:
            sr, cm, ts, ws = evolve(psi_v, v=v, dt=dt, n_t=n_t, well=V_s,
                                    well_psi=psi_s, **kw)
            half = len(ts) // 2
            vel = float(np.polyfit(ts[half:], cm[half:], 1)[0])
            w_late = ws[-1] / ws[-max(len(ws) // 4, 1)] - 1.0
            z = phase_at_com(sr[half:], cm[half:])
            rate, resid = rate_of(ts[half:], z)
            pred = e_s / g
            dev = rate / pred - 1.0
            devs[name].append(dev)
            wlates[name].append(w_late)
            psi_r_end = boost_state(shift_periodic(sr[-1], -cm[-1]), -v)
            probes[name].append(phase_distance(psi_r_end, psi_s))
            print("  v=%.2f %-2s 质心速度=%.4f  末段宽漂移=%+.3f%%  钟率偏差=%+.3f%%  探针=%.3f"
                  % (v, name, vel, 100 * w_late, 100 * dev, probes[name][-1]))

    print("\n== 拟合与判据 ==")
    coeffs = {}
    for name, _ in arms:
        c, se = fit_coeff(vs, devs[name])
        coeffs[name] = c
        print("  臂 %-2s  v^2 系数 %+.4f（SE %.4f）  三档偏差 %s"
              % (name, c, se, " ".join("%+.3f" % (100 * d) for d in devs[name])))
    cA, cBp = coeffs["A"], coeffs["Bp"]
    j2 = (0.20 <= abs(cA) <= 0.36) and (0.55 <= abs(cBp) <= 0.75)
    print("  J2 防错归因：c_A=%.3f（0.20 至 0.36）、c_B'=%.3f（0.55 至 0.75）-> %s"
          % (abs(cA), abs(cBp), "PASS" if j2 else "FAIL"))
    j4 = all(abs(w) <= 0.05 for w in wlates["BP"])
    print("  J4 维持：钉源臂末段宽漂移 %s -> %s"
          % (" ".join("%+.3f" % (100 * w) for w in wlates["BP"]),
             "PASS" if j4 else "FAIL"))
    band = 0.05
    join_bp = max(abs(devs["BP"][i] - devs["A"][i]) for i in range(3))
    d_floor = abs(coeffs["BP"] - cA)
    d_base = abs(coeffs["BP"] - cBp)
    print("  臂 BP 系数差 |c-c_A|=%.3f（地板带 %.2f）、|c-c_B'|=%.3f、逐档最大差 %.3f%%"
          % (d_floor, band, d_base, 100 * join_bp))
    j3 = None
    if d_floor <= band and join_bp <= 0.010:
        j3 = "collapse"
        print("  J3 判别：钉源臂塌缩到地板且逐档汇合 -> 候选一证实（残道来自态偏离 boost 流形，重映射本征层）")
    elif d_base <= band:
        j3 = "unmoved"
        print("  J3 判别：钉源臂不动（系数在基线带内）-> 候选一排除（残道在演化器或阱-演化干涉的 v 依赖）")
    else:
        j3 = "partial"
        share = (cBp - coeffs["BP"]) / (cBp - cA)
        print("  J3 判别：部分承载 -> 态非本征性份额估计 %.2f，余项登记" % share)
    print("  探针（真实态去 boost 对流形距离）：")
    for name, _ in arms:
        print("    臂 %-2s %s" % (name, "  ".join("%.3f" % d for d in probes[name])))

    print("\n== 判据汇总 ==")
    print("  J1=%s  J2=%s  J4=%s  J3=%s"
          % ("PASS" if j1 else "FAIL", "PASS" if j2 else "FAIL",
             "PASS" if j4 else "FAIL",
             {"collapse": "塌缩（候选一证实）", "unmoved": "不动（候选一排除）",
              "partial": "部分承载"}[j3]))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axes[0]
    marks = {"A": "s", "Bp": "^", "BP": "D"}
    colors = {"A": "#555555", "Bp": "#c9313d", "BP": "#1f6feb"}
    v2 = [v * v for v in vs]
    for name, _ in arms:
        ax.plot(v2, [100 * d for d in devs[name]], marks[name] + "-",
                color=colors[name], label=name, ms=6)
    ax.set_xlabel(r"$v^2$")
    ax.set_ylabel("钟率偏差 (%)")
    ax.set_title("三臂钟率偏差对 $1/\\gamma$ 预言（BP 钉源）")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax = axes[1]
    names = ["A", "Bp", "BP"]
    vals = [abs(coeffs[n]) for n in names]
    bars = ax.bar(names, vals, color=[colors[n] for n in names])
    ax.axhspan(abs(cA) - band, abs(cA) + band, color="#555555", alpha=0.15,
               label="地板带 $c_A\\pm0.05$")
    for b, val in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.01, "%.3f" % val,
                ha="center", fontsize=9)
    ax.set_ylabel(r"$v^2$ 拟合系数（$|$dev$|$ 口径）")
    ax.set_title("钉源臂判别（残道 0.36 的单因素隔离）")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    out = os.path.join("images", "p927_pin_manifold.png")
    fig.savefig(out, dpi=150)
    print("\n图已出：%s" % out)


if __name__ == "__main__":
    main()
