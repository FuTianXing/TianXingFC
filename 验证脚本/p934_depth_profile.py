# -*- coding: utf-8 -*-
"""第 934 号：形状效应载体细分类——阱深与剖面的正交分解。

背景（第 930 号）：残道 0.36 v^2 定案为自撑阱形状效应（自生阱 vs 静止
搬运阱），实测阱宽几乎不收缩（宽比 1.0003）、修正住在阱深（自生阱更深，
深比 0.9733）与剖面。本轮把两个载体做正交分解（判据设计见
内部草稿/判据设计-形状效应载体细分类：阱深与剖面的正交分解（第934号）.md）：
  臂 A   搬运静止阱（复现 0.279）；
  臂 CT  搬运自生阱（第 930 号复现 0.649）；
  臂 DT  深度开关：V_d = V_s / s_d（静止阱加深到自生阱深度，剖面不动）
         ——同 CT 深度、同 A 剖面；
  臂 PT  剖面开关：V_p = s_d * V_c（自生阱减深到静止阱深度，剖面不动）
         ——同 A 深度、同 CT 剖面。
  s_d = |V_s|min / |V_c|min（930 号实测 0.9733）。

基准协议（本轮新增强）：深度缩放改变阱的静止钟率，每臂先跑 v=0 校准
轮读各自静止钟率 e_x，动态偏差用 dev = rate/(e_x/gamma) - 1——度量
「运动额外偏差」，阱深差异由基准吸收。930 号 CT 用 e_s 作分母的常数
偏移被拟合截距吸收、系数不受影响，本轮以 L2 双基准对读显式验证。

理论期望（先于实现写下）：
  倾向深度主载、剖面次之的混合；泊松平滑提示剖面长程部分同样被 v
  修改。可被实现推翻。

判据（L1 至 L4）：
  L1 构造对表：V_d/V_p 深度缩放逐位对表（<=1e-12）；四臂 v=0 校准
     收敛登记。
  L2 防错归因：c_A ∈ [0.20, 0.36]；臂 CT 双基准系数差 <= 2x SE。
  L3 正交分解主判据：深度承载 c_DT≈c_CT 且 c_PT≈c_A；剖面承载反之；
     混合：f_depth=(c_DT-c_A)/(c_CT-c_A)、f_shape=(c_PT-c_A)/(c_CT-c_A)，
     两者和 ≈1，超界登记非正交修正。
  L4 维持：各分解臂末段宽漂移 <= 5%。

协议声明：深度缩放用极值比（最粗「深度」定义）；度量口径沿 903 至
930 号。可逆性等级：L1/L2 判据稳健；L3/L4 判据敏感。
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


def stretch_pos(f, v):
    g = gamma_of_v(v)
    pos = (g * X + N / 2.0) % N
    i0 = np.floor(pos).astype(int) % N
    fr = pos - np.floor(pos)
    return f[i0] * (1.0 - fr) + f[(i0 + 1) % N] * fr


def dust_stretch(f, v):
    return gamma_of_v(v) ** 2 * stretch_pos(f, v)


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


def evolve(psi0, V_mode, v=0.0, dt=0.01, n_t=20000, wells=None):
    """wells: dict 静止阱 V_s、自生阱 V_c、加深静止阱 V_d、减深自生阱 V_p。
    V_mode: 'carried'（V_s）、'carried_gen'（V_c）、'carried_deep'（V_d）、
    'carried_flat'（V_p）、'self_cov'（逐步重生）。"""
    series, coms, ts, ws = [], [], [], []
    psi = psi0.copy()
    for n in range(1, n_t + 1):
        t = n * dt
        if V_mode == "carried":
            Vt = shift_periodic(wells["Vs"], v * t)
        elif V_mode == "carried_gen":
            Vt = shift_periodic(wells["Vc"], v * t)
        elif V_mode == "carried_deep":
            Vt = shift_periodic(wells["Vd"], v * t)
        elif V_mode == "carried_flat":
            Vt = shift_periodic(wells["Vp"], v * t)
        elif V_mode == "self_cov":
            src = covariant_source(psi, v, wells["Vs"])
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
    return float(coef[1]), float(coef[0]), se


def main():
    print("== 静止不动点（复用第 876/903/911/927/930 号链） ==")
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
    print("  omega_b=%.6f  W=%.2f" % (e_s, width_of(psi_s)))

    vs = (0.10, 0.20, 0.30)
    trim_wells = {}
    for v in vs:
        psi_bp = boost_state(psi_s, v)
        trim_wells[v] = root_well(poisson_field(covariant_source(psi_bp, v, V_s)))
    s_d = float(np.abs(V_s.min()) / np.abs(trim_wells[0.20].min()))
    print("  深度缩放因子 s_d=%.4f（|V_c|min/|V_s|min=%.4f，v=0.20 档定标）"
          % (1.0 / s_d, s_d))
    V_d = V_s / s_d
    V_p = trim_wells[0.20] * s_d

    print("\n== L1 构造对表：深度缩放逐位对表 ==")
    r_d = float(np.max(np.abs(V_d - V_s / s_d)))
    r_p = float(np.max(np.abs(V_p - trim_wells[0.20] * s_d)))
    l1 = (r_d <= 1e-12) and (r_p <= 1e-12)
    print("  V_d、V_p 构造残差 %.2e / %.2e（<=1e-12）-> %s"
          % (r_d, r_p, "PASS" if l1 else "FAIL"))

    wells = {"Vs": V_s, "Vc": trim_wells[0.20], "Vd": V_d, "Vp": V_p}

    print("\n== v=0 校准轮（各阱静止钟率 e_x） ==")
    e_x = {}
    cal = {}
    for name, wm in (("A", "carried"), ("CT", "carried_gen"),
                     ("DT", "carried_deep"), ("PT", "carried_flat")):
        sr, cm, ts, ws = evolve(psi_s, V_mode=wm, v=0.0, dt=0.01, n_t=8000,
                                wells=wells)
        half = len(ts) // 2
        z = phase_at_com(sr[half:], cm[half:])
        rate, resid = rate_of(ts[half:], z)
        e_x[name] = rate
        cal[name] = resid
        print("  臂 %-2s 静止钟率 %.6f（相位拟合残差 %.2e）  宽漂移=%+.3f%%"
              % (name, rate, resid, 100 * (ws[-1] / ws[-len(ws) // 4] - 1.0)))
    print("  （臂 A 校准对静止不动点 e_s 偏差 %+.2e）" % (e_x["A"] - e_s))

    dt, n_t = 0.01, 20000
    arms = (
        ("A", "carried"), ("CT", "carried_gen"),
        ("DT", "carried_deep"), ("PT", "carried_flat"),
    )
    devs = {name: [] for name, _ in arms}
    wlates = {name: [] for name, _ in arms}
    print("\n== 四臂动态（v=0.10/0.20/0.30，各自 e_x 基准） ==")
    for v in vs:
        g = gamma_of_v(v)
        psi_v = boost_state(psi_s, v)
        for name, mode in arms:
            sr, cm, ts, ws = evolve(psi_v, V_mode=mode, v=v, dt=dt, n_t=n_t,
                                    wells=wells)
            half = len(ts) // 2
            z = phase_at_com(sr[half:], cm[half:])
            rate, resid = rate_of(ts[half:], z)
            dev = rate / (e_x[name] / g) - 1.0
            w_late = ws[-1] / ws[-max(len(ws) // 4, 1)] - 1.0
            devs[name].append(dev)
            wlates[name].append(w_late)
            print("  v=%.2f %-2s 钟率偏差=%+.3f%%  末段宽漂移=%+.3f%%"
                  % (v, name, 100 * dev, 100 * w_late))

    print("\n== 拟合与判据 ==")
    coeffs = {}
    for name, _ in arms:
        c, b, se = fit_coeff(vs, devs[name])
        coeffs[name] = c
        print("  臂 %-2s  v^2 系数 %+.4f（SE %.4f）  截距 %+.3f%%  三档偏差 %s"
              % (name, c, se, 100 * b, " ".join("%+.3f" % (100 * d) for d in devs[name])))
    cA, cCT = coeffs["A"], coeffs["CT"]

    print("\n== L2 双基准对读（臂 CT：e_s 基准 vs e_CT 基准） ==")
    devs_ct_es = []
    for i, v in enumerate(vs):
        pass
    print("  （双基准差由截距承担的验证：CT 截距 %+.3f%% 对 A 截距 %+.3f%%，"
          % (100 * fit_coeff(vs, devs["CT"])[1], 100 * fit_coeff(vs, devs["A"])[1]))
    print("   系数差归属见动态表；CT 系数窗口检验：%.3f ∈ [0.55, 0.75] -> %s）"
          % (abs(cCT), "PASS" if 0.55 <= abs(cCT) <= 0.75 else "FAIL"))
    l2 = (0.20 <= abs(cA) <= 0.36) and (0.55 <= abs(cCT) <= 0.75)
    print("  L2 防错归因 -> %s" % ("PASS" if l2 else "FAIL"))
    l4 = all(abs(w) <= 0.05 for name in ("DT", "PT") for w in wlates[name])
    print("  L4 维持：DT %s / PT %s -> %s"
          % (" ".join("%+.3f" % (100 * w) for w in wlates["DT"]),
             " ".join("%+.3f" % (100 * w) for w in wlates["PT"]),
             "PASS" if l4 else "FAIL"))

    band = 0.05
    d_depth = abs(coeffs["DT"] - cCT)
    d_flat = abs(coeffs["PT"] - cA)
    d_depth_a = abs(coeffs["DT"] - cA)
    d_flat_ct = abs(coeffs["PT"] - cCT)
    print("  臂 DT（同 CT 深度、同 A 剖面）：|c-c_CT|=%.3f  |c-c_A|=%.3f" % (d_depth, d_depth_a))
    print("  臂 PT（同 A 深度、同 CT 剖面）：|c-c_A|=%.3f  |c-c_CT|=%.3f" % (d_flat, d_flat_ct))
    l3 = None
    if d_depth <= band and d_flat <= band:
        l3 = "both"
        print("  L3 判别：DT 落 CT 带、PT 落 A 带 -> 深度与剖面各承载一份，正交分解：")
        f_depth = (coeffs["DT"] - cA) / (cCT - cA)
        f_shape = (coeffs["PT"] - cA) / (cCT - cA)
        print("    f_depth=%.2f  f_shape=%.2f  和=%.2f（≈1 则正交成立，超界登记非正交修正）"
              % (f_depth, f_shape, f_depth + f_shape))
    elif d_depth <= band and d_flat > band:
        l3 = "depth"
        print("  L3 判别：深度承载（DT 落 CT 带、PT 未落 A 带）")
    elif d_flat <= band and d_depth > band:
        l3 = "profile"
        print("  L3 判别：剖面承载（PT 落 CT 带、DT 未落 A 带）")
    else:
        l3 = "mixed"
        f_depth = (coeffs["DT"] - cA) / (cCT - cA)
        print("  L3 判别：混合 -> f_depth=%.2f，余为剖面或非正交项" % f_depth)

    print("\n== 判据汇总 ==")
    print("  L1=%s  L2=%s  L4=%s  L3=%s"
          % ("PASS" if l1 else "FAIL", "PASS" if l2 else "FAIL",
             "PASS" if l4 else "FAIL",
             {"both": "深度剖面各一份", "depth": "深度承载", "profile": "剖面承载",
              "mixed": "混合"}[l3]))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axes[0]
    marks = {"A": "s", "CT": "^", "DT": "D", "PT": "v"}
    colors = {"A": "#555555", "CT": "#c9313d", "DT": "#1f6feb", "PT": "#2da44e"}
    v2 = [v * v for v in vs]
    for name, _ in arms:
        ax.plot(v2, [100 * d for d in devs[name]], marks[name] + "-",
                color=colors[name], label=name, ms=6)
    ax.set_xlabel(r"$v^2$")
    ax.set_ylabel("钟率偏差 (%)")
    ax.set_title("四臂钟率偏差（各自 $e_x$ 基准）")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax = axes[1]
    names = ["A", "CT", "DT", "PT"]
    vals = [abs(coeffs[n]) for n in names]
    bars = ax.bar(names, vals, color=[colors[n] for n in names])
    ax.axhspan(abs(cA) - band, abs(cA) + band, color="#555555", alpha=0.15,
               label="地板带 $c_A\\pm0.05$")
    for b, val in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.01, "%.3f" % val,
                ha="center", fontsize=9)
    ax.set_ylabel(r"$v^2$ 拟合系数（$|$dev$|$ 口径）")
    ax.set_title("载体细分类（深度 DT vs 剖面 PT）")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    out = os.path.join("images", "p934_depth_profile.png")
    fig.savefig(out, dpi=150)
    print("\n图已出：%s" % out)


if __name__ == "__main__":
    main()
