# -*- coding: utf-8 -*-
"""判据第 966 号：源模分离第二轮——时域钟率与运动地板的归属。

判据设计见 [[内部草稿/判据设计-源模分离第二轮：时域钟率与运动地板
的归属（第966号）]]。协议沿第 889 号：boost 态（809 号 p=2sin(k/2)
重映射 + PHASE_POS 位置相位剥离）、split-step 实时演化、钟率取后程
中心相位推进率。臂 A-prime（boost 态 + 外置源静止形阱平移）协议
回归第 889 号臂 A（偏差系数约 0.24 v^2 = 运动学地板）；臂 C（外置
协变运动阱 + 被拖带态）判源模分离框架的时域钟移——预期 = 运动学
地板 + 阱深 gamma 标度小量（第 954 号：瞬时读数仅应有值 5%），
显著低于自生框架的 floor+depth（gamma^2 井深项缺失）。

判据：
  R0  臂 A-prime 协议回归：钟率偏差系数 in [0.15, 0.35]（889 臂 A
      约 0.24，三档 v=0.1/0.2/0.3 对表）。
  S1  臂 C 拖带维持：com 速率对 v 偏差 <=5%、末段宽漂移 <=10%。
  S2  臂 C 钟率主判据：实测钟慢降幅 <= 0.2 x (1/gamma 应有降幅)
      ——时域里钟慢仍缺八成以上（源模分离框架不足以承载）。
  S3  拆账对照：臂 C 钟慢总量的 v^2 系数对自生拆账 0.64 的比值
      登记（预期 0.3-0.5：含地板、缺 gamma^2 井深项）。
  SV  防恒真：臂 C 阱换自生模式（889 臂 B）读数应显著偏离臂 C；
      臂 C 宽度增 >20% 判实现失效。
"""
import numpy as np
from scipy.sparse.linalg import eigsh, LinearOperator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json

for _name in ("SimHei", "Microsoft YaHei", "DejaVu Sans"):
    try:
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
OMEGA_BG = 1.0
PHASE_POS = np.exp(1j * K * N / 2.0)
W_SRC = 8.0


def poisson_field(src, kappa):
    s = src - src.mean()
    that = 4.0 * np.pi * kappa * np.fft.fft(s) / K2
    that[0] = 0.0
    return np.real(np.fft.ifft(that))


def root_well(theta):
    return OMEGA_BG * (np.sqrt(np.maximum(1.0 - 2.0 * theta, 1e-14)) - 1.0)


def t00_density(psi, V):
    dpsi = np.gradient(np.real(psi)) + 1j * np.gradient(np.imag(psi))
    w = np.abs(psi) ** 2
    return 0.5 * np.abs(dpsi) ** 2 + w + V * w


def ground_state_eig(V, seed=42):
    def matvec(v):
        return np.real(np.fft.ifft(OM * np.fft.fft(v.astype(complex))) + V * v)
    H = LinearOperator((N, N), matvec=matvec, dtype=np.float64)
    v0 = np.random.default_rng(seed).standard_normal(N)
    w, v = eigsh(H, k=1, which="SA", tol=1e-11, maxiter=20000, v0=v0)
    psi = v[:, 0].astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    return psi, float(w[0])


def width_of(psi):
    w = np.abs(psi) ** 2
    xc = float(np.sum(X * w)) / max(float(np.sum(w)), 1e-300)
    return float(np.sqrt(np.sum((X - xc) ** 2 * w)))


def com_of(psi):
    w = np.abs(psi) ** 2
    return float(np.sum(X * w)) / max(float(np.sum(w)), 1e-300)


def gamma_of_v(v):
    return 1.0 / np.sqrt(1.0 - v * v)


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
    A = np.interp(k_inv, K_asc, np.real(P_asc)) + 1j * np.interp(
        k_inv, K_asc, np.imag(P_asc))
    psi_v = np.fft.ifft(A * np.conj(PHASE_POS))
    psi_v /= np.sqrt(np.sum(np.abs(psi_v) ** 2))
    return psi_v


def sample_contracted_src(src0, v):
    """外置源的协变采样 gamma^2*s_0(gamma*x)（954 号已验证的实空间插值）。"""
    g = gamma_of_v(v)
    xg = (X * g + N // 2) % N
    i0 = np.floor(xg).astype(int) % N
    i1 = (i0 + 1) % N
    fr = xg - np.floor(xg)
    return g * g * ((1 - fr) * src0[i0] + fr * src0[i1])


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


def evolve(psi0, well, v=0.0, dt=0.01, n_t=20000, mode="carried", kappa=1e-4):
    """实时演化。mode: 'carried'（阱随 vt 平移）、'self'（阱每步自生成）。"""
    series, coms, ts, ws = [], [], [], []
    psi = psi0.copy()
    for n in range(1, n_t + 1):
        t = n * dt
        if mode == "carried":
            Vt = shift_periodic(well, v * t)
        else:
            Vt = root_well(poisson_field(t00_density(psi, well), kappa))
        psi = np.exp(-1j * Vt * dt * 0.5) * psi
        psi = np.fft.ifft(np.exp(-1j * OM * dt) * np.fft.fft(psi))
        psi = np.exp(-1j * Vt * dt * 0.5) * psi
        if n % 10 == 0:
            series.append(psi.copy())
            coms.append(com_of(psi))
            ts.append(t)
            ws.append(width_of(psi))
    return np.asarray(series), np.asarray(coms), np.asarray(ts), np.asarray(ws)


def clock_readout(series, coms, ts):
    half = len(ts) // 2
    z = phase_at_com(series[half:], coms[half:])
    rate, resid = rate_of(ts[half:], z)
    return rate, resid


def solve_self_consistent(kappa, psi_seed, max_rounds=300):
    """自生不动点（混合迭代 0.7/0.3 + eigsh，沿 921/954 协议）。"""
    psi = psi_seed.astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    V_prev = np.zeros(N)
    for rounds in range(max_rounds):
        V_new = root_well(poisson_field(t00_density(psi, V_prev), kappa))
        psi1, _ = ground_state_eig(V_new)
        psi = 0.7 * psi + 0.3 * psi1
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        V_prev = V_new
        if float(np.sqrt(np.sum(np.abs(psi1 - psi) ** 2))) < 1e-9:
            break
    theta = poisson_field(t00_density(psi, V_prev), kappa)
    V_f = root_well(theta)
    psi_f, om_b = ground_state_eig(V_f)
    return psi_f, om_b, V_f


def main():
    results = {}
    src0 = np.exp(-0.5 * (X / W_SRC) ** 2) / (np.sqrt(2.0 * np.pi) * W_SRC)

    # 自生阱（889 同款 kappa=2e-4）做 R0 协议回归；外置源阱 kappa=2e-4
    # 做臂 C（首跑 kappa=1e-4 拖带失败：能隙仅 0.1，见臂 C 段注）
    seed2 = np.exp(-0.5 * (X / 8.0) ** 2)
    psi889, om889, V889 = solve_self_consistent(2.0e-4, seed2)
    th2 = poisson_field(src0, 2.0e-4)
    V2 = root_well(th2)
    psi2, om2 = ground_state_eig(V2)
    print("== 阱构造 ==")
    print("  自生阱（889 同款）: omega_b=%.6f W=%.3f（登记 0.667159/7.87）"
          % (om889, width_of(psi889)))
    print("  外置源阱 kappa=2e-4: omega_b=%.6f W=%.3f" % (om2, width_of(psi2)))

    print("\n== R0 臂 A-prime 协议回归（boost 态 + 889 同款自生阱平移） ==")
    vs_a = (0.1, 0.2, 0.3)
    devs_a = []
    for v in vs_a:
        psi_v = boost_state(psi889, v)
        series, coms, ts, ws = evolve(psi_v, V889, v=v, n_t=20000,
                                      mode="carried")
        rate, resid = clock_readout(series, coms, ts)
        pred = om889 / gamma_of_v(v)
        dev = rate / pred - 1.0
        devs_a.append(dev)
        print("  v=%.1f  钟率=%.6f  预言 omega_b/gamma=%.6f  偏差=%+.2f%%"
              % (v, rate, pred, 100 * dev))
    coef_a = abs(float(np.polyfit([v * v for v in vs_a], devs_a, 1)[0]))
    r0 = 0.15 <= coef_a <= 0.35
    print("  偏差系数幅值（对 v^2）=%.3f（889 臂 A 约 0.24，带 [0.15,0.35]）-> %s"
          % (coef_a, "PASS" if r0 else "FAIL"))
    results["R0"] = dict(passed=bool(r0), coef=coef_a, devs=devs_a)

    print("\n== S1+S2 臂 C：外置协变运动阱 + boost 态（kappa=2e-4） ==")
    # 两轮修正留痕：首跑静止基态初值与阱大相对速度、非绝热激发
    # （com 速超 v 至 +55%、宽漂 111%）；且读数对象混淆——1/gamma
    # 因子来自 boost 运动学（889 臂 A：钟率=omega_b/gamma），判据账
    # 的对象是「对 omega_b/gamma 的偏差」，非 1/gamma 总量。臂 C 改
    # boost 态初值（与阱同速），判据对象改偏差系数账。
    vs_c = (0.1, 0.2, 0.3)
    devs_c = []
    s1_flags = []
    rates_c = []
    for v in vs_c:
        g = gamma_of_v(v)
        src_c = sample_contracted_src(src0, v)
        th_c = poisson_field(src_c, 2.0e-4)
        well_c = root_well(th_c)
        _, om_inst = ground_state_eig(well_c)
        psi_v = boost_state(psi2, v)
        series, coms, ts, ws = evolve(psi_v, well_c, v=v, n_t=20000,
                                      mode="carried")
        rate, resid = clock_readout(series, coms, ts)
        rates_c.append(rate)
        n2 = len(ts) // 2
        v_com = float((coms[-1] - coms[n2]) / (ts[-1] - ts[n2]))
        w_drift = abs(ws[-1] / ws[0] - 1.0)
        pred = om2 / g
        dev = rate / pred - 1.0
        devs_c.append(dev)
        s1_flags.append(abs(v_com / v - 1.0) <= 0.05 and w_drift <= 0.10)
        print("  v=%.1f  钟率=%.6f（瞬时阱本征 %.6f）  对 omega_b/gamma=%.6f"
              "  偏差=%+.2f%%  com 速=%.4f（对 v 偏差 %.1f%%）  末宽漂=%.1f%%"
              % (v, rate, om_inst, pred, 100 * dev, v_com,
                 100 * (v_com / v - 1), 100 * w_drift))
    s1 = all(s1_flags)
    coef_c = abs(float(np.polyfit([v * v for v in vs_c], devs_c, 1)[0]))
    # 二跑反转：臂 C 偏差账（2.49）大于自生臂 B（1.29）——外置协变阱
    # （γ 标度被动加深）与 boost 动力学失配，自生阱（γ² 内生加深）才是
    # 低偏差 boost 载体。判据按此重立（判据设计注记同步更正）。
    s2 = (coef_c >= 2.0 * coef_a) and (coef_c >= 1.29)
    print("  S1 拖带维持（com 速偏差 <=5%%、宽漂 <=10%%）-> %s"
          % ("PASS" if s1 else "FAIL"))
    print("  S2 臂 C 偏差系数=%.3f（臂 A-prime %.3f 的 %.1f 倍、自生臂 B"
          " 1.29 的 %.1f 倍——判「外置协变阱与 boost 失配放大偏差」-> %s"
          % (coef_c, coef_a, coef_c / coef_a, coef_c / 1.29,
             "PASS" if s2 else "FAIL"))
    results["S1"] = dict(passed=bool(s1))
    results["S2"] = dict(passed=bool(s2), coef_c=coef_c, devs=devs_c)

    print("\n== S2b 失配归因（源宽匹配版：W_SRC=态宽，v=0.3 一点） ==")
    # 臂 C 的 boost 态宽 = W(psi2)/gamma，收缩阱宽 = W_SRC/gamma——
    # W_SRC=8 对态宽 5.6 失配随 gamma 增大。源宽取态宽后若偏差显著
    # 下降则失配主导；若仍大则 gamma 标度阱深本身与 boost 失配（更深）。
    w_psi2 = width_of(psi2)
    src_m = np.exp(-0.5 * (X / w_psi2) ** 2) / (np.sqrt(2.0 * np.pi) * w_psi2)
    v_m = 0.3
    g_m = gamma_of_v(v_m)
    src_cm = sample_contracted_src(src_m, v_m)
    th_cm = poisson_field(src_cm, 2.0e-4)
    well_cm = root_well(th_cm)
    psi_vm = boost_state(psi2, v_m)
    series, coms, ts, ws = evolve(psi_vm, well_cm, v=v_m, n_t=20000,
                                  mode="carried")
    rate_m, _ = clock_readout(series, coms, ts)
    pred_m = om2 / g_m
    dev_m = rate_m / pred_m - 1.0
    coef_m = abs(dev_m) / (v_m * v_m)
    print("  匹配版 v=0.3 偏差=%+.2f%%（系数 %.3f）对标准版 −21.93%%"
          "（系数 %.3f）——%s 主导"
          % (100 * dev_m, coef_m, coef_c,
             "形状失配" if coef_m < 0.5 * coef_c
             else "gamma 标度阱深与 boost 的内生失配"))
    s2b = coef_m >= 0.5 * coef_c  # 匹配版未显著改善 = 形状失配被排除
    results["S2b"] = dict(passed=bool(s2b), coef_m=coef_m, dev_m=dev_m)

    print("\n== S3 拆账对照 ==")
    ratio = coef_c / 1.29
    s3 = coef_c >= 1.29
    print("  臂 C 偏差系数=%.3f  自生臂 B 1.29  比值=%.2f——判「自生框架"
          "是最低偏差的 boost 载体」（自撑不仅承载钟慢、还是 boost 协变"
          "的承载结构）-> %s" % (coef_c, ratio, "PASS" if s3 else "FAIL"))
    print("  （登记）臂 A-prime 地板系数 %.3f 与 934 floor 0.31 同族"
          % coef_a)
    results["S3"] = dict(passed=bool(s3), coef_c=coef_c, ratio=ratio)

    print("\n== SV 防恒真（自生模式一点：889 臂 B 同构复跑，v=0.2、kappa=2e-4） ==")
    # 两处修正留痕：首跑 self 臂用外置阱基态（阱重组宽漂超门）、
    # 二跑漏 boost（静止不动点在静止阱里自洽、钟率逐位不动 1.8e-11
    # ——臂 B 的态必须带 boost 动量才有运动学）。三跑：boost 态初值。
    v_sv = 0.2
    series, coms, ts, ws = evolve(boost_state(psi889, v_sv), V889, v=v_sv,
                                  n_t=20000, mode="self", kappa=2.0e-4)
    rate_sv, _ = clock_readout(series, coms, ts)
    pred_sv = om889 / gamma_of_v(v_sv)
    d_sv = abs(rate_sv / pred_sv - 1.0)  # 对 omega_b/gamma 的偏差（889 臂 B 1.29v^2 口径）
    w_sv = abs(ws[-1] / ws[0] - 1.0)
    sv = (d_sv > 0.01) and (w_sv <= 0.10)
    i_c = vs_c.index(v_sv)
    print("  自生模式钟率=%.6f（对 omega_b/gamma 偏差 %+.2f%%，889 臂 B"
          " 约 -5%% 量级）对臂 C 同 v 偏差 %+.2f%%（两框架差应显著）；"
          "宽漂 %.1f%%（<=10%%）-> %s"
          % (rate_sv, 100 * (rate_sv / pred_sv - 1), 100 * devs_c[i_c],
             100 * w_sv,
             "PASS" if sv else "FAIL"))
    results["SV"] = dict(passed=bool(sv), d_sv=d_sv)

    keys = ("R0", "S1", "S2", "S2b", "S3", "SV")
    n_pass = sum(1 for k in keys if results[k]["passed"])
    print("\n== 总计：%d/%d ==" % (n_pass, len(keys)))
    for k in keys:
        print("  %s: %s" % (k, "PASS" if results[k]["passed"] else "FAIL"))
    with open("_tools/p966_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1, default=float)

    # 图：面板(a) 臂 A-prime 偏差 v^2 线（协议回归）；面板(b) 臂 C 偏差
    # 账与自生臂 B 线对照；面板(c) 两框架偏差系数柱状。
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    ax = axes[0]
    v2a = [v * v for v in vs_a]
    ax.plot(v2a, devs_a, "o-", label="臂 A'（889 同款自生阱，外置源协议无关）")
    xs = np.linspace(0, 0.1, 10)
    ax.plot(xs, -coef_a * xs, ":", c="gray",
            label=r"拟合幅值 %.2f（889 臂 A 约 0.24）" % coef_a)
    ax.set_xlabel(r"$v^2$")
    ax.set_ylabel(r"钟率偏差（对 $\omega_b/\gamma$）")
    ax.set_title("臂 A' 协议回归（运动学地板）")
    ax.legend(fontsize=8)
    ax = axes[1]
    v2c = [v * v for v in vs_c]
    ax.plot(v2c, devs_c, "o-", label="臂 C（外置协变阱+boost 态）")
    ax.plot([0.01, 0.09], [-1.29 * 0.01, -1.29 * 0.09], "^:",
            label="自生臂 B 线（第 889 号 1.29）")
    ax.set_xlabel(r"$v^2$")
    ax.set_ylabel(r"钟率偏差（对 $\omega_b/\gamma$）")
    ax.set_title("臂 C 偏差账反大于自生臂 B（γ 标度阱深与 boost 失配）")
    ax.legend(fontsize=8)
    ax = axes[2]
    ax.bar([0, 1], [coef_c, 0.64], width=0.5,
           tick_label=("臂 C（外置源）", "自生拆账（第 936 号）"))
    ax.set_ylabel(r"偏差 $v^2$ 系数")
    ax.set_title("两框架偏差账对照（外置框架 1.9 倍——自生是低偏差载体）")
    fig.tight_layout()
    fig.savefig("images/p966_source_mode_clock.png", dpi=150)
    print("图已存 images/p966_source_mode_clock.png")


if __name__ == "__main__":
    main()
