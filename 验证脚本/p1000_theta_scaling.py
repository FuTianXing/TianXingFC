# -*- coding: utf-8 -*-
"""判据第 1000 号：源模分离第三轮——阱深标度的底模分离重测。

判据设计见 [[内部草稿/判据设计-源模分离第三轮：阱深标度的底模分离
重测与γ²口径检验（第1000号）]]。开工侦察：第 936 号 M2 的 θ_max
三档读数对 γ 假设偏差仅 +0.03% 至 +0.17%（对 γ² 为 -0.5% 至
-4.5%）——θ_max 是绝对峰值、含底模（A_km∝γ），γ 拟合胜出可能是
底模假象。本轮测自生 v 档对（889 臂 B 演化收敛末态）的局域差分
θ_loc（954 协议）真标度，判「γ² 加深」口径存废。

判据（读数对两假设预言的 RMS 残差比，>=3 倍择优、[1/3,3] 模糊）：
  J1  局域标度判别：theta_loc(v)/theta_loc(0) 对 H-γ（γ·ln 修正）
      与 H-γ2（γ²）的残差比——局域层真标度。
  J2  底模假象定量：theta_max 对 H-γ 的残差登记 + (theta_max -
      theta_loc) 的 γ 标度——解释 936 号 M2 的通过方式。
  J3  源强标度：M_v=∫T00 对 γ / γ² 残差比（H-γ2 的源强渠道）。
  SV  外置源阱同口径（954 号已测 γ 标度）作对照臂登记。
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


def theta_loc_readout(theta, com=0.0, r_b=60):
    """局域差分读数以态中心（com，阱底随动）为锚——首跑漏 com 锚、
    v 档读成 X=0 处的值导致 θ_loc 假负（就地更正）。"""
    i0 = int(round(com)) + N // 2
    i0 = max(1, min(N - 2, i0))
    far = np.abs(X - com) >= r_b
    th_far_max = float(theta[far].max())
    return float(theta[i0]), th_far_max, float(theta[i0]) - th_far_max


def solve_self_consistent(kappa, psi_seed, max_rounds=300):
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
    return psi_f, om_b, V_f, theta


def evolve_self(psi0, V0, v, kappa=2.0e-4, dt=0.01, n_t=20000):
    """889 臂 B 同构：阱每步由态自生成，返回末态与末帧阱。"""
    psi = psi0.copy()
    V = V0
    for n in range(1, n_t + 1):
        t = n * dt
        V = root_well(poisson_field(t00_density(psi, V), kappa))
        psi = np.exp(-1j * V * dt * 0.5) * psi
        psi = np.fft.ifft(np.exp(-1j * OM * dt) * np.fft.fft(psi))
        psi = np.exp(-1j * V * dt * 0.5) * psi
    theta_T = poisson_field(t00_density(psi, V), kappa)
    return psi, theta_T


def main():
    results = {}
    # 静止自生不动点（889 同款）
    seed = np.exp(-0.5 * (X / 8.0) ** 2)
    psi0, om0, V0, th0 = solve_self_consistent(2.0e-4, seed)
    th0_max = float(th0.max())
    _, _, th0_loc = theta_loc_readout(th0, 0.0)
    M0 = float(np.sum(t00_density(psi0, V0)))
    print("== 静止自生对（kappa=2e-4，889 同款） ==")
    print("  omega_b=%.6f W=%.3f theta_max=%.4f theta_loc=%.4f M=%.4f"
          % (om0, width_of(psi0), th0_max, th0_loc, M0))

    vs = (0.1, 0.2, 0.3)
    rows = []
    print("\n== 臂 B 演化收敛末态读数（v 三档） ==")
    for v in vs:
        g = gamma_of_v(v)
        psi_v0 = boost_state(psi0, v)
        psi_T, th_T = evolve_self(psi_v0, V0, v)
        th_max = float(th_T.max())
        com_T = float(np.sum(X * np.abs(psi_T) ** 2)) / max(
            float(np.sum(np.abs(psi_T) ** 2)), 1e-300)
        _, _, th_loc = theta_loc_readout(th_T, com_T)
        M_v = float(np.sum(t00_density(psi_T, root_well(th_T))))
        W = width_of(psi_T)
        com = float(np.sum(X * np.abs(psi_T) ** 2))
        rows.append(dict(v=v, g=g, th_max=th_max, th_loc=th_loc, M=M_v, W=W,
                         com=com, th_T=th_T))
        print("  v=%.1f  W=%.3f  com=%.2f  theta_max=%.4f（比 %.4f）  "
              "theta_loc=%.4f（比 %.4f）  M=%.4f（比 %.4f）"
              % (v, W, com, th_max, th_max / th0_max, th_loc,
                 th_loc / th0_loc, M_v, M_v / M0))

    def judge(name, ratios, pred_gamma, pred_gamma2):
        """读数比对两假设预言的 RMS 残差（对数域）。"""
        lg = np.array([np.log(r / pg) for r, pg in zip(ratios, pred_gamma)])
        l2 = np.array([np.log(r / pg) for r, pg in zip(ratios, pred_gamma2)])
        rg = float(np.sqrt(np.mean(lg ** 2)))
        r2 = float(np.sqrt(np.mean(l2 ** 2)))
        if max(rg, r2) <= 0:
            verdict = "不可判别"
        elif rg <= r2 / 3.0:
            verdict = "H-γ"
        elif r2 <= rg / 3.0:
            verdict = "H-γ2"
        else:
            verdict = "不可判别"
        print("  %s：对 H-γ 残差 RMS=%.2e、对 H-γ2 残差 RMS=%.2e"
              "（比 %.1f）-> %s" % (name, rg, r2, max(rg, r2) / min(rg, r2),
                                    verdict))
        return dict(verdict=verdict, rms_gamma=rg, rms_gamma2=r2,
                    pred_gamma=pred_gamma, pred_gamma2=pred_gamma2,
                    ratios=ratios)

    print("\n== J1 局域标度判别（theta_loc，H-γ=γ·ln 修正 vs H-γ2=γ²） ==")
    ratios_loc = [r["th_loc"] / th0_loc for r in rows]
    g_ln = [r["g"] * np.log(r["g"] * N / 8.0) / np.log(N / 8.0) for r in rows]
    g2 = [r["g"] ** 2 for r in rows]
    j1 = judge("theta_loc", ratios_loc, g_ln, g2)
    results["J1"] = j1

    print("\n== J2 底模假象定量（theta_max 与 底+远结构） ==")
    ratios_max = [r["th_max"] / th0_max for r in rows]
    pred_g_max = [r["g"] for r in rows]
    j2 = judge("theta_max", ratios_max, pred_g_max, g2)
    # 底+远结构分量（theta_max - theta_loc）的标度
    bg0 = th0_max - th0_loc
    ratios_bg = [(r["th_max"] - r["th_loc"]) / bg0 for r in rows]
    print("  （登记）(theta_max-theta_loc) 比：%s——底+远结构的 γ 标度核对"
          % np.array2string(np.array(ratios_bg), precision=4))
    results["J2"] = j2

    print("\n== J3 源强标度（M_v=∫T00） ==")
    ratios_M = [r["M"] / M0 for r in rows]
    j3 = judge("M_v", ratios_M, pred_g_max, g2)
    results["J3"] = j3

    print("\n== SV 外置源阱对照臂（954 号已测 γ 标度，登记） ==")
    print("  954 号外置源阱 theta_loc 比 1.024/1.108/1.281 对 γ·ln 解析"
          " 1.024/1.108/1.300（±2%）——若 J1 判 H-γ 则两框架同标度、"
          "口径统一；判 H-γ2 则维持结构分歧")

    n_pass = sum(1 for k in ("J1", "J2", "J3") if results[k]["verdict"]
                 not in ("不可判别",))
    print("\n== 判别完成：%d/3 项可判别 ==" % n_pass)
    for k in ("J1", "J2", "J3"):
        print("  %s: %s" % (k, results[k]["verdict"]))
    with open("_tools/p1000_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1, default=float)

    # 图：面板(a) 三读数的标度对照（实测比 vs γ 线 vs γ² 线）；
    # 面板(b) 对数残差条形（两假设）；面板(c) θ 剖面 v=0 与 v=0.3。
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    ax = axes[0]
    gsv = [1.0] + [r["g"] for r in rows]
    ax.plot(gsv, [1.0] + ratios_loc, "o-", label=r"$\theta_{\rm loc}$ 实测")
    ax.plot(gsv, [1.0] + g_ln, ":", c="gray", label=r"H-γ（$\gamma\ln$）")
    ax.plot(gsv, [1.0] + g2, "s--", label=r"H-γ2（$\gamma^2$）")
    ax.set_xlabel(r"$\gamma$")
    ax.set_ylabel("局域阱深比")
    ax.set_title("局域标度判别（J1）")
    ax.legend(fontsize=8)
    ax = axes[1]
    labels = (r"$\theta_{\rm loc}$", r"$\theta_{\max}$", r"$M_v$")
    rg_ = [results[k]["rms_gamma"] for k in ("J1", "J2", "J3")]
    r2_ = [results[k]["rms_gamma2"] for k in ("J1", "J2", "J3")]
    xx = np.arange(3)
    ax.bar(xx - 0.18, rg_, width=0.36, label="H-γ 残差")
    ax.bar(xx + 0.18, r2_, width=0.36, label=r"H-γ2 残差")
    ax.set_xticks(xx, labels)
    ax.set_yscale("log")
    ax.set_ylabel("对数域 RMS 残差")
    ax.set_title("两假设残差对照（J1/J2/J3）")
    ax.legend(fontsize=8)
    ax = axes[2]
    m = np.abs(X) < 80
    ax.plot(X[m], th0[m], label="v=0", lw=1.3)
    ax.plot(X[m], rows[-1]["th_T"][m], "--", label="v=0.3 末帧", lw=1.1)
    ax.set_xlabel("x")
    ax.set_ylabel(r"$\theta(x)$")
    ax.set_title("静止自生对剖面（参照）")
    ax.legend(fontsize=8)
    fig.delaxes(axes[2])
    fig.tight_layout()
    fig.savefig("images/p1000_theta_scaling.png", dpi=150)
    print("图已存 images/p1000_theta_scaling.png")


if __name__ == "__main__":
    main()
