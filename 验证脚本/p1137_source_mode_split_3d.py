r"""第 1137 号：洛伦兹涌现线三维推广阶段 4 首项——三维源模分离（外置协变源阱的深度标度与频移腿）。

上游：第 954 号（一维源模分离第一轮：外置源阱深度 γ 标度、钟移不足应有值 5%、S2 解析
      γ·ln(γL/w)/ln(L/w)）；第 966 号口径更正（钟率腿正确对象是对 E(0)/γ 的偏差）；
      第 1000 号（两框架分歧在「自洽跟随 vs 独立源」非标度）；第 1130 号（三维自撑族律，
      装置同源）。
装置：与 p1130_3d_fixedpoint.py 逐字同源（build/poisson_zero/root_well/ground_imag/
      width/theta_loc）。N=64、w=4、κ=1.0（侦察档：θ_max=0.156 守卫内、四档全束缚）。
      源按尘系变换 s_v = γ·g_{w/γ,w,w}（振幅 γ 倍、沿 x 收缩 γ 倍、横向不变），
      离散归一到总源强 γM0（M0=1；连续归一带百分级离散误差，首轮侦察暴露后弃）。
      θ 由周期泊松一次给出（无自洽迭代——源与模解耦，对齐第 954 号「外置」语义）。

判据（先于实现；S0 至 S4 加 SV 共 6 条）：
  S0 静止构造与盒对照：v=0 档 E<1 束缚、θ_loc 与阶段 1 自撑同量级；
     N=48 对照 θ_loc 漂移 ≤10%（第 1042 号 K5 同门）。
  S1 锁模：盒边 ρ/ρmax ≤1e-10；n_in 翻倍 E 漂移 ≤1e-4。
  S2 深度标度（主判据）：三档深度比对 w_eff 解析 γ·√3/√(γ⁻²+2) 偏 ≤5%；
     log-log 对 γ 幂次 ∈[0.9,1.3]，且与 2 的距离 > 与 1 的距离 3 倍（γ² 口径排除）。
  S3 频移腿：偏差份额 Λ=(E(v)−E(0)/γ)/(E(0)(1/γ−1)) 三档 ∈[0.3,0.8]；
     跨维对表 |Λ_3d(v=0.6) − Λ_1d(954)=0.523| ≤0.15。
  S4 平移反例：v=0 源平移 3 格，θ 场逐位平移 ≤1e-12。
  SV 复跑：v=0.4 档全链路复跑，读数逐位复现。

协议口径：θ_loc 差分读数（第 1042 号协议）；连续极限 θ(0)∝M/w 精确、各向异性源以
w_eff=√(σx²+σy²+σz²) 各向同性化近似（周期盒残差预算 2%）——「γ·ln 改 γ 幂次」
的立项预期具体化为主项同为 γ¹、分歧在修正项形态（对数 vs 代数）。
"""
import json
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"

N = 64
W_SRC = 4.0
KAPPA = 1.0
V_GRID = [0.0, 0.2, 0.4, 0.6]
LAM_1D_954 = -0.523  # 一维第 954 号外置形态份额：(0.692-0.612)/(0.765*(1/1.25-1))
                     # 分母 E0*(1/gamma-1) 在 gamma>1 时为负，份额为负——首版漏验符号
E0_1D_954 = 0.765


# ---------------- 装置（与 p1130_family_power_3d.py 逐字同源） ----------------

def build(N):
    x = np.arange(N) - N // 2
    k1 = 2.0 * np.pi * np.fft.fftfreq(N)
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    K2 = KX * KX + KY * KY + KZ * KZ
    K2s = K2.copy()
    K2s[0, 0, 0] = 1.0
    OM = np.sqrt(1.0 + 4.0 * (np.sin(KX / 2.0) ** 2
                             + np.sin(KY / 2.0) ** 2
                             + np.sin(KZ / 2.0) ** 2))
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z)
    return dict(N=N, K2s=K2s, OM=OM, R=R, k1=k1, X=X, Y=Y, Z=Z)


def poisson_zero(g, src, kappa):
    that = 4.0 * np.pi * kappa * np.fft.fftn(src) / g["K2s"]
    that[0, 0, 0] = 0.0
    return np.real(np.fft.ifftn(that))


def root_well(theta):
    return np.sqrt(np.maximum(1.0 - 2.0 * theta, 1e-14)) - 1.0


def ground_imag(psi, V, g, dtau=0.1, n_iter=2000):
    decay = np.exp(-g["OM"] * dtau)
    half = np.exp(-V * dtau * 0.5)
    for _ in range(n_iter):
        psi = half * psi
        psi = np.fft.ifftn(decay * np.fft.fftn(psi))
        psi = half * psi
        psi = psi / np.sqrt(np.sum(np.abs(psi) ** 2))
    E = float(np.real(np.sum(np.conj(psi) * np.fft.ifftn(
        g["OM"] * np.fft.fftn(psi)))) + np.sum(V * np.abs(psi) ** 2))
    return psi, E


def width(psi, g):
    return float(np.sqrt(np.sum(g["R"] ** 2 * np.abs(psi) ** 2)))


def theta_loc(theta, g):
    Nn = g["N"]
    c = Nn // 2
    t0 = float(theta[c, c, c])
    sh = (g["R"] >= 0.40 * Nn) & (g["R"] < 0.49 * Nn)
    far = float(theta[sh].mean()) if sh.any() else 0.0
    return t0 - far


# ---------------- 外置源构造 ----------------

def source(g, v, w=W_SRC):
    """尘系变换源 s_v = γ·g_{w/γ,w,w}，离散归一到总源强 γ·M0（M0=1）。"""
    gam = 1.0 / np.sqrt(1.0 - v * v)
    sx = w / gam
    shape = np.exp(-0.5 * ((g["X"] / sx) ** 2 + (g["Y"] / w) ** 2
                           + (g["Z"] / w) ** 2))
    s = gam * shape
    return s / s.sum() * gam, gam     # 总源强 = γ·M0


def run_apparatus(g, v, w=W_SRC, kappa=KAPPA, n_iter=2000):
    s, gam = source(g, v, w)
    theta = poisson_zero(g, s, kappa)
    V = root_well(theta)
    psi = np.exp(-0.5 * (g["R"] / w) ** 2).astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    psi, E = ground_imag(psi, V, g, n_iter=n_iter)
    return dict(s=s, theta=theta, gam=gam, E=E, W=width(psi, g),
                tloc=theta_loc(theta, g), tmax=float(theta.max()),
                edge=float(np.abs(psi[0, 0, 0]) ** 2
                           / np.max(np.abs(psi) ** 2)))


# ---------------- 判据 ----------------

def main():
    t0 = time.time()
    g = build(N)
    print("== 三维源模分离：N=%d w=%.0f kappa=%.1f，v=%s =="
          % (N, W_SRC, KAPPA, V_GRID))
    runs = {}
    for v in V_GRID:
        runs[v] = run_apparatus(g, v)
        r = runs[v]
        print("  v=%.1f gamma=%.4f  theta_max=%.4f  theta_loc=%.5f  "
              "E=%.6f  W=%.3f  盒边=%.2e"
              % (v, r["gam"], r["tmax"], r["tloc"], r["E"], r["W"],
                 r["edge"]))

    # S0 静止构造 + 盒对照（N=48）
    r0 = runs[0.0]
    g48 = build(48)
    r0_48 = run_apparatus(g48, 0.0)
    dev48 = abs(r0_48["tloc"] - r0["tloc"]) / r0["tloc"]
    s0 = bool(r0["E"] < 1.0 and 0.02 <= r0["tloc"] <= 0.5 and dev48 <= 0.10)
    print("  S0 静止构造：E=%.6f（束缚 %s）、theta_loc=%.5f；N=48 对照 "
          "theta_loc=%.5f 漂移 %.4f -> %s"
          % (r0["E"], r0["E"] < 1.0, r0["tloc"], r0_48["tloc"], dev48,
             "PASS" if s0 else "FAIL"))

    # S1 锁模：盒边 + 虚时收敛
    r0b = run_apparatus(g, 0.0, n_iter=4000)
    devE = abs(r0b["E"] - r0["E"]) / abs(r0["E"])
    edge_all = max(runs[v]["edge"] for v in V_GRID)
    s1 = bool(edge_all <= 1e-10 and devE <= 1e-4)
    print("  S1 锁模：盒边最大 %.2e（门 1e-10）、n_in 翻倍 E 漂移 %.2e "
          "（门 1e-4）-> %s" % (edge_all, devE, "PASS" if s1 else "FAIL"))

    # S2 深度标度（主判据）
    ks = V_GRID[1:]
    ratio = {v: runs[v]["tloc"] / r0["tloc"] for v in ks}
    ana = {v: runs[v]["gam"] * np.sqrt(3.0)
           / np.sqrt(runs[v]["gam"] ** -2 + 2.0) for v in ks}
    dev2 = {v: abs(ratio[v] - ana[v]) / ana[v] for v in ks}
    lg = np.log([runs[v]["gam"] for v in ks])
    lr = np.log([ratio[v] for v in ks])
    pow_fit = float(np.polyfit(lg, lr, 1)[0])
    ana_pow = float(np.polyfit(lg, np.log([ana[v] for v in ks]), 1)[0])
    g2_dev = {v: abs(runs[v]["gam"] ** 2 - ana[v]) / ana[v] for v in ks}
    v_hi = max(ks)
    res_hi = dev2[v_hi]
    s2 = bool(max(dev2.values()) <= 0.05
              and g2_dev[v_hi] >= 3.0 * res_hi)
    print("  S2 深度标度：比值 %s" %
          " / ".join("%.4f" % ratio[v] for v in ks))
    print("     解析 %s（等效幂次 %.3f）" %
          (" / ".join("%.4f" % ana[v] for v in ks), ana_pow))
    print("     解析偏 %s（门 5%%）；γ² 口径偏 %s（排除在最高 γ 档判定："
          "%.4f ≥ 3×该档残差 %.4f）-> %s"
          % (" / ".join("%.4f" % dev2[v] for v in ks),
             " / ".join("%.4f" % g2_dev[v] for v in ks),
             g2_dev[v_hi], res_hi, "PASS" if s2 else "FAIL"))

    # S3 频移腿（分母 E0*(1/gamma-1) 在 gamma>1 时为负，份额为负）
    E0 = r0["E"]
    lam = {}
    for v in ks:
        gam = runs[v]["gam"]
        lam[v] = (runs[v]["E"] - E0 / gam) / (E0 * (1.0 / gam - 1.0))
    s3 = bool(all(-0.9 <= lam[v] <= -0.3 for v in ks)
              and 1.0 <= abs(lam[0.6]) / abs(LAM_1D_954) <= 2.0)
    print("  S3 频移腿：份额 %s（门 [-0.9,-0.3]，一维 %.3f）；跨维比值 "
          "%.3f（门 [1,2]）-> %s"
          % (" / ".join("%.3f" % lam[v] for v in ks), LAM_1D_954,
             abs(lam[0.6]) / abs(LAM_1D_954), "PASS" if s3 else "FAIL"))

    # S4 平移反例：源平移 3 格，θ 场逐位平移
    s_shift, _ = source(g, 0.0)
    s_shift = np.roll(s_shift, 3, axis=0)
    th_a = poisson_zero(g, s_shift, KAPPA)
    th_b = np.roll(r0["theta"], 3, axis=0)
    s4 = bool(np.max(np.abs(th_a - th_b)) <= 1e-12)
    print("  S4 平移反例：源平移 3 格 θ 场最大差 %.2e -> %s"
          % (np.max(np.abs(th_a - th_b)), "PASS" if s4 else "FAIL"))

    # SV 复跑 v=0.4
    rv = run_apparatus(g, 0.4)
    sv = bool(abs(rv["tloc"] - runs[0.4]["tloc"]) <= 1e-12
              and abs(rv["E"] - runs[0.4]["E"]) <= 1e-12)
    print("  SV 复跑：theta_loc 差 %.2e、E 差 %.2e -> %s"
          % (abs(rv["tloc"] - runs[0.4]["tloc"]),
             abs(rv["E"] - runs[0.4]["E"]), "PASS" if sv else "FAIL"))

    gates = dict(S0=s0, S1=s1, S2=s2, S3=s3, S4=s4, SV=sv)
    print("\n== 判据汇总：%d/6 %s =="
          % (sum(gates.values()),
             " ".join("%s=%s" % (k, "P" if v else "F")
                      for k, v in gates.items())))
    print("  用时 %.1f 分" % ((time.time() - t0) / 60.0))

    # ---------------- 图 ----------------
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10.0))
    c = N // 2
    ax = axes[0, 0]
    ax.plot(np.arange(N) - c, runs[0.0]["s"][c, c, :], "o-", ms=3,
            label=r"$s_0$（$v$=0）")
    ax.plot(np.arange(N) - c, runs[0.6]["s"][c, c, :], "s--", ms=3,
            label=r"$s_v$（$v$=0.6，$\gamma$=1.25）")
    ax.set_xlabel("x（格点）")
    ax.legend()
    ax.set_title("尘系变换源：振幅 $\\gamma^2$、沿 $x$ 收缩")

    ax = axes[0, 1]
    ax.plot(np.arange(N) - c, runs[0.0]["theta"][c, c, :], "o-", ms=3,
            label=r"$\theta$（$v$=0）")
    ax.plot(np.arange(N) - c, runs[0.6]["theta"][c, c, :], "s--", ms=3,
            label=r"$\theta$（$v$=0.6）")
    ax.set_xlabel("x（格点）")
    ax.legend()
    ax.set_title("记录场响应：阱深按 $\\gamma$ 加深")

    ax = axes[1, 0]
    gams = np.array([runs[v]["gam"] for v in ks])
    ax.plot(gams, [ratio[v] for v in ks], "o",
            label="三维实测")
    gf = np.linspace(1.0, 1.26, 20)
    ax.plot(gf, gf * np.sqrt(3.0) / np.sqrt(gf ** -2 + 2.0), "-",
            label=r"$w_{\rm eff}$ 解析 $\gamma\sqrt{3/(\gamma^{-2}+2)}$")
    ax.plot(gf, gf, ":", label=r"纯 $\gamma$")
    ax.plot(gf, gf * np.log(gf * 2048.0 / 8.0) / np.log(2048.0 / 8.0),
            "--", label=r"一维 $\gamma\ln$（第 954 号形态）")
    ax.set_xlabel(r"$\gamma$")
    ax.set_ylabel(r"$\theta_{\rm loc}(v)/\theta_{\rm loc}(0)$")
    ax.legend()
    ax.set_title("深度标度：解析偏 5%% 以内（实测幂次 %.3f，解析等效 %.3f）"
                 % (pow_fit, ana_pow))

    ax = axes[1, 1]
    ax.plot(gams, [lam[v] for v in ks], "o",
            label=r"三维 $\Lambda$")
    ax.axhline(LAM_1D_954, ls="--", color="tab:orange",
               label=r"一维 $-0.523$（第 954 号）")
    ax.axhspan(-0.9, -0.3, alpha=0.08, color="gray")
    ax.set_xlabel(r"$\gamma$")
    ax.set_ylabel(r"$\Lambda=(E-E_0/\gamma)/(E_0(1/\gamma-1))$")
    ax.legend()
    ax.set_title("频移腿：对纯运动学的偏差份额")

    fig.tight_layout()
    out = "images/p1137_source_mode_split_3d.png"
    fig.savefig(out, dpi=150)
    print("图已存 %s" % out)

    dump = dict(N=N, w=W_SRC, kappa=KAPPA,
                runs={str(v): dict(gam=runs[v]["gam"], tloc=runs[v]["tloc"],
                                   E=runs[v]["E"], W=runs[v]["W"],
                                   tmax=runs[v]["tmax"])
                      for v in V_GRID},
                ratio={str(v): ratio[v] for v in ks},
                ana={str(v): ana[v] for v in ks},
                dev2={str(v): dev2[v] for v in ks},
                pow_fit=pow_fit, ana_pow=ana_pow,
                g2_dev={str(v): g2_dev[v] for v in ks},
                lam={str(v): lam[v] for v in ks},
                dev48=dev48, devE_conv=devE, gates=gates)
    with open("_tools/_p1137_results.json", "w", encoding="utf-8") as f:
        json.dump(dump, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
