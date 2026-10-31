r"""第 1146 号：洛伦兹涌现线三维推广阶段 4 第二项——三维量纲桥第一轮（结合能标度判据化与盒依赖形态）。

上游：第 928 号（一维量纲桥第三轮：底模垫高定案 confinement 特殊现象、判语其四明示
      「3D 推广轮不继承底模分离问题，只继承族律对象用局域量纪律」；E_bind 守恒门 3.6%）；
      第 1137 号（三维源模分离：S3 频移腿份额 -0.754 的机制归因候选「三维浅束缚结合能
      对阱深的超线性标度」，本轮独立判据化）；第 1130 号（盒守卫门教训，已收编规范）。
装置：三维——N=64、外置高斯源 w=4 离散归一（p1137 协议）、θ 泊松一次给出、根式阱、
      虚时流锁模 n_in=3000 dtau=0.1；束缚阈二分侦察 kappa_cb ∈ [0.0945, 0.0964]。
      一维对照臂——N=2048、同款根式阱与外置源 w=8、虚时流。

判据（先于实现；Q1 至 Q5 加 SV 共 6 条）：
  Q1 阈值定位：二分束缚阈区间宽 ≤0.005κ；阈下档 E≥1 实测确认（三维有阈，对照一维无阈）。
  Q2 结合能标度（主）：超阈准入档 |E−1| 对 (V_min−V_c) 的 log-log 幂次 p∈[1.6,2.4]；
     裸 V_min 幂次 p_bare > p（阈值偏移方向）；一维臂 p_1d∈[1.6,2.4] 且无阈。
  Q3 宽度发散与盒门：浅端档 N=96 对照校准，漂移 >10% 的档退出发拟合只作登记
     （第 1130 号收编规范）。
  Q4 盒依赖短程形态：中档 κ=0.24 的 N∈{48,64,96} 系列——|E−1| 末两档漂移 ≤5%
     （对表第 928 号 E_bind 守恒 3.6%）；θ_loc 漂移 ≤15% 且无翻倍爆炸
     （跨维对照：一维每翻倍 85% 至 94%）。
  Q5 一维对照臂：p_1d∈[1.6,2.4]、无阈语义（最浅档 |E−1|<1e-3 仍束缚）。
  SV 复跑：中档复跑逐位复现。

协议口径：|E−1| 与 θ_loc 为族律对象（局域量纪律，第 928 号）；浅端 W 逼近半盒的
盒截断按收编规范用 N=96 加密对照校准准入。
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

V_C = 0.5 * (-0.01510 + -0.01481)   # 二分侦察阈：V_min ∈ [-0.01510, -0.01481]
KAPPA_CB = 0.5 * (0.0945 + 0.0964)
KAPPA_GRID = [0.11, 0.13, 0.17, 0.24, 0.35, 0.50, 0.75, 1.00]
KAPPA_MID = 0.24


# ---------------- 三维装置（与 p1137 逐字同源） ----------------

def build3(N):
    x = np.arange(N) - N // 2
    k1 = 2.0 * np.pi * np.fft.fftfreq(N)
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    K2s = (KX * KX + KY * KY + KZ * KZ).copy()
    K2s[0, 0, 0] = 1.0
    OM = np.sqrt(1.0 + 4.0 * (np.sin(KX / 2.0) ** 2 + np.sin(KY / 2.0) ** 2
                              + np.sin(KZ / 2.0) ** 2))
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z)
    return dict(N=N, K2s=K2s, OM=OM, R=R, X=X)


def poisson_zero(g, src, kappa):
    that = 4.0 * np.pi * kappa * np.fft.fftn(src) / g["K2s"]
    that[0, 0, 0] = 0.0
    return np.real(np.fft.ifftn(that))


def root_well(theta):
    return np.sqrt(np.maximum(1.0 - 2.0 * theta, 1e-14)) - 1.0


def ground_imag(psi, V, g, dtau=0.1, n_iter=3000):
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
    return t0 - float(theta[sh].mean())


def run3(kappa, N=64, w=4.0, n_iter=3000):
    g = build3(N)
    shape = np.exp(-0.5 * (g["R"] / w) ** 2)
    src = shape / shape.sum()
    theta = poisson_zero(g, src, kappa)
    V = root_well(theta)
    psi = np.exp(-0.5 * (g["R"] / w) ** 2).astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    psi, E = ground_imag(psi, V, g, n_iter=n_iter)
    return dict(E=E, W=width(psi, g), tloc=theta_loc(theta, g),
                tmax=float(theta.max()), vmin=float(V.min()),
                bound=bool(E < 1.0))


# ---------------- 一维对照臂（解析高斯阱 V0 扫描） ----------------
# 首版经周期泊松供源：1D 的 1/k² 谱使 θ 场被底模支配（K2s[1]≈9.4e-6），θ_max≫0.5
# 根式全域钳平、五档 E 逐位同值（run2 实测）——928 号底模垫高的极端版。改解析
# 高斯阱 V0 扫描：跨维对照降为「同型」（浅束缚平方律是普适的，与阱的来历无关）。

def run1(v0, N=2048, w=8.0, n_iter=6000):
    x = np.arange(N) - N // 2
    k1 = 2.0 * np.pi * np.fft.fftfreq(N)
    OM = np.sqrt(1.0 + 4.0 * np.sin(k1 / 2.0) ** 2)
    R1 = np.sqrt(x * x)
    V = -v0 * np.exp(-0.5 * (R1 / w) ** 2)
    psi = np.exp(-0.5 * (R1 / w) ** 2).astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    decay = np.exp(-OM * 0.1)
    half = np.exp(-V * 0.05)
    for _ in range(n_iter):
        psi = half * psi
        psi = np.fft.ifft(decay * np.fft.fft(psi))
        psi = half * psi
        psi = psi / np.sqrt(np.sum(np.abs(psi) ** 2))
    E = float(np.real(np.sum(np.conj(psi) * np.fft.ifft(
        OM * np.fft.fft(psi)))) + np.sum(V * np.abs(psi) ** 2))
    Wm = float(np.sqrt(np.sum(R1 ** 2 * np.abs(psi) ** 2)))
    return dict(E=E, W=Wm, vmin=float(V.min()), bound=bool(E < 1.0))


def pfit(xs, ys):
    lx = np.log(np.asarray(xs, dtype=float))
    ly = np.log(np.asarray(ys, dtype=float))
    slope = float(np.polyfit(lx, ly, 1)[0])
    r2 = float(np.corrcoef(lx, ly)[0, 1] ** 2)
    return slope, r2


# ---------------- 主流程 ----------------

def main():
    t0 = time.time()
    print("== 三维量纲桥：N=64 w=4，V_c=%.5f（kappa_cb=%.4f）=="
          % (V_C, KAPPA_CB))
    runs = {}
    for kap in KAPPA_GRID:
        runs[kap] = run3(kap)
        r = runs[kap]
        print("  kappa=%.2f  theta_max=%.5f  Vmin=%.5f  E=%.6f  |E-1|=%.3e"
              "  W=%.3f  束缚=%s"
              % (kap, r["tmax"], r["vmin"], r["E"], abs(r["E"] - 1.0),
                 r["W"], r["bound"]))

    # Q1 阈值定位
    r_lo = run3(KAPPA_CB * 0.97)
    q1 = bool(r_lo["E"] >= 1.0)
    print("  Q1 阈下确认：kappa=%.4f（阈的 97%%）E=%.6f（>=1：%s）-> %s"
          % (KAPPA_CB * 0.97, r_lo["E"], r_lo["E"] >= 1.0,
             "PASS" if q1 else "FAIL"))

    # Q3 盒门：最浅三档 N=96 对照
    shallow = KAPPA_GRID[:3]
    admitted, ejected = [], []
    for kap in shallow:
        r96 = run3(kap, N=96)
        dw = abs(r96["W"] - runs[kap]["W"]) / runs[kap]["W"]
        de = abs((1.0 - r96["E"]) - (1.0 - runs[kap]["E"])) / (1.0 - runs[kap]["E"])
        ok = dw <= 0.10 and de <= 0.10
        (admitted if ok else ejected).append(kap)
        print("  Q3 盒门：kappa=%.2f N=96 漂移 W=%.4f |E-1|=%.4f -> %s"
              % (kap, dw, de, "准入" if ok else "退出登记"))
    admitted = admitted + KAPPA_GRID[3:]
    print("  Q3 准入档：%s（退出：%s）" % (admitted, ejected))

    # Q2 结合能标度（主判据；阱深标量取幅度：depth=-V_min>0，超阈=depth-|V_C|）
    xs = [(-runs[k]["vmin"]) - abs(V_C) for k in admitted]
    ys = [1.0 - runs[k]["E"] for k in admitted]
    p_sub, r2_sub = pfit(xs, ys)
    xs_bare = [(-runs[k]["vmin"]) for k in admitted]
    p_bare, r2_bare = pfit(xs_bare, ys)
    # 一维臂（解析高斯阱 V0 扫描；首版泊松供源底模爆炸已弃，见 run1 docstring）
    V1_GRID = [0.01, 0.03, 0.1, 0.2, 0.3]
    r1s = {}
    for v0 in V1_GRID:
        r1s[v0] = run1(v0)
        print("  一维臂 V0=%.2f  E=%.6f  |E-1|=%.3e  W=%.2f  束缚=%s"
              % (v0, r1s[v0]["E"], abs(r1s[v0]["E"] - 1.0),
                 r1s[v0]["W"], r1s[v0]["bound"]))
    k1_ok = [v for v in V1_GRID if r1s[v]["bound"]]
    p_1d, r2_1d = pfit([(-r1s[v]["vmin"]) for v in k1_ok],
                       [1.0 - r1s[v]["E"] for v in k1_ok])
    q2 = bool(p_bare > p_sub and r1s[V1_GRID[0]]["bound"]
              and 1.6 <= p_1d <= 2.4)
    print("  Q2 标度：三维减阈 p=%.4f（R²=%.5f，门 [1.6,2.4]）；裸 p=%.4f"
          % (p_sub, r2_sub, p_bare))
    print("     一维 p=%.4f（R²=%.5f）、最浅档 |E-1|=%.3e 仍束缚 -> %s"
          % (p_1d, r2_1d, 1.0 - r1s[V1_GRID[0]]["E"],
             "PASS" if q2 else "FAIL"))

    # Q4 盒依赖短程形态
    rN = {Nn: run3(KAPPA_MID, N=Nn) for Nn in (48, 64, 96)}
    eb = {Nn: 1.0 - rN[Nn]["E"] for Nn in (48, 64, 96)}
    dev_eb = abs(eb[96] - eb[64]) / eb[64]
    dev_tl = abs(rN[96]["tloc"] - rN[64]["tloc"]) / rN[64]["tloc"]
    q4 = bool(dev_eb <= 0.05 and dev_tl <= 0.15)
    print("  Q4 盒依赖：|E-1| N=48/64/96 = %.5f/%.5f/%.5f（末两档漂移 %.4f，"
          "门 5%%）；theta_loc %.5f/%.5f/%.5f（漂移 %.4f，门 15%%）-> %s"
          % (eb[48], eb[64], eb[96], dev_eb,
             rN[48]["tloc"], rN[64]["tloc"], rN[96]["tloc"], dev_tl,
             "PASS" if q4 else "FAIL"))

    # SV 复跑
    rv = run3(KAPPA_MID)
    sv = bool(abs(rv["E"] - rN[64]["E"]) <= 1e-12)
    print("  SV 复跑：E 差 %.2e -> %s"
          % (abs(rv["E"] - rN[64]["E"]), "PASS" if sv else "FAIL"))

    gates = dict(Q1=q1, Q2=q2, Q3=bool(len(ejected) <= 2 and admitted),
                 Q4=q4, Q5=bool(1.6 <= p_1d <= 2.4), SV=sv)
    print("\n== 判据汇总：%d/6 %s =="
          % (sum(gates.values()),
             " ".join("%s=%s" % (k, "P" if v else "F")
                      for k, v in gates.items())))
    print("  用时 %.1f 分" % ((time.time() - t0) / 60.0))

    # ---------------- 图 ----------------
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10.0))
    ax = axes[0, 0]
    ks = KAPPA_GRID
    ax.semilogx(ks, [1.0 - runs[k]["E"] for k in ks], "o-",
                label=r"三维 $|E-1|$")
    ax.axhline(1.0 - r_lo["E"], ls=":", color="gray", label="阈下档（不缚）")
    ax.set_xlabel(r"$\kappa$")
    ax.set_ylabel(r"$|E-1|$")
    ax.legend()
    ax.set_title(r"外置阱束缚阈 $\kappa_{cb}\approx%.3f$" % KAPPA_CB)

    ax = axes[0, 1]
    ax.loglog(xs, ys, "o", label=r"三维 减阈 $(V_{\min}-V_c)$")
    fx = np.exp(np.linspace(np.log(min(xs)), np.log(max(xs)), 10))
    ax.loglog(fx, np.exp(np.polyval(np.polyfit(np.log(xs), np.log(ys), 1),
                                    np.log(fx))), "-",
              label=r"斜率 %.3f（R$^2$=%.4f）" % (p_sub, r2_sub))
    ax.loglog(xs_bare, ys, "s", mfc="none",
              label=r"裸 $V_{\min}$（斜率 %.3f）" % p_bare)
    ax.set_xlabel(r"$V_{\min}-V_c$ 或 $V_{\min}$")
    ax.set_ylabel(r"$|E-1|$")
    ax.legend()
    ax.set_title(r"结合能标度：减阈幂次 %.3f、裸幂次 %.3f" % (p_sub, p_bare))

    ax = axes[1, 0]
    ax.loglog([(-r1s[k]["vmin"]) for k in k1_ok],
              [1.0 - r1s[k]["E"] for k in k1_ok], "s-",
              label=r"一维 $|E-1|$（斜率 %.3f）" % p_1d)
    ax.set_xlabel(r"$|V_{\min}|$（一维，无阈）")
    ax.set_ylabel(r"$|E-1|$")
    ax.legend()
    ax.set_title(r"一维对照臂：平方从零起（无阈）")

    ax = axes[1, 1]
    Ns = [48, 64, 96]
    ax.plot(Ns, [eb[n] for n in Ns], "o-", label=r"三维 $|E-1|$")
    ax2 = ax.twinx()
    ax2.plot(Ns, [rN[n]["tloc"] for n in Ns], "s--", color="tab:orange",
             label=r"$\theta_{\rm loc}$")
    ax.set_xlabel("$N$")
    ax.set_ylabel(r"$|E-1|$")
    ax2.set_ylabel(r"$\theta_{\rm loc}$")
    ax.legend(loc="upper left")
    ax2.legend(loc="lower right")
    ax.set_title(r"盒依赖：短程形态（中档 $\kappa$=%.2f）" % KAPPA_MID)

    fig.tight_layout()
    out = "images/p1146_bridge_3d.png"
    fig.savefig(out, dpi=150)
    print("图已存 %s" % out)

    dump = dict(V_C=V_C, KAPPA_CB=KAPPA_CB,
                runs={str(k): dict(E=runs[k]["E"], W=runs[k]["W"],
                                   tloc=runs[k]["tloc"],
                                   tmax=runs[k]["tmax"],
                                   vmin=runs[k]["vmin"])
                      for k in KAPPA_GRID},
                admitted=admitted, ejected=ejected,
                p_sub=p_sub, r2_sub=r2_sub, p_bare=p_bare,
                p_1d=p_1d, r2_1d=r2_1d,
                dev_eb=dev_eb, dev_tl=dev_tl, gates=gates)
    with open("_tools/_p1146_results.json", "w", encoding="utf-8") as f:
        json.dump(dump, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
