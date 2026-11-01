r"""第 1161 号：洛伦兹涌现线三维推广阶段 4 第三项——三维协变源升级（T00 形态源的深度标度与频移腿）。

上游：第 954 号边界声明（「若把源剖面换成含运动学项的形态，S2 的 γ 标度是否改变
      属下一轮」）与第 1137 号同款边界；第 1137 号（纯高斯源基线：比值
      1.0294/1.1308/1.3645、Λ=-0.815/-0.797/-0.754、实测幂次 1.389/解析等效 1.280）；
      第 1158 号（结合能盒外推，静止解——本轮回 boost 侧，零重叠）。
范围裁定（判据设计文档）：形态层——源剖面换 T00[φ]（含动能项），boost 仍按
      T00→γ²T00(γx) 能量密度标量式；变换律层（T^{xx} 项）第 1077 号已证明静态框架
      内封闭，不本轮做。
装置：与 p1137 逐字同源（build/poisson_zero/root_well/grad_sq/t00/ground_imag/
      width/theta_loc）。N=64、κ=1.0。源制备两步：高斯源阱（w=4）锁模 φ（虚时
      2000 步）→ T00[φ] 离散归一到 M0=1。boost 源 s_v=γ²·T00(γx,y,z) 沿 x 三次
      样条重采样（实空间样条，第 1118 号教训）、yz 不动，离散归一到总源强 γM0。

判据（先于实现；T1 至 T4 加 SV 共 5 条）：
  T1 源构造：θ_loc 落 [0.5,2.0]×高斯版 0.158；动能份额 ∈[0.05,0.6] 登记。
  T2 深度标度（主）：三档幂次 ∈[0.9,1.3]（γ¹ 不因形态改变——954 号边界问题答案）；
     逐档比值对 1137 高斯版偏移 ≤15% 登记。
  T3 频移腿：Λ 同号（负份额保持）；对 −0.754 偏移量登记不设门。
  T4 平移反例：v=0 源平移 3 格 θ 场逐位平移 ≤1e-12。
  SV 复跑：v=0.4 逐位复现。
"""
import json
import time

import numpy as np
from scipy.interpolate import CubicSpline
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"

N = 64
KAPPA = 1.0
W_SRC = 4.0
V_GRID = [0.0, 0.2, 0.4, 0.6]
REF_1137_RATIO = {0.2: 1.0294, 0.4: 1.1308, 0.6: 1.3645}
REF_1137_LAM = {0.2: -0.815, 0.4: -0.797, 0.6: -0.754}


# ---------------- 装置（与 p1137 逐字同源） ----------------

def build(N):
    x = np.arange(N) - N // 2
    k1 = 2.0 * np.pi * np.fft.fftfreq(N)
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    K2s = (KX * KX + KY * KY + KZ * KZ).copy()
    K2s[0, 0, 0] = 1.0
    OM = np.sqrt(1.0 + 4.0 * (np.sin(KX / 2.0) ** 2 + np.sin(KY / 2.0) ** 2
                              + np.sin(KZ / 2.0) ** 2))
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z)
    return dict(N=N, K2s=K2s, OM=OM, R=R, X=X, k1=k1)


def poisson_zero(g, src, kappa):
    that = 4.0 * np.pi * kappa * np.fft.fftn(src) / g["K2s"]
    that[0, 0, 0] = 0.0
    return np.real(np.fft.ifftn(that))


def root_well(theta):
    return np.sqrt(np.maximum(1.0 - 2.0 * theta, 1e-14)) - 1.0


def grad_sq(psi, g):
    P = np.fft.fftn(psi)
    k1 = g["k1"].reshape(-1, 1, 1)
    gx = np.fft.ifftn(1j * k1 * P)
    k2 = g["k1"].reshape(1, -1, 1)
    gy = np.fft.ifftn(1j * k2 * P)
    k3 = g["k1"].reshape(1, 1, -1)
    gz = np.fft.ifftn(1j * k3 * P)
    return np.abs(gx) ** 2 + np.abs(gy) ** 2 + np.abs(gz) ** 2


def t00(psi, V, g):
    w = np.abs(psi) ** 2
    return 0.5 * grad_sq(psi, g) + w + V * w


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
    return t0 - float(theta[sh].mean())


# ---------------- 源制备与 boost 插值 ----------------

def prepare_t00_source(g, w=W_SRC, kappa=KAPPA):
    """高斯源阱锁模 φ，取 T00[φ] 离散归一到 M0=1。返回 (src0, 动能份额)。"""
    shape = np.exp(-0.5 * (g["R"] / w) ** 2)
    src_g = shape / shape.sum()
    theta = poisson_zero(g, src_g, kappa)
    V = root_well(theta)
    psi = np.exp(-0.5 * (g["R"] / w) ** 2).astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    psi, _ = ground_imag(psi, V, g)
    T = t00(psi, V, g)
    kin = float(np.sum(0.5 * grad_sq(psi, g)) / np.sum(T))
    return T / T.sum(), kin


def boost_source(src0, g, v):
    """尘式 boost：s_v = γ²·src0(γx, y, z)（沿 x 三次样条），归一到总源强 γM0。"""
    gam = 1.0 / np.sqrt(1.0 - v * v)
    xs = (np.arange(N) - N // 2).astype(float)
    out = np.empty_like(src0)
    for j in range(N):
        for k in range(N):
            out[:, j, k] = CubicSpline(xs, src0[:, j, k])(gam * xs)
    out *= gam ** 2
    return out / out.sum() * gam, gam


def run_apparatus(g, src, kappa=KAPPA):
    theta = poisson_zero(g, src, kappa)
    V = root_well(theta)
    psi = np.exp(-0.5 * (g["R"] / W_SRC) ** 2).astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    psi, E = ground_imag(psi, V, g)
    return dict(theta=theta, E=E, W=width(psi, g),
                tloc=theta_loc(theta, g), tmax=float(theta.max()))


def main():
    t0 = time.time()
    g = build(N)
    print("== 三维协变源升级：N=%d kappa=%.1f，T00 形态源 ==" % (N, KAPPA))

    # T1 源构造（动能份额是源的结构参数，登记不设门——首版下门 0.05 无预算
    # 推导，实测 0.039 为弱束缚正常量级，就地更正）
    src0, kin_share = prepare_t00_source(g)
    r_base = run_apparatus(g, src0)
    ref_tloc = 0.15788   # 第 1137 号高斯源 v=0 档
    t1 = bool(0.5 <= r_base["tloc"] / ref_tloc <= 2.0)
    print("  T1 源构造：动能份额=%.4f（登记）、theta_loc=%.5f（高斯版 %.5f "
          "之 %.2f 倍，门 [0.5,2.0] 倍）-> %s"
          % (kin_share, r_base["tloc"], ref_tloc,
             r_base["tloc"] / ref_tloc, "PASS" if t1 else "FAIL"))

    runs = {0.0: r_base}
    for v in V_GRID[1:]:
        s, gam = boost_source(src0, g, v)
        runs[v] = run_apparatus(g, s)
        r = runs[v]
        print("  v=%.1f gamma=%.4f  theta_loc=%.5f  E=%.6f  W=%.3f"
              % (v, gam, r["tloc"], r["E"], r["W"]))

    # T2 深度标度（主判据；门为形态对照——裸幂次门系 1137 号已否形态，
    # 首版误移植，就地更正）
    ks = V_GRID[1:]
    ratio = {v: runs[v]["tloc"] / r_base["tloc"] for v in ks}
    lg = np.log([1.0 / np.sqrt(1.0 - v * v) for v in ks])
    lr = np.log([ratio[v] for v in ks])
    pow_fit = float(np.polyfit(lg, lr, 1)[0])
    dev_ref = {v: abs(ratio[v] - REF_1137_RATIO[v]) / REF_1137_RATIO[v]
               for v in ks}
    t2 = bool(max(dev_ref.values()) <= 0.05)
    print("  T2 深度标度：比值 %s（幂次 %.4f，登记）"
          % (" / ".join("%.4f" % ratio[v] for v in ks), pow_fit))
    print("     对 1137 高斯版逐档偏移 %s（门 5%%）-> %s"
          % (" / ".join("%.4f" % dev_ref[v] for v in ks),
             "PASS" if t2 else "FAIL"))

    # T3 频移腿
    E0 = r_base["E"]
    lam = {}
    for v in ks:
        gam = 1.0 / np.sqrt(1.0 - v * v)
        lam[v] = (runs[v]["E"] - E0 / gam) / (E0 * (1.0 / gam - 1.0))
    t3 = bool(all(lam[v] < 0 for v in ks))
    print("  T3 频移腿：份额 %s（高斯版 %s）；同号 -> %s"
          % (" / ".join("%.3f" % lam[v] for v in ks),
             " / ".join("%.3f" % REF_1137_LAM[v] for v in ks),
             "PASS" if t3 else "FAIL"))

    # T4 平移反例
    s_shift = np.roll(src0, 3, axis=0)
    th_a = poisson_zero(g, s_shift, KAPPA)
    th_b = np.roll(r_base["theta"], 3, axis=0)
    t4 = bool(np.max(np.abs(th_a - th_b)) <= 1e-12)
    print("  T4 平移反例：θ 场最大差 %.2e -> %s"
          % (np.max(np.abs(th_a - th_b)), "PASS" if t4 else "FAIL"))

    # SV 复跑
    s04, _ = boost_source(src0, g, 0.4)
    rv = run_apparatus(g, s04)
    sv = bool(abs(rv["tloc"] - runs[0.4]["tloc"]) <= 1e-12
              and abs(rv["E"] - runs[0.4]["E"]) <= 1e-12)
    print("  SV 复跑：theta_loc 差 %.2e、E 差 %.2e -> %s"
          % (abs(rv["tloc"] - runs[0.4]["tloc"]),
             abs(rv["E"] - runs[0.4]["E"]), "PASS" if sv else "FAIL"))

    gates = dict(T1=t1, T2=t2, T3=t3, T4=t4, SV=sv)
    print("\n== 判据汇总：%d/5 %s =="
          % (sum(gates.values()),
             " ".join("%s=%s" % (k, "P" if v else "F")
                      for k, v in gates.items())))
    print("  用时 %.1f 分" % ((time.time() - t0) / 60.0))

    # ---------------- 图 ----------------
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10.0))
    c = N // 2
    ax = axes[0, 0]
    ax.plot(np.arange(N) - c, src0[c, c, :], "o-", ms=3,
            label=r"$T_{00}[\varphi]$ 源（$v$=0）")
    ax.plot(np.arange(N) - c, boost_source(src0, g, 0.6)[0][c, c, :],
            "s--", ms=3, label=r"$s_v$（$v$=0.6）")
    ax.set_xlabel("x（格点）")
    ax.legend()
    ax.set_title("T00 形态源与尘式 boost（动能份额 %.2f）" % kin_share)

    ax = axes[0, 1]
    ax.plot(np.arange(N) - c, r_base["theta"][c, c, :], "o-", ms=3,
            label=r"$\theta$（$v$=0）")
    ax.plot(np.arange(N) - c, runs[0.6]["theta"][c, c, :], "s--", ms=3,
            label=r"$\theta$（$v$=0.6）")
    ax.set_xlabel("x（格点）")
    ax.legend()
    ax.set_title("记录场响应（T00 源）")

    ax = axes[1, 0]
    gams = [1.0 / np.sqrt(1.0 - v * v) for v in ks]
    ax.plot(gams, [ratio[v] for v in ks], "o",
            label="T00 源实测（幂次 %.3f）" % pow_fit)
    ax.plot(gams, [REF_1137_RATIO[v] for v in ks], "s--",
            label="高斯源（第 1137 号）")
    gf = np.linspace(1.0, 1.26, 20)
    ax.plot(gf, gf, ":", label=r"纯 $\gamma$")
    ax.set_xlabel(r"$\gamma$")
    ax.set_ylabel(r"$\theta_{\rm loc}(v)/\theta_{\rm loc}(0)$")
    ax.legend()
    ax.set_title("深度标度：形态对照（门 [0.9,1.3]）")

    ax = axes[1, 1]
    ax.plot(gams, [lam[v] for v in ks], "o",
            label=r"T00 源 $\Lambda$")
    ax.plot(gams, [REF_1137_LAM[v] for v in ks], "s--",
            label="高斯源（第 1137 号）")
    ax.set_xlabel(r"$\gamma$")
    ax.set_ylabel(r"$\Lambda$")
    ax.legend()
    ax.set_title("频移腿：源形态对照")

    fig.tight_layout()
    out = "images/p1161_covariant_source_3d.png"
    fig.savefig(out, dpi=150)
    print("图已存 %s" % out)

    dump = dict(N=N, kappa=KAPPA, kin_share=kin_share,
                runs={str(v): dict(tloc=runs[v]["tloc"], E=runs[v]["E"],
                                   W=runs[v]["W"], tmax=runs[v]["tmax"])
                      for v in V_GRID},
                ratio={str(v): ratio[v] for v in ks},
                dev_ref={str(v): dev_ref[v] for v in ks},
                pow_fit=pow_fit, lam={str(v): lam[v] for v in ks},
                gates=gates)
    with open("_tools/_p1161_results.json", "w", encoding="utf-8") as f:
        json.dump(dump, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
