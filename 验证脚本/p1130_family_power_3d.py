r"""第 1130 号：洛伦兹涌现线三维推广阶段 1 余项——族幂次三维版（自撑不动点族扫描）。

上游：第 1042 号（三维自撑不动点单点 κ=1.2，明留「族幂次未做」）；
      一维对应第 852 号 F6（d ln Δω/d ln W = −2.5754，R²=0.9935，流协议口径见第 921 号）。
装置：与 p1042_3d_fixedpoint.py 逐字同源（build/poisson_zero/root_well/ground_imag/
      width/theta_loc/iterate 全套复制，不改 p1042 本体）。N=32，色散带底 E=1，
      亚隙束缚态频移 Δω=1−E，宽度 W=rms 半径，κ 扮演一维 g 的角色，
      有效域窄带 κ_c≈0.86（第 1032 号）< κ < κ_max≈1.5（第 1042 号）。

判据（先于实现；G1 至 G7 共 7 条）：
  G1 族存在：κ∈{0.90,0.95,1.00,1.10,1.20,1.30,1.40} 至少 5 档收敛到非平凡
     不动点（末 |Δψ|≤1e-5、θ_max<0.5、W≤0.25N=8.0 盒守卫、E<1 亚隙）。
  G2 族有序：准入档 W(κ) 逐步单调下降、Δω(κ)=1−E 逐步单调上升。
  G3 族律幂次：准入段 log-log 拟合 d ln Δω/d ln W，斜率有限为负、R²>0.99；
     恒真对照：Δω 序列随机重排 200 次，重排 R² 最大值 < 真 R²（严格分离）。
     斜率数值是本轮产出不作门——三维核与维度均不同，预期与一维 −2.58 不同值。
  G4 临界发散方向：主形态——最低档 κ=0.90 准入且 W(0.90) ≥ 2×W(最高准入档)；
     若 0.90 未准入（超盒门或不收敛），改判「族律低端弯离单一幂次：准入段
     按 W 中位分两半，两半段各自拟合斜率之差 >10%」（弯离方向不预立，作读数）。
  G5 压缩性保持：全准入档 ρ_iter（末 10 轮比值均值）< 1；走向形态
     （随 κ 单调升 or U 形）作读数登记不作门。
  G6 上游对表：κ=1.2 档 W、E、θ_loc 对第 1042 号入库读数
     （3.2711/0.845103/0.344755）相对差 ≤1%。
  G7 协议稳健：κ=1.2 档 dtau=0.05（减半）的 W、Δω 漂移 ≤1%；
     最宽准入档 N=48 对照的 θ_loc 漂移 ≤10%（第 1042 号 K5 同门）。

协议口径：宽度与能量取虚时流协议（n_in=800、dtau=0.1）——第 921 号教训，
引用族幂次与宽度须注明流协议口径；族内同协议自洽。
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

N = 32
KAPPA_GRID = [0.90, 0.95, 1.00, 1.10, 1.20, 1.30, 1.40]
W_BOX_GATE = 0.25 * N          # 盒守卫：rms 半径准入上限 8.0
REF_1042 = dict(w=3.2711, E=0.845103, tloc=0.344755)  # 第 1042 号 K1 读数


# ---------------- 装置（与 p1042_3d_fixedpoint.py 逐字同源） ----------------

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
    return dict(N=N, K2s=K2s, OM=OM, R=R, k1=k1)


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


def ground_imag(psi, V, g, dtau=0.1, n_iter=800):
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


def iterate(Nn, kappa, w_src=4.0, alpha=0.5, n_out=200, n_in=800,
            dtau=0.1, tol=1e-5):
    g = build(Nn)
    psi = np.exp(-0.5 * (g["R"] / w_src) ** 2).astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    V = np.zeros_like(g["R"])
    dhist, rhist = [], []
    dprev = None
    for it in range(n_out):
        rho_src = t00(psi, V, g)
        theta = poisson_zero(g, rho_src, kappa)
        V = root_well(theta)
        psi_new, E = ground_imag(psi, V, g, dtau=dtau, n_iter=n_in)
        d = float(np.sqrt(np.sum(np.abs(psi_new - psi) ** 2)))
        psi = (1 - alpha) * psi + alpha * psi_new
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        dhist.append(d)
        if dprev is not None and dprev > 1e-12:
            rhist.append(d / dprev)
        dprev = d
        if d < tol:
            break
    return dict(g=g, psi=psi, theta=theta, d=dhist, w=width(psi, g),
                E=E, dom=float(1.0 - E), tmax=float(theta.max()),
                tloc=theta_loc(theta, g), rho=float(np.mean(rhist[-10:])),
                n=len(dhist), conv=bool(dhist[-1] <= tol))


# ---------------- 族扫描 ----------------

def main():
    t_start = time.time()
    print("== 族扫描：N=%d，kappa=%s ==" % (N, KAPPA_GRID))
    runs = {}
    for kap in KAPPA_GRID:
        r = iterate(N, kap)
        runs[kap] = r
        adm = (r["conv"] and r["tmax"] < 0.5 and r["w"] <= W_BOX_GATE
               and r["E"] < 1.0)
        print("  kappa=%.2f  conv=%s(%d 轮)  末dpsi=%.2e  W=%.4f  E=%.6f "
              "domega=%.6f  theta_max=%.4f  theta_loc=%.5f  rho=%.4f  准入=%s"
              % (kap, r["conv"], r["n"], r["d"][-1], r["w"], r["E"],
                 r["dom"], r["tmax"], r["tloc"], r["rho"], adm))
        r["adm"] = adm

    adm_ks = [k for k in KAPPA_GRID if runs[k]["adm"]]
    print("  准入档：%s（%d 档）" % (adm_ks, len(adm_ks)))
    g1 = len(adm_ks) >= 5
    print("  G1 族存在（准入 >=5 档）-> %s" % ("PASS" if g1 else "FAIL"))

    # N=48 盒对照提前：最宽准入档（kappa 最小档）盒依赖实测，决定主拟合段
    kw = min(adm_ks) if adm_ks else 1.20   # 最宽准入档 = κ 最小档，盒效应最重
    r48 = iterate(48, kw)
    dev48 = abs(r48["tloc"] - runs[kw]["tloc"]) / abs(runs[kw]["tloc"])
    box_ok = dev48 <= 0.10
    print("  盒对照：最宽档 kappa=%.2f N=48 theta_loc 漂移 %.4f -> 主段=%s"
          % (kw, dev48, "全准入段" if box_ok else "去污染段（剔除 %.2f）" % kw))

    # G2 有序
    ws = [runs[k]["w"] for k in adm_ks]
    dms = [runs[k]["dom"] for k in adm_ks]
    g2 = all(ws[i] > ws[i + 1] for i in range(len(ws) - 1)) and \
         all(dms[i] < dms[i + 1] for i in range(len(dms) - 1))
    print("  G2 有序（W 降、domega 升）-> %s" % ("PASS" if g2 else "FAIL"))

    # G3 幂次 + 恒真对照（两套拟合：全准入段 + 去污染段，主读数按盒对照选）
    def fit_seg(seg_ks):
        lw_ = np.log(np.asarray([runs[k]["w"] for k in seg_ks]))
        ld_ = np.log(np.asarray([runs[k]["dom"] for k in seg_ks]))
        s_, b_ = np.polyfit(lw_, ld_, 1)
        r2_ = float(np.corrcoef(lw_, ld_)[0, 1] ** 2)
        return s_, b_, r2_

    slope, intercept, r2 = fit_seg(adm_ks)
    seg_all = dict(slope=slope, intercept=intercept, r2=r2, n=len(adm_ks))
    seg_clean = seg_all
    if not box_ok and len(adm_ks) >= 5:
        slope_c, intercept_c, r2_c = fit_seg(adm_ks[1:])
        seg_clean = dict(slope=slope_c, intercept=intercept_c, r2=r2_c,
                         n=len(adm_ks) - 1)
    main_seg = seg_all if box_ok else seg_clean
    slope, intercept, r2 = (main_seg["slope"], main_seg["intercept"],
                            main_seg["r2"])
    print("  G3 族律：全准入段 %.4f（R^2=%.5f，n=%d）"
          % (seg_all["slope"], seg_all["r2"], seg_all["n"]))
    if seg_clean is not seg_all:
        print("     去污染段 %.4f（R^2=%.5f，n=%d）<- 主读数"
              % (seg_clean["slope"], seg_clean["r2"], seg_clean["n"]))
    lw = np.log(np.asarray([runs[k]["w"] for k in adm_ks]))
    ld = np.log(np.asarray([runs[k]["dom"] for k in adm_ks]))
    rng = np.random.default_rng(1130)
    r2_null = []
    for _ in range(200):
        ld_p = rng.permutation(ld)
        r2_null.append(float(np.corrcoef(lw, ld_p)[0, 1] ** 2))
    sep = max(r2_null) < r2
    g3 = bool(np.isfinite(slope) and slope < 0 and r2 > 0.99 and sep)
    print("  G3 门：主段斜率有限为负 + R^2>0.99 + 恒真分离；"
          "重排 R^2 最大 %.4f %s 真 R^2 -> %s"
          % (max(r2_null), "<" if sep else ">=",
             "PASS" if g3 else "FAIL"))

    # G4 临界发散方向（两形态）
    if adm_ks and min(KAPPA_GRID) in adm_ks:
        ratio = runs[min(adm_ks)]["w"] / runs[max(adm_ks)]["w"]
        g4 = bool(ratio >= 2.0)
        g4_form = "主形态：W(%.2f)/W(%.2f)=%.3f" % (
            min(adm_ks), max(adm_ks), ratio)
    else:
        med = np.median(lw)
        lo, hi = lw <= med, lw > med
        s_lo = float(np.polyfit(lw[lo], ld[lo], 1)[0])
        s_hi = float(np.polyfit(lw[hi], ld[hi], 1)[0])
        g4 = bool(abs(s_lo - s_hi) > 0.1 * max(abs(s_hi), 1e-12))
        g4_form = "副形态：低半段斜率 %.3f 对高半段 %.3f（弯离单一幂次）" % (
            s_lo, s_hi)
    print("  G4 发散方向（%s）-> %s" % (g4_form, "PASS" if g4 else "FAIL"))

    # G5 压缩性
    rhos = [runs[k]["rho"] for k in adm_ks]
    g5 = all(r < 1.0 for r in rhos)
    rho_trend = ("单调上升" if all(rhos[i] < rhos[i + 1]
                                  for i in range(len(rhos) - 1))
                 else ("单调下降" if all(rhos[i] > rhos[i + 1]
                                        for i in range(len(rhos) - 1))
                       else "非单调（U 形候选）"))
    print("  G5 压缩（全准入 rho<1）-> %s；走向：%s（%s）"
          % ("PASS" if g5 else "FAIL", rho_trend,
             " ".join("%.3f" % r for r in rhos)))

    # G6 上游对表（kappa=1.2 对第 1042 号）
    r12 = runs[1.20]
    rel = dict(w=abs(r12["w"] - REF_1042["w"]) / REF_1042["w"],
               E=abs(r12["E"] - REF_1042["E"]) / abs(REF_1042["E"]),
               tloc=abs(r12["tloc"] - REF_1042["tloc"]) / REF_1042["tloc"])
    g6 = all(v <= 0.01 for v in rel.values())
    print("  G6 对表 1042：W 相对差 %.2e、E %.2e、theta_loc %.2e -> %s"
          % (rel["w"], rel["E"], rel["tloc"], "PASS" if g6 else "FAIL"))

    # G7 协议稳健：dtau 减半（N=48 盒对照已提前跑，FAIL 触发的段上移在 G3）
    r12h = iterate(N, 1.20, dtau=0.05)
    dev_h = dict(w=abs(r12h["w"] - r12["w"]) / r12["w"],
                 dom=abs((1.0 - r12h["E"]) - r12["dom"]) / r12["dom"])
    g7 = bool(dev_h["w"] <= 0.01 and dev_h["dom"] <= 0.01 and box_ok)
    print("  G7 协议：dtau 减半 W 漂移 %.2e、domega %.2e；最宽档 kappa=%.2f "
          "N=48 theta_loc 漂移 %.4f -> %s"
          % (dev_h["w"], dev_h["dom"], kw, dev48, "PASS" if g7 else "FAIL"))

    gates = dict(G1=g1, G2=g2, G3=g3, G4=g4, G5=g5, G6=g6, G7=g7)
    print("\n== 判据汇总：%d/7 %s =="
          % (sum(gates.values()),
             " ".join("%s=%s" % (k, "P" if v else "F")
                      for k, v in gates.items())))
    print("  用时 %.1f 分" % ((time.time() - t_start) / 60.0))

    # ---------------- 图 ----------------
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10.0))
    c = N // 2
    diag = np.arange(N) - c
    ax = axes[0, 0]
    ax.plot(diag, runs[1.20]["theta"][c, c, :], "o-", ms=3,
            label=r"$\theta$（$\kappa$=1.20 对角切面）")
    ax.plot(diag, np.abs(runs[1.20]["psi"][c, c, :]) ** 2, "s--", ms=3,
            label=r"$|\psi|^2$")
    ax.set_xlabel("x（格点）")
    ax.legend()
    ax.set_title("不动点剖面（第 1130 号）")

    ax = axes[0, 1]
    ax.plot(KAPPA_GRID, [runs[k]["w"] if runs[k]["adm"] else np.nan
                         for k in KAPPA_GRID], "o-", label="W（准入）")
    ax.plot(KAPPA_GRID, [runs[k]["w"] if not runs[k]["adm"] else np.nan
                         for k in KAPPA_GRID], "x", ms=9, color="tab:red",
            label="退出档")
    ax.axhline(W_BOX_GATE, ls=":", color="gray", label="盒守卫门")
    ax.set_xlabel(r"$\kappa$")
    ax.set_ylabel("W")
    ax.legend()
    ax.set_title("族宽度走向")

    ax = axes[1, 0]
    ax.loglog(ws, dms, "o")
    xs = np.exp(np.linspace(lw.min(), lw.max(), 10))
    ax.loglog(xs, np.exp(intercept + slope * np.log(xs)), "-",
              label="主段拟合斜率 %.3f" % slope)
    if seg_clean is not seg_all:
        xs2 = np.exp(np.linspace(np.log(runs[adm_ks[1]]["w"]),
                                 np.log(runs[adm_ks[-1]]["w"]), 10))
        ax.loglog(xs2, np.exp(intercept_c + slope_c * np.log(xs2)), "-.",
                  label="去污染段 %.3f" % slope_c)
    ref_x = np.array([min(ws), max(ws)])
    ax.loglog(ref_x, dms[-1] * (ref_x / max(ws)) ** (-2.5754), "--",
              label="一维 −2.575（第 852 号）")
    ax.set_xlabel("W")
    ax.set_ylabel(r"$\Delta\omega$")
    ax.legend()
    ax.set_title(r"族幂次 $\Delta\omega$–W（R$^2$=%.4f）" % r2)

    ax = axes[1, 1]
    ax.plot(KAPPA_GRID, [runs[k]["rho"] if runs[k]["adm"] else np.nan
                         for k in KAPPA_GRID], "o-", label="本轮准入档")
    ax.plot([1.2, 1.4], [0.852, 0.93], "s", color="tab:orange",
            label="第 1042 号读数")
    ax.set_xlabel(r"$\kappa$")
    ax.set_ylabel(r"$\rho_{\rm iter}$（末 10 轮均值）")
    ax.legend()
    ax.set_title("收缩率走向（%s）" % rho_trend)

    fig.tight_layout()
    out = "images/p1130_family_power_3d.png"
    fig.savefig(out, dpi=150)
    print("图已存 %s" % out)

    dump = dict(kappas=KAPPA_GRID, N=N,
                runs={str(k): dict(conv=runs[k]["conv"], n=runs[k]["n"],
                                   w=runs[k]["w"], E=runs[k]["E"],
                                   dom=runs[k]["dom"], tmax=runs[k]["tmax"],
                                   tloc=runs[k]["tloc"], rho=runs[k]["rho"],
                                   adm=runs[k]["adm"])
                      for k in KAPPA_GRID},
                slope=slope, r2=r2, r2_null_max=max(r2_null),
                seg_all=dict((k, seg_all[k]) for k in ("slope", "r2", "n")),
                seg_clean=dict((k, seg_clean[k]) for k in ("slope", "r2", "n")),
                main_seg="all" if box_ok else "clean",
                g4_form=g4_form, rho_trend=rho_trend,
                dev_h=dev_h, dev48=dev48, kappa_widest=kw,
                gates=gates)
    with open("_tools/_p1130_results.json", "w", encoding="utf-8") as f:
        json.dump(dump, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
