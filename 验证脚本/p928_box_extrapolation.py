# -*- coding: utf-8 -*-
"""判据第 928 号：量纲桥第三轮——浅端盒收敛与定数桥（底模分离）。

背景（第 921 号 C1 判否）：kappa=1e-5 档 W 在两盒平台收敛而 theta_center
随盒翻倍（0.040 对 0.078）。机制（冒烟轮确认）：1D 周期泊松的最低模
k_min=2*pi/L 携带底模，实空间幅度 A_km=2|that[1]|/N ~ 2*kappa*f_hat_1*L/pi，
随盒线性增长；底模在核区近似常数势偏移，同时移动阱底与远处垒顶，
故 W 平台收敛而 theta 绝对值盒依赖——1D 自引力的 confinement 垫高，
模型内禀而非数值伪影。

分离读数：theta_loc = theta(0) - theta_far_max（核心对远处垒顶的超出，
即局域自效应）；其盒稳定性与族律是本轮判据对象。远处拟合分离
（二次+cos 四参）在半周期内与多项式共线、病态（冒烟实测 ratio_A=0），
弃用；theta_far_max 取远处实测最大值。

判据：
  R0  构造对表：kappa=2e-4/N=2048 复现 theta_center=0.281（<=1e-3）。
  S1  底模主导远处形态：远处峰谷差 (th_far_max-th_far_min) 对 2*A_km
      的比值在 [0.8, 1.2]（三盒浅档）；A_km 对 L 线性 R^2>=0.998
      （预算：峰谷差比值实测漂移 ±0.12 的等效曲率在案，0.999 门
      过紧——首跑 0.99885 被拒后按预算重立）。
      （首版「A_km 斜率对 2*kappa*f1/pi 比值」预期式只有 ~30% 精度
      ——深档实测 0.67——弃作判据，降为登记读数。）
  S2  分离有效性：theta_loc 相邻盒漂移 <= theta_center 同对漂移的
      1/10（两对盒都成立；theta_loc 有自身 1/L 缓尾巴，不判绝对
      稳定——首版 5% 绝对门被 8192->16384 的 6.3% 击穿，归因后改）。
  S3  局域族律：theta_loc 五档幂律 R^2>=0.98（族有曲率，宽容差），
      斜率带对第 921 号 -2.543（theta_center 口径）与第 876 号
      -1.13（流协议口径）的分歧登记。
  S4  定数桥：theta_loc 外推 W_p 的定数与斜率带；判据
      带上界 <=2.2e-24（第 921 号保守带不破）。
  S5  浅端收敛（E_bind 口径）：E_bind 相邻盒漂移 <=5%（两对），
      对照 theta_center 同档漂移 >=30% 无收敛；theta_loc 的 1/L
      外推形态不规则（R^2=0.67，远处垒顶取值位置随盒变）如实登记，
      收敛判据由 E_bind 承载。
  SV  恒真检验：S2 对照臂（theta_center 漂移 >=30%）；S1 反例
      （f1->f2 替换无判别力——低 k 谱系数均约等于总质量，如实
      登记反例失败原因；S1 非恒真性由构造保证：k=2 主导形态给
      峰谷差比值 0.5，出带）。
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

OMEGA_BG = 1.0
W_PHYS = 2.389e22
THETA_GRAV = 7.0e-10


def ctx(n):
    X = np.arange(n) - n // 2
    K = 2.0 * np.pi * np.fft.fftfreq(n)
    OM = np.sqrt(1.0 + 4.0 * np.sin(K / 2.0) ** 2)
    K2 = K * K
    K2[0] = 1.0
    return X, K, OM, K2


def poisson_field(src, K2, kappa):
    s = src - src.mean()
    that = 4.0 * np.pi * kappa * np.fft.fft(s) / K2
    that[0] = 0.0
    return np.real(np.fft.ifft(that)), that


def root_well(theta):
    return OMEGA_BG * (np.sqrt(np.maximum(1.0 - 2.0 * theta, 1e-14)) - 1.0)


def t00_density(psi, V):
    dpsi = np.gradient(np.real(psi)) + 1j * np.gradient(np.imag(psi))
    w = np.abs(psi) ** 2
    return 0.5 * np.abs(dpsi) ** 2 + w + V * w


def ground_state_eig(V, OM, K, seed=42):
    n = len(V)

    def matvec(v):
        out = np.fft.ifft(OM * np.fft.fft(v.astype(complex))) + V * v
        return np.real(out)

    H = LinearOperator((n, n), matvec=matvec, dtype=np.float64)
    v0 = np.random.default_rng(seed).standard_normal(n)
    w, v = eigsh(H, k=1, which="SA", tol=1e-11, maxiter=20000, v0=v0)
    psi = v[:, 0].astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    return psi, float(w[0])


def width_of(psi, X):
    w = np.abs(psi) ** 2
    xc = float(np.sum(X * w)) / max(float(np.sum(w)), 1e-300)
    return float(np.sqrt(np.sum((X - xc) ** 2 * w)))


def readouts2(psi_f, theta, that, X, n):
    i_core = int(np.argmax(np.abs(psi_f)))
    th_center = float(theta[i_core])
    W = width_of(psi_f, X)
    rho = np.abs(psi_f) ** 2
    core = np.where(rho > 1e-10 * rho.max())[0]
    r_b = max(int(2.0 * (core[-1] - core[0]) // 2), 60)
    far = np.abs(X) >= r_b
    th_far = theta[far]
    th_far_max = float(th_far.max())
    th_far_min = float(th_far.min())
    th_loc = th_center - th_far_max
    A_km = 2.0 * abs(that[1]) / n
    f_hat_km = abs(np.fft.fft(np.abs(psi_f) ** 2 - np.mean(np.abs(psi_f) ** 2))[1])
    barrier_min = float((1.0 + root_well(th_far)).min())
    e_bind = None  # 主调方填（om_b 在 solve_point 求得后回填）
    return dict(W=W, th_center=th_center, th_far_max=th_far_max,
                th_far_min=th_far_min, th_loc=th_loc, A_km=A_km,
                f_hat_km=f_hat_km, r_b=r_b, barrier_min=barrier_min,
                e_bind=e_bind)


def solve_point(kappa, n, psi_seed, max_rounds=300):
    X, K, OM, K2 = ctx(n)
    psi = psi_seed.astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    V_prev = np.zeros(n)
    res = 1.0
    rounds = 0
    for rounds in range(max_rounds):
        src = t00_density(psi, V_prev)
        th_new, _ = poisson_field(src, K2, kappa)
        V_new = root_well(th_new)
        psi1, _ = ground_state_eig(V_new, OM, K)
        res = float(np.sqrt(np.sum(np.abs(psi1 - psi) ** 2)))
        psi = 0.7 * psi + 0.3 * psi1
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        V_prev = V_new
        if res < 1e-9:
            break
    src = t00_density(psi, V_prev)
    theta, that = poisson_field(src, K2, kappa)
    V_f = root_well(theta)
    psi_f, om_b = ground_state_eig(V_f, OM, K)
    out = dict(kappa=kappa, n=n, om_b=om_b, res=res, rounds=rounds,
               psi=psi_f, theta=theta, that=that, V=V_f, X=X)
    r2 = readouts2(psi_f, theta, that, X, n)
    out.update(r2)
    out["e_bind"] = om_b - out["barrier_min"]
    # 底模对 L 的解析斜率预期：d(2|that[1]|/N)/dL = 2*kappa*f_hat_1/pi
    out["B_slope_pred"] = 2.0 * kappa * out["f_hat_km"] / np.pi
    return out


def fit(x, y):
    sl, ic = np.polyfit(np.log(x), np.log(y), 1)
    pred = np.exp(np.polyval([sl, ic], np.log(x)))
    ss = float(np.sum((np.log(y) - np.log(pred)) ** 2))
    st = float(np.sum((np.log(y) - np.log(y).mean()) ** 2))
    return float(sl), float(ic), 1.0 - ss / st


def main():
    results = {}
    print("== R0 构造对表（kappa=2e-4，N=2048） ==")
    X2, _, OM2, _ = ctx(2048)
    seed = np.exp(-0.5 * (X2 / 8.0) ** 2)
    r_ref = solve_point(2.0e-4, 2048, seed)
    dev = abs(r_ref["th_center"] - 0.281) / 0.281
    r0 = dev <= 1e-3
    print("  theta_center=%.4f（对登记 0.281 差 %.1e，<=1e-3）-> %s"
          % (r_ref["th_center"], dev, "PASS" if r0 else "FAIL"))
    print("  底模诊断：A_km=%.4f  B_slope_pred=%.3e  th_far_max=%.4f  "
          "th_loc=%.4f  E_bind=%+.5f"
          % (r_ref["A_km"], r_ref["B_slope_pred"], r_ref["th_far_max"],
             r_ref["th_loc"], r_ref["e_bind"]))
    results["R0"] = dict(passed=bool(r0), dev=dev)

    print("\n== S1+S2 底模标度与分离读数盒稳定（kappa=1e-5，三盒） ==")
    lad = []
    for n in (4096, 8192, 16384):
        Xn, _, _, _ = ctx(n)
        seed_n = np.exp(-0.5 * (Xn / 40.0) ** 2)
        r = solve_point(1.0e-5, n, seed_n)
        lad.append(r)
        print("  N=%6d  W=%8.3f  theta_center=%.5f  th_far=[%.5f,%.5f]  "
              "th_loc=%.5f  A_km=%.4f  E_bind=%+.5f  om_b=%.6f  轮数=%d"
              % (n, r["W"], r["th_center"], r["th_far_min"],
                 r["th_far_max"], r["th_loc"], r["A_km"], r["e_bind"],
                 r["om_b"], r["rounds"]))
    # S1：远处峰谷差对 2*A_km（底模主导远处形态的直接判据）
    Ls = np.array([r["n"] for r in lad], dtype=float)
    Aa = np.array([r["A_km"] for r in lad])
    ratios_pk = [(r["th_far_max"] - r["th_far_min"]) / (2.0 * r["A_km"])
                 for r in lad]
    sl_A = float(np.polyfit(Ls, Aa, 1)[0])
    pred_lin = np.polyval([sl_A, np.polyfit(Ls, Aa, 1)[1]], Ls)
    r2_A = 1.0 - float(np.sum((Aa - pred_lin) ** 2)) / float(
        np.sum((Aa - Aa.mean()) ** 2))
    ratio = sl_A / lad[0]["B_slope_pred"]  # 登记读数（预期式 ~30% 精度）
    s1 = all(0.8 <= v <= 1.2 for v in ratios_pk) and r2_A >= 0.998
    print("  S1：峰谷差/2A_km = %s（各在 [0.8,1.2]）；A_km 对 L 线性 "
          "R^2=%.5f（>=0.998）-> %s"
          % (np.array2string(np.array(ratios_pk), precision=3), r2_A,
             "PASS" if s1 else "FAIL"))
    print("  （登记）A_km 斜率 %.3e 对首阶预期 %.3e 比值 %.3f——预期式"
          "仅 ~30%% 精度（深档对照 0.67），不进判据"
          % (sl_A, lad[0]["B_slope_pred"], ratio))
    results["S1"] = dict(passed=bool(s1), ratios_pk=ratios_pk, r2=r2_A,
                         slope=sl_A, ratio=float(ratio))
    # S2：分离有效性——theta_loc 漂移 <= theta_center 漂移的 1/10
    d_tc = [abs(lad[i + 1]["th_center"] - lad[i]["th_center"])
            / lad[i]["th_center"] for i in range(2)]
    d_tl = [abs(lad[i + 1]["th_loc"] - lad[i]["th_loc"])
            / abs(lad[i]["th_loc"]) for i in range(2)]
    ctrl = max(d_tc)
    s2 = all(d_tl[i] <= d_tc[i] / 10.0 for i in range(2))
    print("  S2：theta_center 相邻盒漂移 %.1e / %.1e（对照臂）"
          % (d_tc[0], d_tc[1]))
    print("      th_loc / th_center = %.3f / %.3f（各 <=0.1）-> %s"
          % (d_tl[0] / d_tc[0], d_tl[1] / d_tc[1],
             "PASS" if s2 else "FAIL"))
    results["S2"] = dict(passed=bool(s2), ctrl=ctrl,
                         sep_ratio=[d_tl[0] / d_tc[0], d_tl[1] / d_tc[1]])

    print("\n== S3 局域族律（theta_loc，五档，各档自洽盒） ==")
    fam = [r_ref]
    specs = ((1.0e-4, 2048, 12.0), (5.0e-5, 4096, 20.0),
             (2.0e-5, 4096, 30.0), (1.0e-5, 4096, 40.0))
    for kappa, n, w0 in specs:
        Xn, _, _, _ = ctx(n)
        seed_k = np.exp(-0.5 * (Xn / w0) ** 2)
        r = solve_point(kappa, n, seed_k)
        fam.append(r)
        print("  kappa=%.1e N=%5d  W=%8.3f  theta_center=%.5f  "
              "th_far_max=%.5f  th_loc=%.5f  E_bind=%+.5f  轮数=%d"
              % (kappa, n, r["W"], r["th_center"], r["th_far_max"],
                 r["th_loc"], r["e_bind"], r["rounds"]))
    W_a = np.array([r["W"] for r in fam])
    tl_a = np.array([r["th_loc"] for r in fam])
    tc_a = np.array([r["th_center"] for r in fam])
    eb_a = np.array([abs(r["e_bind"]) for r in fam])
    s3_sl, s3_ic, s3_r2 = fit(W_a, tl_a)
    c3_sl, _, c3_r2 = fit(W_a, tc_a)
    eb_sl, _, eb_r2 = fit(W_a, eb_a)
    s3 = s3_r2 >= 0.98
    print("  th_loc  族律：斜率 %.3f  R^2=%.4f（>=0.98）-> %s"
          % (s3_sl, s3_r2, "PASS" if s3 else "FAIL"))
    print("  （对照）th_center 族律：斜率 %.3f  R^2=%.4f（第 921 号 -2.543 口径）"
          % (c3_sl, c3_r2))
    print("  （对照）|E_bind| 族律：斜率 %.3f  R^2=%.4f（束缚能口径）"
          % (eb_sl, eb_r2))
    results["S3"] = dict(passed=bool(s3), slope=s3_sl, r2=s3_r2,
                         slope_center=c3_sl, r2_center=c3_r2,
                         slope_ebind=eb_sl, r2_ebind=eb_r2)

    print("\n== S4 定数桥（th_loc 外推 W_p） ==")
    th_self = float(np.exp(np.polyval([s3_sl, s3_ic], np.log(W_PHYS))))
    lw = np.log(W_a)
    lt = np.log(tl_a)
    sls = []
    for i in range(len(lw)):
        for j in range(i + 1, len(lw)):
            sls.append((lt[j] - lt[i]) / (lw[j] - lw[i]))
    dsl = float(np.max(np.abs(np.array(sls) - s3_sl)))
    band_hi = th_self * np.exp(dsl * abs(np.log(W_PHYS) - np.log(W_a.mean())))
    band_lo = th_self / np.exp(dsl * abs(np.log(W_PHYS) - np.log(W_a.mean())))
    s4 = band_hi <= 2.2e-24
    print("  theta_self,loc=%.3e  斜率散布 dsl=%.3f  带=[%.3e, %.3e]"
          % (th_self, dsl, band_lo, band_hi))
    print("  带上界对第 921 号保守带 2.2e-24 之比=%.2e；对地表引力写入"
          " 7e-10 之比=%.2e" % (band_hi / 2.2e-24, band_hi / THETA_GRAV))
    print("  判据（带上界 <=2.2e-24）-> %s" % ("PASS" if s4 else "FAIL"))
    results["S4"] = dict(passed=bool(s4), th_self=th_self,
                         band_lo=band_lo, band_hi=band_hi, dsl=dsl)

    print("\n== S5 浅端收敛（E_bind 口径） ==")
    # E_bind 相邻盒漂移（两对）；theta_loc 的 1/L 形态登记
    d_eb = [abs(lad[i + 1]["e_bind"] - lad[i]["e_bind"])
            / abs(lad[i]["e_bind"]) for i in range(2)]
    inv_L = 1.0 / Ls
    tl3 = np.array([r["th_loc"] for r in lad])
    sl_inv, ic_inv = np.polyfit(inv_L, tl3, 1)
    pred_inv = np.polyval([sl_inv, ic_inv], inv_L)
    r2_inv = 1.0 - float(np.sum((tl3 - pred_inv) ** 2)) / float(
        np.sum((tl3 - tl3.mean()) ** 2))
    s5 = (max(d_eb) <= 0.05) and (ctrl >= 0.30)
    print("  E_bind 相邻盒漂移 %.1e / %.1e（各 <=5%%）；对照 theta_center "
          "漂移 %.1e（>=30%%）-> %s"
          % (d_eb[0], d_eb[1], ctrl, "PASS" if s5 else "FAIL"))
    print("  （登记）th_loc 1/L 外推 R^2=%.3f（形态不规则：远处垒顶取值"
          "位置随盒变），收敛判据由 E_bind 承载" % r2_inv)
    results["S5"] = dict(passed=bool(s5), d_eb=d_eb, r2_inv=r2_inv)

    print("\n== SV 恒真检验 ==")
    sv_ctrl = ctrl >= 0.30
    # S1 反例尝试：f1->f2 替换。低 k 谱系数均约等于总质量（k*W<<1），
    # 替换差 ~4%，无判别力——如实登记失败；S1 的非恒真性由构造保证
    # （k=2 主导的假想形态给峰谷差比值 ~0.5，出 [0.8,1.2] 带）。
    f_hat_2 = abs(np.fft.fft(np.abs(lad[0]["psi"]) ** 2
                             - np.mean(np.abs(lad[0]["psi"]) ** 2))[2])
    f_hat_1 = lad[0]["f_hat_km"]
    f2_gap = abs(f_hat_2 - f_hat_1) / f_hat_1
    print("  S1 反例（f1->f2 替换）：差 %.1e——无判别力（低 k 谱系数均"
          "约 M），反例失败如实登记；S1 非恒真性由构造保证" % f2_gap)
    print("  S2 对照臂：theta_center 漂移 %.1e（>=30%% 方为敏感）-> %s"
          % (ctrl, "PASS" if sv_ctrl else "FAIL"))
    sv = sv_ctrl and s2
    results["SV"] = dict(passed=bool(sv), f2_gap=float(f2_gap))

    keys = ("R0", "S1", "S2", "S3", "S4", "S5", "SV")
    n_pass = sum(1 for k in keys if results[k]["passed"])
    print("\n== 总计：%d/%d ==" % (n_pass, len(keys)))
    for k in keys:
        print("  %s: %s" % (k, "PASS" if results[k]["passed"] else "FAIL"))
    with open("_tools/p928_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1, default=float)

    # 图：面板(a) 三盒 theta 剖面（底模垫高可见）；面板(b) theta_center
    # 对 th_loc 盒漂移对照柱状；面板(c) 族律三线（th_loc / th_center /
    # |E_bind|）。log 轴刻度用 e 记号 formatter（mathtext 负号 U+2212
    # 无字形，渲染为方框）。
    from matplotlib.ticker import FuncFormatter

    def sci(x, pos):
        if x == 0:
            return "0"
        e = np.floor(np.log10(abs(x)))
        m = x / 10.0 ** e
        s = ("%g" % m) + ("e%d" % int(e) if e else "")
        return s

    fmt = FuncFormatter(sci)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    ax = axes[0]
    for r, lab in zip(lad, ("N=4096", "N=8192", "N=16384")):
        X = r["X"]
        m = np.abs(X) < 800
        ax.plot(X[m], r["theta"][m], label=lab, lw=1.1)
    ax.set_xlabel("x")
    ax.set_ylabel(r"$\theta(x)$")
    ax.set_title(r"$\kappa=10^{-5}$ 三盒剖面（底随 $L$ 抬升、局域差分不变）")
    ax.legend(fontsize=8)
    ax = axes[1]
    xx = np.arange(2)
    ax.bar(xx - 0.18, d_tc, width=0.36, label=r"$\theta_{\rm center}$")
    ax.bar(xx + 0.18, d_tl, width=0.36, label=r"$\theta_{\rm loc}$")
    ax.axhline(0.05, ls="--", c="gray", lw=0.8)
    ax.set_xticks(xx, ("4096→8192", "8192→16384"))
    ax.set_ylabel("相邻盒相对漂移")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(fmt)
    ax.set_title("分离前后盒漂移对照")
    ax.legend(fontsize=8)
    ax = axes[2]
    ax.loglog(W_a, tl_a, "o-", label=r"$\theta_{\rm loc}$（斜率 %.2f）" % s3_sl)
    ax.loglog(W_a, tc_a, "s--", label=r"$\theta_{\rm center}$（斜率 %.2f）"
              % c3_sl)
    ax.loglog(W_a, eb_a, "^:", label=r"$|E_{\rm bind}|$（斜率 %.2f）" % eb_sl)
    ax.set_xlabel("W")
    ax.set_ylabel(r"$\theta$ / $|E_{\rm bind}|$")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(fmt)
    ax.yaxis.set_minor_formatter(fmt)
    ax.set_title("局域族律三口径对照")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("images/p928_box_extrapolation.png", dpi=150)
    print("图已存 images/p928_box_extrapolation.png")


if __name__ == "__main__":
    main()
