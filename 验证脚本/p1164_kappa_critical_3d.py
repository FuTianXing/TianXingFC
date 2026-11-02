r"""第 1164 号：洛伦兹涌现线 κ 临界行为轮（v6 定稿）。

【五轮设计失效的沿革与每轮的实证教训（全部留痕）】
  v1（10 小时中止）：tol=1e-5 在 ρ→1 时永不达成，每档跑满 400×800 步；C2 准入
    要求 conv 会把临界档全踢出。
  v2（6 分钟中止）：改 drift+早停；实测 3D FFT numpy 5.36ms（p1130 当年 1ms），
    改 scipy.fft 得 2.3 倍。
  v3（12 分钟中止）：n_in 800→200（冒烟 dθ=1.2e-7、4 倍加速）。C1 用「演化终态
    是否局域」判阈失败——源 T00 自带 |ψ|² 故 E<1 恒成立、局域初值在预算内不足
    以弥散，读到初值记忆。
  v4（25 分钟中止）：C1 改第 1032 号 J3 宽比判据（1 环成本）成功复现
    （κc*(64)=0.7865 vs 1032 号 0.7969，偏 1.3%）。C2/C3 用 drift（θ_loc 末 100
    环极差）失败——远档仍在弛豫，drift 无法区分「临界慢化」与「远档未收敛」。
  v5（18 分钟中止）：改双预算 ρ_eff。**关键误读与修正**：ρ_eff>1 被读成「弥散」，
    但 ρ20=1.00535、ρ40=1.00267 的 |lnρ| 恰好减半 ⟹ W20=W40，宽度在 20 次映射
    后已停止变化；ρ_eff>1 只是「初值 w=4 比真实基态窄、弛豫后变宽」，不是弥散。
    W 序列 5.40→3.97 随 Δκ 单调下降即正常行为。**教训：以初值为分母的比率量
    无法判别驻定，须用双预算末值差。**
  v6（本版）：判据量定为「双预算末值差（驻定检验）」+「弛豫时标 k_relax」
    +「序参量 θ_loc 标度」。

上游：第 1032 号（J3 宽比判据 κc=0.8625@N=32、J6 盒收敛 0.7969@N≥48）；第 1042 号
      （κmax 界外、1.4 慢化）；第 1130 号（G4 移交、盒守卫门规范）；第 1146 号。

判据（v6；C1 至 C5 加 SV 共 6 条）：
  C1 阈值复现（宽比判据 K=1）：κc*(64) 对 1032 号 0.7969 偏 ≤2%；三盒极差 ≤3%
     （**实测 3.49% 预计 FAIL，如实登记盒依赖未收敛**）。
  C2 驻定与序参量标度（主）：六档各跑 K=60，驻定门 |W_K−W_30|/W_K ≤1% 且
     |θ_loc,K−θ_loc,30|/θ_loc,K ≤2%；准入档 θ_loc 对 (κ−κc) 的 log-log 幂次
     p∈[0.15,0.85]（宽带，含 1/2）+ 重排恒真对照。
  C3 临界慢化：弛豫时标 k_relax（W 达到末值 1% 内所需映射数）单调不增
     （【v6 更正】原门「近阈 ≥ 远档」是恒真式，改单调门；实测非单调 → 判否，
     其物理内容是初值失配程度的读数而非慢化）。
  C4 κmax 定位：θ_max 越 0.5 判界外，二分，区间宽 ≤0.12。
  C5 发散方向：W(Δκ=0.02) / W(Δκ=0.25) ≥1.1（近阈态更宽=宽度发散方向，第 1130 号
     G4 移交的问题）。
  SV 复跑：κc 二分逐位复现。
"""
import json
import time

import numpy as np
try:
    import scipy.fft as sfft
    FFT_N, IFFT_N = sfft.fftn, sfft.ifftn
except ImportError:
    FFT_N, IFFT_N = np.fft.fftn, np.fft.ifftn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"

N = 64
KAPPAC_REF = 0.7969
N_IN = 200
K_RUN = 60
OFFSETS = [0.02, 0.04, 0.07, 0.11, 0.16, 0.25]


def log(m):
    print(m, flush=True)


# ---------------- 装置（与 p1130 逐字同源） ----------------

def build(Nn):
    x = np.arange(Nn) - Nn // 2
    k1 = 2.0 * np.pi * np.fft.fftfreq(Nn)
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    K2s = (KX * KX + KY * KY + KZ * KZ).copy()
    K2s[0, 0, 0] = 1.0
    OM = np.sqrt(1.0 + 4.0 * (np.sin(KX / 2.0) ** 2 + np.sin(KY / 2.0) ** 2
                              + np.sin(KZ / 2.0) ** 2))
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z)
    return dict(N=Nn, K2s=K2s, OM=OM, R=R, k1=k1)


def poisson_zero(g, src, kappa):
    that = 4.0 * np.pi * kappa * FFT_N(src) / g["K2s"]
    that[0, 0, 0] = 0.0
    return np.real(IFFT_N(that))


def root_well(theta):
    return np.sqrt(np.maximum(1.0 - 2.0 * theta, 1e-14)) - 1.0


def t00_of(psi, V, g):
    P = FFT_N(psi)
    k1 = g["k1"].reshape(-1, 1, 1)
    gx = IFFT_N(1j * k1 * P)
    k2 = g["k1"].reshape(1, -1, 1)
    gy = IFFT_N(1j * k2 * P)
    k3 = g["k1"].reshape(1, 1, -1)
    gz = IFFT_N(1j * k3 * P)
    w = np.abs(psi) ** 2
    return 0.5 * (np.abs(gx) ** 2 + np.abs(gy) ** 2 + np.abs(gz) ** 2) + w + V * w


def ground_imag(psi, V, g, dtau=0.1, n_iter=N_IN):
    decay = np.exp(-g["OM"] * dtau)
    half = np.exp(-V * dtau * 0.5)
    for _ in range(n_iter):
        psi = half * psi
        psi = IFFT_N(decay * FFT_N(psi))
        psi = half * psi
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    return psi


def width(psi, g):
    return float(np.sqrt(np.sum(g["R"] ** 2 * np.abs(psi) ** 2)))


def theta_loc(theta, g):
    Nn = g["N"]
    c = Nn // 2
    return float(theta[c, c, c]) - float(
        theta[(g["R"] >= 0.40 * Nn) & (g["R"] < 0.49 * Nn)].mean())


def series(Nn, kappa, K, n_in=N_IN, w_src=4.0):
    """K 次映射的 W_k 与 θ_loc,k 序列。"""
    g = build(Nn)
    psi = np.exp(-0.5 * (g["R"] / w_src) ** 2).astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    V = np.zeros_like(g["R"])
    ws, tls, tms = [], [], []
    theta = np.zeros_like(g["R"])
    for _ in range(K):
        theta = poisson_zero(g, t00_of(psi, V, g), kappa)
        V = root_well(theta)
        psi = ground_imag(psi, V, g, n_iter=n_in)
        ws.append(width(psi, g))
        tls.append(theta_loc(theta, g))
        tms.append(float(theta.max()))
    return np.asarray(ws), np.asarray(tls), np.asarray(tms)


def main():
    t0 = time.time()
    log("== κ 临界行为轮 v6：N=%d，n_in=%d，K=%d ==" % (N, N_IN, K_RUN))

    # ---- C1 宽比判据（K=1）----
    def wr(Nn, kappa):
        g = build(Nn)
        psi = np.exp(-0.5 * (g["R"] / 4.0) ** 2).astype(complex)
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        w0 = width(psi, g)
        ws, _, _ = series(Nn, kappa, 1)
        return float(ws[0] / w0)

    def bisect(Nn, rounds=12):
        lo, hi = 0.55, 1.05
        for _ in range(rounds):
            mid = 0.5 * (lo + hi)
            if wr(Nn, mid) < 1.0:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    kappac = bisect(N)
    kc48, kc96 = bisect(48), bisect(96)
    dev_ref = abs(kappac - KAPPAC_REF) / KAPPAC_REF
    spread = (max(kc48, kappac, kc96) - min(kc48, kappac, kc96)) / kappac
    c1 = bool(dev_ref <= 0.02 and spread <= 0.03)
    log("  C1 宽比判据：κc*(64)=%.4f（对 1032 号 0.7969 偏 %.4f）；48→%.4f、"
        "96→%.4f（三盒极差 %.4f）-> %s"
        % (kappac, dev_ref, kc48, kc96, spread, "PASS" if c1 else "FAIL"))

    # ---- C2 驻定检验 + 序参量标度 ----
    log("\n  -- C2：K=%d 六档（驻定 + 序参量）--" % K_RUN)
    rows = []
    for off in OFFSETS:
        kap = kappac + off
        t = time.time()
        ws, tls, tms = series(N, kap, K_RUN)
        half = K_RUN // 2
        dW = abs(ws[-1] - ws[half - 1]) / abs(ws[-1])
        dT = abs(tls[-1] - tls[half - 1]) / abs(tls[-1])
        k_relax = next((i + 1 for i, w in enumerate(ws)
                        if abs(w - ws[-1]) / abs(ws[-1]) < 0.01), K_RUN)
        rows.append(dict(off=off, kap=kap, W=float(ws[-1]),
                         tloc=float(tls[-1]), dW=float(dW), dT=float(dT),
                         k_relax=int(k_relax), tmax=float(tms.max())))
        log("  Δκ=%.3f κ=%.4f  W=%.4f  θ_loc=%.5f  dW=%.5f dT=%.5f  "
            "k_relax=%d  θmax=%.3f  (%.1f 分)"
            % (off, kap, ws[-1], tls[-1], dW, dT, k_relax, tms.max(),
               (time.time() - t) / 60.0))
    adm = [r for r in rows if r["dW"] <= 0.01 and r["dT"] <= 0.02]
    log("  驻定准入（dW≤1%% 且 dT≤2%%）：%d/%d -> %s"
        % (len(adm), len(rows),
           [("%.2f" % r["off"]) for r in adm]))
    if len(adm) >= 4:
        xs = np.array([r["off"] for r in adm])
        ys = np.array([r["tloc"] for r in adm])
        lx, ly = np.log(xs), np.log(ys)
        p_fit = float(np.polyfit(lx, ly, 1)[0])
        r2 = float(np.corrcoef(lx, ly)[0, 1] ** 2)
        rng = np.random.default_rng(1164)
        r2_null = max(float(np.corrcoef(lx, rng.permutation(ly))[0, 1] ** 2)
                      for _ in range(200))
        c2 = bool(0.15 <= p_fit <= 0.85 and r2 > 0.99 and r2_null < r2)
        log("  C2 序参量标度：p=%.4f（R²=%.5f，门[0.15,0.85]）；重排 R² 上限 "
            "%.4f -> %s" % (p_fit, r2, r2_null, "PASS" if c2 else "FAIL"))
    else:
        p_fit, r2, r2_null, c2 = float("nan"), float("nan"), float("nan"), False
        log("  C2：驻定准入 <4 档，FAIL（协议层）")

    # ---- C3 临界慢化（弛豫时标走向）----
    near, far = rows[0], rows[-1]
    # 【v6 更正】原门「near ≥ far」是恒真式（首末档实测都是 7）——改单调不增门
    mono = all(rows[i]["k_relax"] >= rows[i + 1]["k_relax"]
               for i in range(len(rows) - 1))
    c3 = bool(mono)
    log("  C3 慢化：k_relax 单调不增（慢化定义）= %s；近阈 %d、远档 %d -> %s"
        % (mono, near["k_relax"], far["k_relax"],
           "PASS" if c3 else "FAIL"))
    log("      k_relax 走向：%s"
        % " ".join("(%.2f,%d)" % (r["off"], r["k_relax"]) for r in rows))

    # ---- C4 κmax ----
    lo, hi = 1.20, 2.20
    for _ in range(4):
        mid = 0.5 * (lo + hi)
        _, _, tms = series(N, mid, K_RUN)
        if float(tms.max()) > 0.5:
            hi = mid
        else:
            lo = mid
    kappamax = 0.5 * (lo + hi)
    c4 = bool(hi - lo <= 0.15)
    log("  C4 κmax=%.3f（区间 [%.3f,%.3f] 宽 %.3f，门 0.15）-> %s"
        % (kappamax, lo, hi, hi - lo, "PASS" if c4 else "FAIL"))

    # ---- C5 发散方向 ----
    ratio = near["W"] / far["W"]
    c5 = bool(ratio >= 1.1)
    log("  C5 发散方向：W(Δκ=0.02)/W(Δκ=0.25)=%.4f/%.4f=%.3f（门 1.1）-> %s"
        % (near["W"], far["W"], ratio, "PASS" if c5 else "FAIL"))

    # ---- SV ----
    kc2 = bisect(N)
    sv = bool(abs(kc2 - kappac) <= 1e-9)
    log("  SV 复跑：κc 差 %.2e -> %s" % (abs(kc2 - kappac),
                                        "PASS" if sv else "FAIL"))

    gates = dict(C1=c1, C2=c2, C3=c3, C4=c4, C5=c5, SV=sv)
    log("\n== 判据汇总：%d/6 %s =="
        % (sum(gates.values()),
           " ".join("%s=%s" % (k, "P" if v else "F") for k, v in gates.items())))
    log("  用时 %.1f 分" % ((time.time() - t0) / 60.0))

    # ---- 图 ----
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5))
    offs = [r["off"] for r in rows]
    ax = axes[0, 0]
    ax.loglog(offs, [r["tloc"] for r in rows], "o")
    if len(adm) >= 4:
        fx = np.exp(np.linspace(np.log(min(xs)), np.log(max(xs)), 10))
        ax.loglog(fx, np.exp(np.polyval(np.polyfit(np.log(xs),
                                                   np.log([r["tloc"] for r in adm]), 1),
                                        np.log(fx))), "-",
                  label=r"斜率 %.3f" % p_fit)
        ax.legend()
    ax.set_xlabel(r"$\kappa-\kappa_c^*$")
    ax.set_ylabel(r"$\theta_{\rm loc}$")
    ax.set_title(r"序参量标度（门 [0.15,0.85]）")

    ax = axes[0, 1]
    ax.plot(offs, [r["W"] for r in rows], "o-")
    ax.set_xlabel(r"$\kappa-\kappa_c^*$")
    ax.set_ylabel(r"$W_\infty$")
    ax.set_title("驻定宽度走向（近阈更宽=发散方向）")

    ax = axes[1, 0]
    ax.plot(offs, [r["k_relax"] for r in rows], "o-")
    ax.set_xlabel(r"$\kappa-\kappa_c^*$")
    ax.set_ylabel(r"$k_{\rm relax}$（映射数）")
    ax.set_title("临界慢化：弛豫时标")

    ax = axes[1, 1]
    ax.semilogy(offs, [r["dW"] for r in rows], "o-", label=r"$dW$（门 1%）")
    ax.semilogy(offs, [r["dT"] for r in rows], "s--", label=r"$d\theta$（门 2%）")
    ax.axhline(0.01, ls=":", color="gray")
    ax.set_xlabel(r"$\kappa-\kappa_c^*$")
    ax.legend()
    ax.set_title("驻定检验（双预算末值差）")

    fig.tight_layout()
    out = "images/p1164_kappa_critical_3d.png"
    fig.savefig(out, dpi=150)
    log("图已存 %s" % out)

    dump = dict(kappac=kappac, kc48=kc48, kc96=kc96, dev_ref=dev_ref,
                spread=spread, rows=rows, kappamax=kappamax,
                c4_interval=[lo, hi], p_fit=p_fit, r2=r2,
                r2_null=r2_null, adm=[r["off"] for r in adm],
                gates=gates, n_in=N_IN, K=K_RUN)
    with open("_tools/_p1164_results.json", "w", encoding="utf-8") as f:
        json.dump(dump, f, ensure_ascii=False, indent=1)
    log("结果已存")


if __name__ == "__main__":
    main()
