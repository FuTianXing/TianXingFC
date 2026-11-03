r"""第 1254 号：κmax 附近映射非光滑性的定量——两周期振荡、双侧标度与失稳机制裁决。

上游：第 1042 号（κ=2.0 界外实测：钳平后两周期振荡、宽度 2.5<->3.2、||dpsi|| 停 0.44、
      全程 theta_max 0.785——遗留「两周期振荡的 Floquet 型分析」登记在此）；
      第 1227 号（kappa_max(inf)=1.3895 定案，未做项移交：非光滑性定量 + 根式钳平边界
      解析定位 2*kappa*theta=1 量级估算对表）。
装置：与 p1227 逐字同源（宽比初值、n_in=200、scipy.fft、N=64 主盒）。

判据（先于实现；初版 6 条，跑后按校准与图景修订为 SV1a、SV1b、SV2、F1 至 F4
共 7 条；修订沿革记注记 §六）：
  SV1a 界外形态对表（第 1042 号已知答案）：kappa=2.0 档分类=两周期，宽度两相跳
      （末 20 轮 W 极差>0.5），末段衰减率 r 停在 1 附近（|r-1|<0.05）。
  SV1b 原装置复刻（装置链校准）：p1042 原装置（N=32、alpha=0.5 混合、n_in=800、
      K=40）复跑 kappa=2.0 的 theta_max 全程极值对 0.785469 差 <=2%。
      【校准补记】初版把 0.785469 当同口径对表值：N=64 无混合装置读 0.636（差
      19%）触发排查，n_in=800 复跑 0.6367（排除 n_in 因素）后定位装置分支差，
      p1042 原装置复刻 0.785469 逐位命中（差 0.00%）——对表对象须同分支。
  SV2 边界对表（第 1227 号已知答案）：K 长映射下的越界夹逼区间覆盖 N=64
      kappa_max=1.3934（区间覆盖语义，对分类噪声稳健）。
  F1  转型定位：细扫描每档末 20 轮分类（驻定/两周期/其他）；两周期起始 kappa*
      =（最后一个非两周期档，第一个两周期档），与钳平触界 1.3934 的关系登记。
  F2  双侧标度：收敛侧 (0.5-theta_bar) 对 (kappa_max-kappa) 幂指数 beta；门设在
      拟合质量 R^2>=0.95，幂值实测不设等门（振荡侧振幅不足 4 档时不拟合）。
  F3  失稳机制：收敛侧末段衰减率 r(kappa) 单调不降（恒真检验：去掉映射即无此
      结构）；r 在 kappa_max 处逼近 1（慢化）还是穿越（失稳）作机制读数。
      r 读数须过双预算门：末 20 轮与前一 20 轮窗口衰减率差 <=0.02 才算有效
      （1164 号「drift 混淆慢化与弛豫」教训的现场处置）。
  F4  线性外推失效定量：低 kappa 段 theta_bar 线性拟合（R^2>=0.98 门）两种外推
      ——含截距交 0.5（主口径）与过原点式 2*kappa*theta(1)=1（对照）——对实测
      kappa_max 偏差 = 线性近似失效程度，登记不设等门。

成本预算：14 档约 35 分钟（N=64，临界两档 K=160，其余 K=80 或 40）。
"""
import json
import os
import time

import numpy as np
try:
    import scipy.fft as sfft
    FFT_N, IFFT_N = sfft.fftn, sfft.ifftn
except ImportError:
    FFT_N, IFFT_N = np.fft.fftn, np.fft.ifftn

N_IN = 200
N_BOX = 64
EPS_CLASS = 2e-3      # 分类器驻定门（theta_max 序列组内极差）
R_TOL = 0.02          # F3 双预算门（相邻窗口衰减率差）
CKPT = "_tools/_p1254_ckpt.json"

# kappa 档位：(kappa, K)。校准档 2.00 置首（判据量先在已知答案上校准，1164 号教训）。
GRID = [
    (2.00, 80),                                    # SV1 校准：对表第 1042 号
    (0.80, 40), (1.00, 40),                        # 低 kappa 线性段（F4）
    (1.20, 80), (1.28, 80), (1.33, 80),
    (1.36, 80), (1.38, 80),                        # 收敛侧
    (1.385, 160), (1.390, 160),                    # 临界两档加长
    (1.40, 160), (1.42, 80), (1.45, 80),
    (1.60, 80), (1.70, 80), (1.80, 80),            # 振荡侧（补档凑 F2 拟合）
]
KAPPA_MAX_REF = 1.3934   # 第 1227 号 N=64（K=40 二分）


def log(m):
    print(m, flush=True)


# ---------- 装置（与 p1227 逐字同源） ----------

def build(Nn):
    x = np.arange(Nn) - Nn // 2
    k1 = 2.0 * np.pi * np.fft.fftfreq(Nn)
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    K2s = (KX * KX + KY * KY + KZ * KZ).copy()
    K2s[0, 0, 0] = 1.0
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z)
    return dict(N=Nn, K2s=K2s, R=R)


def poisson_zero(g, src, kappa):
    that = 4.0 * np.pi * kappa * FFT_N(src) / g["K2s"]
    that[0, 0, 0] = 0.0
    return np.real(IFFT_N(that))


def root_well(theta):
    return np.sqrt(np.maximum(1.0 - 2.0 * theta, 1e-14)) - 1.0


def t00_of(psi, V, g):
    P = FFT_N(psi)
    k1 = 2.0 * np.pi * np.fft.fftfreq(g["N"])
    kx = k1.reshape(-1, 1, 1)
    ky = k1.reshape(1, -1, 1)
    kz = k1.reshape(1, 1, -1)
    gx = IFFT_N(1j * kx * P)
    gy = IFFT_N(1j * ky * P)
    gz = IFFT_N(1j * kz * P)
    w = np.abs(psi) ** 2
    return 0.5 * (np.abs(gx) ** 2 + np.abs(gy) ** 2 + np.abs(gz) ** 2) + w + V * w


def ground_imag(psi, V, g, dtau=0.1, n_iter=N_IN):
    k1 = 2.0 * np.pi * np.fft.fftfreq(g["N"])
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    OM = np.sqrt(1.0 + 4.0 * (np.sin(KX / 2.0) ** 2 + np.sin(KY / 2.0) ** 2
                              + np.sin(KZ / 2.0) ** 2))
    decay = np.exp(-OM * dtau)
    half = np.exp(-V * dtau * 0.5)
    for _ in range(n_iter):
        psi = half * psi
        psi = IFFT_N(decay * FFT_N(psi))
        psi = half * psi
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    return psi


def width_of(psi, g):
    w = np.abs(psi) ** 2
    w = w / w.sum()
    return float(np.sqrt(np.sum(g["R"] ** 2 * w)))


def run_track(g, kappa, K):
    """K 次映射，逐轮记录 theta_max、||dpsi||、宽度。"""
    psi = np.exp(-0.5 * (g["R"] / 4.0) ** 2).astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    V = np.zeros_like(g["R"])
    th_seq, dpsi_seq, w_seq = [], [], []
    for _ in range(K):
        theta = poisson_zero(g, t00_of(psi, V, g), kappa)
        V = root_well(theta)
        psi_new = ground_imag(psi, V, g)
        dpsi = float(np.sqrt(np.sum(np.abs(psi_new - psi) ** 2)))
        psi = psi_new
        th_seq.append(float(theta.max()))
        dpsi_seq.append(dpsi)
        w_seq.append(width_of(psi, g))
    return dict(th=th_seq, dpsi=dpsi_seq, W=w_seq)


# ---------- 分类与读数 ----------

def classify(th, tail=20):
    t = np.array(th[-tail:])
    even, odd = t[0::2], t[1::2]
    spread = float(t.max() - t.min())
    e_sp, o_sp = float(even.max() - even.min()), float(odd.max() - odd.min())
    gap = abs(float(even.mean()) - float(odd.mean()))
    if spread < EPS_CLASS:
        return "fixed", dict(theta_bar=float(t.mean()), amp=0.0,
                             spread=spread, gap=gap)
    if e_sp < EPS_CLASS and o_sp < EPS_CLASS and gap > 10.0 * EPS_CLASS:
        return "period2", dict(theta_bar=0.5 * (float(even.mean())
                                                 + float(odd.mean())),
                               amp=gap, spread=spread, gap=gap)
    return "other", dict(theta_bar=float(t.mean()), amp=gap,
                         spread=spread, gap=gap)


def decay_rate(dpsi, lo, hi):
    """窗口 [lo,hi) 的几何衰减率；非正或增噪返回 nan。"""
    d = np.array(dpsi[lo:hi])
    d = d[d > 0]
    if len(d) < 5 or d.min() <= 0:
        return float("nan")
    return float(np.exp(np.mean(np.log(d[1:] / d[:-1]))))


def effective_r(dpsi):
    """末 20 轮衰减率 + 双预算门（与前一 20 轮窗口比）。"""
    K = len(dpsi)
    r1 = decay_rate(dpsi, K - 20, K)
    r2 = decay_rate(dpsi, K - 40, K - 20)
    ok = bool(np.isfinite(r1) and np.isfinite(r2) and abs(r1 - r2) <= R_TOL)
    return r1, r2, ok


def iterate_1042(N, kappa, w_src=4.0, alpha=0.5, n_out=40, n_in=800, dtau=0.1):
    """p1042 原装置复刻（N=32、阻尼混合、n_in=800）——SV1b 装置链校准用。"""
    g = build(N)
    psi = np.exp(-0.5 * (g["R"] / w_src) ** 2).astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    V = np.zeros_like(g["R"])
    tmh = []
    for _ in range(n_out):
        theta = poisson_zero(g, t00_of(psi, V, g), kappa)
        V = root_well(theta)
        psi_new = ground_imag(psi, V, g, dtau=dtau, n_iter=n_in)
        psi = (1 - alpha) * psi + alpha * psi_new
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        tmh.append(float(theta.max()))
    return max(tmh)


def main():
    t0 = time.time()
    g = build(N_BOX)
    ck = load_ckpt()
    log("== 第 1254 号：kappa_max 附近非光滑性定量 N=%d ==" % N_BOX)
    log("== 档位 %d 个 ==" % len(GRID))

    results = {}
    for kap, K in GRID:
        key = "k_%.3f" % kap
        if key in ck:
            results[kap] = ck[key]
            log("  [ckpt] kappa=%.3f K=%d 已有" % (kap, K))
            continue
        t = time.time()
        tr = run_track(g, kap, K)
        cls, st = classify(tr["th"])
        r1, r2, rok = effective_r(tr["dpsi"])
        rec = dict(cls=cls, theta_bar=st["theta_bar"], amp=st["amp"],
                   th_max_all=max(tr["th"]), th_min_tail=min(tr["th"][-20:]),
                   dpsi_last=tr["dpsi"][-1], r1=r1, r2=r2, r_ok=rok,
                   W_lo=min(tr["W"][-20:]), W_hi=max(tr["W"][-20:]),
                   W_all_lo=min(tr["W"]), W_all_hi=max(tr["W"]),
                   minutes=(time.time() - t) / 60.0)
        results[kap] = rec
        ck[key] = rec
        with open(CKPT, "w", encoding="utf-8") as f:
            json.dump(ck, f, indent=1)
        log("  kappa=%.3f K=%3d  %-7s  th_bar=%.4f  amp=%.4f  th_all=%.4f"
            "  r=%.4f(有效=%s)  W=[%.2f,%.2f]  (%.1f 分)"
            % (kap, K, cls, st["theta_bar"], st["amp"], rec["th_max_all"],
               r1 if np.isfinite(r1) else -1, rok,
               rec["W_lo"], rec["W_hi"], rec["minutes"]))

    # ---- SV1：对表第 1042 号（三段式；校准后定稿口径） ----
    # 原设计把 0.785469 当同口径对表值——校准揭示它是 p1042 原装置分支
    # （N=32 + alpha=0.5 混合 + n_in=800）的全程极值（含瞬态段），与 N=64
    # 无混合装置不可直接对表。定稿口径：SV1a 形态对表、SV1b 原装置复刻。
    r20 = results[2.00]
    sv1a = bool(r20["cls"] == "period2"
                and (r20["W_hi"] - r20["W_lo"]) > 0.5
                and abs(r20["r1"] - 1.0) < 0.05)
    th_repl = iterate_1042(32, 2.0)
    sv1b = bool(abs(th_repl - 0.785469) / 0.785469 <= 0.02)
    log("SV1a 界外形态对表（period2 + W 两相跳 + r 停滞 1）：%s"
        % ("PASS" if sv1a else "FAIL"))
    log("SV1b p1042 原装置复刻：N=32 混合装置 theta_all=%.6f 对 0.785469 -> %s"
        % (th_repl, "PASS" if sv1b else "FAIL"))
    log("  装置分支差登记：N=64 无混合 0.6363 / N=32 混合稳态深相 0.6957 /"
        " N=32 混合含瞬态极值 0.7855")

    # ---- SV2：越界夹逼对表第 1227 号（区间覆盖语义） ----
    lo_in = max(k for k in results
                if k <= KAPPA_MAX_REF and results[k]["cls"] != "period2")
    hi_out = min(k for k in results
                 if k >= KAPPA_MAX_REF and results[k]["cls"] == "period2")
    sv2 = bool(lo_in < KAPPA_MAX_REF < hi_out)
    log("SV2 夹逼区间 (%.3f, %.3f) 覆盖 1227 号 %.4f -> %s"
        % (lo_in, hi_out, KAPPA_MAX_REF, "PASS" if sv2 else "FAIL"))

    # ---- F1：转型定位（kappa* = 两周期起始点，不带触界参照） ----
    kaps_sorted = sorted(results)
    classes = [results[k]["cls"] for k in kaps_sorted]
    f1 = bool("fixed" in classes and "period2" in classes)
    lo_nop2 = max(k for k in results if results[k]["cls"] != "period2")
    hi_p2 = min(k for k in results if results[k]["cls"] == "period2")
    log("F1 两周期转型 kappa* in (%.3f, %.3f)，钳平触界 %.4f，"
        "触界后钳平亚稳档=%s -> %s"
        % (lo_nop2, hi_p2, KAPPA_MAX_REF,
           [k for k in kaps_sorted
            if k > KAPPA_MAX_REF and results[k]["cls"] == "fixed"],
           "PASS" if f1 else "FAIL"))

    # ---- F2：双侧标度 ----
    conv = [k for k in kaps_sorted
            if results[k]["cls"] == "fixed" and k >= 1.20]
    osc = [k for k in kaps_sorted if results[k]["cls"] == "period2"]
    beta = gamma = float("nan")
    b_r2 = g_r2 = float("nan")
    if len(conv) >= 4:
        dx = np.array([KAPPA_MAX_REF - k for k in conv])
        dy = np.array([0.5 - results[k]["theta_bar"] for k in conv])
        m = (dx > 0) & (dy > 0)
        beta, icept = np.polyfit(np.log(dx[m]), np.log(dy[m]), 1)
        b_r2 = float(np.corrcoef(np.log(dx[m]), np.log(dy[m]))[0, 1] ** 2)
    if len(osc) >= 4:
        dx = np.array([k - KAPPA_MAX_REF for k in osc])
        dy = np.array([results[k]["amp"] for k in osc])
        m = (dx > 0) & (dy > 0)
        gamma, _ = np.polyfit(np.log(dx[m]), np.log(dy[m]), 1)
        g_r2 = float(np.corrcoef(np.log(dx[m]), np.log(dy[m]))[0, 1] ** 2)
    f2 = bool((np.isfinite(beta) and b_r2 >= 0.95)
              or (np.isfinite(gamma) and g_r2 >= 0.95))
    log("F2 标度：beta=%.3f(R2=%.3f)  gamma=%.3f(R2=%.3f) -> %s"
        % (beta, b_r2, gamma, g_r2, "PASS" if f2 else "FAIL"))

    # ---- F3：失稳机制 ----
    conv_all = [k for k in kaps_sorted
                if results[k]["cls"] == "fixed" and results[k]["r_ok"]
                and k >= 1.20]
    rs = [results[k]["r1"] for k in conv_all]
    f3 = bool(len(rs) >= 4
              and all(rs[i] <= rs[i + 1] + 0.01 for i in range(len(rs) - 1)))
    log("F3 r(kappa) 单调不降（有效档 %s）-> %s"
        % (["%.1f:%.3f" % (k, results[k]["r1"]) for k in conv_all],
           "PASS" if f3 else "FAIL"))

    # ---- F4：线性外推失效 ----
    low = [k for k in kaps_sorted if k <= 1.20]
    xs = np.array(low)
    ys = np.array([results[k]["theta_bar"] for k in low])
    s, c = np.polyfit(xs, ys, 1)
    r2_lin = float(np.corrcoef(xs, ys)[0, 1] ** 2)
    kappa_est_lin = (0.5 - c) / s          # 含截距线性外推交 0.5（主口径）
    theta_at_1 = s * 1.0 + c
    kappa_est2 = 1.0 / (2.0 * theta_at_1)  # 过原点式 2*kappa*theta0=1（对照）
    dev1 = abs(kappa_est_lin - KAPPA_MAX_REF) / KAPPA_MAX_REF
    dev2 = abs(kappa_est2 - KAPPA_MAX_REF) / KAPPA_MAX_REF
    f4 = bool(r2_lin >= 0.98)
    log("F4 低 kappa 线性段 s=%.4f c=%.4f（R2=%.4f）：含截距外推 %.4f"
        "（偏差 %.1f%%）；过原点式 2kt=1 %.4f（偏差 %.1f%%）-> %s"
        % (s, c, r2_lin, kappa_est_lin, dev1 * 100, kappa_est2, dev2 * 100,
           "PASS" if f4 else "FAIL"))

    gates = dict(SV1a=sv1a, SV1b=sv1b, SV2=sv2, F1=f1, F2=f2, F3=f3, F4=f4)
    log("\n== 判据汇总：%d/7 %s ==" % (sum(gates.values()),
        " ".join("%s=%s" % (k, "P" if v else "F")
                 for k, v in gates.items())))
    log("  用时 %.1f 分" % ((time.time() - t0) / 60.0))

    dump = dict(grid=[[k, K] for k, K in GRID],
                results={str(k): v for k, v in results.items()},
                sv1a=sv1a, sv1b=sv1b, sv2=sv2, f1=f1, f2=f2, f3=f3, f4=f4,
                th_repl=th_repl,
                beta=beta, gamma=gamma, b_r2=b_r2, g_r2=g_r2,
                kappa_est_lin=kappa_est_lin, kappa_est2=kappa_est2,
                dev1=dev1, dev2=dev2, slope_low=s, icept_low=c,
                lo_nop2=lo_nop2, hi_p2=hi_p2)
    with open("_tools/_p1254_results.json", "w", encoding="utf-8") as f:
        json.dump(dump, f, ensure_ascii=False, indent=1, default=float)
    log("结果已存 _tools/_p1254_results.json")

    # ---- 图 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))
    ax = axes[0]
    kc = [k for k in conv]
    ko = [k for k in osc]
    ax.plot(kc, [0.5 - results[k]["theta_bar"] for k in kc], "o-",
            label=r"收敛侧 $0.5-\bar\theta$")
    if ko:
        ax.plot(ko, [results[k]["theta_bar"] for k in ko], "s-",
                label=r"振荡侧 $\bar\theta$")
        ax.plot(ko, [results[k]["amp"] for k in ko], "^--",
                label=r"振荡振幅 $A$")
    ax.axvline(KAPPA_MAX_REF, ls=":", color="gray",
               label=r"$\kappa_{\max}=1.3934$")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\kappa$")
    ax.legend(fontsize=8)
    ax.set_title(r"双侧标度：$\beta=%.2f$、$\gamma=%.2f$" % (beta, gamma))
    ax = axes[1]
    ax.plot([k for k in kaps_sorted if results[k]["r_ok"]],
            [results[k]["r1"] for k in kaps_sorted if results[k]["r_ok"]],
            "o-", label=r"末段衰减率 $r$")
    ax.axhline(1.0, ls=":", color="gray")
    ax.axvline(KAPPA_MAX_REF, ls=":", color="gray")
    ax.set_ylim(0.7, 1.05)
    ax.set_xlabel(r"$\kappa$")
    ax.legend(fontsize=8)
    ax.set_title("失稳机制：慢化走向 vs 形态跳变")
    fig.tight_layout()
    fig.savefig("images/p1254_kmax_nonsmooth.png", dpi=150)
    log("图已存 images/p1254_kmax_nonsmooth.png")


def load_ckpt():
    if os.path.exists(CKPT):
        with open(CKPT, encoding="utf-8") as f:
            return json.load(f)
    return {}


if __name__ == "__main__":
    main()
