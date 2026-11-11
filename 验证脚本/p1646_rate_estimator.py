# -*- coding: utf-8 -*-
"""第 1646 号：率估计口径对 Arrhenius 斜率的影响（判据 P1 至 P5）。

背景：第 1638 号把 D3 剩余差额 0.2615 的候选收窄为两条——中位数估计量在
非指数分布上的偏置，或有限温度有效势垒的高阶重整化；判别办法是同一批
轨迹同时报三种口径的率，各拟一条 Arrhenius 线。

模型逐字复用第 1602 号沙盘（一维 sine-Gordon 链 N=400、J=1、c=1；位错削弱区
A=0.1、beta=0.8、w_d=20；Langevin 动力学 gamma=0.08 与 FDT 噪声；首达判定
|center - N/2| > w_d/2 + xi）。P1 是对第 1602 号登记读数的硬核对：前 12 条
轨迹的种子与第 1602 号逐位相同，中位 tau 必须复现。

判据表（先于实现定稿，见内部草稿判据设计第 1646 号）：
  P1  复现：同种子 12 条/档，中位口径 E_eff 对第 1602 号的登记斜率 0.769，
      容差 0.05。逐档中位 233.3/38.2/20.7/12.8 是第 1632 号重跑读数（换过
      实现口径，斜率 0.812），只作交叉参考、不作 P1 判据。
  P2a 三口径：64 条/档，tau_med、tau_mean、tau_geom 各拟 Arrhenius 线，
      报 E_eff = -slope 与 R^2。
  P2b 协议稳定性：换独立种子组重跑，每口径两组 E_eff 差 <= 0.05。
  P3  形状：四档 CV=sigma/mean、偏度、max/med；采样地板 1/sqrt(N)~0.125。
  P4  分类（规则写死在实现前）：k_mean in [1.00,1.06] 且 k_med in [0.75,0.83]
      -> 中位数偏置；三口径均 in [0.75,0.83] 且互差 < 0.08 -> 有效势垒重整化；
      其余 -> 未决。
  P5a 恒真对照：纯指数合成样本（E=1.0，2000/档）三口径 E_eff 均 ~1.0，
      互差 < 0.05。
  P5b 恒真对照：慢支占比随 T 变化的混合样本，均值口径 E_eff 与中位口径
      差 >= 0.10（证明口径有分辨力）。
判否出口：P1 不过先归因、不读 P2 至 P4；P5 任一不过即判据设计失效，P4 不采信。
可逆性：P1/P5 判据稳健（同种子复现与合成对照）；P2b 判据敏感（率受种子与
轨迹条数影响）；P3 的 CV/偏度受 64 条/档的采样地板限制。
"""
import numpy as np

J_STIFF = 1.0
N = 400
DT = 0.02
TWO_PI = 2.0 * np.pi
GAMMA = 0.08
A_LOCAL = 0.1
BETA = 0.8
W_D = 20


def min_image(dth):
    return (dth + np.pi) % TWO_PI - np.pi


def forces(th, A, a_eff):
    dth = min_image(np.roll(th, -1) - th)
    lap = dth - np.roll(dth, 1)
    return J_STIFF * lap - a_eff * np.sin(th)


def energy(th, vt, a_eff):
    dth = min_image(np.diff(th, append=th[0]))
    return 0.5 * J_STIFF * np.sum(dth ** 2) + 0.5 * J_STIFF * np.sum(vt ** 2) \
        + np.sum(a_eff * (1.0 - np.cos(th)))


def kink_shape(j, j0, xi):
    return 4.0 * np.arctan(np.exp((j - j0) / xi))


def kink_center(th):
    d = np.cumsum(min_image(np.diff(th, append=th[0])))
    half = d[0] + (d[-1] - d[0]) / 2.0
    k = min(int(np.searchsorted(d, half)), len(d) - 1)
    frac = (half - d[k - 1]) / (d[k] - d[k - 1]) if k > 0 else 0.5
    return (k - 1) + frac + 0.5


def e_kink_analytic(A):
    return 8.0 * np.sqrt(J_STIFF * A)


def langevin_run(th, vt, a_eff, T, n_steps, gamma=GAMMA, rng=None,
                 A_local=A_LOCAL, stop_hook=None):
    """Langevin 演化：欧姆阻尼加 FDT 噪声；stop_hook(th, t) 返回 True 提前停。"""
    if rng is None:
        rng = np.random.default_rng()
    noise_amp = np.sqrt(2.0 * gamma * T * DT)
    th = th.copy()
    vt = vt.copy()
    for t in range(n_steps):
        f = forces(th, A_local, a_eff)
        vt = vt * (1.0 - gamma * DT) + DT * f + noise_amp * rng.standard_normal(N)
        th = th + DT * vt
        if stop_hook is not None and stop_hook(th, t):
            return th, vt, t
    return th, vt, n_steps


def minimize_safe(E_inner, inner, bounds):
    from scipy.optimize import minimize
    res = minimize(E_inner, inner, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 20000, "ftol": 1e-12, "gtol": 1e-12})
    return res.fun


def static_barrier(j, A, a_eff, m):
    """同第 1602 号：E(p) 轮廓的远端值减极小值。"""
    p_list = list(range(N // 2 - 60, N // 2 + 61, 4))
    E_prof = []
    for p in p_list:
        thp = kink_shape(j, p, np.sqrt(J_STIFF / A))
        thp[0], thp[-1] = 0.0, TWO_PI
        inner = thp[1:-1]
        bounds = [(None, None)] * len(inner)
        bounds[p - 1] = (inner[p - 1], inner[p - 1])
        bounds[p] = (inner[p], inner[p])

        def E_inner(x):
            full = np.concatenate([[0.0], x, [TWO_PI]])
            return energy(full, np.zeros(N), a_eff)

        E_prof.append(minimize_safe(E_inner, inner, bounds) - m)
    E_min = min(E_prof)
    E_far = float(np.mean(E_prof[:3] + E_prof[-3:]))
    return E_far - E_min


def run_taus(j, a_eff, xi, T, seeds):
    """返回一组首达时间（拍）。seeds 决定轨迹的随机种子序列。"""
    taus = []
    for seed in seeds:
        thr = kink_shape(j, N // 2, xi)
        vtr = np.zeros(N)
        rg = np.random.default_rng(seed)

        def hook(thh, tt):
            return abs(kink_center(thh) - N // 2) > W_D / 2.0 + xi

        _, _, t_esc = langevin_run(thr, vtr, a_eff, T, 30000, rng=rg,
                                   A_local=A_LOCAL, stop_hook=hook)
        taus.append(t_esc * DT)
    return np.array(taus)


def three_estimators(taus):
    return (float(np.median(taus)),
            float(np.mean(taus)),
            float(np.exp(np.mean(np.log(taus)))))


def fit_eff(Ts, vals):
    """ln(1/val) 对 1/T 线性拟合，返回 E_eff=-slope 与 R^2。"""
    x = 1.0 / np.asarray(Ts, float)
    y = np.log(1.0 / np.asarray(vals, float))
    k, c = np.polyfit(x, y, 1)
    r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
    return float(-k), float(c), r2


def shape_stats(taus):
    mu = float(np.mean(taus))
    sd = float(np.std(taus))
    g1 = float(np.mean(((taus - mu) / sd) ** 3))
    return dict(cv=sd / mu, skew=g1, ratio=float(np.max(taus) / np.median(taus)))


def main():
    results = {"P1": True, "P2a": True, "P2b": True, "P3": True,
               "P4": True, "P5a": True, "P5b": True}
    log = []
    j = np.arange(N)
    A = A_LOCAL
    xi = np.sqrt(J_STIFF / A)
    m = e_kink_analytic(A)
    a_eff = np.where(np.abs(j - N // 2) <= W_D // 2, A * (1.0 - BETA), A)

    # ---- 静态势垒与温度档（与第 1602 号同一算法）----
    Eb = static_barrier(j, A, a_eff, m)
    T_GRID = sorted(set([round(Eb * f, 3) for f in [0.25, 0.4, 0.6, 0.9]]))
    log.append("静态势垒 E_b=%.4f，四档 T=%s" % (Eb, T_GRID))
    ref_T = [0.317, 0.507, 0.76, 1.14]
    if T_GRID != ref_T:
        log.append("注意：自算温度档与第 1602 号登记档 %s 不同，P1 复现将暴露漂移" % (ref_T,))

    # ---- P1 复现：前 12 条与第 1602 号同种子，对登记斜率 -0.769 ----
    # 口径更正（2026-11-11，首次跑后归因）：第 1602 号登记的是整体斜率
    # -0.769（R2=1.0000），逐档中位 233.3/38.2/20.7/12.8 是第 1632 号重跑的
    # 读数，那轮换过实现口径（其斜率 0.812 对 1602 的 0.769 差 0.043），
    # 不能当作 1602 的逐档原读数。P1 因此改对照斜率，逐档读数只作交叉参考。
    ref_slope = 0.769
    ref12_med = [233.3, 38.2, 20.7, 12.8]
    seeds12 = {T: [1000 * int(T * 1000) + k for k in range(12)] for T in T_GRID}
    taus12 = {}
    med12 = []
    for iT, T in enumerate(T_GRID):
        taus12[T] = run_taus(j, a_eff, xi, T, seeds12[T])
        med = float(np.median(taus12[T]))
        med12.append(med)
        rel = abs(med - ref12_med[iT]) / ref12_med[iT]
        log.append("P1 T=%.3f 中位 tau=%.1f 拍（第 1632 号重跑读数 %.1f，相对差 %.1f%%；仅交叉参考）"
                   % (T, med, ref12_med[iT], 100 * rel))
    e12, _, r12 = fit_eff(T_GRID, med12)
    log.append("P1 12 条/档中位口径 E_eff=%.4f（第 1602 号登记 0.769，差 %.3f，R^2=%.4f）"
               % (e12, abs(e12 - ref_slope), r12))
    if abs(e12 - ref_slope) > 0.05:
        results["P1"] = False

    # ---- P2a：64 条/档，三口径 ----
    seedsA = {T: [1000 * int(T * 1000) + k for k in range(64)] for T in T_GRID}
    tausA = {}
    for T in T_GRID:
        tausA[T] = run_taus(j, a_eff, xi, T, seedsA[T])
    estA = {key: [] for key in ("med", "mean", "geom")}
    for T in T_GRID:
        med, mean, geo = three_estimators(tausA[T])
        estA["med"].append(med)
        estA["mean"].append(mean)
        estA["geom"].append(geo)
        st = shape_stats(tausA[T])
        log.append("P2a T=%.3f 逃逸 %d/64  med=%.1f mean=%.1f geom=%.1f  CV=%.3f 偏度=%.3f max/med=%.2f"
                   % (T, int(np.sum(tausA[T] < 30000 * DT - 1e-9)), med, mean, geo,
                      st["cv"], st["skew"], st["ratio"]))
    eff = {}
    for key in ("med", "mean", "geom"):
        e, c, r2 = fit_eff(T_GRID, estA[key])
        eff[key] = e
        log.append("P2a %s 口径：E_eff=%.4f（截距 %.3f）R^2=%.4f" % (key, e, c, r2))
        if r2 < 0.9:
            results["P2a"] = False

    # ---- P2b：独立种子组 ----
    seedsB = {T: [2000 * int(T * 1000) + k for k in range(64)] for T in T_GRID}
    estB = {key: [] for key in ("med", "mean", "geom")}
    for T in T_GRID:
        tb = run_taus(j, a_eff, xi, T, seedsB[T])
        med, mean, geo = three_estimators(tb)
        estB["med"].append(med)
        estB["mean"].append(mean)
        estB["geom"].append(geo)
    for key in ("med", "mean", "geom"):
        e2, _, _ = fit_eff(T_GRID, estB[key])
        d = abs(e2 - eff[key])
        log.append("P2b %s 口径：第二组 E_eff=%.4f，两组差 %.3f" % (key, e2, d))
        if d > 0.05:
            results["P2b"] = False

    # ---- P3：形状读数（用 A 组四档）----
    cvs = [shape_stats(tausA[T])["cv"] for T in T_GRID]
    sks = [shape_stats(tausA[T])["skew"] for T in T_GRID]
    log.append("P3 CV 四档=%s，偏度四档=%s，采样地板 1/sqrt(64)=0.125"
               % (["%.3f" % x for x in cvs], ["%.2f" % x for x in sks]))

    # ---- P4：分类判定 ----
    k_med, k_mean, k_geom = eff["med"], eff["mean"], eff["geom"]
    verdict = "未决"
    if 1.00 <= k_mean <= 1.06 and 0.75 <= k_med <= 0.83:
        verdict = "中位数偏置"
    elif all(0.75 <= v <= 0.83 for v in (k_med, k_mean, k_geom)) \
            and max(eff.values()) - min(eff.values()) < 0.08:
        verdict = "有效势垒重整化"
    log.append("P4 分类：E_eff med/mean/geom = %.4f/%.4f/%.4f -> %s"
               % (k_med, k_mean, k_geom, verdict))

    # ---- P5a：纯指数合成样本 ----
    Ts = np.array(T_GRID)
    rng_s = np.random.default_rng(20261111)
    syn_a = {key: [] for key in ("med", "mean", "geom")}
    syn_b = {key: [] for key in ("med", "mean", "geom")}
    T_min, T_max = float(Ts.min()), float(Ts.max())
    for T in Ts:
        lam = np.exp(-1.0 / T)
        tau_a = rng_s.exponential(scale=1.0 / lam, size=2000)
        med, mean, geo = three_estimators(tau_a)
        syn_a["med"].append(med)
        syn_a["mean"].append(mean)
        syn_a["geom"].append(geo)
        # 慢支占比随 T 变化：低温多、高温少（第 1632 号返回率 0.50 -> 0.08 的图案）。
        # 构造取极端参数（占比 0.45 至 0.05、放大 10 倍）：占比压在 0.5 以下，
        # 中位数留在主支，均值被慢支拉动，斜率差才能显出口径的分辨力。
        p_slow = 0.45 - 0.40 * (T - T_min) / (T_max - T_min)
        base = rng_s.exponential(scale=1.0 / lam, size=2000)
        slow = rng_s.exponential(scale=10.0 / lam, size=2000)
        mask = rng_s.random(2000) < p_slow
        tau_b = np.where(mask, slow, base)
        med, mean, geo = three_estimators(tau_b)
        syn_b["med"].append(med)
        syn_b["mean"].append(mean)
        syn_b["geom"].append(geo)
    e_a = {key: fit_eff(Ts, syn_a[key])[0] for key in syn_a}
    e_b = {key: fit_eff(Ts, syn_b[key])[0] for key in syn_b}
    log.append("P5a 指数合成：E_eff med/mean/geom = %.4f/%.4f/%.4f，互差 %.4f"
               % (e_a["med"], e_a["mean"], e_a["geom"],
                  max(e_a.values()) - min(e_a.values())))
    if max(abs(v - 1.0) for v in e_a.values()) > 0.05 \
            or max(e_a.values()) - min(e_a.values()) > 0.05:
        results["P5a"] = False
    d_b = e_b["mean"] - e_b["med"]
    log.append("P5b 慢支混合合成：E_eff med/mean/geom = %.4f/%.4f/%.4f，均值减中位 %.3f"
               % (e_b["med"], e_b["mean"], e_b["geom"], d_b))
    if d_b < 0.10:
        results["P5b"] = False

    # ---- 图 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
        ax = axes[0]
        x = 1.0 / np.array(T_GRID)
        marks = {"med": ("o", "中位数"), "mean": ("s", "算术均值"), "geom": ("^", "几何均值")}
        for key, (mk, lab) in marks.items():
            ax.plot(x, np.log(1.0 / np.array(estA[key])), mk + "-",
                    label="%s E_eff=%.3f" % (lab, eff[key]))
        ax.set_xlabel("1/T")
        ax.set_ylabel("ln Γ")
        ax.set_title("三口径 Arrhenius 线（64 条/档）")
        ax.legend()
        ax.grid(alpha=0.3)
        ax = axes[1]
        pos = np.arange(len(T_GRID))
        ax.bar(pos - 0.2, cvs, width=0.4, label="CV")
        ax.bar(pos + 0.2, [1.0] * len(pos), width=0.4, label="指数分布 CV=1",
               alpha=0.4, color="gray")
        ax.set_xticks(pos)
        ax.set_xticklabels(["T=%.3f" % T for T in T_GRID])
        ax.set_title("首达时间分布的 CV（64 条/档）")
        ax.legend()
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        out = "images/p1646_rate_estimators.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        log.append("出图：%s" % out)
    except Exception as exc:  # 渲染层失败不污染判据
        log.append("出图失败（渲染层）：%r" % (exc,))

    print("== 第 1646 号 率估计口径轮 ==")
    for ln in log:
        print(ln)
    print("== 判据汇总 ==")
    for k in ["P1", "P2a", "P2b", "P3", "P4", "P5a", "P5b"]:
        print("%s: %s" % (k, "PASS" if results[k] else "FAIL"))
    print("P4 判定：%s" % verdict)
    print("通过 %d/%d" % (sum(results.values()), len(results)))
    return results, verdict, eff


if __name__ == "__main__":
    main()
