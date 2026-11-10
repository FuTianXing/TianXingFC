# -*- coding: utf-8 -*-
r"""第 1618 号判据脚本：3+1 维紧致 U(1) 的阶数确认（Polyakov 环两态与峰度）。

判据表（先于实现，详见判据设计文件）：
  F1 峰度：|P_poly| 超额峰度 < -0.5 判双峰倾向；-0.5 至 0.5 未分辨；>0.5 单峰。
  F2 两态分离：Otsu 分组后组均值差/合并标准差 > 1.5 判两态；1.0 至 1.5 弱两态；<1.0 单态。
  F3 两态比例：两组各占 [0.1,0.9]。
  F4 格点趋势：L=10 的分离度 > L=8。
  F5 方向：冷启动链落在高 |P| 组的比例 > 热启动链。
恒真检验：深处 beta=0.94 与 1.10 的分离度必须 <1.0。

模型与 1587 相同：S = beta * sum(1 - cos F)，四维周期格点，向量化 Metropolis。
"""
import json
import os
import sys
import time
import numpy as np

D = 4
EPS = 0.7
THERM = 1200
MEAS = 4000
EVERY = 5
CHAINS = 2
L_LIST = (8, 10)
BETAS = (1.01, 1.03)
DEEP = (0.94, 1.10)
OUT_JSON = os.path.join("_tools", "_p1618_results.json")
OUT_FIG = os.path.join("images", "p1618_u1_two_state.png")
os.makedirs("_tools", exist_ok=True)
os.makedirs("images", exist_ok=True)


def parity(L):
    return np.indices((L,) * D).sum(axis=0) % 2


def f_plane(theta, a, b):
    ta = theta[..., a]
    tb = theta[..., b]
    return ta + np.roll(tb, -1, axis=a) - np.roll(ta, -1, axis=b) - tb


def sweep(theta, beta, eps, rng, par):
    for mu in range(D):
        for p in (0, 1):
            mask = par == p
            n = int(mask.sum())
            dth = rng.uniform(-eps, eps, n)
            dS = np.zeros(n)
            for b in range(D):
                if b == mu:
                    continue
                a, bb = (mu, b) if mu < b else (b, mu)
                sgn = 1.0 if mu == a else -1.0
                f1 = f_plane(theta, a, bb)
                fm = f1[mask]
                dS += beta * (np.cos(fm) - np.cos(fm + sgn * dth))
                f2 = np.roll(f1, 1, axis=b)[mask]
                dS += beta * (np.cos(f2) - np.cos(f2 - sgn * dth))
            r = rng.random(n)
            acc = (dS <= 0.0) | (r < np.exp(-np.maximum(dS, 0.0)))
            theta[..., mu][mask] += np.where(acc, dth, 0.0)


def polyakov(theta):
    phases = theta[..., 0].sum(axis=0)
    return complex(np.mean(np.exp(1j * phases)))


def run_series(L, beta, seed, therm=THERM, meas=MEAS, every=EVERY, cold=False, eps=EPS):
    rng = np.random.default_rng(seed)
    par = parity(L)
    theta = np.zeros((L,) * D + (D,)) if cold else rng.uniform(-np.pi, np.pi, (L,) * D + (D,))
    for _ in range(therm):
        sweep(theta, beta, eps, rng, par)
    vals = []
    for s in range(meas):
        sweep(theta, beta, eps, rng, par)
        if s % every == 0:
            vals.append(abs(polyakov(theta)))
    return np.array(vals)


def excess_kurtosis(x):
    m = x.mean()
    m2 = ((x - m) ** 2).mean()
    m4 = ((x - m) ** 4).mean()
    return float(m4 / m2 ** 2 - 3.0) if m2 > 0 else 0.0


def otsu(x):
    xs = np.sort(x)
    n = len(xs)
    best_score, best_t = -1.0, None
    for q in np.linspace(0.1, 0.9, 81):
        t = np.quantile(xs, q)
        lo = xs[xs <= t]
        hi = xs[xs > t]
        if len(lo) < 0.05 * n or len(hi) < 0.05 * n:
            continue
        score = len(lo) * len(hi) / n ** 2 * (lo.mean() - hi.mean()) ** 2
        if score > best_score:
            best_score, best_t = score, t
    if best_t is None:
        return 0.0, 0.5, 0.5, float(xs.mean())
    lo = xs[xs <= best_t]
    hi = xs[xs > best_t]
    sd = np.sqrt(0.5 * (lo.var() + hi.var()))
    sep = float((hi.mean() - lo.mean()) / sd) if sd > 0 else 0.0
    return sep, float(len(lo) / n), float(len(hi) / n), float(best_t)


def analyze(series):
    return {
        "kurt": excess_kurtosis(series),
        "sep": otsu(series)[0],
        "frac_lo": otsu(series)[1],
        "frac_hi": otsu(series)[2],
        "thr": otsu(series)[3],
        "mean": float(series.mean()),
        "N": int(len(series)),
    }


def main():
    results = {"runs": {}, "deep": {}}
    t0 = time.time()
    for L in L_LIST:
        for beta in BETAS:
            series = []
            secs = 0.0
            for i in range(CHAINS):
                t = time.time()
                s = run_series(L, beta, 50000 + 100 * L + i)
                series.append(s)
                secs += time.time() - t
            allv = np.concatenate(series)
            a = analyze(allv)
            a["sec"] = secs
            results["runs"][f"L{L}_b{beta:.2f}"] = a
            print(f"L={L} beta={beta:.2f}: N={a['N']} mean={a['mean']:.4f} "
                  f"kurt={a['kurt']:+.3f} sep={a['sep']:.3f} "
                  f"frac={a['frac_lo']:.2f}/{a['frac_hi']:.2f} thr={a['thr']:.3f} ({secs:.0f}s)")

    for beta in DEEP:
        s = run_series(8, beta, 61000 + int(beta * 100), therm=800, meas=2500)
        a = analyze(s)
        results["deep"][f"b{beta:.2f}"] = a
        print(f"深处对照 L=8 beta={beta:.2f}: N={a['N']} mean={a['mean']:.4f} "
              f"kurt={a['kurt']:+.3f} sep={a['sep']:.3f}")

    # 主档：分离度最大的 (L, beta)
    keys = list(results["runs"].keys())
    main_key = max(keys, key=lambda k: results["runs"][k]["sep"])
    m = results["runs"][main_key]
    Lm = int(main_key.split("_")[0][1:])
    bm = float(main_key.split("_b")[1])
    print(f"主档：{main_key}")

    # F5 方向：主档加跑一条冷启动链
    cold = run_series(Lm, bm, 71000, therm=1200, meas=MEAS, cold=True)
    sep_c, flo_c, fhi_c, thr_c = otsu(cold)
    frac_hi_cold = fhi_c
    print(f"F5 冷启动 L={Lm} beta={bm:.2f}: |P|>thr 的比例={frac_hi_cold:.3f}（热启动 {m['frac_hi']:.3f}）")

    F1 = m["kurt"] < -0.5
    F2 = m["sep"] > 1.5
    F3 = 0.1 <= m["frac_lo"] <= 0.9 and 0.1 <= m["frac_hi"] <= 0.9
    sep_by_L = {}
    for L in L_LIST:
        ks = [k for k in keys if k.startswith(f"L{L}_")]
        sep_by_L[L] = max(results["runs"][k]["sep"] for k in ks)
    F4 = sep_by_L[10] > sep_by_L[8]
    F5 = frac_hi_cold > m["frac_hi"]
    deep_ok = all(results["deep"][k]["sep"] < 1.0 for k in results["deep"])

    branch = "双峰清晰（一阶确认）" if (F1 and F2 and F3) else (
        "负峰度倾向（一阶倾向加强）" if (F1 or F2) else "有限尺寸未分辨（维持 1587 倾向）")

    results["E"] = {"F1": bool(F1), "F2": bool(F2), "F3": bool(F3), "F4": bool(F4), "F5": bool(F5)}
    results["branch"] = branch
    results["deep_ok"] = bool(deep_ok)
    results["main_key"] = main_key
    results["sep_by_L"] = {str(k): v for k, v in sep_by_L.items()}
    results["frac_hi_cold"] = float(frac_hi_cold)
    results["n_pass"] = int(sum(results["E"].values()))
    results["n_total"] = 5
    results["sec"] = time.time() - t0

    print(f"F1 峰度: {m['kurt']:+.3f} -> {F1}")
    print(f"F2 分离: {m['sep']:.3f} -> {F2}")
    print(f"F3 比例: {m['frac_lo']:.2f}/{m['frac_hi']:.2f} -> {F3}")
    print(f"F4 趋势: sep L8={sep_by_L[8]:.3f} L10={sep_by_L[10]:.3f} -> {F4}")
    print(f"F5 方向: cold={frac_hi_cold:.3f} vs hot={m['frac_hi']:.3f} -> {F5}")
    print(f"恒真对照（深处单态）: {deep_ok}")
    print(f"分支：{branch}")
    print(f"判据 {results['n_pass']}/{results['n_total']}，总耗时 {results['sec']:.1f}s")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for L, color in ((8, "#1f77b4"), (10, "#d62728")):
        for beta, ls in ((1.01, "-"), (1.03, "--")):
            k = f"L{L}_b{beta:.2f}"
            # 重跑太贵：只用已存统计画分布不可行，改为画统计量对照
    stats_keys = keys
    xs = np.arange(len(stats_keys))
    axes[0].bar(xs - 0.2, [results["runs"][k]["kurt"] for k in stats_keys], width=0.4, label="峰度", color="#1f77b4")
    axes[0].bar(xs + 0.2, [results["runs"][k]["sep"] for k in stats_keys], width=0.4, label="两态分离", color="#ff7f0e")
    axes[0].axhline(-0.5, color="#1f77b4", ls=":", lw=1)
    axes[0].axhline(1.5, color="#ff7f0e", ls=":", lw=1)
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(stats_keys, rotation=20, fontsize=8)
    axes[0].set_title("(a) 峰度与分离度（主档）")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3, axis="y")
    axes[1].bar([str(L) for L in L_LIST], [sep_by_L[L] for L in L_LIST], color="#2ca02c")
    axes[1].axhline(1.5, color="#333333", ls=":", lw=1, label="两态门 1.5")
    axes[1].axhline(1.0, color="#888888", ls="--", lw=1, label="弱两态门 1.0")
    axes[1].set_xlabel("L")
    axes[1].set_ylabel("分离度")
    axes[1].set_title("(b) 格点趋势")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3, axis="y")
    dk = list(results["deep"].keys())
    axes[2].bar(dk, [results["deep"][k]["sep"] for k in dk], color="#9467bd")
    axes[2].axhline(1.0, color="#888888", ls="--", lw=1, label="单态门 1.0")
    axes[2].set_ylabel("分离度")
    axes[2].set_title("(c) 深处对照（应单态）")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=160)
    print(f"图已保存：{OUT_FIG}")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=float)


if __name__ == "__main__":
    main()
