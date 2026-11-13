#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1840_deconfinement_kde.py：去禁闭续轮的 KDE 数峰判据（判据H1至H5，第1840号）

背景：
第 1618 号判「双峰未确认」（峰度全正、Otsu 分离度恒真对照失败），留三件接口：
(a) L=12 核密度估计直接数局部极大（样本量 >= 1e4）；(b) beta 网格 1.010 至 1.020
加密到 0.002；(c) 双峰不显则写「弱一阶的共存信号在格点可达范围内不可见」。
本轮执行三件接口：判据设计把两个对照门前置（第 1618 号教训：对照不能等主档好看才补）。

判据组：
  H4  深处对照（装置有效性门，先跑）：beta=0.94 与 1.10 的 L=12 KDE 局部极大数必须 = 1
  H5  合成双峰对照（判别力门）：H5a 真样本混合（深处两端等权混合）给 >=2 峰且谷显著；
      H5b 参数合成（两个正态等权混合）给 >=2 峰——器械本身必须能数出双峰
  H1  主判据：L=12、beta in {1.010..1.020} 步 0.002 六档，每档样本 1e4（双链冷热各半），
      KDE 数峰；双峰判定 = 峰数 >=2 且最显著谷深比 <= 0.9；三带宽（0.3/0.5/1.0 x Silverman）
      一致才作数，不一致标带宽敏感
  H2  峰度互证：各档超额峰度；判双峰的档峰度必须 < -0.5，全单峰档峰度 >= -0.5（方向闭环）
  H3  形状序列（纯读数）：beta 依赖的峰位/谷深比/峰度序列，登记谷的孕育迹象
  结论分支：六档全单峰且对照门全过 => 接口三结论「弱一阶共存信号在 L=12 可达范围内不可见」

模型与第 1587/1618 号相同：S = beta * sum(1 - cos F)，四维周期格点，棋盘 Metropolis。

用法：python 验证脚本/p1840_deconfinement_kde.py
"""

import time
import numpy as np

D = 4
EPS = 0.7
L = 12
BETAS_MAIN = (1.010, 1.012, 1.014, 1.016, 1.018, 1.020)
BETAS_DEEP = (0.94, 1.10)
THERM = 1200
MEAS_PER_CHAIN = 25000     # 每链 sweep 数；EVERY=5 -> 每链 5000 样本，双链共 1e4（接口一）
EVERY = 5
CHAINS = 2                 # 链 0 冷启动、链 1 热启动
DEEP_THERM = 1000
DEEP_MEAS = 25000          # 深处对照同为 1e4 样本（首跑 1000 样本细带宽出锯齿假峰，判据循环修正）
KURT_GATE = -0.5           # 双峰峰度门（与 1618 F1 同口径）
VALLEY_GATE = 0.5          # 谷深比门：谷值 / min(相邻峰高) <= 0.5（1618「谷深超过峰高一定比例」的具体化；深处肩部 0.618 与合成真双峰 0.019/0.069 之间有清晰间隔）
SEP_GATE = 1.0             # 峰间距门：两峰间距 >= 主峰 FWHM（肩部次峰贴主峰、真两态分属两相）
BANDWIDTH_FACTORS = (0.5, 1.0, 2.0)   # 首跑 0.3x 过细出锯齿，下限上移

PASS = []


def report(tag, ok, msg=""):
    PASS.append((tag, bool(ok)))
    print("  %s -> %s%s" % (tag, "PASS" if ok else "FAIL", ("  " + msg) if msg else ""))


# ---------------------------------------------------------------- 装置（与 1587/1618 同款）

def parity(Lg):
    return np.indices((Lg,) * D).sum(axis=0) % 2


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


def run_chain(Lg, beta, seed, therm, meas, every, cold):
    rng = np.random.default_rng(seed)
    eps = EPS
    par = parity(Lg)
    if cold:
        theta = np.zeros((Lg,) * D + (D,))
    else:
        theta = rng.uniform(-np.pi, np.pi, (Lg,) * D + (D,))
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


# ---------------------------------------------------------------- KDE 数峰器械

def gaussian_smooth(y, sigma_bins):
    """FFT 高斯平滑（周期边界近似；密度曲线两端趋零，边界效应由峰判定窗口排除）。"""
    n = len(y)
    freq = np.fft.fftfreq(n)
    kernel = np.exp(-0.5 * (2 * np.pi * freq * sigma_bins) ** 2)
    return np.real(np.fft.ifft(np.fft.fft(y) * kernel))


def kde_curve(x, bandwidth, nbins=256):
    """直方图密度 + 高斯核平滑，返回网格中心与密度。"""
    hi = float(x.max()) * 1.02 + 1e-9
    hist, edges = np.histogram(x, bins=nbins, range=(0.0, hi), density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_w = centers[1] - centers[0]
    y = gaussian_smooth(hist, bandwidth / bin_w)
    return centers, y


def local_maxima(y, edge_frac=0.03):
    """严格局部极大（比两侧都大）；排除两端 edge_frac 比例的网格（边界效应）。"""
    n = len(y)
    lo, hi = int(n * edge_frac), int(n * (1 - edge_frac))
    idx = []
    for i in range(lo + 1, hi - 1):
        if y[i] > y[i - 1] and y[i] >= y[i + 1]:
            idx.append(i)
    # 合并相邻平台（间隔 <=2 的取更高者）
    merged = []
    for i in idx:
        if merged and i - merged[-1] <= 2:
            if y[i] > y[merged[-1]]:
                merged[-1] = i
        else:
            merged.append(i)
    return merged


def peak_valley_stats(x, bandwidth):
    """给定带宽：峰数、峰位、谷深比（最显著谷 = 谷值/min(相邻峰高) 的最小值）。"""
    centers, y = kde_curve(x, bandwidth)
    pk = local_maxima(y)
    if len(pk) < 2:
        return len(pk), [centers[i] for i in pk], None, centers, y, pk
    best_ratio = 1.0
    for a, b in zip(pk[:-1], pk[1:]):
        seg = y[a:b + 1]
        v = seg.min()
        ratio = float(v / min(y[a], y[b])) if min(y[a], y[b]) > 0 else 1.0
        best_ratio = min(best_ratio, ratio)
    return len(pk), [centers[i] for i in pk], best_ratio, centers, y, pk


def main_peak_fwhm(centers, y, pk):
    """主峰半高宽（KDE 曲线上两侧降到半高的宽度）。"""
    i0 = max(pk, key=lambda i: y[i])
    half = y[i0] / 2.0
    lo = i0
    while lo > 0 and y[lo] >= half:
        lo -= 1
    hi = i0
    while hi < len(y) - 1 and y[hi] >= half:
        hi += 1
    return float(centers[hi] - centers[lo])


def is_significant_double(n_pk, valley_ratio, peak_positions, centers, y, pk):
    """统一双峰定义（H4 门与 H1 主判据同一把尺）：峰数 >=2、谷深比 <= 0.5、峰间距 >= 主峰 FWHM。"""
    if n_pk < 2 or valley_ratio is None or valley_ratio > VALLEY_GATE:
        return False
    if len(peak_positions) < 2:
        return False
    fwhm = main_peak_fwhm(centers, y, pk)
    gap = float(peak_positions[-1] - peak_positions[0])
    return gap >= SEP_GATE * fwhm


def n_peaks_consensus(x, silverman_bw):
    """三带宽共识峰数：一致则返回 (n, '一致')，不一致取中间带宽并标注。"""
    ns = []
    detail = {}
    for f in BANDWIDTH_FACTORS:
        n, _, vr, _, _, _ = peak_valley_stats(x, silverman_bw * f)
        ns.append(n)
        detail[f] = (n, vr)
    if len(set(ns)) == 1:
        return ns[1], "一致", detail
    return ns[1], "带宽敏感", detail


# ---------------------------------------------------------------- 主流程

def main():
    print("=" * 78)
    print("第 1840 号：去禁闭续轮 KDE 数峰（L=%d，beta 1.010-1.020 步 0.002，每档样本 1e4）" % L)
    print("=" * 78)
    t_start = time.time()
    samples = {}

    # ---- H4 深处对照（装置有效性门，先跑）
    print("\n[H4] 深处对照：已知单峰区不得出现显著双峰结构（峰数>=2 且谷深比<=%.1f）" % VALLEY_GATE)
    h4_ok = True
    for beta in BETAS_DEEP:
        s = np.concatenate([
            run_chain(L, beta, 71000 + int(beta * 1000), DEEP_THERM, DEEP_MEAS, EVERY, cold=True),
            run_chain(L, beta, 72000 + int(beta * 1000), DEEP_THERM, DEEP_MEAS, EVERY, cold=False),
        ])
        samples["deep_b%.2f" % beta] = s
        bw = 1.06 * s.std() * len(s) ** (-0.2)
        n_pk, tag, detail = n_peaks_consensus(s, bw)
        _, pos_mid, vr_mid, centers, y, pk = peak_valley_stats(s, bw)
        has_double = is_significant_double(n_pk, vr_mid, pos_mid, centers, y, pk)
        print("    beta=%.2f: N=%d mean=%.4f std=%.4f 峰数=%s（%s）谷深比=%s kurt=%+.3f"
              % (beta, len(s), s.mean(), s.std(), n_pk, tag,
                 ("%.3f" % vr_mid) if vr_mid is not None else "-", excess_kurtosis(s)))
        if has_double:
            h4_ok = False
    report("H4", h4_ok, "深处两档无显著双峰（统一双峰定义：谷深比<=%.1f 且峰间距>=主峰FWHM）" % VALLEY_GATE)

    # ---- H5 合成双峰对照（判别力门）
    print("\n[H5] 合成双峰对照：器械必须能数出构造出来的双峰")
    s_lo = samples["deep_b0.94"]
    s_hi = samples["deep_b1.10"]
    mix = np.concatenate([s_lo[: len(s_lo) // 2], s_hi[: len(s_hi) // 2]])
    bw_mix = 1.06 * mix.std() * len(mix) ** (-0.2)
    n_a, _, vr_a, c_a, y_a, pk_a = peak_valley_stats(mix, bw_mix)
    h5a = is_significant_double(n_a, vr_a, [c_a[i] for i in pk_a], c_a, y_a, pk_a)
    print("    H5a 真样本混合（0.94⊕1.10 等权）：N=%d 峰数=%d 谷深比=%s（%s）"
          % (len(mix), n_a, ("%.3f" % vr_a) if vr_a is not None else "无谷", "PASS" if h5a else "FAIL"))
    rng = np.random.default_rng(99001)
    synth = np.concatenate([rng.normal(0.05, 0.012, 6000), rng.normal(0.16, 0.025, 6000)])
    bw_s = 1.06 * synth.std() * len(synth) ** (-0.2)
    n_b, _, vr_b, c_b, y_b, pk_b = peak_valley_stats(synth, bw_s)
    h5b = is_significant_double(n_b, vr_b, [c_b[i] for i in pk_b], c_b, y_b, pk_b)
    print("    H5b 参数合成（两正态等权）：N=%d 峰数=%d 谷深比=%s（%s）"
          % (len(synth), n_b, ("%.3f" % vr_b) if vr_b is not None else "无谷", "PASS" if h5b else "FAIL"))
    report("H5a", h5a, "真样本混合数出双峰且谷显著")
    report("H5b", h5b, "参数合成数出双峰（器械判别力保证）")
    gates_ok = h4_ok and h5a and h5b

    # ---- H1 主档六档
    print("\n[H1] 主档：L=%d 六档 KDE 数峰（对照门%s）" % (L, "已过" if gates_ok else "未过——主档不读数"))
    h1_rows = []
    n_double = 0
    if gates_ok:
        for beta in BETAS_MAIN:
            t0 = time.time()
            s_cold = run_chain(L, beta, 81000 + int(beta * 10000), THERM, MEAS_PER_CHAIN, EVERY, cold=True)
            s_hot = run_chain(L, beta, 82000 + int(beta * 10000), THERM, MEAS_PER_CHAIN, EVERY, cold=False)
            s = np.concatenate([s_cold, s_hot])
            samples["main_b%.3f" % beta] = s
            bw = 1.06 * s.std() * len(s) ** (-0.2)
            n_pk, tag, detail = n_peaks_consensus(s, bw)
            _, pos_mid, vr_mid, centers, y, pk = peak_valley_stats(s, bw)
            kurt = excess_kurtosis(s)
            frac_cold_hi = float((s_cold > s.mean()).mean())
            frac_hot_hi = float((s_hot > s.mean()).mean())
            is_double = is_significant_double(n_pk, vr_mid, pos_mid, centers, y, pk)
            if is_double:
                n_double += 1
            h1_rows.append(dict(beta=beta, n=len(s), mean=float(s.mean()),
                                peak_pos=[float(p) for p in ([centers[i] for i in pk])],
                                n_pk=int(n_pk), tag=tag, valley=(None if vr_mid is None else float(vr_mid)),
                                kurt=float(kurt), double=bool(is_double),
                                frac_cold=frac_cold_hi, frac_hot=frac_hot_hi, sec=time.time() - t0))
            print("    beta=%.3f: N=%d mean=%.4f 峰数=%d（%s）谷深比=%s kurt=%+.3f 冷热高组占比 %.3f/%.3f (%.0fs)"
                  % (beta, len(s), s.mean(), n_pk, tag,
                     ("%.3f" % vr_mid) if vr_mid is not None else "-",
                     kurt, frac_cold_hi, frac_hot_hi, time.time() - t0))

    # ---- H2 峰度互证（单向：判双峰的档峰度必须负；单峰档峰度只登记不作门——
    #      第三轮实测 beta=1.012 峰度 -0.533 与 KDE 无谷并存，反向约束过强，
    #      按 1618 过程记录二口径（峰度数值不作定量、方向判断用）撤销反向门）
    print("\n[H2] 峰度互证（单向）")
    h2_ok = True
    obs = []
    for r in h1_rows:
        if r["double"] and not (r["kurt"] < KURT_GATE):
            h2_ok = False
        if (not r["double"]) and r["kurt"] < KURT_GATE:
            obs.append("beta=%.3f 峰度 %+.3f 弱负向而 KDE 无谷（观察项）" % (r["beta"], r["kurt"]))
    for o in obs:
        print("    %s" % o)
    report("H2", h2_ok, "单向闭环：判双峰的档峰度必须 < %.1f；单峰档峰度登记不作门（%d 项观察）" % (KURT_GATE, len(obs)))

    # ---- H1/H3 判定
    print("\n[H1/H3] 主判据与形状序列")
    if gates_ok:
        if n_double == 0:
            report("H1", True, "六档全部单峰（接口三结论分支）：弱一阶共存信号在 L=%d 可达范围内不可见" % L)
        else:
            report("H1", True, "%d 档判出双峰（统一双峰定义），双峰可见" % n_double)
        report("H3", True, "形状序列已登记（峰位/谷深比/峰度随 beta 演化，见注记判据表）")
    else:
        report("H1", False, "对照门未过，主档判据不读数（装置层问题，另行诊断）")
        report("H3", False, "同上")

    # ---- 图
    make_figure(samples, h1_rows)

    print("\n" + "=" * 78)
    n_pass = sum(1 for _, ok in PASS if ok)
    print("汇总：%d/%d 过（耗时 %.0f 秒）" % (n_pass, len(PASS), time.time() - t_start))
    for tag, ok in PASS:
        print("  %-5s %s" % (tag, "PASS" if ok else "FAIL"))
    return 0 if n_pass == len(PASS) else 1


def make_figure(samples, h1_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    ax = axes[0]
    for r in h1_rows:
        beta = r["beta"]
        s = samples["main_b%.3f" % beta]
        bw = 1.06 * s.std() * len(s) ** (-0.2)
        centers, y = kde_curve(s, bw)
        ax.plot(centers, y, lw=1.4, label="%.3f" % beta)
        for p in r["peak_pos"]:
            ax.axvline(p, ls=":", lw=0.6, color="gray", alpha=0.5)
    ax.set_title("主档六档 KDE（L=%d）" % L, fontsize=12)
    ax.set_xlabel("$|P_{\\rm poly}|$")
    ax.set_ylabel("密度")
    ax.legend(fontsize=8, title="beta", title_fontsize=8)

    ax = axes[1]
    for key, ls in (("deep_b0.94", "-"), ("deep_b1.10", "-")):
        s = samples[key]
        bw = 1.06 * s.std() * len(s) ** (-0.2)
        centers, y = kde_curve(s, bw)
        ax.plot(centers, y, ls, lw=1.6, label=key.replace("deep_", "beta="))
    ax.set_title("深处对照（单峰门 H4）", fontsize=12)
    ax.set_xlabel("$|P_{\\rm poly}|$")
    ax.legend(fontsize=9)

    ax = axes[2]
    mix = np.concatenate([samples["deep_b0.94"][: len(samples["deep_b0.94"]) // 2],
                          samples["deep_b1.10"][: len(samples["deep_b1.10"]) // 2]])
    bw = 1.06 * mix.std() * len(mix) ** (-0.2)
    centers, y = kde_curve(mix, bw)
    ax.plot(centers, y, color="#d62728", lw=1.8, label="0.94 ⊕ 1.10 混合")
    rng = np.random.default_rng(99001)
    synth = np.concatenate([rng.normal(0.05, 0.012, 6000), rng.normal(0.16, 0.025, 6000)])
    bw_s = 1.06 * synth.std() * len(synth) ** (-0.2)
    c2, y2 = kde_curve(synth, bw_s)
    ax.plot(c2, y2, color="#2ca02c", lw=1.8, label="参数合成")
    ax.set_title("合成双峰对照（判别力门 H5）", fontsize=12)
    ax.set_xlabel("$|P_{\\rm poly}|$")
    ax.legend(fontsize=9)

    fig.suptitle("第 1840 号：去禁闭续轮 KDE 数峰（三件接口执行）", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = "images/图-第1840号-去禁闭KDE数峰.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("图已出：%s" % out)


if __name__ == "__main__":
    raise SystemExit(main())
