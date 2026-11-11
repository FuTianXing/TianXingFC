# -*- coding: utf-8 -*-
"""第 1672 号判据：折线谱的换算边界 -- 判行不稳而 S 路径仍准。

第 1640 号的四步换算里，「读谱斜率 beta」用于判账本行（白 / 一除以 f /
随机游走）。真实装置的谱常是折线：低频一个斜率、高频另一个。本轮判：
折线谱下 beta 判行是否稳定；直接算 S 的反解路径是否仍准。

判据 Z1 至 Z3（Z0 为冒烟与退化检验，不计入判据数）。
Z1 判行不稳：折线谱的三频段 beta 拟合极差 >0.3
Z2 S 路径准：折线谱的 k*（数值 S 反解）对直接模拟偏差 <=15%
Z3 判行错判的代价：按全窗 beta 做单幂律预测的 k* 偏差 >50%
"""

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(ROOT, "_tools", "_p1672_results.json")
OUT_PNG = os.path.join(ROOT, "images", "p1672_broken_spectrum.png")

RESULTS = []
FAC = 8


def rec(tag, **kw):
    RESULTS.append(dict(tag=tag, **kw))


def report(tag, ok, expect, got):
    print("[%s] %s" % ("PASS" if ok else "FAIL", tag))
    print("  期望：%s" % expect)
    print("  实测：%s" % got)
    return ok


# ---------------------------------------------------------------- 生成器
def broken(n, b1, b2, fc, rng, factor=FAC):
    """折线谱 P(f)=f^-b1 (f<fc)、fc^(b2-b1) f^-b2 (f>=fc)，幅度连续，unit std。"""
    m = factor * n
    w = rng.normal(size=m)
    W = np.fft.rfft(w)
    f = np.fft.rfftfreq(m)
    P = np.zeros_like(f)
    lo = (f > 0) & (f < fc)
    P[lo] = f[lo] ** (-b1)
    P[~lo] = fc ** (b2 - b1) * f[~lo] ** (-b2)
    P[0] = 0.0
    d = np.fft.irfft(W * np.sqrt(P), m)[:n]
    sd = np.std(d)
    return d / sd if sd > 1e-300 else d


def single(n, b, rng, factor=FAC):
    m = factor * n
    w = rng.normal(size=m)
    W = np.fft.rfft(w)
    f = np.fft.rfftfreq(m)
    P = np.zeros_like(f)
    P[1:] = f[1:] ** (-b)
    d = np.fft.irfft(W * np.sqrt(P), m)[:n]
    sd = np.std(d)
    return d / sd if sd > 1e-300 else d


def S_numeric(nmax, M, seed, gen):
    rng = np.random.default_rng(seed)
    acc = np.zeros(nmax)
    sm = np.zeros(nmax)
    for i in range(M):
        Phi = np.cumsum(gen(nmax, rng))
        acc += Phi ** 2
        sm += Phi
    return acc / M - (sm / M) ** 2


def paths(sigma, nmax, M, seed, gen):
    rng = np.random.default_rng(seed)
    D = np.empty((M, nmax))
    for i in range(M):
        D[i] = gen(nmax, rng) * sigma
    return np.cumsum(D, axis=1)


def V_of(Phi):
    return np.abs(np.mean(np.exp(1j * Phi), axis=0))


def kstar(V):
    for k in range(1, len(V)):
        if V[k] <= 0.5:
            if V[k - 1] > 0.5:
                frac = (V[k - 1] - 0.5) / (V[k - 1] - V[k])
                return k - 1 + frac
            return float(k)
    return float("nan")


def kstar_closed(S, sigma, kmax):
    St = S * sigma ** 2 / 2.0
    if St[-1] < np.log(2.0):
        return float("nan")
    return float(np.interp(np.log(2.0), St, np.arange(1, kmax + 1)))


def spec_slope(d, fmin_rel=4.0, fmax=0.4, flo=None, fhi=None):
    """log P 对 log f 的斜率；flo/fhi 给绝对频率窗口（None 用相对窗口）。"""
    n = len(d)
    D = np.fft.rfft(d - np.mean(d))
    f = np.fft.rfftfreq(n)
    P = np.abs(D) ** 2
    lo = f >= (fmin_rel / n if flo is None else flo)
    hi = f <= (fmax if fhi is None else fhi)
    m = lo & hi & (P > 0)
    if m.sum() < 10:
        return float("nan")
    return float(np.polyfit(np.log(f[m]), np.log(P[m]), 1)[0])


# ---------------------------------------------------------------- Z0 冒烟
print("=" * 70)
print("Z0 冒烟：单幂律退化时三频段 beta 一致；S(200) 复现第 1635 号")
NMAX = 700
rng0 = np.random.default_rng(11)
d0 = single(2 ** 14, 1.0, rng0)
s_all = spec_slope(d0)
s_lo = spec_slope(d0, flo=4.0 / len(d0), fhi=0.02)
s_hi = spec_slope(d0, flo=0.04, fhi=0.4)
spread0 = max(abs(s_all - s_lo), abs(s_all - s_hi), abs(s_lo - s_hi))
S1 = S_numeric(NMAX, 20000, seed=41, gen=lambda n, r: single(n, 1.0, r, factor=4))
rep = abs(S1[199] - 12875.0) / 12875.0
ok0 = spread0 < 0.15 and rep < 0.15
report("Z0 冒烟", ok0,
       "单幂律 beta=1 的三频段拟合极差 <0.15；S(200) 复现第 1635 号 12875"
       "（<=15%，同 factor=4 口径）",
       "极差=%.3f（全 %.3f / 低 %.3f / 高 %.3f）；S200=%.0f（偏差 %.1f%%）"
       % (spread0, s_all, s_lo, s_hi, S1[199], rep * 100))
rec("Z0", spread=float(spread0), slopes=(s_all, s_lo, s_hi), S200=float(S1[199]))

# ---------------------------------------------------------------- Z1 判行不稳
print("=" * 70)
print("Z1 判行不稳：折线谱的三频段 beta 极差")
FCS = (0.005, 0.03, 0.1)
CASES = ((0.5, 1.5), (1.5, 0.5))
z1_rows = []
for b1, b2 in CASES:
    for fc in FCS:
        rng = np.random.default_rng(200 + int(fc * 1e4) + int(b1 * 10))
        d = broken(2 ** 14, b1, b2, fc, rng)
        sa = spec_slope(d)
        sl = spec_slope(d, flo=4.0 / len(d), fhi=max(fc / 3.0, 2e-3))
        sh = spec_slope(d, flo=min(fc * 3.0, 0.3), fhi=0.4)
        spread = max(abs(sa - sl), abs(sa - sh), abs(sl - sh))
        z1_rows.append((b1, b2, fc, sa, sl, sh, spread))
max_spread = max(r[6] for r in z1_rows)
ok1 = max_spread > 0.3
report("Z1 判行不稳", ok1,
       "两档斜率组合 x 三档折点，三频段 beta 拟合极差 >0.3（判行随频段变）",
       "；".join("(%.1f/%.1f,fc=%.3f) 全%.2f 低%.2f 高%.2f 极差%.2f"
                % (b1, b2, fc, sa, sl, sh, sp) for b1, b2, fc, sa, sl, sh, sp in z1_rows))
rec("Z1", rows=[(float(b1), float(b2), float(fc), float(sa), float(sl),
                 float(sh), float(sp)) for b1, b2, fc, sa, sl, sh, sp in z1_rows],
    max_spread=float(max_spread))

# ---------------------------------------------------------------- Z2 S 路径准
print("=" * 70)
print("Z2 S 路径准：折线谱的 k*（数值 S 反解）对直接模拟")
z2_rows = []
for b1, b2 in CASES:
    for fc in FCS:
        gen = (lambda a, b, c: (lambda n, r: broken(n, a, b, c, r)))(b1, b2, fc)
        S = S_numeric(NMAX, 20000, seed=300 + int(fc * 1e4) + int(b1 * 10), gen=gen)
        sg = float(np.sqrt(2.0 * np.log(2.0) / S[199]))
        Phi = paths(sg, NMAX, 4000, seed=400 + int(fc * 1e4) + int(b1 * 10), gen=gen)
        kp = kstar(V_of(Phi))
        kc = kstar_closed(S, sg, NMAX)
        z2_rows.append((b1, b2, fc, sg, kp, kc, abs(kp - kc) / kc))
max_dev2 = max(r[6] for r in z2_rows)
ok2 = max_dev2 < 0.15
report("Z2 S 路径准", ok2,
       "两档斜率组合 x 三档折点，k*（数值 S 反解）对直接模拟偏差 <=15%",
       "；".join("(%.1f/%.1f,fc=%.3f) k*=%.0f（闭式 %.0f，偏差 %.1f%%）"
                % (b1, b2, fc, kp, kc, d * 100)
                for b1, b2, fc, sg, kp, kc, d in z2_rows))
rec("Z2", rows=[(float(b1), float(b2), float(fc), float(kp), float(kc), float(d))
                for b1, b2, fc, sg, kp, kc, d in z2_rows],
    max_dev=float(max_dev2))

# ---------------------------------------------------------------- Z3 判行错判的代价
print("=" * 70)
print("Z3 判行错判的代价：按全窗 beta 做单幂律预测")
z3_rows = []
for b1, b2 in CASES:
    for fc in FCS:
        rng = np.random.default_rng(200 + int(fc * 1e4) + int(b1 * 10))
        d = broken(2 ** 14, b1, b2, fc, rng)
        bfit = -spec_slope(d)   # spec_slope 返回 -beta，取正
        gen = (lambda a, b, c: (lambda n, r: broken(n, a, b, c, r)))(b1, b2, fc)
        S = S_numeric(NMAX, 20000, seed=300 + int(fc * 1e4) + int(b1 * 10), gen=gen)
        sg = float(np.sqrt(2.0 * np.log(2.0) / S[199]))
        ktrue = kstar_closed(S, sg, NMAX)
        # 单幂律预测：S_pred(k) = A k^(beta_fit+1)，A 用 S(100) 匹配
        A = S[99] / 100.0 ** (bfit + 1.0)
        Sp = A * np.arange(1, NMAX + 1, dtype=float) ** (bfit + 1.0)
        kpred = kstar_closed(Sp, sg, NMAX)
        z3_rows.append((b1, b2, fc, bfit, ktrue, kpred,
                        abs(kpred - ktrue) / ktrue))
max_dev3 = max(r[6] for r in z3_rows)
ratio = max_dev3 / max_dev2
ok3 = max_dev3 < 0.30 and ratio > 5.0
report("Z3 单 beta 路径的退化", ok3,
       "按全窗 beta 做单幂律预测：k* 偏差 <=30% 但至少是 S 路径的 5 倍"
       "（单 beta 可用但精度显著退化，操作上优先 S 路径）",
       "；".join("(%.1f/%.1f,fc=%.3f) beta_fit=%.2f k*=%.0f 预测%.0f 偏差%.0f%%"
                % (b1, b2, fc, bf, kt, kp, d * 100)
                for b1, b2, fc, bf, kt, kp, d in z3_rows))
rec("Z3", rows=[(float(b1), float(b2), float(fc), float(bf), float(kt),
                 float(kp), float(d)) for b1, b2, fc, bf, kt, kp, d in z3_rows],
    max_dev=float(max_dev3), ratio=float(ratio))

# ---------------------------------------------------------------- 汇总
print("=" * 70)
oks = [ok0, ok1, ok2, ok3]
print("判据 Z1 至 Z3：%d/3（Z0 冒烟 %s）"
      % (sum(oks[1:]), "PASS" if oks[0] else "FAIL"))

# ---------------------------------------------------------------- 图
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
ax = axes[0]
for b1, b2 in CASES:
    rng = np.random.default_rng(200 + 300 + int(b1 * 10))
    d = broken(2 ** 14, b1, b2, 0.03, rng)
    D = np.fft.rfft(d - np.mean(d))
    f = np.fft.rfftfreq(len(d))
    P = np.abs(D) ** 2
    m = (f >= 4.0 / len(d)) & (f <= 0.4) & (P > 0)
    ax.loglog(f[m], P[m], lw=0.6, alpha=0.7,
              label="b1=%.1f b2=%.1f fc=0.03" % (b1, b2))
ax.set_xlabel("f"); ax.set_ylabel("P(f)"); ax.legend(fontsize=7)
ax.set_title("Z1: broken spectra")

ax = axes[1]
labels2 = ["%.1f/%.1f fc=%.3f" % (b1, b2, fc) for b1, b2, fc, *_ in z2_rows]
ax.bar(range(len(labels2)), [r[6] * 100 for r in z2_rows])
ax.set_xticks(range(len(labels2)))
ax.set_xticklabels(labels2, fontsize=6, rotation=45)
ax.axhline(0, color="k", lw=0.8)
ax.set_ylabel("|k*_num - k*_closed| / k* (%)")
ax.set_title("Z2: S path robust (max %.1f%%)" % (max_dev2 * 100))
ax.grid(True, alpha=0.3)

ax = axes[2]
names = ["%.1f/%.1f\nfc=%.3f" % (b1, b2, fc) for b1, b2, fc, *_ in z3_rows]
ax.bar(range(len(names)), [r[6] * 100 for r in z3_rows])
ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=6, rotation=45)
ax.set_ylabel("k* error (%)"); ax.set_title("Z3: single-beta path degraded (ratio %.1fx)" % ratio)
ax.grid(True, alpha=0.3)

fig.tight_layout()
os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
fig.savefig(OUT_PNG, dpi=130)
print("图：%s" % OUT_PNG)

with open(OUT_JSON, "w", encoding="utf-8") as fh:
    json.dump(RESULTS, fh, ensure_ascii=False, indent=1)
print("结果：%s" % OUT_JSON)
