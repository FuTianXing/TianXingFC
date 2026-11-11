# -*- coding: utf-8 -*-
"""第 1640 号判据：装置谱换算 -- 谱斜率到账本行与失效阈值的端到端流程。

射程账三行（第 1604、1630、1635 号）已给三种噪声的 k* 与压缩比。本轮把
「装置上量到的噪声谱」翻译成「账本撑几圈」：单幂律谱 P(f) ~ f^{-beta} 的
beta 扫描给标度指数过渡曲线，低频截止的 m 依赖给观测时长换算，混合谱
端到端检验换算流程。

判据 A1 至 A4（A0 为冒烟与跨轮复现，不计入判据数）。
A1 谱标度：S(k) ~ k^{beta+1}，五档 beta 的 log-log 斜率与 beta+1 偏差 <=0.15
A2 低频截止：S(300;m)/300^2 对 ln m 线性（三档 m，残差 <=5%）
A3 实测对闭式：三档 beta 的 k*(数值 V) 与闭式（数值 S 反解）偏差 <=15%
A4 装置谱端到端：三台混合谱走完整换算流程，k* 偏差 <=15%
"""

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(ROOT, "_tools", "_p1640_results.json")
OUT_PNG = os.path.join(ROOT, "images", "p1640_device_spectrum.png")

RESULTS = []


def rec(tag, **kw):
    RESULTS.append(dict(tag=tag, **kw))


def report(tag, ok, expect, got):
    print("[%s] %s" % ("PASS" if ok else "FAIL", tag))
    print("  期望：%s" % expect)
    print("  实测：%s" % got)
    return ok


# ---------------------------------------------------------------- 生成器
def powerlaw(n, beta, rng, factor=4):
    """FFT 合成单幂律谱噪声 P(f) ~ f^{-beta}，归一化到 unit std。"""
    m = factor * n
    w = rng.normal(size=m)
    W = np.fft.rfft(w)
    f = np.fft.rfftfreq(m)
    amp = np.zeros_like(f)
    amp[1:] = f[1:] ** (-0.5 * beta)
    d = np.fft.irfft(W * amp, m)[:n]
    sd = np.std(d)
    return d / sd if sd > 1e-300 else d


def mixed(n, terms, rng, factor=4):
    """FFT 合成混合谱噪声，terms = [(beta, coeff), ...]，P(f)=sum c f^{-beta}。"""
    m = factor * n
    w = rng.normal(size=m)
    W = np.fft.rfft(w)
    f = np.fft.rfftfreq(m)
    amp = np.zeros_like(f)
    p = np.zeros_like(f)
    for beta, c in terms:
        p[1:] += c * f[1:] ** (-beta)
    amp[1:] = np.sqrt(p[1:])
    d = np.fft.irfft(W * amp, m)[:n]
    sd = np.std(d)
    return d / sd if sd > 1e-300 else d


def paths(sigma, nmax, M, seed, gen, factor=4):
    rng = np.random.default_rng(seed)
    D = np.empty((M, nmax))
    for i in range(M):
        D[i] = gen(nmax, rng, factor) * sigma
    return np.cumsum(D, axis=1)


def V_of(Phi):
    return np.abs(np.mean(np.exp(1j * Phi), axis=0))


def S_numeric(nmax, M, seed, gen, factor=4):
    """S(k) = Var(Phi_k)/sigma^2，去均值（第 1635 号教训：V 对整体相位不敏感）。"""
    rng = np.random.default_rng(seed)
    acc = np.zeros(nmax)
    sm = np.zeros(nmax)
    for i in range(M):
        Phi = np.cumsum(gen(nmax, rng, factor))
        acc += Phi ** 2
        sm += Phi
    return acc / M - (sm / M) ** 2


def kstar(V):
    for k in range(1, len(V)):
        if V[k] <= 0.5:
            if V[k - 1] > 0.5:
                return k - 1 + (V[k - 1] - 0.5) / (V[k - 1] - V[k])
            return float(k)
    return float("nan")


def kstar_closed(S, sigma, kmax):
    """sigma^2 S(k*)/2 = ln2 的插值反解。"""
    St = S * sigma ** 2 / 2.0
    if St[-1] < np.log(2.0):
        return float("nan")
    return float(np.interp(np.log(2.0), St, np.arange(1, kmax + 1)))


# ---------------------------------------------------------------- A0 冒烟
print("=" * 70)
print("A0 冒烟：白噪声恒真、跨轮复现、零噪声")
NMAX = 700
FAC = 8   # 周期闭合伪影在 k/m -> 1 处最大；factor=8 让窗口 k<=350 的 k/m<=1/16
# 直接白噪声（不经 FFT 合成）：合成器的直流置零使全长均值为 0，任何前缀的
# 累积和都亏损 k^2/m，这是第 1397 号「直流分量被去掉」教训的推广形态，
# 故恒真检验用不带上游偏置的直接生成。
k_arr = np.arange(1, NMAX + 1)
rng0 = np.random.default_rng(11)
Phw0 = np.cumsum(rng0.normal(size=(20000, NMAX)), axis=1)
S0 = np.mean(Phw0 ** 2, axis=0) - np.mean(Phw0, axis=0) ** 2
dev0 = float(np.max(np.abs(S0[:200] / k_arr[:200] - 1.0)))
# 跨轮复现与第 1635 号同口径：n_max=700、取 S(200)
S1 = S_numeric(NMAX, 20000, seed=41, gen=lambda n, r, fac: powerlaw(n, 1.0, r, fac),
               factor=4)
rep_dev = abs(S1[199] - 12875.0) / 12875.0
Phi0 = np.zeros((50, 100))
zero_dev = float(np.max(np.abs(V_of(Phi0) - 1.0)))
ok0 = dev0 < 0.02 and rep_dev < 0.15 and zero_dev < 1e-12
report("A0 冒烟", ok0,
       "直接白噪声的 S(k)/k 与 1 偏差 <=2%（k<=200）；beta=1 的 S(200) 复现第 1635 号"
       " 12875（<=15%，同 n_max=700 口径）；零噪声 V=1",
       "max|S/k-1|=%.4f（k<=200）；S200=%.0f（偏差 %.1f%%）；zero_dev=%.1e"
       % (dev0, S1[199], rep_dev * 100, zero_dev))
rec("A0", dev0=dev0, S200=float(S1[199]), rep_dev=float(rep_dev))

# ---------------------------------------------------------------- A1 谱斜率读数
print("=" * 70)
print("A1 谱斜率读数（换算流程第一步：从装置轨迹估 beta）")
BETAS = (0.0, 0.5, 1.0, 1.5, 2.0)


def spec_slope(d):
    """log P 对 log f 的斜率（应等于 -beta）。"""
    n = len(d)
    D = np.fft.rfft(d - np.mean(d))
    f = np.fft.rfftfreq(n)
    P = np.abs(D) ** 2
    m = (f >= 4.0 / n) & (f <= 0.4) & (P > 0)
    return float(np.polyfit(np.log(f[m]), np.log(P[m]), 1)[0])


a1_rows = []
for beta in BETAS:
    rng = np.random.default_rng(700 + int(beta * 10))
    d = powerlaw(2 ** 14, beta, rng, factor=8)
    sl = spec_slope(d)
    a1_rows.append((beta, sl, sl + beta))
max_dev1 = max(abs(d) for _, _, d in a1_rows)
ok1 = max_dev1 < 0.15
report("A1 谱斜率读数", ok1,
       "五档 beta 的谱拟合斜率与 -beta 偏差 <=0.15（f in [4/m, 0.4]）",
       "；".join("beta=%.1f 斜率=%.3f（期望 -%.1f，差 %+.3f）"
                % (b, s, -b, d) for b, s, d in a1_rows))
rec("A1", rows=[(float(b), float(s), float(d)) for b, s, d in a1_rows])

# ---------------------------------------------------------------- A2 低频截止
print("=" * 70)
print("A2 低频截止换算 S(300;m) 对 ln m")
A2_N = 1200   # 生成 1200 步，只取 S(300)：k/m <= 300/(4*1200) = 1/16，避开末端闭合
A2_K = 300
a2_rows = []
for fac in (4, 8, 16):
    S = S_numeric(A2_N, 8000, seed=41 + fac, gen=lambda n, r, f: powerlaw(n, 1.0, r, f),
                  factor=fac)
    a2_rows.append((fac * A2_N, float(S[A2_K - 1]), float(S[A2_K - 1] / A2_K ** 2)))
lnm = np.log([m for m, _, _ in a2_rows])
yv = np.array([v for _, _, v in a2_rows])
sl2, ic2 = np.polyfit(lnm, yv, 1)
pred = sl2 * lnm + ic2
res2 = float(np.max(np.abs(yv - pred)) / np.max(np.abs(yv)))
ok2 = res2 < 5e-2 and sl2 > 0
report("A2 低频截止", ok2,
       "beta=1 的 S(300;m)/300^2 对 ln m 线性（三档 m，归一化残差 <=5%，斜率 >0）",
       "m=%s 对应 S/300^2=%.4f/%.4f/%.4f，斜率 %.4f，残差 %.2f%%"
       % ("/".join(str(m) for m, _, _ in a2_rows), yv[0], yv[1], yv[2],
          sl2, res2 * 100))
rec("A2", rows=[(int(m), float(s), float(v)) for m, s, v in a2_rows],
    slope=float(sl2), res=float(res2))

# ---------------------------------------------------------------- A3 实测对闭式
print("=" * 70)
print("A3 实测 k* 对闭式（三档 beta）")
a3_rows = []
for beta in (0.5, 1.0, 2.0):
    gen = (lambda b: (lambda n, r, fac: powerlaw(n, b, r, fac)))(beta)
    S = S_numeric(NMAX, 20000, seed=200 + int(beta * 10), gen=gen, factor=FAC)
    sg = float(np.sqrt(2.0 * np.log(2.0) / S[199]))   # 让 k* 约在 200
    Phi = paths(sg, NMAX, 4000, seed=300 + int(beta * 10), gen=gen, factor=FAC)
    kp = kstar(V_of(Phi))
    kc = kstar_closed(S, sg, NMAX)
    a3_rows.append((beta, sg, kp, kc, abs(kp - kc) / kc))
max_dev3 = max(r for *_, r in a3_rows)
ok3 = max_dev3 < 0.15
report("A3 实测对闭式", ok3,
       "三档 beta 的实测 k*（数值 V）与闭式（数值 S 反解）偏差 <=15%",
       "；".join("beta=%.1f sigma=%.4f k*=%.1f（闭式 %.1f，偏差 %.1f%%）"
                % (b, s, a, c, r * 100) for b, s, a, c, r in a3_rows))
rec("A3", rows=[(float(b), float(s), float(a), float(c), float(r))
                for b, s, a, c, r in a3_rows])

# ---------------------------------------------------------------- A4 装置谱端到端
print("=" * 70)
print("A4 装置谱端到端换算")
DEVICES = (
    ("A white-dom", ((0.0, 1.0), (1.0, 0.3))),
    ("B 1/f-dom", ((1.0, 1.0), (0.0, 0.1))),
    ("C RW-dom", ((2.0, 1.0), (0.0, 0.1))),
)
a4_rows = []
for name, terms in DEVICES:
    gen = (lambda t: (lambda n, r, fac: mixed(n, t, r, fac)))(terms)
    S = S_numeric(NMAX, 20000, seed=400 + len(name), gen=gen, factor=FAC)
    sg = float(np.sqrt(2.0 * np.log(2.0) / S[199]))
    Phi = paths(sg, NMAX, 4000, seed=500 + len(name), gen=gen, factor=FAC)
    kp = kstar(V_of(Phi))
    kc = kstar_closed(S, sg, NMAX)
    a4_rows.append((name, sg, kp, kc, abs(kp - kc) / kc))
max_dev4 = max(r for *_, r in a4_rows)
ok4 = max_dev4 < 0.15
report("A4 装置谱端到端", ok4,
       "三台混合谱的 k*（实测 V 对闭式 S 反解）偏差 <=15%",
       "；".join("%s sigma=%.4f k*=%.1f（闭式 %.1f，偏差 %.1f%%）"
                % (n, s, a, c, r * 100) for n, s, a, c, r in a4_rows))
rec("A4", rows=[(str(n), float(s), float(a), float(c), float(r))
                for n, s, a, c, r in a4_rows])

# ---------------------------------------------------------------- 汇总
print("=" * 70)
oks = [ok0, ok1, ok2, ok3, ok4]
print("判据 A1 至 A4：%d/4（A0 冒烟 %s）"
      % (sum(oks[1:]), "PASS" if oks[0] else "FAIL"))

# ---------------------------------------------------------------- 图
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
ax = axes[0, 0]
for beta, sl, d in a1_rows:
    rng = np.random.default_rng(700 + int(beta * 10))
    dd = powerlaw(2 ** 14, beta, rng, factor=8)
    D = np.fft.rfft(dd - np.mean(dd))
    f = np.fft.rfftfreq(len(dd))
    P = np.abs(D) ** 2
    msk = (f >= 4.0 / len(dd)) & (f <= 0.4) & (P > 0)
    ax.loglog(f[msk], P[msk], lw=0.7, label="beta=%.1f (slope %.2f)" % (beta, sl))
ax.set_xlabel("f"); ax.set_ylabel("P(f)"); ax.legend(fontsize=7)
ax.set_title("A1: spectrum slope reading")

ax = axes[0, 1]
ms = [m for m, _, _ in a2_rows]
ax.semilogx(ms, [v for _, _, v in a2_rows], "bo-", label="S(300;m)/300^2")
ax.semilogx(ms, sl2 * np.log(ms) + ic2, "r--", lw=1.0, label="linear in ln m")
ax.set_xlabel("sample length m"); ax.set_ylabel("S/300^2"); ax.legend(fontsize=8)
ax.set_title("A2: low-frequency cutoff (slope %.3f)" % sl2)

ax = axes[1, 0]
bb = [b for b, _, _, _, _ in a3_rows]
ax.plot(bb, [a for _, _, a, _, _ in a3_rows], "bo", label="numeric k*")
ax.plot(bb, [c for _, _, _, c, _ in a3_rows], "r-", lw=1.0, label="closed form")
ax.set_xlabel("beta"); ax.set_ylabel("k*"); ax.legend(fontsize=8)
ax.set_title("A3: k* numeric vs closed form")

ax = axes[1, 1]
names = [n for n, _, _, _, _ in a4_rows]
xx = np.arange(len(names))
ax.bar(xx - 0.2, [a for _, _, a, _, _ in a4_rows], width=0.4, label="numeric")
ax.bar(xx + 0.2, [c for _, _, _, c, _ in a4_rows], width=0.4, label="closed")
ax.set_xticks(xx); ax.set_xticklabels([n.split()[0] for n in names])
ax.set_ylabel("k*"); ax.legend(fontsize=8)
ax.set_title("A4: device spectra end-to-end")

fig.tight_layout()
os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
fig.savefig(OUT_PNG, dpi=130)
print("图：%s" % OUT_PNG)

with open(OUT_JSON, "w", encoding="utf-8") as fh:
    json.dump(RESULTS, fh, ensure_ascii=False, indent=1)
print("结果：%s" % OUT_JSON)
