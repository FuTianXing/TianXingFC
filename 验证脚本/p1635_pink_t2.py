# -*- coding: utf-8 -*-
"""第 1635 号判据：T2 射程账的 1/f 格 -- 对数修正下的失效阈值与标度指数。

语境：T2 构型回归的可见度 V_k = |<exp(i Phi_k)>|，Phi_k = sum_{j<=k} delta_j。
第 1604 号判白噪声（S = k，k* = 2 ln2 / sigma^2），第 1630 号判 AR(1)
（S = k + 2 sum (k-m) e^{-m/xi}，k* 由 sigma^2 S(k*)/2 = ln2 定）。
本轮判 1/f：承第 1397 号 S(k) ~ k^2 (C - gamma ln k)，包络形式 e^{-sigma^2 S/2}。

判据 X1 至 X5（X0 为冒烟与跨轮复现，不计入判据数）。
X1 合成噪声谱斜率 -1（白噪声对照 0）
X2 S/k^2 对 ln k 线性（白噪声对照非线性）
X3 包络 V_k = exp(-sigma^2 S_num(k)/2) 逐 k 吻合
X4 k* 对 sigma 的标度指数 -1（白噪声对照 -2）  <- 主交付
X5 形式可辨：留出外推下 k^2 ln k 模型优于线性与平方（白噪声对照反向）
"""

import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(ROOT, "_tools", "_p1635_results.json")
OUT_PNG = os.path.join(ROOT, "images", "p1635_pink_t2.png")

RESULTS = []


def rec(tag, **kw):
    RESULTS.append(dict(tag=tag, **kw))


def report(tag, ok, expect, got):
    print("[%s] %s" % ("PASS" if ok else "FAIL", tag))
    print("  期望：%s" % expect)
    print("  实测：%s" % got)
    return ok


# ---------------------------------------------------------------- 生成器
def pink(n, rng, factor=4):
    """FFT 合成 1/f 噪声（频域幅度 1/sqrt(f)），归一化到 unit std。

    第 1397 号教训：FFT 合成是周期的，累积和在长度末端强制闭合。生成
    factor*n 长再截前 n 段，factor 越大末端伪影越远。第 1397 号用 2，
    本轮主窗口 700 用 4，冒烟档用 2 复现其读数。
    """
    m = factor * n
    w = rng.normal(size=m)
    W = np.fft.rfft(w)
    f = np.fft.rfftfreq(m)
    amp = np.zeros_like(f)
    amp[1:] = 1.0 / np.sqrt(f[1:])
    d = np.fft.irfft(W * amp, m)[:n]
    sd = np.std(d)
    return d / sd if sd > 1e-300 else d


def pink_paths(sigma, nmax, M, seed, factor=4):
    """返回累积相位 Phi，形状 (M, nmax)；Phi[:, k-1] = Phi_k。"""
    rng = np.random.default_rng(seed)
    D = np.empty((M, nmax))
    for i in range(M):
        D[i] = pink(nmax, rng, factor) * sigma
    return np.cumsum(D, axis=1)


def white_paths(sigma, nmax, M, seed):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.normal(scale=sigma, size=(M, nmax)), axis=1)


def V_of(Phi):
    return np.abs(np.mean(np.exp(1j * Phi), axis=0))


def S_numeric(nmax, M, seed, factor=4):
    """S(k) = Var(Phi_k) / sigma^2，delta 已归一到 unit std。

    必须用方差而非二阶矩：V_k = |<exp(i Phi_k)>| 对整体相位不敏感，
    高斯下精确等于 exp(-Var(Phi_k)/2)。1/f 的低频漂移使 <Phi_k> 显著
    非零（有限窗口内的慢漂移），用二阶矩会把漂移计入 S 而 V 看不到它，
    造成闭式过估衰减（首跑 X3 偏差 13% 至 126% 的根因）。
    """
    rng = np.random.default_rng(seed)
    acc = np.zeros(nmax)
    sm = np.zeros(nmax)
    for i in range(M):
        Phi = np.cumsum(pink(nmax, rng, factor))
        acc += Phi ** 2
        sm += Phi
    mean = sm / M
    return acc / M - mean ** 2


def kstar(V):
    for k in range(1, len(V)):
        if V[k] <= 0.5:
            if V[k - 1] > 0.5:
                frac = (V[k - 1] - 0.5) / (V[k - 1] - V[k])
                return k - 1 + frac
            return float(k)
    return float("nan")


# ---------------------------------------------------------------- X0 冒烟
print("=" * 70)
print("X0 冒烟：生成器统计、零噪声恒真、跨轮复现")
rng0 = np.random.default_rng(7)
d0 = pink(2000, rng0, factor=4)
sm_std = float(np.std(d0))
sm_mean = float(np.mean(d0))
# 零噪声：V_k 恒等 1
Phi0 = np.zeros((50, 100))
zero_dev = float(np.max(np.abs(V_of(Phi0) - 1.0)))
# 跨轮复现：第 1397 号 factor=2 的 S(200)=3269
S_rep = S_numeric(200, 4000, seed=31, factor=2)
rep_dev = abs(S_rep[-1] - 3269.0) / 3269.0
ok0 = (abs(sm_std - 1.0) < 0.05 and zero_dev < 1e-12 and rep_dev < 0.15)
report("X0 冒烟", ok0,
       "std~1、零噪声 V=1、S(200) 复现第 1397 号 3269（偏差<15%）",
       "std=%.4f zero_dev=%.1e S200=%.1f 复现偏差=%.1f%%"
       % (sm_std, zero_dev, S_rep[-1], rep_dev * 100))
rec("X0", std=sm_std, mean=sm_mean, zero_dev=zero_dev,
    S200=float(S_rep[-1]), rep_dev=float(rep_dev))

# ---------------------------------------------------------------- X1 谱斜率
print("=" * 70)
print("X1 合成噪声谱斜率")


def spec_slope(d):
    n = len(d)
    D = np.fft.rfft(d - np.mean(d))
    f = np.fft.rfftfreq(n)
    P = np.abs(D) ** 2
    m = (f >= 4.0 / n) & (f <= 0.4) & (P > 0)
    x, y = np.log(f[m]), np.log(P[m])
    return float(np.polyfit(x, y, 1)[0])


slopes = []
for n in (2 ** 14, 2 ** 16, 2 ** 18):
    r = np.random.default_rng(101 + n)
    slopes.append((n, spec_slope(pink(n, r, factor=4))))
r = np.random.default_rng(202)
white_slope = spec_slope(r.normal(size=2 ** 16))
max_dev1 = max(abs(s + 1.0) for _, s in slopes)
ok1 = max_dev1 < 0.12 and abs(white_slope) < 0.05
report("X1 谱斜率", ok1,
       "三档 n 的 1/f 斜率 -1（偏差<0.12）；白噪声斜率 0（|s|<0.05）",
       "1/f 斜率 %s；白噪声 %.4f"
       % ("、".join("n=2^%d:%.3f" % (int(np.log2(n)), s) for n, s in slopes),
          white_slope))
rec("X1", slopes=[(int(n), float(s)) for n, s in slopes],
    white=white_slope, max_dev=float(max_dev1))

# ---------------------------------------------------------------- X2 累积方差形状
print("=" * 70)
print("X2 累积方差形状 S/k^2 对 ln k")
NMAX = 700
S_pink = S_numeric(NMAX, 20000, seed=41, factor=4)
nn = np.arange(1, NMAX + 1)
idx = nn >= 20
x = np.log(nn[idx])
y = S_pink[idx] / nn[idx] ** 2
sl, ic = np.polyfit(x, y, 1)
pred = sl * x + ic
res_pink = float(np.max(np.abs(y - pred)) / max(np.max(np.abs(y)), 1e-30))
# 白噪声对照：同一线性拟合应显著变差
S_white = np.cumsum(np.ones(NMAX))  # 精确 S = k
y_w = S_white[idx] / nn[idx] ** 2
slw, icw = np.polyfit(x, y_w, 1)
res_white = float(np.max(np.abs(y_w - (slw * x + icw))) / max(np.max(np.abs(y_w)), 1e-30))
ok2 = res_pink < 5e-2 and res_white > 0.3
report("X2 累积方差形状", ok2,
       "1/f 的 S/k^2 对 ln k 线性（归一化残差<5e-2）；白噪声同拟合残差>0.3",
       "1/f 残差=%.3e 斜率 gamma=%.4f；白噪声残差=%.3e"
       % (res_pink, -sl, res_white))
rec("X2", res_pink=float(res_pink), gamma=float(-sl), res_white=float(res_white),
    S200=float(S_pink[199]), S700=float(S_pink[-1]))

# ---------------------------------------------------------------- X3 包络移植
print("=" * 70)
print("X3 包络 V_k = exp(-sigma^2 S_num(k)/2)")
SIG3 = (0.006, 0.010, 0.014)
K3 = 200   # 判据窗：k<=200（V_cl>=0.3）。k>200 尾部非高斯修正转读数，见下
M3 = 4000
x3 = []
ok3 = True
for sg in SIG3:
    # 必须用与 S_pink 相同的 k_max（同一低频截止 m=4*NMAX）：1/f 的 S(k)
    # 依赖合成的低频截止，不同 k_max 的生成器给出不可比的 S（首跑 X3
    # 偏差 13% 至 126% 的第二个根因）。
    Phi = pink_paths(sg, NMAX, M3, seed=1000 + int(sg * 1e4), factor=4)
    V = V_of(Phi)
    Vcl = np.exp(-0.5 * sg ** 2 * S_pink)
    # 误差预算：V 的标准误 sqrt((1-V^2)/(2M))（M 个独立样本的圆形均值），
    # S 的 1% 统计误差进指数给 Vcl 约 3% 系统项。容差 = 3se + 3% Vcl。
    se = np.sqrt(np.maximum(1.0 - Vcl ** 2, 0.0) / (2.0 * M3))
    tol = 3.0 * se + 0.03 * Vcl
    resid = np.abs(V[:K3] - Vcl[:K3])
    okk = bool(np.all(resid <= tol[:K3]))
    ok3 = ok3 and okk
    rel = float(np.max(resid / Vcl[:K3]))
    worst = int(np.argmax(resid / Vcl[:K3])) + 1
    x3.append((sg, rel, float(V[K3 - 1]), float(Vcl[K3 - 1]), okk, worst))
    if sg == SIG3[-1]:
        r_tail = float(-np.log(max(float(V[299]), 1e-12))
                       / -np.log(max(float(Vcl[299]), 1e-12)))
report("X3 包络移植", ok3,
       "三档 sigma 的 V_k 与 exp(-sigma^2 S_num/2) 在 k<=200 逐 k 残差 "
       "<= 3se + 3%Vcl（se=sqrt((1-V^2)/2M)）",
       "；".join("sigma=%.3f 最大相对差=%.2f%%（k=%d，V_200 数值 %.3f 闭式 %.3f）%s"
                % (s, r * 100, w, a, b, "" if o else " FAIL")
                for s, r, a, b, o, w in x3))
# 尾部读数（非判据）：k=300 处 -ln V 与 Var/2 的比值（>1 即实际衰减快于闭式）
rec("X3", rows=[(float(s), float(r), float(a), float(b), bool(o), int(w))
                for s, r, a, b, o, w in x3], r_tail_300=r_tail)

# ---------------------------------------------------------------- X4 失效阈值标度
print("=" * 70)
print("X4 失效阈值 k* 对 sigma 的标度（主交付）")
SIG4 = (0.008, 0.012, 0.020, 0.030, 0.045)
SIG4W = (0.05, 0.07, 0.10, 0.14, 0.20)   # 白噪声档：让 k*=2ln2/sigma^2 落在窗口 700 内
K4 = 700
kstars_pink, kstars_white = [], []
for sg in SIG4:
    Phi = pink_paths(sg, K4, 4000, seed=2000 + int(sg * 1e4), factor=4)
    kp = kstar(V_of(Phi))
    # 闭式：sigma^2 S_num(k*)/2 = ln2，用数值 S 插值反解
    St = S_pink * sg ** 2 / 2.0
    kc = np.interp(np.log(2.0), St, np.arange(1, K4 + 1))
    kstars_pink.append((sg, kp, float(kc)))
for sg in SIG4W:
    Phw = white_paths(sg, K4, 4000, seed=3000 + int(sg * 1e4))
    kstars_white.append((sg, kstar(V_of(Phw))))
lns = np.log([s for s, _, _ in kstars_pink])
lnk = np.log([k for _, k, _ in kstars_pink])
slope_pink = float(np.polyfit(lns, lnk, 1)[0])
lnsw = np.log([s for s, _ in kstars_white])
lnkw = np.log([k for _, k in kstars_white])
slope_white = float(np.polyfit(lnsw, lnkw, 1)[0])
cl_dev = max(abs(k - c) / c for _, k, c in kstars_pink)
ok4 = (-1.35 < slope_pink < -0.75 and -2.25 < slope_white < -1.75
       and abs(slope_white - slope_pink) > 0.6 and cl_dev < 0.12)
report("X4 失效阈值标度", ok4,
       "1/f 的 ln k* 对 ln sigma 斜率在 (-1.35,-0.75)；白噪声在 (-2.25,-1.75)；"
       "两者差>0.6；k* 与闭式偏差<12%",
       "1/f 斜率=%.3f；白噪声斜率=%.3f；差=%.3f；闭式最大偏差=%.1f%%"
       % (slope_pink, slope_white, abs(slope_white - slope_pink), cl_dev * 100))
rec("X4", pink=[(float(s), float(k), float(c)) for s, k, c in kstars_pink],
    white=[(float(s), float(k)) for s, k in kstars_white],
    slope_pink=slope_pink, slope_white=slope_white, cl_dev=float(cl_dev))

# ---------------------------------------------------------------- X5 形式可辨
print("=" * 70)
print("X5 形式可辨：留出外推")


def extrap_rms(kfit, Vfit, kext, Vext):
    """三模型在拟合窗最小二乘、外推窗算 RMS 相对误差。"""
    def design(k):
        k = np.asarray(k, dtype=float)
        return {"lin": np.column_stack([np.ones_like(k), k]),
                "quad": np.column_stack([np.ones_like(k), k ** 2]),
                "quadlog": np.column_stack([np.ones_like(k), k ** 2, k ** 2 * np.log(k)])}
    y = np.log(Vfit)
    out = {}
    for name, A in design(kfit).items():
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        Ae = design(kext)[name]
        pred = np.exp(Ae @ c)
        m = Vext > 0.05
        out[name] = float(np.sqrt(np.mean(((pred[m] - Vext[m]) / Vext[m]) ** 2)))
    return out


# 1/f 档：sigma=0.008，窗口 600，拟合 10..150，外推 151..600
sg5 = 0.008
Phi5 = pink_paths(sg5, 600, 4000, seed=4001, factor=4)
V5 = V_of(Phi5)
kall = np.arange(1, 601)
fit_m = (kall >= 10) & (kall <= 150)
ext_m = kall >= 151
e_pink = extrap_rms(kall[fit_m], V5[fit_m], kall[ext_m], V5[ext_m])
# 白噪声对照：sigma=0.09，让 V 在窗口内衰减到 ~0.09
Phw5 = white_paths(0.09, 600, 4000, seed=4002)
Vw5 = V_of(Phw5)
e_white = extrap_rms(kall[fit_m], Vw5[fit_m], kall[ext_m], Vw5[ext_m])
ok5 = (e_pink["quadlog"] < 0.5 * min(e_pink["lin"], e_pink["quad"])
       and e_white["lin"] < 0.5 * min(e_white["quad"], e_white["quadlog"]))
report("X5 形式可辨", ok5,
       "1/f 上 quadlog 外推 RMS 小于 min(lin,quad) 的一半；白噪声上 lin 小于 "
       "min(quad,quadlog) 的一半",
       "1/f：lin=%.3e quad=%.3e quadlog=%.3e；白：lin=%.3e quad=%.3e quadlog=%.3e"
       % (e_pink["lin"], e_pink["quad"], e_pink["quadlog"],
          e_white["lin"], e_white["quad"], e_white["quadlog"]))
rec("X5", pink=e_pink, white=e_white, sigma_pink=sg5, sigma_white=0.09)

# ---------------------------------------------------------------- 判据汇总
print("=" * 70)
oks = [ok0, ok1, ok2, ok3, ok4, ok5]
print("判据 X1 至 X5：%d/5（X0 冒烟 %s）"
      % (sum(oks[1:]), "PASS" if oks[0] else "FAIL"))

# ---------------------------------------------------------------- 图
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
ax = axes[0, 0]
ax.loglog(nn, S_pink, "b-", lw=1.6, label="1/f S(k)")
ax.loglog(nn, nn, "k--", lw=1.0, label="k (white)")
ax.loglog(nn, nn ** 2, "k:", lw=1.0, label="k^2 (global)")
ax.loglog(nn, nn ** 2 * (ic + sl * np.log(nn)), "r-", lw=1.2,
          label="k^2(C - gamma ln k)")
ax.set_xlabel("k"); ax.set_ylabel("S(k)"); ax.legend(fontsize=8)
ax.set_title("X2: cumulative variance of 1/f")

ax = axes[0, 1]
for sg, rel, v_end, vc_end, _okk, _worst in x3:
    KPLOT = 300
    Phi = pink_paths(sg, NMAX, 4000, seed=1000 + int(sg * 1e4), factor=4)
    V = V_of(Phi)[:KPLOT]
    Vcl = np.exp(-0.5 * sg ** 2 * S_pink[:KPLOT])
    ax.plot(np.arange(1, KPLOT + 1), V, ".", ms=1.5, alpha=0.6)
    ax.plot(np.arange(1, KPLOT + 1), Vcl, "-", lw=1.4,
            label="sigma=%.3f" % sg)
ax.axvline(K3, color="k", ls=":", lw=1.0)
ax.text(K3 + 5, 0.9, "judged k<=%d" % K3, fontsize=7)
ax.set_xlabel("k"); ax.set_ylabel("V(k)"); ax.legend(fontsize=8)
ax.set_title("X3: envelope vs exp(-sigma^2 S/2)")

ax = axes[1, 0]
sp = [s for s, _, _ in kstars_pink]
kp = [k for _, k, _ in kstars_pink]
kc = [c for _, _, c in kstars_pink]
sw = [s for s, _ in kstars_white]
kw = [k for _, k in kstars_white]
ax.loglog(sp, kp, "bo", label="1/f numeric")
ax.loglog(sp, kc, "b-", lw=1.0, label="1/f closed form")
ax.loglog(sw, kw, "ks", label="white numeric")
ref = np.array(sp)
ax.loglog(ref, kp[0] * (ref / sp[0]) ** -1.0, "b:", lw=1.0, label="slope -1")
ax.loglog(ref, kw[0] * (ref / sw[0]) ** -2.0, "k:", lw=1.0, label="slope -2")
ax.set_xlabel("sigma"); ax.set_ylabel("k*"); ax.legend(fontsize=8)
ax.set_title("X4: k* scaling (1/f: %.2f, white: %.2f)"
             % (slope_pink, slope_white))

ax = axes[1, 1]
labels = ["lin", "quad", "quadlog"]
xx = np.arange(3)
ax.bar(xx - 0.2, [e_pink[l] for l in labels], width=0.4, label="1/f")
ax.bar(xx + 0.2, [e_white[l] for l in labels], width=0.4, label="white")
ax.set_yscale("log"); ax.set_xticks(xx); ax.set_xticklabels(labels)
ax.set_ylabel("hold-out RMS rel. err"); ax.legend(fontsize=8)
ax.set_title("X5: form discrimination by extrapolation")

fig.tight_layout()
os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
fig.savefig(OUT_PNG, dpi=130)
print("图：%s" % OUT_PNG)

with open(OUT_JSON, "w", encoding="utf-8") as fh:
    json.dump(RESULTS, fh, ensure_ascii=False, indent=1)
print("结果：%s" % OUT_JSON)
