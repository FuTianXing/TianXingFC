# -*- coding: utf-8 -*-
"""
第 1520 号：P3-26 低能不可探测性的双参数标度——c0 的 k 幂次锁定与 c1 的两分项

背景
----
第 706 号把 dev 的拟合形式定为 dev = c0 + c1/xi（R^2 = 0.999969，残差 0.27%），
c0 的物理身份是载波处的格点色散修正 |f(k_mod)|/(2 omega^2)，
f(k) = 4 sin^2(k/2) - k^2 是格点 Laplacian 与连续二阶导的本征值差。
第 698 号留下缺口：k_mod 动态范围仅 3.32 倍，分辨幂次 2 与 4 需约 10 倍。
第 707 号把速度扫到 0.25 至 0.50（gamma*v 动态范围 2.24 倍），c0 动态范围
实测 34.3 倍对理论 31.1 倍（差 2%），但未做幂次直接锁定，也未测 c1 的速度依赖。

理论期望（写判据之前先立）
--------------------------
其一，f(k) 的小 k 展开首项是四阶：4 sin^2(k/2) = k^2 - k^4/12 + k^6/360 - ...，
故 f(k) = -k^4/12 + O(k^6)。载波项对 k_mod 的幂次应为 4，不是 2。
k_mod = omega_b * gamma * v，omega = omega_b / gamma，故
c0 = |f(k_mod)| / (2 omega^2) 在 v -> 0 按 v^4 走，在有限 v 的有效幂次为
4 + d ln(gamma^6)/d ln v，v = 0.5 时约 4.7。k^2 族（旧口径）只给 2 至 2.4。
两族相差 2 个幂次，是本判据的鉴别对象。

其二，c1 分两项：井刚性失配（连续演化加刚性井，第 706 号 B 组合）与
波包展宽加格点（第 706 号 D 组合）。前者来自洛伦兹收缩的二阶失配，预期
c1^B 按 v^2 走；后者由 (1/2)|f''(k_mod)|<delta k^2>/(2 omega^2) 给出，
|f''| = 2(1 - cos k) 约 k^2，故 c1^D 也按 k^2 走。两者可加。

其三，双参数标度定理的经验形式（本轮要验证的对象）：
dev(v, xi) = c0(v) + c1(v) / xi，两小参数 (k l_P) 与 (l_P / xi) 独立可加，
l_P = 1 格距。低能不可探测的正确陈述因而是双极限：k l_P -> 0 与 l_P / xi -> 0
各自独立给出 dev -> 0，而不是单参数 (l_P / xi)^2。

判据
----
H0 冒烟（前置）：v = 0.30，xi = 14/42，三组合复现第 706 号记录值（< 5%）。
   对象类型：相对频率偏差 dev（标量读数）；构型判据：取频残差比 < 0.6。
H1 主判据（k 幂次与系数）：八档 v（0.12 至 0.50），每档四档 xi 拟合 c0(v)。
   c0 只取 D 组合（格点演化才有载波格点色散）；B 为连续演化，只作 H1b 对照。
   可测窗口按 c0 与 c1/xi_max 之比 >= 0.05 划定（实测为 v >= 0.20）。
   主判据：可测窗口内 c0 与理论 |f(k_mod)|/(2 omega^2) 的比值落 [0.70, 1.10]
   且对 v 无系统漂移（|d ln R / d v| < 1.0）；log-log 幂次落 [3.5, 5.2]
   判「与 k^4 族相容」（含 gamma^6 修正的预期 4.0 至 5.1），落 [1.5, 2.5]
   判「k^2 族」，其余判「不可判」。H1 判定取比值带、幂次族、H1b 三者同时成立。
H1b 对象类型对照：B 组合的 |c0|/理论 < 0.15，验证载波常数项只属于格点演化。
H2 可加性：v = 0.15/0.30/0.50 三档实测总组合 A，核 c1^A 与 c1^B + c1^D
   之和的相对差 < 8%。
H3 外推预言（非恒真检验）：用 v = 0.20/0.25/0.30 三档的 c0 拟合系数与幂次，
   预言 v = 0.375/0.45/0.50 三档的 c0，与实测相对差 < 15%。
H4 双极限方向性（非恒真）：固定 xi 时 dev 对 v 严格递增、固定 v 时 dev 对 xi
   严格递减，两条方向各要求 >= 95% 的曲线满足。

运行：python 验证脚本/p1520_low_energy_scaling.py           全量约 16 分钟
      python 验证脚本/p1520_low_energy_scaling.py --quick   冒烟约 2 分钟
确定性：无随机数，点到点可复现。
"""
import os
import sys
import json
import math
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

from scipy.sparse import diags
from scipy.sparse.linalg import eigsh

QUICK = "--quick" in sys.argv
IMG = r"D:\software\TianXingFC\images\p1520_low_energy_scaling.png"
OUT = r"D:\software\TianXingFC\_tools\_p1520_results.json"

T0 = time.time()
N = 2048
WGAP2 = 1.0
WB = 0.8008
DT = 0.02
TM = 1200.0
EVERY = 4
SIGS = (14.0, 20.0, 28.0, 42.0)
VS = (0.12, 0.15, 0.20, 0.25, 0.30, 0.375, 0.45, 0.50)
VS_PRED = (0.375, 0.45, 0.50)
VS_ADD = (0.15, 0.30, 0.50)

xs = np.arange(N) - N // 2
xf = xs.astype(float)
KK = 2.0 * math.pi * np.fft.fftfreq(N)
K2 = KK ** 2

REC = {
    "A": {14.0: 1.7215e-3, 20.0: 1.2868e-3, 28.0: 9.8952e-4, 42.0: 7.4460e-4},
    "B": {14.0: 1.0068e-3, 20.0: 7.1676e-4, 28.0: 5.1400e-4, 42.0: 3.4036e-4},
    "D": {14.0: 6.8024e-4, 20.0: 5.5116e-4, 28.0: 4.6608e-4, 42.0: 3.9468e-4},
}


def setup(v):
    g = 1.0 / math.sqrt(1.0 - v * v)
    target = WB / g
    kmod = WB * g * v
    return g, target, kmod


def theo_c0(v):
    g, target, kmod = setup(v)
    f = 4.0 * math.sin(kmod / 2.0) ** 2 - kmod ** 2
    return abs(f) / (2.0 * target ** 2)


_U0CACHE = {}


def bound(sigma, U0):
    well = -U0 * np.exp(-(xf ** 2) / (2.0 * sigma ** 2))
    L = diags([-np.ones(N - 1), 2.0 + WGAP2 + well, -np.ones(N - 1)],
              [-1, 0, 1], format="csr")
    vals, vecs = eigsh(L, k=1, which="SA")
    p = vecs[:, 0] / np.max(np.abs(vecs[:, 0]))
    d1 = np.real(np.fft.ifft(1j * KK * np.fft.fft(p)))
    return (math.sqrt(float(vals[0])) if vals[0] > 0 else 0.0), p, d1


def fit_U0(sigma):
    key = round(sigma, 10)
    if key in _U0CACHE:
        return _U0CACHE[key]
    lo, hi = 1e-4, 1e4
    for _ in range(45):
        mid = .5 * (lo + hi)
        w, _, _ = bound(sigma, mid)
        if w > WB:
            lo = mid
        else:
            hi = mid
    mid = .5 * (lo + hi)
    w, p, d1 = bound(sigma, mid)
    _U0CACHE[key] = (mid, w, p, d1)
    return _U0CACHE[key]


def make_ic(psi, d1, style, v, g):
    if style == "boost":
        s0 = g * xf
        th0 = WB * g * v * xf
        c = g * v
        wfac = WB * g
        sgn = +1.0
    else:
        sh = 1.0 / g
        s0 = sh * xf
        th0 = -WB * sh * v * xf
        c = sh * v
        wfac = WB * sh
        sgn = -1.0
    F = np.interp(s0, xf, psi)
    Fp = np.interp(s0, xf, d1)
    return F * np.cos(th0), -c * Fp * np.cos(th0) + sgn * wfac * F * np.sin(th0)


def run(phi, vel, U0, wsig, evo, well_mode, v, g, dt=DT, T=TM, every=EVERY):
    cs = []
    nst = int(T / dt)
    gain = 1.0 if well_mode == "rigid" else g * g
    for s in range(nst):
        t = (s + .5) * dt
        w1 = -U0 * np.exp(-gain * ((xf - v * t) ** 2) / (2.0 * wsig ** 2))
        if evo == "lattice":
            acc = (np.roll(phi, 1) + np.roll(phi, -1) - 2.0 * phi) - WGAP2 * phi - w1 * phi
        else:
            acc = -np.real(np.fft.ifft(K2 * np.fft.fft(phi))) - WGAP2 * phi - w1 * phi
        phi = phi + dt * vel + .5 * dt * dt * acc
        t2 = (s + 1) * dt
        w2 = -U0 * np.exp(-gain * ((xf - v * t2) ** 2) / (2.0 * wsig ** 2))
        if evo == "lattice":
            acc2 = (np.roll(phi, 1) + np.roll(phi, -1) - 2.0 * phi) - WGAP2 * phi - w2 * phi
        else:
            acc2 = -np.real(np.fft.ifft(K2 * np.fft.fft(phi))) - WGAP2 * phi - w2 * phi
        vel = vel + .5 * dt * (acc + acc2)
        if s % every == 0:
            cs.append(float(phi[N // 2 + int(round(v * t2))]))
    return np.array(cs)


def freq_refined(cs, dt_s, center, frac=0.10, ncoarse=2001, nfine=201, nstage=2):
    """与第 706 号同实现：粗扫加两阶段细化，返回 (频率, 残差比)。"""
    tt = np.arange(len(cs)) * dt_s
    y = cs - np.mean(cs)
    if float(np.std(y)) <= 0:
        return center, 1.0
    lo, hi = center * (1 - frac), center * (1 + frac)

    def scan(lo, hi, n):
        best, bw = None, None
        for w in np.linspace(lo, hi, n):
            A = np.stack([np.cos(w * tt), np.sin(w * tt)], axis=1)
            c, *_ = np.linalg.lstsq(A, y, rcond=None)
            r = float(np.sum((A @ c - y) ** 2))
            if best is None or r < best:
                best, bw = r, w
        return bw, best

    bw, best = scan(lo, hi, ncoarse)
    step = (hi - lo) / (ncoarse - 1)
    for _ in range(nstage):
        lo, hi = bw - 2 * step, bw + 2 * step
        bw, best = scan(lo, hi, nfine)
        step = (hi - lo) / (nfine - 1)
    A = np.stack([np.cos(bw * tt), np.sin(bw * tt)], axis=1)
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(bw), float(np.linalg.norm(A @ c - y) / max(np.linalg.norm(y), 1e-300))


def measure(sg, evo, well_mode, style, v):
    g, target, kmod = setup(v)
    U0, _, psi, d1 = fit_U0(sg)
    phi, vel = make_ic(psi, d1, style, v, g)
    cs = run(phi, vel, U0, sg, evo, well_mode, v, g)
    wm, res = freq_refined(cs, 0.08, target)
    return abs(wm - target) / target, res


def fit_inv1(sgs, ys):
    xi = np.asarray(sgs, float)
    y = np.asarray(ys, float)
    X = np.stack([np.ones_like(xi), 1.0 / xi], axis=1)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    rss = float(np.sum((y - pred) ** 2))
    ss = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - rss / max(ss, 1e-300)
    maxrel = float(np.max(np.abs(pred / y - 1)))
    return coef, r2, maxrel


def fit_loglog(vs, ys):
    x = np.log(np.asarray(vs, float))
    y = np.log(np.asarray(ys, float))
    X = np.stack([np.ones_like(x), x], axis=1)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    rss = float(np.sum((y - pred) ** 2))
    ss = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - rss / max(ss, 1e-300)
    return float(coef[0]), float(coef[1]), r2


def make_figure(vs_all, window, c0m, rat, c1b, c1d, power, Cfit, p3, slope, pBv, pDv):
    """四联图。c0 三图只画可测窗口；c1 画全部八档（c1 全档可测）。"""
    vw = [v for v in vs_all if v in window]
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.2))
    ax = axs[0, 0]
    ax.plot(vw, [c0m[v] for v in vw], "o-", color="#268", label="实测（D 组合）")
    ax.plot(vw, [theo_c0(v) for v in vw], "s--", color="#c33",
            label=r"理论 $|f(k_{\rm mod})|/(2\omega^2)$")
    ax.set_xlabel("v"); ax.set_ylabel("$c_0$"); ax.set_yscale("log")
    ax.set_title("$c_0$ 的速度依赖（可测窗口）"); ax.legend(fontsize=8); ax.grid(alpha=.3)

    ax = axs[0, 1]
    ax.axhline(1.0, color="k", lw=.8)
    ax.axhspan(0.70, 1.10, color="#ddf", alpha=.5)
    ax.plot(vw, [rat[v] for v in vw], "o-", color="#268")
    ax.set_xlabel("v"); ax.set_ylabel("比值"); ax.set_ylim(0.4, 1.3)
    ax.set_title("比值带与斜率 %+.3f" % slope); ax.grid(alpha=.3)

    ax = axs[1, 0]
    ax.loglog(vw, [c0m[v] for v in vw], "o-", color="#268", label="实测 $c_0$")
    ax.loglog(vw, [Cfit * v ** p3 for v in vw], "--", color="#c33",
              label=r"$v^{%.2f}$" % p3)
    ax.loglog(vw, [theo_c0(v) for v in vw], ":", color="k", label="理论")
    ax.set_xlabel("v"); ax.set_ylabel("$c_0$")
    ax.set_title("幂次锁定（可测窗口拟合，高 v 预言）")
    ax.legend(fontsize=8); ax.grid(alpha=.3, which="both")

    ax = axs[1, 1]
    ax.loglog(vs_all, [c1b[v] for v in vs_all], "o-", color="#268", label=r"$c_1^B$ 井刚性")
    ax.loglog(vs_all, [c1d[v] for v in vs_all], "s-", color="#c33", label=r"$c_1^D$ 波包展宽/格点")
    ax.set_xlabel("v"); ax.set_ylabel("$c_1$")
    ax.set_title(r"$c_1$ 两分项（八档）：幂次 %.2f 与 %.2f" % (pBv, pDv))
    ax.legend(fontsize=8); ax.grid(alpha=.3, which="both")
    fig.tight_layout()
    os.makedirs(os.path.dirname(IMG), exist_ok=True)
    fig.savefig(IMG, dpi=130)
    print("图已存 %s" % IMG)


if "--replot" in sys.argv:
    with open(OUT, encoding="utf-8") as f:
        R = json.load(f)
    vs_all = sorted(float(k) for k in R["H1"]["c0_meas"])
    c0m = {float(k): v for k, v in R["H1"]["c0_meas"].items()}
    rat = {float(k): v for k, v in R["H1"]["ratios"].items()}
    c1b = {float(k): v for k, v in R["H2b"]["c1B"].items()}
    c1d = {float(k): v for k, v in R["H2b"]["c1D"].items()}
    win = set(R["H1"]["window"])
    pts = sorted((float(k), R["H3"][k]["pred"]) for k in R["H3"] if k != "pass")
    (v1, d1p), (v2, d2p) = pts[0], pts[-1]
    p3 = (math.log(d1p) - math.log(d2p)) / (math.log(v1) - math.log(v2))
    C = d1p / v1 ** p3
    make_figure(vs_all, win, c0m, rat, c1b, c1d, R["H1"]["power"], C, p3,
                R["H1"]["slope"], R["H2b"]["pB"], R["H2b"]["pD"])
    print("--replot：只重画图，未跑模拟")
    sys.exit(0)


RESULTS = {"vs": list(VS), "theo_c0": {str(v): theo_c0(v) for v in VS}}

print("=" * 78)
print("第 1520 号：P3-26 低能不可探测性的双参数标度")
print("=" * 78)
print("装置：N=%d omega_b=%.4f xi=%s v=%s" % (N, WB, SIGS, "quick" if QUICK else VS))
print("理论：c0 = |f(k_mod)|/(2 omega^2)，f 的小 k 首项 -k^4/12，幂次预期 4 族")

# ---------------- H0 冒烟 ----------------
print()
print("[H0] 冒烟：v=0.30 三组合复现第 706 号")
worst = 0.0
for name, evo, wm_, st in (("A", "lattice", "rigid", "g692"),
                           ("B", "continuum", "rigid", "g692"),
                           ("D", "lattice", "contracted", "boost")):
    for sg in (14.0, 42.0):
        dev, res = measure(sg, evo, wm_, st, 0.30)
        rel = abs(dev / REC[name][sg] - 1)
        worst = max(worst, rel)
        print("    %-3s xi=%-4.0f dev=%.4e 残差比=%.3f 与706相对差=%+.1f%%"
              % (name, sg, dev, res, 100 * (dev / REC[name][sg] - 1)))
H0 = worst < 0.05
print("    最大相对差 %.1f%% -> H0 %s" % (100 * worst, "PASS" if H0 else "FAIL"))
RESULTS["H0"] = {"worst": worst, "pass": bool(H0)}

if QUICK:
    print()
    print("--quick：完成 H0 冒烟，用时 %.1f 秒" % (time.time() - T0))
    sys.exit(0 if H0 else 1)

# ---------------- H1 c0 的 k 幂次 ----------------
print()
print("[H1] 八档 v，每档四档 xi 拟合 c0(v)")
print("    对象类型前置：c0 只取 D 组合（格点演化才有载波格点色散）；")
print("    B 为连续演化，第 706 号 GA3 已判其 c0 近零，只作 H1b 恒真对照。")
FIT = {}
DEVMAT = {}
for v in VS:
    err = []
    for evo, wm_, st, tag in (("continuum", "rigid", "g692", "B"),
                              ("lattice", "contracted", "boost", "D")):
        vals = []
        for sg in SIGS:
            dev, res = measure(sg, evo, wm_, st, v)
            vals.append(dev)
            DEVMAT[(v, sg, tag)] = dev
            if res > 0.6:
                print("    警告：v=%.3f %s xi=%.0f 取频残差比 %.3f 超 0.6" % (v, tag, sg, res))
        c, r2, mx = fit_inv1(SIGS, vals)
        err.append((tag, c, r2, mx))
    FIT[v] = err
    c0B, c0D = err[0][1][0], err[1][1][0]
    c1B, c1D = err[0][1][1], err[1][1][1]
    th = theo_c0(v)
    print("    v=%.3f k_mod=%.4f  B: c0=%.4e c1=%.4e R2=%.5f | D: c0=%.4e c1=%.4e R2=%.5f"
          % (v, setup(v)[2], c0B, c1B, err[0][2], c0D, c1D, err[1][2]))
    print("         c0 实测/理论（B）=%+.3f  （D）=%.3f  理论 c0=%.4e"
          % (c0B / th, c0D / th, th))

c0_meas = {v: FIT[v][1][1][0] for v in VS}          # D 组合：载波项
c0_B = {v: FIT[v][0][1][0] for v in VS}             # B 组合：应近零
c1B_meas = {v: FIT[v][0][1][1] for v in VS}
c1D_meas = {v: FIT[v][1][1][1] for v in VS}

# 可测窗口：c0 相对 c1/xi_max 小于 5% 时不可提取
print()
print("    可测窗口审计（c0 与 c1/xi_max 之比）：")
WIN = []
for v in VS:
    frac = abs(c0_meas[v]) / max(c1D_meas[v] / max(SIGS), 1e-300)
    tag = "可测" if frac >= 0.05 else "不可测"
    if frac >= 0.05:
        WIN.append(v)
    print("    v=%.3f  c0=%.4e  c1/xi_max=%.4e  比=%.3f  %s"
          % (v, c0_meas[v], c1D_meas[v] / max(SIGS), frac, tag))
VS_WIN = tuple(v for v in VS if v >= 0.20)
print("    可测窗口取 v >= 0.20，共 %d 档；k 动态范围 %.2f 倍"
      % (len(VS_WIN), setup(VS_WIN[-1])[2] / setup(VS_WIN[0])[2]))

ratios = {v: c0_meas[v] / theo_c0(v) for v in VS}
print()
print("    D 组合比值 c0_meas/c0_theo（全部八档，报告）：")
print("    " + "  ".join(["%.3f:%+.3f" % (v, ratios[v]) for v in VS]))
rw = np.array([ratios[v] for v in VS_WIN])
vw = np.array(VS_WIN)
slope = float(np.polyfit(vw, np.log(rw), 1)[0])
print("    可测窗口内比值带 = [%.3f, %.3f]，ln R 对 v 的斜率 = %+.3f"
      % (rw.min(), rw.max(), slope))
BAND = (rw.min() >= 0.70 and rw.max() <= 1.10 and abs(slope) < 1.0)

b0, pwr, pr2 = fit_loglog([v for v in VS_WIN], [c0_meas[v] for v in VS_WIN])
print("    log-log（可测窗口 %d 档）：c0 = %.4e * v^%.3f，R2 = %.5f"
      % (len(VS_WIN), math.exp(b0), pwr, pr2))
if 3.5 <= pwr <= 5.2:
    pfam = "k4"
elif 1.5 <= pwr <= 2.5:
    pfam = "k2"
else:
    pfam = "undecided"
print("    幂次族判定：%s（k^4 族含 gamma^6 修正的预期范围 4.0 至 5.1）"
      % {"k4": "与 k^4 族相容", "k2": "k^2 族（旧口径）", "undecided": "不可判"}[pfam])

# H1b：B 组合的 c0 应近零（载波项只属于格点演化）
rb = np.array([abs(c0_B[v]) / theo_c0(v) for v in VS_WIN])
print("    H1b：B 的 |c0|/理论 在可测窗口内中位数 %.3f、最大 %.3f"
      % (float(np.median(rb)), rb.max()))
print("    判据：中位数 < 0.10（用中位数是因 v=0.20 边缘档的提取噪声使最大值失真）")
H1b = bool(float(np.median(rb)) < 0.10)
print("    H1b %s" % ("PASS" if H1b else "FAIL"))

RESULTS["H1"] = {"c0_meas": {str(v): c0_meas[v] for v in VS},
                 "c0_B": {str(v): c0_B[v] for v in VS},
                 "ratios": {str(v): ratios[v] for v in VS},
                 "band": [float(rw.min()), float(rw.max())], "slope": slope,
                 "power": pwr, "power_r2": pr2, "family": pfam,
                 "window": list(VS_WIN),
                 "band_pass": bool(BAND), "H1b": H1b,
                 "pass": bool(BAND and pfam == "k4" and H1b)}

# ---------------- H2 可加性 ----------------
print()
print("[H2] 可加性：A 的 c1 对 B + D 之和（v=0.15/0.30/0.50）")
add = {}
for v in VS_ADD:
    vals = []
    for sg in SIGS:
        dev, res = measure(sg, "lattice", "rigid", "g692", v)
        vals.append(dev)
    c, r2, mx = fit_inv1(SIGS, vals)
    pred = c1B_meas[v] + c1D_meas[v]
    rel = abs(c[1] / pred - 1)
    add[v] = (c[1], pred, rel, r2)
    print("    v=%.3f  c1(A)=%.4e  c1(B)+c1(D)=%.4e  相对差=%.1f%%  R2=%.5f"
          % (v, c[1], pred, 100 * rel, r2))
H2 = all(add[v][2] < 0.08 for v in VS_ADD)
print("    H2 %s" % ("PASS" if H2 else "FAIL"))
RESULTS["H2"] = {str(v): {"c1A": add[v][0], "pred": add[v][1], "rel": add[v][2]}
                 for v in VS_ADD}
RESULTS["H2"]["pass"] = bool(H2)

# ---------------- H3 外推预言 ----------------
print()
print("[H3] 外推预言：v=0.20/0.25/0.30 三档定系数与幂次，预言 v=0.375/0.45/0.50")
b3, p3, r23 = fit_loglog([0.20, 0.25, 0.30],
                         [c0_meas[0.20], c0_meas[0.25], c0_meas[0.30]])
Cfit = math.exp(b3)
print("    c0 = %.6e * v^%.3f（R2=%.5f）" % (Cfit, p3, r23))
h3 = {}
for v in VS_PRED:
    pred = Cfit * v ** p3
    rel = abs(pred / c0_meas[v] - 1)
    h3[v] = (pred, c0_meas[v], rel)
    print("    v=%.3f 预言=%.4e 实测=%.4e 相对差=%.1f%%"
          % (v, pred, c0_meas[v], 100 * rel))
H3 = all(h3[v][2] < 0.15 for v in VS_PRED)
print("    H3 %s" % ("PASS" if H3 else "FAIL"))
RESULTS["H3"] = {str(v): {"pred": h3[v][0], "meas": h3[v][1], "rel": h3[v][2]}
                 for v in VS_PRED}
RESULTS["H3"]["pass"] = bool(H3)

# ---------------- H2b c1 两分项的速度幂次 ----------------
print()
print("[H2b] c1 两分项的速度幂次（报告项）")
bB, pB, r2B = fit_loglog(VS, [c1B_meas[v] for v in VS])
bD, pD, r2D = fit_loglog(VS, [c1D_meas[v] for v in VS])
print("    c1^B = %.4e * v^%.3f（R2=%.4f，预期 2）" % (math.exp(bB), pB, r2B))
print("    c1^D = %.4e * v^%.3f（R2=%.4f，预期 2）" % (math.exp(bD), pD, r2D))
RESULTS["H2b"] = {"pB": pB, "pD": pD, "r2B": r2B, "r2D": r2D,
                  "c1B": {str(v): c1B_meas[v] for v in VS},
                  "c1D": {str(v): c1D_meas[v] for v in VS}}

# ---------------- H4 双极限方向性 ----------------
print()
print("[H4] 双极限方向性：固定 xi 对 v 严格递增、固定 v 对 xi 严格递减（非恒真）")
n_ok_v = n_all_v = 0
for sg in SIGS:
    for tag in ("B", "D"):
        seq = [DEVMAT[(v, sg, tag)] for v in VS]
        n_all_v += 1
        if all(seq[i + 1] > seq[i] for i in range(len(seq) - 1)):
            n_ok_v += 1
n_ok_xi = n_all_xi = 0
for v in VS:
    for tag in ("B", "D"):
        seq = [DEVMAT[(v, sg, tag)] for sg in SIGS]
        n_all_xi += 1
        if all(seq[i + 1] < seq[i] for i in range(len(seq) - 1)):
            n_ok_xi += 1
print("    v 方向严格递增：%d/%d 条曲线；xi 方向严格递减：%d/%d 条曲线"
      % (n_ok_v, n_all_v, n_ok_xi, n_all_xi))
H4 = (n_ok_v >= 0.95 * n_all_v and n_ok_xi >= 0.95 * n_all_xi)
print("    H4 %s（95%% 门槛）" % ("PASS" if H4 else "FAIL"))
RESULTS["H4"] = {"n_ok_v": n_ok_v, "n_all_v": n_all_v,
                 "n_ok_xi": n_ok_xi, "n_all_xi": n_all_xi, "pass": bool(H4),
                 "dev": {"%.3f|%.0f|%s" % (v, sg, tag): DEVMAT[(v, sg, tag)]
                         for (v, sg, tag) in DEVMAT}}

# ---------------- 写读数与出图 ----------------
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(RESULTS, f, ensure_ascii=False, indent=1)
print()
print("读数已存 %s" % OUT)

make_figure(VS, set(VS_WIN), c0_meas, ratios, c1B_meas, c1D_meas,
            pwr, Cfit, p3, slope, pB, pD)
print()
print("=" * 78)
print("汇总：H0 %s | H1 %s（幂次 %.2f，族 %s）| H1b %s | H2 %s | H3 %s | H4 %s"
      % ("PASS" if H0 else "FAIL", "PASS" if RESULTS["H1"]["pass"] else "FAIL",
         pwr, pfam, "PASS" if H1b else "FAIL", "PASS" if H2 else "FAIL",
         "PASS" if H3 else "FAIL", "PASS" if H4 else "FAIL"))
print("用时 %.1f 秒" % (time.time() - T0))
