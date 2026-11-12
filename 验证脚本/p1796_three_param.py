# -*- coding: utf-8 -*-
"""第 1796 号：低能不可探测极限的三参数精确化。

对象：B 组合（连续演化 + 刚性井 + g692 初值）的 dev(v, xi) 的 xi^-2 项。
恒真对照：D 组合（格点演化 + 收缩井 + boost 初值）——它的 xi 依赖来自波包
展宽，不应有刚性失配的 xi^-2 结构。
理论期望：第 706 号 GA4 报总 dev 的 c2 显著性 1.5 sigma（不显著），但 B 单独
26 sigma（井刚性项有未纳入的高阶结构）。本轮把它展开。
"""

import json
import math
import sys
import time

import numpy as np

from scipy.sparse import diags
from scipy.sparse.linalg import eigsh

QUICK = "--quick" in sys.argv
OUT = r"D:\software\TianXingFC\_tools\_p1796_results.json"

T0 = time.time()
N = 2048
WGAP2 = 1.0
WB = 0.8008
DT = 0.02
TM = 1200.0
EVERY = 4
SIGS = (14.0, 20.0, 28.0, 42.0)
VS = (0.20, 0.30, 0.375, 0.50)

xs = np.arange(N) - N // 2
xf = xs.astype(float)
KK = 2.0 * math.pi * np.fft.fftfreq(N)
K2 = KK ** 2


def setup(v):
    g = 1.0 / math.sqrt(1.0 - v * v)
    target = WB / g
    kmod = WB * g * v
    return g, target, kmod


def bound(sigma, U0):
    well = -U0 * np.exp(-(xf ** 2) / (2.0 * sigma ** 2))
    L = diags([-np.ones(N - 1), 2.0 + WGAP2 + well, -np.ones(N - 1)],
              [-1, 0, 1], format="csr")
    vals, vecs = eigsh(L, k=1, which="SA")
    p = vecs[:, 0] / np.max(np.abs(vecs[:, 0]))
    d1 = np.real(np.fft.ifft(1j * KK * np.fft.fft(p)))
    return (math.sqrt(float(vals[0])) if vals[0] > 0 else 0.0), p, d1


_U0CACHE = {}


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


def design(sigs, order):
    xi = np.asarray(sigs, float)
    return np.stack([xi ** (-k) for k in range(order)], axis=1)


def fit_poly(sigs, ys, order):
    X = design(sigs, order)
    y = np.asarray(ys, float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    rss = float(np.sum((y - pred) ** 2))
    ss = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - rss / max(ss, 1e-300)
    n, p = X.shape
    se = None
    if n > p:
        cov = np.linalg.inv(X.T @ X) * rss / (n - p)
        se = np.sqrt(np.diag(cov))
    return coef, r2, se, pred, y


def leave_one_out(sigs, ys, order):
    errs = []
    for i in range(len(sigs)):
        tr = [j for j in range(len(sigs)) if j != i]
        coef, *_ = np.linalg.lstsq(design([sigs[j] for j in tr], order), 
                                   np.asarray([ys[j] for j in tr], float), rcond=None)
        pred = float((design([sigs[i]], order) @ coef)[0])
        errs.append(abs(pred - ys[i]))
    return float(np.median(errs)), float(np.max(errs))


COMBOS = {
    "B": ("continuum", "rigid", "g692"),
    "D": ("lattice", "contracted", "boost"),
}

RESULTS = {"quick": QUICK, "combo": {}, "elapsed_s": 0.0}

# ---------------- 冒烟 ----------------
print("[S0] 冒烟：v=0.30, xi=14/42, B 与 D")
rec_ref = {"B": {14.0: 1.0068e-3, 42.0: 3.4036e-4},
           "D": {14.0: 6.8024e-4, 42.0: 3.9468e-4}}
worst = 0.0
for name, (evo, wm_, st) in COMBOS.items():
    for sg in (14.0, 42.0):
        dev, res = measure(sg, evo, wm_, st, 0.30)
        rel = abs(dev / rec_ref[name][sg] - 1)
        worst = max(worst, rel)
        print("    %s xi=%-4.0f dev=%.4e 残差比=%.3f 与1520记录差=%+.1f%%"
              % (name, sg, dev, res, 100 * rel))
S0 = worst < 0.05
print("    最大相对差 %.1f%% -> S0 %s" % (100 * worst, "PASS" if S0 else "FAIL"))
RESULTS["S0"] = {"worst": worst, "pass": bool(S0)}

if not S0:
    print("冒烟不过，终止。")
    json.dump(RESULTS, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    sys.exit(1)

if QUICK:
    RESULTS["elapsed_s"] = time.time() - T0
    json.dump(RESULTS, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("--quick 完成，用时 %.1f 秒" % (time.time() - T0))
    sys.exit(0)

# ---------------- T1/T1b：c2 显著性 ----------------
print()
print("[T1] 每档 v：两参数与三参数拟合，c2 的显著性（B 主判，D 恒真对照）")
DATA = {}
for name, (evo, wm_, st) in COMBOS.items():
    print("  组合 %s" % name)
    for v in VS:
        ys = []
        for sg in SIGS:
            dev, res = measure(sg, evo, wm_, st, v)
            ys.append(dev)
            print("    v=%.3f xi=%-4.0f dev=%.6e 残差比=%.3f" % (v, sg, dev, res))
        c2f, r2f, sef, predf, yv = fit_poly(SIGS, ys, 2)
        c3f, r23, se3, pred3, _ = fit_poly(SIGS, ys, 3)
        z3 = None
        if se3 is not None and se3[2] > 0:
            z3 = float(c3f[2] / se3[2])
        loo2 = leave_one_out(SIGS, ys, 2)
        loo3 = leave_one_out(SIGS, ys, 3)
        DATA[(name, v)] = {
            "ys": ys, "c2": float(c2f[1]), "r2_2": float(r2f),
            "c3": [float(x) for x in c3f], "r2_3": float(r23),
            "se3": [float(x) for x in se3] if se3 is not None else None,
            "z_c2": z3, "loo2": loo2, "loo3": loo3,
            "rss2": float(np.sum((predf - yv) ** 2)),
            "rss3": float(np.sum((pred3 - yv) ** 2)),
        }
        print("      两参数 c1=%.4e R2=%.5f LOO中位=%.3e"
              % (float(c2f[1]), float(r2f), loo2[0]))
        print("      三参数 c1=%.4e c2=%.4e z(c2)=%.2f R2=%.5f LOO中位=%.3e"
              % (float(c3f[1]), float(c3f[2]), (z3 if z3 is not None else float("nan")),
                 float(r23), loo3[0]))

# 判据汇总
zB = [DATA[("B", v)]["z_c2"] for v in VS]
zD = [DATA[("D", v)]["z_c2"] for v in VS]
T1 = all(z is not None and abs(z) > 5.0 for z in zB)
T1b = all(z is not None and abs(z) < 2.0 for z in zD)
print()
print("[T1] B 的 |z(c2)| 四档：%s -> %s（要求全部 >5）"
      % (["%.1f" % z for z in zB], "PASS" if T1 else "FAIL"))
print("[T1b] D 的 |z(c2)| 四档：%s -> %s（恒真对照，要求全部 <2）"
      % (["%.1f" % z for z in zD], "PASS" if T1b else "FAIL"))

# ---------------- T2/T2b：留一交叉检验 ----------------
print()
print("[T2] 留一交叉检验：三参数/两参数的 LOO 中位误差比")
rat = {"B": [], "D": []}
for name in ("B", "D"):
    for v in VS:
        d = DATA[(name, v)]
        r = d["loo3"][0] / max(d["loo2"][0], 1e-300)
        rat[name].append(r)
        print("    %s v=%.3f  两参数 %.3e  三参数 %.3e  比 %.3f"
              % (name, v, d["loo2"][0], d["loo3"][0], r))
medB = float(np.median(rat["B"]))
medD = float(np.median(rat["D"]))
T2 = medB <= 0.7
T2b = 0.8 <= medD <= 1.2
print("    B 中位比 %.3f -> %s（要求 <=0.7）" % (medB, "PASS" if T2 else "FAIL"))
print("    D 中位比 %.3f -> %s（恒真对照，要求 [0.8,1.2]）" % (medD, "PASS" if T2b else "FAIL"))

# ---------------- T3：c2 对 v 的幂次（报告） ----------------
c2v = [DATA[("B", v)]["c3"][2] for v in VS]
ok = all(c != 0 for c in c2v) and len(set(np.sign(c2v))) == 1
if ok:
    x = np.log(VS)
    y = np.log(np.abs(c2v))
    A = np.stack([np.ones_like(x), x], axis=1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    p2, a2 = float(coef[1]), float(coef[0])
    print()
    print("[T3] B 的 c2 对 v 的幂次 %.3f（同号成立=%s）" % (p2, ok))
else:
    p2 = None
    print()
    print("[T3] B 的 c2 变号，幂次不拟。")

# ---------------- 写读数 ----------------
RESULTS["combo"] = {
    "%s_v%.3f" % (name, v): {k: (list(map(float, vv)) if isinstance(vv, tuple)
                                 else vv) for k, vv in d.items()
                             if k != "ys"}
    for (name, v), d in DATA.items()
}
RESULTS["raw"] = {"%s_v%.3f" % (n, v): d["ys"] for (n, v), d in DATA.items()}
RESULTS["criteria"] = {"S0": bool(S0), "T1": bool(T1), "T1b": bool(T1b),
                       "T2": bool(T2), "T2b": bool(T2b),
                       "zB": zB, "zD": zD, "medB": medB, "medD": medD,
                       "power_c2": p2}
RESULTS["elapsed_s"] = time.time() - T0
json.dump(RESULTS, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print()
print("总用时 %.1f 秒；读数写入 %s" % (time.time() - T0, OUT))
