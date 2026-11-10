# -*- coding: utf-8 -*-
"""
第 1530 号：c0 系数亏损的归因——三参数吸收量与理论缺口的两分

背景
----
第 1520 号锁定 c0 的 k 幂次为 4.94（k^4 族），但可测窗口内的比值只到
0.726 至 0.879，即 c0 的系统性亏损 12% 至 27%，当时只用「两参数拟合吸收
xi^-2 项」作定性归因。第 705 号边界声明里另有一个 17% 的空白（实测对理论
的比值 0.83），候选是 gamma 收缩对 k 分布的修正与谱加权细节，未定位。
本轮把这两条候选做成可判的差额。

理论期望（写判据之前先立）
--------------------------
真形式取三参数 y = c0 + c1/xi + c2/xi^2。用两参数 (1, 1/xi) 拟合四档 xi 时，
最小二乘的线性性质给出吸收关系

    a0 = c0 + c2 * alpha,

其中 alpha 是 1/xi^2 对 (1, 1/xi) 的最小二乘截距，四档 xi 固定时为常数。
本装置的 xi 取 (14, 20, 28, 42)，alpha 为负（约 -2e-3）。

故两条候选可分成一个可判的差额：若真值 c0 等于理论 |f(k_mod)|/(2 omega^2)，
则两参数读数应为 a0_pred = c0_theo + c2 * alpha。实测两参数读数与 a0_pred
之差 g = c0_meas - a0_pred 就是「拟合形式吸收不了、只能归给理论式缺口」的量。

符号上要先看清：alpha 为负，故 c2 > 0 时吸收使两参数读数低于理论值，与观测
（读数低于理论）同向，吸收可解释亏损；c2 < 0 时吸收使读数高于理论值，与观测
反向，亏损只能来自理论式与真实 <f> 的差。

判据
----
K0 冒烟：v = 0.30，四档 xi，复现第 1520 号的 D 组合 c0 = 2.5186e-4（< 5%）。
K1 主判据（吸收与缺口的二分）：六档可测窗口 v，逐档算 g = c0_meas - a0_pred。
   判据带 |g| / c0_meas < 5% 判「吸收归因闭合」；否则判「吸收不足，剩余为
   理论式缺口」，并报 g / c0_theo。本判据用理论 c0_theo，不用三参数 c0_meas，
   以免退化为线性代数恒等式（恒真检验）。
K2 c2 的显著性：六档中 c2 超过 2 sigma 的档数 >= 4 判显著，并报符号一致性。
K3 跨装置一致性（报告项）：三参数 c0 / c0_theo 的带，与第 705 号 0.83 对照。

运行：python 验证脚本/p1530_c0_deficit_attribution.py（确定性，约 2.5 分钟）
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

IMG = r"D:\software\TianXingFC\images\p1530_c0_deficit_attribution.png"
OUT = r"D:\software\TianXingFC\_tools\_p1530_results.json"

T0 = time.time()
N = 2048
WGAP2 = 1.0
WB = 0.8008
DT = 0.02
TM = 1200.0
EVERY = 4
SIGS = (14.0, 20.0, 28.0, 42.0)
VS = (0.20, 0.25, 0.30, 0.375, 0.45, 0.50)

xs = np.arange(N) - N // 2
xf = xs.astype(float)
KK = 2.0 * math.pi * np.fft.fftfreq(N)
K2 = KK ** 2

REC_1520 = {0.20: 3.5070e-05, 0.25: 9.2223e-05, 0.30: 2.5186e-04,
            0.375: 7.2029e-04, 0.45: 1.8014e-03, 0.50: 3.1951e-03}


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


def measure(sg, v):
    """只跑 D 组合：格点演化 + 收缩井 + boost 初值。"""
    g, target, kmod = setup(v)
    U0, _, psi, d1 = fit_U0(sg)
    phi, vel = make_ic(psi, d1, "boost", v, g)
    cs = run(phi, vel, U0, sg, "lattice", "contracted", v, g)
    wm, res = freq_refined(cs, 0.08, target)
    return abs(wm - target) / target, res


def fit_form(sgs, ys, kind):
    xi = np.asarray(sgs, float)
    y = np.asarray(ys, float)
    if kind == "inv1":
        X = np.stack([np.ones_like(xi), 1.0 / xi], axis=1)
    else:
        X = np.stack([np.ones_like(xi), 1.0 / xi, 1.0 / xi ** 2], axis=1)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    rss = float(np.sum((y - pred) ** 2))
    ss = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - rss / max(ss, 1e-300)
    dof = max(len(y) - X.shape[1], 1)
    cov = (rss / dof) * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return coef, se, r2


# alpha：1/xi^2 对 (1, 1/xi) 的最小二乘截距
_x = np.array([1.0 / s for s in SIGS])
_A = np.stack([np.ones_like(_x), _x], axis=1)
_ab, *_ = np.linalg.lstsq(_A, _x ** 2, rcond=None)
ALPHA, BETA = float(_ab[0]), float(_ab[1])

print("=" * 78)
print("第 1530 号：c0 系数亏损的归因（三参数吸收量对理论缺口）")
print("=" * 78)
print("吸收系数 alpha = %+.6e，beta = %+.6e（xi=%s 四档，1/xi^2 的投影截距与斜率）"
      % (ALPHA, BETA, SIGS))
print("  理论：两参数读数 a0 = c0 + c2*alpha；alpha 为负，故 c2>0 使读数偏低（可解释亏损）")

# ---------------- K0 冒烟 ----------------
print()
print("[K0] 冒烟：v=0.30 四档 xi，复现第 1520 号 D 组合")
vals0 = []
for sg in SIGS:
    dev, res = measure(sg, 0.30)
    vals0.append(dev)
    print("    xi=%-4.0f dev=%.4e 残差比=%.3f" % (sg, dev, res))
c2p, s2p, r22 = fit_form(SIGS, vals0, "inv1")
print("    两参数 c0=%.4e（第 1520 号记录 2.5186e-04，相对差 %+.2f%%）"
      % (c2p[0], 100 * (c2p[0] / REC_1520[0.30] - 1)))
K0 = abs(c2p[0] / REC_1520[0.30] - 1) < 0.05
print("    K0 %s" % ("PASS" if K0 else "FAIL"))
RESULTS = {"alpha": ALPHA, "beta": BETA, "K0": bool(K0)}

# ---------------- K1 与 K2 ----------------
print()
print("[K1] 六档可测窗口：三参数拟合、吸收预言与实测两参数读数的差额")
rows = {}
n_sig = 0
signs = []
for v in VS:
    vals = []
    for sg in SIGS:
        dev, res = measure(sg, v)
        vals.append(dev)
        if res > 0.6:
            print("    警告：v=%.3f xi=%.0f 取频残差比 %.3f 超 0.6" % (v, sg, res))
    c2, se2, r22 = fit_form(SIGS, vals, "inv1")
    c3, se3, r23 = fit_form(SIGS, vals, "inv2")
    th = theo_c0(v)
    a0_pred = th + c3[2] * ALPHA          # 若真值等于理论值，两参数读数应在此
    g = c2[0] - a0_pred                  # 吸收解释不了的部分
    z = abs(c3[2]) / max(se3[2], 1e-300)
    if z >= 2.0:
        n_sig += 1
    signs.append(1 if c3[2] > 0 else -1)
    rows[v] = {"c0_2": float(c2[0]), "c1_2": float(c2[1]),
               "c0_3": float(c3[0]), "c1_3": float(c3[1]), "c2_3": float(c3[2]),
               "se_c2": float(se3[2]), "z": float(z),
               "theo": float(th), "a0_pred": float(a0_pred), "gap": float(g),
               "gap_rel": float(g / c2[0]), "r2_2": float(r22), "r2_3": float(r23)}
    print("    v=%.3f  c0(2)=%.4e  c0(3)=%.4e  c2=%+.3e (%.1fσ)  理论=%.4e"
          % (v, c2[0], c3[0], c3[2], z, th))
    print("         a0_pred=%.4e  g=c0(2)-a0_pred=%+.4e  g/c0(2)=%+.1f%%  比值(3)=%.3f"
          % (a0_pred, g, 100 * g / c2[0], c3[0] / th))

gaps = np.array([rows[v]["gap_rel"] for v in VS])
c0r3 = np.array([rows[v]["c0_3"] / rows[v]["theo"] for v in VS])
c0r2 = np.array([rows[v]["c0_2"] / rows[v]["theo"] for v in VS])
print()
print("    两参数比值(2) 带 = [%.3f, %.3f]；三参数比值(3) 带 = [%.3f, %.3f]"
      % (c0r2.min(), c0r2.max(), c0r3.min(), c0r3.max()))
print("    缺口 g/c0(2) 带 = [%+.1f%%, %+.1f%%]（判据带 ±5%%）"
      % (100 * gaps.min(), 100 * gaps.max()))
K1 = bool(np.all(np.abs(gaps) < 0.05))
print("    K1 %s：%s" % ("PASS" if K1 else "FAIL",
                        "吸收归因闭合" if K1 else "吸收不足，剩余判为理论式缺口"))
print("    K2：c2 显著档数 %d/6，符号 %s"
      % (n_sig, "一致为正" if all(s > 0 for s in signs) else
         ("一致为负" if all(s < 0 for s in signs) else "不一致")))
K2 = bool(n_sig >= 4)
print("    K2 %s" % ("PASS" if K2 else "FAIL"))
RESULTS["K1"] = {"rows": {str(v): rows[v] for v in VS}, "pass": K1,
                 "ratio2": [float(c0r2.min()), float(c0r2.max())],
                 "ratio3": [float(c0r3.min()), float(c0r3.max())]}
RESULTS["K2"] = {"n_sig": n_sig, "signs": signs, "pass": K2}

# ---------------- K3 跨装置一致性 ----------------
print()
print("[K3] 跨装置一致性（报告项）：三参数比值 c0(3)/理论 与第 705 号的 0.83 对照")
print("    三参数比值带 = [%.3f, %.3f]，均值 %.3f；第 705 号实测/预测 0.83（FA2 高估 17%%）"
      % (c0r3.min(), c0r3.max(), float(np.mean(c0r3))))
RESULTS["K3"] = {"mean": float(np.mean(c0r3)),
                 "band": [float(c0r3.min()), float(c0r3.max())]}

# ---------------- 图 ----------------
fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.3))
vv = np.array(VS)
ax = axs[0]
ax.semilogy(vv, [rows[v]["theo"] for v in VS], "s--", color="#c33", label="理论")
ax.semilogy(vv, [rows[v]["c0_2"] for v in VS], "o-", color="#268", label="两参数 $c_0$")
ax.semilogy(vv, [rows[v]["c0_3"] for v in VS], "^:", color="#2a7", label="三参数 $c_0$")
ax.set_xlabel("v"); ax.set_ylabel("$c_0$"); ax.set_title("$c_0$ 的两种拟合")
ax.legend(fontsize=8); ax.grid(alpha=.3, which="both")

ax = axs[1]
ax.axhline(0, color="k", lw=.8)
ax.axhspan(-0.05, 0.05, color="#ddf", alpha=.5)
ax.plot(vv, 100 * gaps, "o-", color="#268")
ax.set_xlabel("v"); ax.set_ylabel("缺口 / $c_0^{(2)}$（%）")
ax.set_title("吸收解释不了的差额 $g$"); ax.grid(alpha=.3)

ax = axs[2]
ax.axhline(0, color="k", lw=.8)
for v in VS:
    ax.errorbar(v, rows[v]["c2_3"], yerr=rows[v]["se_c2"], fmt="o", color="#268", capsize=3)
ax.set_xlabel("v"); ax.set_ylabel("$c_2$")
ax.set_title("三参数 $c_2$ 与 $1\\sigma$ 误差棒"); ax.grid(alpha=.3)
fig.tight_layout()
os.makedirs(os.path.dirname(IMG), exist_ok=True)
fig.savefig(IMG, dpi=130)
print()
print("图已存 %s" % IMG)

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(RESULTS, f, ensure_ascii=False, indent=1)
print("读数已存 %s" % OUT)
print()
print("=" * 78)
print("汇总：K0 %s | K1 %s | K2 %s（c2 显著 %d/6，%s）"
      % ("PASS" if K0 else "FAIL", "PASS" if K1 else "FAIL",
         "PASS" if K2 else "FAIL", n_sig,
         "一致为正" if all(s > 0 for s in signs) else
         ("一致为负" if all(s < 0 for s in signs) else "不一致")))
print("用时 %.1f 秒" % (time.time() - T0))
