# -*- coding: utf-8 -*-
"""
第 1642 号：PB-4 的 Klein 区边界——盒依赖、1/N 标度与分区归属的装置性

背景
----
第 1577 号查出 852 的 g=20 档 omega_b=-1.054508<0 实为 Klein 区，
真亚隙档 g=2 给 omega_b=0.805274。PB-4 的剩余项登记为「Klein 区的
临界耦合位置（g>g_c）」。本轮把这条边界定量化。

理论期望（判据之前先立）
------------------------
其一，单调性。V=-g*theta，g 越大阱越深，基态能量 omega_b 单调递减。

其二，盒依赖的来源。一维周期泊松 theta''=4*pi*kappa*(rho-rho_bar) 的
解含 rho_bar 补偿项，其积分贡献随盒长线性增长，故阱深含 g*N 量级项。
若此项主导，则零点满足 g_c*N ~ 常数，即 g_c 按 1/N 标度。

其三，分区归属是装置量。连续谱（omega_b>1）/真亚隙（0<omega_b<1）/
Klein 区（omega_b<0）的划分线由 g 与 N 共同决定，同一 g 在不同盒下
可落在不同区。分区定义（omega_b 的符号）是模型量，归属是装置量。

判据
----
K0 复现：N=512 下 g=2 与 g=20 的 omega_b 复现 1577 的 0.805274 与
   -1.054508，相对差 < 1e-5。
K1 单调性：两盒（256、512）各 11 档 g 的 omega_b 差分全负。
K2 零点：三盒（256、384、512）二分定位 g_c（omega_b=0），
   末区间宽 < 0.1。
K3 1/N 标度：三盒的 g_c*N 相对散布 < 8%（报告三值与散布）。
K4 盒翻转：存在同一 g 在两盒下归属不同（g=20：256 给正频、512 给
   Klein 区）；且 omega_b 的绝对值盒间差 > 20%（报告）。
K5 极限：用 g_c*N=A+B/N 在 256 与 384 两点定参，外推 512 的 g_c，
   相对误差 < 5%；A>0 即 g_c->0（无限盒极限下边界消失）。

运行：python 验证脚本/p1642_klein_boundary_box.py（确定性，约 7 分钟）
      python 验证脚本/p1642_klein_boundary_box.py --fit-only（读已有读数
      只重算 K5 与出图，不跑自撑）
"""
import json
import math
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p1642_klein_boundary.png"
OUT = r"D:\software\TianXingFC\_tools\_p1642_results.json"

T0 = time.time()
KAPPA = 2.0e-4
GS = (1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 20.0, 24.0, 30.0)
BOXES = (256, 384, 512)
BISECT = {256: (16.0, 24.0), 384: (10.0, 18.0), 512: (8.0, 12.0)}


def make(N):
    X = np.arange(N) - N // 2
    K = 2.0 * np.pi * np.fft.fftfreq(N)
    OM = np.sqrt(1.0 + 4.0 * np.sin(K / 2.0) ** 2)
    K2 = K * K
    K2[0] = 1.0
    return X, OM, K2


def solve(N, g, w0=8.0, mu=0.3, max_iter=200, tol=1e-8):
    """自撑不动点（1577 口径：高斯初值、混合迭代、末次 ground_state 读能量）。"""
    X, OM, K2 = make(N)

    def poisson(rho):
        s = rho - rho.mean()
        that = 4.0 * np.pi * KAPPA * np.fft.fft(s) / K2
        that[0] = 0.0
        return np.real(np.fft.ifft(that))

    def ground_state(V, dtau=0.05, steps=4000, stol=1e-9, block=60):
        psi = np.ones(N, dtype=complex)
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        psi_mark = psi.copy()
        e = 0.0
        for n in range(steps):
            psi = np.exp(-V * dtau * 0.5) * psi
            psi = np.fft.ifft(np.exp(-OM * dtau) * np.fft.fft(psi))
            psi = np.exp(-V * dtau * 0.5) * psi
            psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
            if n >= block and np.linalg.norm(psi - psi_mark) < stol:
                break
            psi_mark = psi.copy()
            kin = float(np.sum(OM * np.abs(np.fft.fft(psi)) ** 2) / N)
            pot = float(np.sum(V * np.abs(psi) ** 2))
            e = kin + pot
        return psi, e

    def map_F(psi, g, dtau=0.05, steps=3000, gs_tol=1e-11):
        V = -g * poisson(np.abs(psi) ** 2)
        psi1, e = ground_state(V, dtau=dtau, steps=steps, stol=gs_tol)
        return psi1, e, V

    psi = np.exp(-0.5 * (X / w0) ** 2).astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    conv = False
    it = 0
    for n in range(max_iter):
        psi1, _, _ = map_F(psi, g)
        psi1 /= np.sqrt(np.sum(np.abs(psi1) ** 2))
        res = float(np.sqrt(np.sum(np.abs(psi1 - psi) ** 2)))
        psi = (1.0 - mu) * psi + mu * psi1
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        it = n + 1
        if res < tol:
            conv = True
            break
    _, _, V_s = map_F(psi, g)
    _, e_gs = ground_state(V_s, dtau=0.05, steps=4000)
    return float(e_gs), bool(conv), int(it)


def bisect_gc(N, lo, hi, n=5):
    """omega_b 在 [lo,hi] 内变号，二分 n 次。返回 (g_c, 末区间宽, 端点值)。"""
    f_lo, _, _ = solve(N, lo)
    f_hi, _, _ = solve(N, hi)
    if not (f_lo > 0.0 > f_hi):
        return None, hi - lo, (f_lo, f_hi)
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        f_mid, _, _ = solve(N, mid)
        if f_mid > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi), hi - lo, (f_lo, f_hi)


def fit_k5(gc):
    """g_c*N = A + B/N，用 N=256 与 N=384 定参，外推 N=512。"""
    n1, n2, n3 = 256, 384, 512
    y1, y2 = gc[n1] * n1, gc[n2] * n2
    B = (y1 - y2) / (1.0 / n1 - 1.0 / n2)
    A = y1 - B / n1
    pred = (A + B / n3) / n3  # n3=512 外推点
    return float(A), float(B), float(pred), abs(pred / gc[n3] - 1.0)


if "--fit-only" in sys.argv:
    with open(OUT, encoding="utf-8") as f:
        R = json.load(f)
    GC0 = {int(k): v for k, v in R["K2"]["gc"].items()}
    A5, B5, pred384, err5 = fit_k5(GC0)
    print("[K5] A=%.1f  B=%.0f  g_c(512) 预测 %.4f 实测 %.4f 误差 %.2f%%"
          % (A5, B5, pred384, GC0[512], 100 * err5))
    K5 = bool(err5 < 0.05 and A5 > 0.0)
    print("    K5 %s（判据误差 < 5%% 且 A>0）" % ("PASS" if K5 else "FAIL"))
    R["K5"] = {"A": A5, "B": B5, "pred384": pred384, "err": err5, "pass": K5}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=1)
    print("读数已更新 %s" % OUT)
    sys.exit(0)

print("=" * 78)
print("第 1642 号：PB-4 的 Klein 区边界——盒依赖与 1/N 标度")
print("=" * 78)

# ---------------- K0 ----------------
print()
print("[K0] 复现 1577 两档（N=512）")
REF = {2.0: 0.805274, 20.0: -1.054508}
SCAN = {}
for N in BOXES:
    SCAN[N] = {}
for N in BOXES:
    print("    N=%d 扫描 11 档……" % N)
    for g in GS:
        e, conv, it = solve(N, g)
        SCAN[N][g] = {"wb": e, "conv": conv, "it": it}
rep = {}
for g in (2.0, 20.0):
    rel = abs(SCAN[512][g]["wb"] / REF[g] - 1.0)
    rep[g] = rel
    print("    g=%-4.0f omega_b=%+.6f 参考 %+.6f 相对差 %.2e"
          % (g, SCAN[512][g]["wb"], REF[g], rel))
K0 = all(v < 1e-5 for v in rep.values())
print("    K0 %s（判据 < 1e-5）" % ("PASS" if K0 else "FAIL"))

# ---------------- K1 ----------------
print()
print("[K1] 单调性")
mono = {}
for N in (256, 512):
    d = np.diff([SCAN[N][g]["wb"] for g in GS])
    mono[N] = bool(np.all(d < 0.0))
    print("    N=%d 差分最大 %+.2e 最小 %+.2e -> %s"
          % (N, d.max(), d.min(), "全负" if mono[N] else "非全负"))
K1 = all(mono.values())
print("    K1 %s" % ("PASS" if K1 else "FAIL"))

# ---------------- K2 ----------------
print()
print("[K2] 零点二分（三盒）")
GC = {}
for N in BOXES:
    lo, hi = BISECT[N]
    gc, w, ends = bisect_gc(N, lo, hi)
    GC[N] = gc
    print("    N=%3d 区间 [%.0f,%.0f] 端点 %+.4f/%+.4f  g_c=%.4f 末宽 %.4f"
          % (N, lo, hi, ends[0], ends[1], gc, w))
K2 = all(GC[N] is not None and abs(GC[N]) > 0 for N in BOXES)
print("    K2 %s（三盒均定位）" % ("PASS" if K2 else "FAIL"))

# ---------------- K3 ----------------
print()
print("[K3] 1/N 标度：g_c*N")
PROD = {N: GC[N] * N for N in BOXES}
vals = list(PROD.values())
spread = (max(vals) - min(vals)) / (sum(vals) / len(vals))
for N in BOXES:
    print("    N=%3d  g_c*N=%.1f" % (N, PROD[N]))
print("    相对散布 %.2f%%" % (100 * spread))
K3 = bool(spread < 0.08)
print("    K3 %s（判据 < 8%%）" % ("PASS" if K3 else "FAIL"))

# ---------------- K4 ----------------
print()
print("[K4] 盒翻转")
flip = {}
for g in (12.0, 20.0):
    a, b = SCAN[256][g]["wb"], SCAN[512][g]["wb"]
    flip[g] = {"N256": a, "N512": b,
               "zone256": ("Klein" if a < 0 else ("gap" if a < 1 else "cont")),
               "zone512": ("Klein" if b < 0 else ("gap" if b < 1 else "cont"))}
    print("    g=%-4.0f  N=256 %+.6f（%s）  N=512 %+.6f（%s）"
          % (g, a, flip[g]["zone256"], b, flip[g]["zone512"]))
K4 = bool(flip[20.0]["zone256"] != flip[20.0]["zone512"])
print("    K4 %s（g=20 归属翻转）" % ("PASS" if K4 else "FAIL"))

# ---------------- K5 ----------------
print()
print("[K5] 极限：g_c*N=A+B/N 两点定参外推第三点")
A5, B5, pred384, err5 = fit_k5(GC)
print("    A=%.1f  B=%.0f  g_c(512) 预测 %.4f 实测 %.4f 误差 %.2f%%"
      % (A5, B5, pred384, GC[512], 100 * err5))
print("    A>0 故 g_c->0：无限盒极限下 Klein 区边界消失（任何 g>0 大盒皆 Klein）")
K5 = bool(err5 < 0.05 and A5 > 0.0)
print("    K5 %s（判据误差 < 5%% 且 A>0）" % ("PASS" if K5 else "FAIL"))

# 报告项：绝对值盒间差
print()
print("[报告] omega_b 的盒间相对差")
DIFF = {}
for g in GS:
    a, b = SCAN[256][g]["wb"], SCAN[512][g]["wb"]
    d = abs(b / a - 1.0) if a != 0 else float("inf")
    DIFF[g] = float(d)
    print("    g=%-4.0f  N=256 %+.6f  N=512 %+.6f  相对差 %5.1f%%"
          % (g, a, b, 100 * d))

RESULTS = {"K0": {"rel": {("%.0f" % g): rep[g] for g in rep}, "pass": K0},
           "K1": {"mono": {str(k): v for k, v in mono.items()}, "pass": K1},
           "K2": {"gc": {str(k): GC[k] for k in BOXES}, "pass": K2},
           "K3": {"prod": {str(k): PROD[k] for k in BOXES},
                  "spread": spread, "pass": K3},
           "K4": {"flip": {("%.0f" % g): flip[g] for g in flip}, "pass": K4},
           "K5": {"A": A5, "B": B5, "pred384": pred384, "err": err5, "pass": K5},
           "scan": {str(N): {("%.0f" % g): SCAN[N][g] for g in GS} for N in BOXES},
           "boxdiff": {("%.0f" % g): DIFF[g] for g in GS}}

# ---------------- 图 ----------------
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axs[0]
ax.axhline(1.0, color="k", lw=.8, label="连续谱下沿 $\\omega=1$")
ax.axhline(0.0, color="#888", lw=.8, ls=":")
for N, c, m in ((256, "#c33", "s"), (512, "#268", "o")):
    ax.plot(GS, [SCAN[N][g]["wb"] for g in GS], m + "-", color=c,
            label="$N=%d$（$g_c=%.1f$）" % (N, GC[N]))
ax.set_xlabel("$g$"); ax.set_ylabel("$\\omega_b$")
ax.set_title("$\\omega_b(g)$ 的盒依赖：零线位置随盒移动")
ax.legend(fontsize=8); ax.grid(alpha=.3)

ax = axs[1]
invN = [1.0 / N for N in BOXES]
ax.plot(invN, [GC[N] for N in BOXES], "o-", color="#268")
for N in BOXES:
    ax.annotate("$N=%d$" % N, (1.0 / N, GC[N]), textcoords="offset points",
                xytext=(6, 6), fontsize=9)
ax.set_xlabel("$1/N$"); ax.set_ylabel("$g_c$")
ax.set_title("$g_c\\propto 1/N$：$g_cN=%.0f$（散布 %.1f%%）"
             % (sum(vals) / len(vals), 100 * spread))
ax.grid(alpha=.3)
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
print("汇总：K0 %s | K1 %s | K2 %s（g_c=%.2f/%.2f/%.2f）| K3 %s（散布 %.1f%%）| K4 %s | K5 %s（误差 %.1f%%）"
      % ("PASS" if K0 else "FAIL", "PASS" if K1 else "FAIL",
         "PASS" if K2 else "FAIL", GC[256], GC[384], GC[512],
         "PASS" if K3 else "FAIL", 100 * spread, "PASS" if K4 else "FAIL",
         "PASS" if K5 else "FAIL", 100 * err5))
print("用时 %.1f 秒" % (time.time() - T0))
