# -*- coding: utf-8 -*-
"""
第 1696 号：三维盆地带（开放边界版）

背景
----
第 1560 号的盆地带只做了一维（周期盒）。三维盆地要有开放边界才有意义：
周期盒的像会把宽初值拖向平凡支，开放边界下 V=-g*theta 处处为负、中心最深，
任何初值都应收敛到同一局域剖面。第 1666 号已验证开放边界的自撑盒无关
（N=16 与 N=24 差 0.05%），本轮的盆地带用同一装置。

理论期望（判据之前先立）
------------------------
其一，粒性侧。自撑不动点由 g 与 kappa 决定、与初值无关（一维 1560 已验，
   三维应同）：不同宽度的初值应收敛到同一局域剖面。
其二，波性侧。初值宽度是整体自由度，盆地的容许范围是它的集合；开放边界下
   没有平凡支，故盆地应无上界（与一维周期不同）。
其三，平移零模。开放边界对源的平移不变，偏置初值应收敛到平移后的同一剖面。

判据
----
B1 全收敛：sigma in {1.2,1.5,2.0,2.5,3.0,3.5,4.0} 七档全部 res < 1e-8。
B2 跨档一致：七档最终剖面（质心对齐后）两两距离 < 1e-6。
B3 步数近常数：收敛步数的极差 < 30%。
B4 居中吸引：偏置 (2,0,0) 的初值收敛到居中剖面（距离 < 1e-6），
   且居中解的能量低于人工平移解（+2 格泛函增量为正）。
B5 报告：七档 omega_b 的极差。

运行：python 验证脚本/p1696_3d_basin.py（确定性，约 12 分钟）
"""
import json
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p1696_3d_basin.png"
OUT = r"D:\software\TianXingFC\_tools\_p1696_results.json"

T0 = time.time()
KAPPA = 2.0e-4
G = 2000.0
SIGMAS = (1.2, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
N = 16


def poisson_open(rho3, C, chunk=8):
    m = rho3.size
    th = np.zeros(m)
    step = max(1, m // chunk)
    rf = rho3.ravel()
    for s in range(0, m, step):
        e = min(m, s + step)
        d = np.sqrt(((C[s:e, None, :] - C[None, :, :]) ** 2).sum(axis=2))
        g = np.where(d > 0.0, 1.0 / np.where(d > 0.0, d, 1.0), 0.0)
        th[s:e] = (g @ rf) * KAPPA
    return th.reshape(rho3.shape)


def solve_open(sigma, g=G, shift=(0, 0, 0), mu=0.3, max_iter=120,
               tol=1e-8, dt=0.05, steps=1500):
    x = np.arange(N) - N // 2
    k1 = 2.0 * np.pi * np.fft.fftfreq(N)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z)
    C = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1).astype(float)
    nrm = float(N) ** 1.5
    kr = 2.0 * np.pi * np.fft.rfftfreq(N)
    KXr, KYr, KZr = np.meshgrid(k1, k1, kr, indexing="ij")
    OMr = np.sqrt(1.0 + 4.0 * (np.sin(KXr / 2.0) ** 2
                              + np.sin(KYr / 2.0) ** 2
                              + np.sin(KZr / 2.0) ** 2))
    KXf, KYf, KZf = np.meshgrid(k1, k1, k1, indexing="ij")
    OMf = np.sqrt(1.0 + 4.0 * (np.sin(KXf / 2.0) ** 2
                              + np.sin(KYf / 2.0) ** 2
                              + np.sin(KZf / 2.0) ** 2))

    def ground_state(V, st, init=None, blk=40):
        psi = (init.copy() if init is not None
               else np.ones((N, N, N)) / nrm)
        psi_mark = psi.copy()
        nuse = st
        for n in range(st):
            psi = np.exp(-V * dt * 0.5) * psi
            psi = np.fft.irfftn(np.exp(-OMr * dt) * np.fft.rfftn(psi),
                                s=(N, N, N), axes=(0, 1, 2))
            psi = np.exp(-V * dt * 0.5) * psi
            psi = psi / np.sqrt(np.sum(psi * psi))
            if n >= blk and np.linalg.norm(psi - psi_mark) < 1e-9:
                nuse = n
                break
            psi_mark = psi.copy()
        return psi, nuse

    def map_F(psi):
        V = -g * poisson_open(psi * psi, C)
        psi1, _ = ground_state(V, steps, init=psi)
        return psi1, V

    Xs, Ys, Zs = X - shift[0], Y - shift[1], Z - shift[2]
    Rs = np.sqrt(Xs * Xs + Ys * Ys + Zs * Zs)
    psi = np.exp(-0.5 * (Rs / sigma) ** 2)
    psi = psi / np.sqrt(np.sum(psi * psi))
    c0 = centroid(psi * psi, x)
    conv = False
    it = 0
    res = 1.0
    for n in range(max_iter):
        psi1, _ = map_F(psi)
        res = float(np.sqrt(np.sum((psi1 - psi) ** 2)))
        psi = (1.0 - mu) * psi + mu * psi1
        psi = psi / np.sqrt(np.sum(psi * psi))
        it = n + 1
        if res < tol:
            conv = True
            break
    V_s = -g * poisson_open(psi * psi, C)
    psi_gs, nuse = ground_state(V_s, 1500, init=psi)
    P = np.fft.fftn(psi_gs)
    kin = float(np.sum(OMf * np.abs(P) ** 2)) / N ** 3
    pot = float(np.sum(V_s * psi_gs * psi_gs))
    return dict(wb=float(kin + pot), conv=bool(conv), it=int(it),
                res=float(res), vmax=float(np.max(np.abs(V_s))),
                psi=psi_gs, x=x, c0=c0, c1=centroid(psi_gs * psi_gs, x))


def centroid(p2, x):
    m = float(p2.sum())
    cx = float((x.reshape(-1, 1, 1) * p2).sum()) / m
    cy = float((x.reshape(1, -1, 1) * p2).sum()) / m
    cz = float((x.reshape(1, 1, -1) * p2).sum()) / m
    return np.array([cx, cy, cz])


def aligned_dist(a, b, x):
    ca = centroid(a * a, x)
    cb = centroid(b * b, x)
    sh = np.rint(ca - cb).astype(int)
    b2 = np.roll(b, tuple(sh), axis=(0, 1, 2))
    return float(np.sqrt(np.sum((a - b2) ** 2))), sh


def energy_of(psi, shift=(0, 0, 0)):
    x = np.arange(N) - N // 2
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    C = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1).astype(float)
    k1 = 2.0 * np.pi * np.fft.fftfreq(N)
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    OM = np.sqrt(1.0 + 4.0 * (np.sin(KX / 2.0) ** 2
                              + np.sin(KY / 2.0) ** 2
                              + np.sin(KZ / 2.0) ** 2))
    V = -G * poisson_open(psi * psi, C)
    P = np.fft.fftn(psi)
    kin = float(np.sum(OM * np.abs(P) ** 2)) / N ** 3
    pot = float(np.sum(V * psi * psi))
    return kin + pot


if "--diag" in sys.argv:
    for sh in ((0, 0, 0), (2, 0, 0), (4, 0, 0)):
        r = solve_open(2.5, shift=sh)
        print("shift=%s  初值质心 %s  终值质心 %s  wb=%.6f  res=%.1e"
              % (sh, np.round(r["c0"], 3), np.round(r["c1"], 3),
                 r["wb"], r["res"]))
    r0 = solve_open(2.5)
    psi0 = r0["psi"]
    print()
    print("能量检验：居中解经人工平移后重算泛函（自洽势）")
    for sh in (0, 1, 2, 3, 4):
        psi_s = np.roll(psi0, (sh, 0, 0), axis=(0, 1, 2))
        psi_s = psi_s / np.sqrt(np.sum(psi_s * psi_s))
        e_s = energy_of(psi_s)
        print("  平移 %+d 格：泛函值 %.9f  与居中差 %+.2e"
              % (sh, e_s, e_s - energy_of(psi0)))
    sys.exit(0)

print("=" * 78)
print("第 1696 号：三维盆地带（开放边界，N=%d，g=%.0f）" % (N, G))
print("=" * 78)

RES = {}
ROWS = {}
for s in SIGMAS:
    t = time.time()
    r = solve_open(s)
    r["sec"] = time.time() - t
    ROWS[s] = r
    print("    sigma=%.1f  wb=%+.6f  conv=%s it=%3d res=%.1e  Vmax=%.3e  %.1f s"
          % (s, r["wb"], r["conv"], r["it"], r["res"], r["vmax"], r["sec"]))

conv_all = all(ROWS[s]["conv"] for s in SIGMAS)
res_max = max(ROWS[s]["res"] for s in SIGMAS)
B1 = bool(conv_all and res_max < 1e-8)
print("    B1 %s（全收敛 %s，最大残差 %.1e）"
      % ("PASS" if B1 else "FAIL", conv_all, res_max))

x = ROWS[SIGMAS[0]]["x"]
base = ROWS[2.5]
dists = {}
for s in SIGMAS:
    d, sh = aligned_dist(base["psi"], ROWS[s]["psi"], x)
    dists[s] = float(d)
    print("    sigma=%.1f 与 2.5 的剖面距离 %.2e（平移 %s）" % (s, d, sh))
B2 = bool(max(dists.values()) < 1e-6)
print("    B2 %s（判据 < 1e-6）" % ("PASS" if B2 else "FAIL"))

its = [ROWS[s]["it"] for s in SIGMAS]
spread_it = (max(its) - min(its)) / max(its)
B3 = bool(spread_it < 0.30)
print("    B3 %s（步数 %d 至 %d，极差 %.1f%%）"
      % ("PASS" if B3 else "FAIL", min(its), max(its), 100 * spread_it))

t = time.time()
rb = solve_open(2.5, shift=(2, 0, 0))
rb["sec"] = time.time() - t
print("    偏置 (2,0,0)：wb=%+.6f conv=%s it=%3d res=%.1e  终值质心 %s  %.1f s"
      % (rb["wb"], rb["conv"], rb["it"], rb["res"],
         np.round(rb["c1"], 3), rb["sec"]))
db, shb = aligned_dist(base["psi"], rb["psi"], x)
# 能量检验：居中解人工平移后的泛函（自洽势）
e0 = energy_of(base["psi"])
e_shifts = {}
for sh in (1, 2, 3, 4):
    ps = np.roll(base["psi"], (sh, 0, 0), axis=(0, 1, 2))
    ps = ps / np.sqrt(np.sum(ps * ps))
    e_shifts[sh] = energy_of(ps) - e0
    print("    平移 +%d 格的泛函增量 %+.2e" % (sh, e_shifts[sh]))
B4 = bool(db < 1e-6 and e_shifts[2] > 0.0)
print("    B4 %s（居中距离 %.2e；+2 格能量增量 %+.2e，居中最低）"
      % ("PASS" if B4 else "FAIL", db, e_shifts[2]))

wbs = [ROWS[s]["wb"] for s in SIGMAS]
spread_wb = (max(wbs) - min(wbs)) / abs(np.mean(wbs))
print("    B5 报告：omega_b %.6f 至 %.6f，极差 %.2e"
      % (min(wbs), max(wbs), spread_wb))

# ---------------- 图 ----------------
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axs[0]
for s, c in zip(SIGMAS, plt.cm.viridis(np.linspace(0.05, 0.9, len(SIGMAS)))):
    ax.plot(x, ROWS[s]["psi"][N // 2, N // 2, :], "-", color=c, lw=1.2,
            label="$\\sigma=%.1f$" % s)
ax.set_xlabel("$x$"); ax.set_ylabel("$\\psi$")
ax.set_title("七档初值宽收敛到同一剖面（$y=z=0$）")
ax.legend(fontsize=6, ncol=2); ax.grid(alpha=.3)

ax = axs[1]
ax.semilogy([s for s in SIGMAS], [dists[s] for s in SIGMAS], "o-", color="#268")
ax.axhline(1e-6, color="#c33", lw=.8, ls="--", label="判据 $10^{-6}$")
ax.set_xlabel("$\\sigma$"); ax.set_ylabel("与 $\\sigma=2.5$ 的剖面距离")
ax.set_title("跨盆地一致（B2）")
ax.legend(fontsize=8); ax.grid(alpha=.3, which="both")
fig.tight_layout()
os.makedirs(os.path.dirname(IMG), exist_ok=True)
fig.savefig(IMG, dpi=130)
print()
print("图已存 %s" % IMG)

RES = {"B1": {"conv": conv_all, "res_max": res_max, "pass": B1},
       "B2": {"dists": {("%.1f" % s): dists[s] for s in SIGMAS}, "pass": B2},
       "B3": {"its": its, "spread": spread_it, "pass": B3},
       "B4": {"d": db, "shift": [int(v) for v in shb],
              "e_inc": {str(k): e_shifts[k] for k in e_shifts}, "pass": B4},
       "B5": {"wb": {("%.1f" % s): ROWS[s]["wb"] for s in SIGMAS},
              "spread": spread_wb},
       "rows": {("%.1f" % s): {k: v for k, v in ROWS[s].items()
                               if k not in ("psi", "x")}
                for s in SIGMAS}}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(RES, f, ensure_ascii=False, indent=1,
              default=lambda o: o.tolist() if hasattr(o, "tolist") else None)
print("读数已存 %s" % OUT)
print()
print("=" * 78)
print("汇总：B1 %s | B2 %s | B3 %s | B4 %s | omega_b 极差 %.1e"
      % ("PASS" if B1 else "FAIL", "PASS" if B2 else "FAIL",
         "PASS" if B3 else "FAIL", "PASS" if B4 else "FAIL", spread_wb))
print("用时 %.1f 秒" % (time.time() - T0))
