# -*- coding: utf-8 -*-
"""
第 1666 号：开放边界 Klein 阈值的二分与 N=24 核对

背景
----
第 1656 号用实空间开放的泊松（无周期像、无零模）拿到三维的自撑曲线：
omega_b 从 g=1000 的 0.9762 连续降到 g=24000 的 -1.5062，Klein 边界落在
(12000,16000)。该读数是单盒（N=16）、线性内插，本轮做两件事：二分把
g_c 收到 ±250，用 N=24 的开放自撑核对盒无关性。

理论期望（判据之前先立）
------------------------
其一，开放边界的泊松不含盒长（源尺度固定时 theta 与 N 无关），故自撑
   的 omega_b(g) 也应与 N 无关；N=24 与 N=16 在同 g 下应给相近值。
其二，omega_b(g) 单调，二分可用（第 1656 号七档已验单调）。
其三，Klein 边界两侧的符号翻转在 N=24 上发生在同一区间。

判据
----
U1 复现：N=16 的 g=12000 与 16000 复现第 1656 号的 0.087842 与
   -0.434325，相对差 < 1e-3。
U2 二分：N=16 在 [12000,16000] 上二分 4 次，末区间宽 < 300。
U3 N=24 两档：g=12000 与 16000 的符号与 N=16 相同（正、负）。
U4 盒无关：同 g 下 N=24 与 N=16 的 omega_b 相对差 < 15%。

运行：python 验证脚本/p1666_open_gc_bisect.py（确定性，约 25 分钟）
      python 验证脚本/p1666_open_gc_bisect.py --n16-only（只做 U1/U2，约 7 分钟）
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

IMG = r"D:\software\TianXingFC\images\p1666_open_gc.png"
OUT = r"D:\software\TianXingFC\_tools\_p1666_results.json"

T0 = time.time()
KAPPA = 2.0e-4
REF = {12000.0: 0.087842, 16000.0: -0.434325}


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


def solve_open(N, g, w0=2.5, mu=0.3, max_iter=120, tol=1e-8,
               dt=0.05, steps=1500):
    x = np.arange(N) - N // 2
    k1 = 2.0 * np.pi * np.fft.fftfreq(N)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    KXf, KYf, KZf = np.meshgrid(k1, k1, k1, indexing="ij")
    OMf = np.sqrt(1.0 + 4.0 * (np.sin(KXf / 2.0) ** 2
                              + np.sin(KYf / 2.0) ** 2
                              + np.sin(KZf / 2.0) ** 2))
    R = np.sqrt(X * X + Y * Y + Z * Z)
    C = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1).astype(float)
    nrm = float(N) ** 1.5
    kr = 2.0 * np.pi * np.fft.rfftfreq(N)
    KXr, KYr, KZr = np.meshgrid(k1, k1, kr, indexing="ij")
    OMr = np.sqrt(1.0 + 4.0 * (np.sin(KXr / 2.0) ** 2
                              + np.sin(KYr / 2.0) ** 2
                              + np.sin(KZr / 2.0) ** 2))

    def ground_state(V, st, blk=40):
        psi = np.ones((N, N, N)) / nrm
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
        psi1, _ = ground_state(V, steps)
        return psi1, V

    psi = np.exp(-0.5 * (R / w0) ** 2)
    psi = psi / np.sqrt(np.sum(psi * psi))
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
    psi_gs, nuse = ground_state(V_s, 1500)
    P = np.fft.fftn(psi_gs)
    kin = float(np.sum(OMf * np.abs(P) ** 2)) / N ** 3
    pot = float(np.sum(V_s * psi_gs * psi_gs))
    return dict(wb=float(kin + pot), conv=bool(conv), it=int(it),
                res=float(res), vmax=float(np.max(np.abs(V_s))), nuse=int(nuse))


print("=" * 78)
print("第 1666 号：开放边界 Klein 阈值的二分与 N=24 核对")
print("=" * 78)

RES = {}
if os.path.exists(OUT):
    with open(OUT, encoding="utf-8") as f:
        RES = json.load(f)

# ---------------- U1 ----------------
print()
print("[U1] 复现第 1656 号两档（N=16）")
U1 = {}
for g, ref in REF.items():
    t = time.time()
    r = solve_open(16, g)
    r["sec"] = time.time() - t
    rel = abs(r["wb"] / ref - 1.0)
    U1[g] = dict(r, ref=ref, rel=rel)
    print("    g=%7.1f  wb=%+.6f 参考 %+.6f 相对差 %.2e  %.1f s"
          % (g, r["wb"], ref, rel, r["sec"]))
U1ok = all(v["rel"] < 1e-3 for v in U1.values())
print("    U1 %s（判据 < 1e-3）" % ("PASS" if U1ok else "FAIL"))
RES["U1"] = {"rows": {("%.0f" % g): U1[g] for g in U1}, "pass": U1ok}

# ---------------- U2 二分 ----------------
print()
print("[U2] N=16 二分 [12000,16000]")
lo, hi = 12000.0, 16000.0
f_lo = U1[lo]["wb"]
f_hi = U1[hi]["wb"]
BIS = []
for k in range(4):
    mid = 0.5 * (lo + hi)
    t = time.time()
    r = solve_open(16, mid)
    BIS.append(dict(g=mid, **r, sec=time.time() - t))
    print("    第 %d 次：g=%.1f  wb=%+.6f  res=%.1e  %.1f s"
          % (k + 1, mid, r["wb"], r["res"], time.time() - t))
    if r["wb"] > 0.0:
        lo = mid
    else:
        hi = mid
gc = 0.5 * (lo + hi)
w = hi - lo
print("    g_c=%.1f  末区间宽 %.1f" % (gc, w))
U2 = bool(w < 300.0)
print("    U2 %s（判据末宽 < 300）" % ("PASS" if U2 else "FAIL"))
RES["U2"] = {"gc": gc, "width": w, "bis": BIS, "pass": U2}

if "--n16-only" in sys.argv:
    print()
    print("（--n16-only：跳过 N=24）")
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(RES, f, ensure_ascii=False, indent=1)
    sys.exit(0)

# ---------------- U3/U4 N=24 ----------------
print()
print("[U3/U4] N=24 两档")
N24 = {}
for g in (12000.0, 16000.0):
    t = time.time()
    r = solve_open(24, g)
    r["sec"] = time.time() - t
    N24[g] = r
    print("    g=%7.1f  wb=%+.6f  conv=%s it=%3d res=%.1e  Vmax=%.3e  %.1f s"
          % (g, r["wb"], r["conv"], r["it"], r["res"], r["vmax"], r["sec"]))
U3 = bool(N24[12000.0]["wb"] > 0.0 > N24[16000.0]["wb"])
print("    U3 %s（两档符号与 N=16 相同）" % ("PASS" if U3 else "FAIL"))
rel24 = {}
for g in (12000.0, 16000.0):
    rel24[g] = abs(N24[g]["wb"] / U1[g]["wb"] - 1.0)
    print("    g=%7.1f  N=16 %+.6f  N=24 %+.6f  相对差 %.2f%%"
          % (g, U1[g]["wb"], N24[g]["wb"], 100 * rel24[g]))
U4 = bool(all(v < 0.15 for v in rel24.values()))
print("    U4 %s（判据 < 15%%）" % ("PASS" if U4 else "FAIL"))
RES["U3"] = {"rows": {("%.0f" % g): N24[g] for g in N24}, "pass": U3}
RES["U4"] = {"rel": {("%.0f" % g): rel24[g] for g in rel24}, "pass": U4}

# ---------------- 图 ----------------
fig, ax = plt.subplots(figsize=(7.2, 4.4))
gs16 = sorted([12000.0, 16000.0])
ax.plot([12000, 16000], [U1[g]["wb"] for g in gs16], "o-", color="#268",
        label="$N=16$")
ax.plot([12000, 16000], [N24[g]["wb"] for g in gs16], "s--", color="#2a7",
        label="$N=24$")
ax.axhline(0.0, color="#888", lw=.8, ls=":")
ax.axvline(gc, color="#c33", lw=.8, ls="--", label="$g_c=%.0f$" % gc)
ax.set_xlabel("$g$"); ax.set_ylabel("$\\omega_b$")
ax.set_title("开放边界：两盒的 $\\omega_b(g)$ 与二分零点")
ax.legend(fontsize=9); ax.grid(alpha=.3)
fig.tight_layout()
os.makedirs(os.path.dirname(IMG), exist_ok=True)
fig.savefig(IMG, dpi=130)
print()
print("图已存 %s" % IMG)

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(RES, f, ensure_ascii=False, indent=1)
print("读数已存 %s" % OUT)
print()
print("=" * 78)
print("汇总：U1 %s | U2 %s（g_c=%.0f）| U3 %s | U4 %s（最大差 %.1f%%）"
      % ("PASS" if U1ok else "FAIL", "PASS" if U2 else "FAIL", gc,
         "PASS" if U3 else "FAIL", "PASS" if U4 else "FAIL",
         100 * max(rel24.values())))
print("用时 %.1f 秒" % (time.time() - T0))
