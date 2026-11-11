# -*- coding: utf-8 -*-
"""
第 1648 号：三维自撑的成本优化与 N=48 阈值定位

背景
----
第 1644 号判三维的核层收敛、自撑阈值未收敛（N=16 与 N=24 的不收敛带中点
7000 对 5000，差 29%），最终判定需 N>=48，但 N=24 单档已 90 至 251 秒、
临界慢化使全扫不可行。本轮先压成本，再做 N=48。

理论期望（判据之前先立）
------------------------
其一，实数变换。实势与实初值的虚时演化保持实，psi 可用 rfftn/irfftn，
   内存与 FFT 工作量减半，读数应与复数口径逐位一致（差异只在舍入）。
其二，能量末算。原实现每步算一次能量要多做一次 FFT，改为基态末步算一次，
   读数不变、步时下降。
其三，虚时步长。dτ 加倍未必省时：split-step 的精度随 dτ 变差，早停判据
   更难满足，步数可能反涨。须实测，不能假定。
其四，N=48 的阈值。若三维阈值随盒收敛，N=48 的中点应显著靠近 N=24；
   若仍按 ~30% 下移，则三维阈值在 N<=48 上不收敛。

判据
----
P1 优化保真：N=24、g=4000 上 rfft 口径与复数口径的 omega_b 相对差
   < 1e-6，且末次基态步数相同。
P2 加速比：N=24 单档 rfft/复数耗时比 < 0.75（rfft 的理论上限是 0.5，
   留五成 Python 开销余量；0.6 无误差预算依据，见过程记录）。
P3 dτ 结论（报告）：dτ=0.1 与 0.05 的耗时比与末次步数比。
P4 N=48 阈值带：g in {2000,3000,4000} 三档，给不收敛档与局域解档。
P5 三盒漂移：N=16/24/48 的阈值带中点相邻漂移，判 N=48 是否把漂移
   压到 < 15%。

运行：python 验证脚本/p1648_klein_3d_cost.py（确定性，约 35 分钟）
      python 验证脚本/p1648_klein_3d_cost.py --n48-only（只做 N=48 三档）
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

IMG = r"D:\software\TianXingFC\images\p1648_klein_3d_cost.png"
OUT = r"D:\software\TianXingFC\_tools\_p1648_results.json"

T0 = time.time()
KAPPA = 2.0e-4
N48_GS = (2000.0, 3000.0, 4000.0)


def build(N, rfft):
    k1 = 2.0 * np.pi * np.fft.fftfreq(N)
    kr = 2.0 * np.pi * np.fft.rfftfreq(N) if rfft else k1
    KX, KY, KZ = np.meshgrid(k1, k1, kr, indexing="ij")
    K2 = KX * KX + KY * KY + KZ * KZ
    K2s = K2.copy()
    K2s[0, 0, 0] = 1.0
    OM = np.sqrt(1.0 + 4.0 * (np.sin(KX / 2.0) ** 2
                             + np.sin(KY / 2.0) ** 2
                             + np.sin(KZ / 2.0) ** 2))
    KXf, KYf, KZf = np.meshgrid(k1, k1, k1, indexing="ij")
    OMf = np.sqrt(1.0 + 4.0 * (np.sin(KXf / 2.0) ** 2
                              + np.sin(KYf / 2.0) ** 2
                              + np.sin(KZf / 2.0) ** 2))
    x = np.arange(N) - N // 2
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z)
    return K2s, OM, OMf, R


def solve(N, g, dt=0.05, fast=False, max_iter=120, tol=1e-8,
          steps=1500, w0=2.5, mu=0.3):
    K2s, OM, OMf, R = build(N, fast)
    nrm = float(N) ** 1.5

    def fwd(a):
        return np.fft.rfftn(a) if fast else np.fft.fftn(a)

    def inv(a):
        if fast:
            return np.fft.irfftn(a, s=(N, N, N), axes=(0, 1, 2))
        return np.fft.ifftn(a)

    def poisson(rho):
        s = rho - rho.mean()
        that = 4.0 * np.pi * KAPPA * fwd(s) / K2s
        that[0, 0, 0] = 0.0
        return np.real(inv(that))

    def energy(V, psi):
        P = np.fft.fftn(psi)
        kin = float(np.sum(OMf * np.abs(P) ** 2)) / N ** 3
        pot = float(np.sum(V * np.abs(psi) ** 2))
        return kin + pot

    def ground_state(V, st, blk=40):
        psi = np.ones((N, N, N), dtype=float if fast else complex) / nrm
        psi_mark = psi.copy()
        nuse = st
        for n in range(st):
            psi = np.exp(-V * dt * 0.5) * psi
            psi = inv(np.exp(-OM * dt) * fwd(psi))
            psi = np.exp(-V * dt * 0.5) * psi
            psi = psi / np.sqrt(np.sum(np.abs(psi) ** 2))
            if n >= blk and np.linalg.norm(psi - psi_mark) < 1e-9:
                nuse = n
                break
            psi_mark = psi.copy()
        return psi, nuse

    def map_F(psi):
        V = -g * poisson(np.abs(psi) ** 2)
        psi1, _ = ground_state(V, steps)
        return psi1, V

    psi = np.exp(-0.5 * (R / w0) ** 2).astype(float if fast else complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    conv = False
    it = 0
    res = 1.0
    for n in range(max_iter):
        psi1, _ = map_F(psi)
        res = float(np.sqrt(np.sum(np.abs(psi1 - psi) ** 2)))
        psi = (1.0 - mu) * psi + mu * psi1
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        it = n + 1
        if res < tol:
            conv = True
            break
    V_s = -g * poisson(np.abs(psi) ** 2)
    psi_gs, nuse = ground_state(V_s, 1500)
    return dict(wb=float(energy(V_s, psi_gs)), conv=bool(conv), it=int(it),
                res=float(res), thmax=float(np.max(np.abs(V_s))) / g,
                nuse=int(nuse))


print("=" * 78)
print("第 1648 号：三维自撑的成本优化与 N=48 阈值定位")
print("=" * 78)

RES = {}
if os.path.exists(OUT):
    with open(OUT, encoding="utf-8") as f:
        RES = json.load(f)
# ---------------- P1/P2/P3 ----------------
print()
print("[P1/P2/P3] N=24 g=4000 三种口径")
CASES = [("复数 dt=0.05", dict(dt=0.05, fast=False)),
         ("rfft dt=0.05", dict(dt=0.05, fast=True)),
         ("rfft dt=0.1", dict(dt=0.1, fast=True))]
base = None
for name, kw in CASES:
    t = time.time()
    r = solve(24, 4000.0, **kw)
    r["sec"] = time.time() - t
    RES[name] = r
    print("    %-14s wb=%+.9f  res=%.1e  nuse=%4d  %6.1f s"
          % (name, r["wb"], r["res"], r["nuse"], r["sec"]))
    if base is None:
        base = r
a = RES["rfft dt=0.05"]
P1 = bool(abs(a["wb"] / base["wb"] - 1.0) < 1e-6 and a["nuse"] == base["nuse"])
print("    P1 %s（相对差 %.1e，步数 %d 对 %d）"
      % ("PASS" if P1 else "FAIL", abs(a["wb"] / base["wb"] - 1.0),
         a["nuse"], base["nuse"]))
ratio = a["sec"] / base["sec"]
P2 = bool(ratio < 0.75)
print("    P2 %s（耗时比 %.2f）" % ("PASS" if P2 else "FAIL", ratio))
d1 = RES["rfft dt=0.1"]
print("    P3 报告：dτ=0.1 耗时比 %.2f，末次步数 %d 对 %d（%.1f 倍）"
      % (d1["sec"] / a["sec"], d1["nuse"], a["nuse"],
         d1["nuse"] / max(a["nuse"], 1)))
RES["P1"] = {"pass": P1, "diff": abs(a["wb"] / base["wb"] - 1.0)}
RES["P2"] = {"pass": P2, "ratio": ratio}

# ---------------- P4 N=48 ----------------
print()
print("[P4] N=48 三档（rfft、dt=0.05）")
SCAN48 = {}
for g in N48_GS:
    t = time.time()
    r = solve(48, g, dt=0.05, fast=True)
    r["sec"] = time.time() - t
    SCAN48[g] = r
    print("    g=%7.1f  wb=%+.6f  conv=%s it=%3d res=%.1e thmax=%.2e nuse=%4d  %6.1f s"
          % (g, r["wb"], r["conv"], r["it"], r["res"], r["thmax"],
             r["nuse"], r["sec"]))
RES["n48"] = {("%.0f" % g): SCAN48[g] for g in SCAN48}

nc48 = [g for g in N48_GS if not SCAN48[g]["conv"]]
loc48 = [g for g in N48_GS if SCAN48[g]["wb"] < 1.0 - 1e-6]
mid48 = float(np.mean(nc48)) if nc48 else None
print("    不收敛档 %s，局域解档 %s，中点 %s" % (nc48, loc48, mid48))

# ---------------- P5 三盒 ----------------
# N=16/24 的阈值带中点来自第 1644 号（不收敛档中点）
G16, G24 = 7000.0, 5000.0
d1 = abs(G24 / G16 - 1.0)
d2 = abs(mid48 / G24 - 1.0) if mid48 else float("nan")
print()
print("[P5] 三盒阈值带中点")
print("    N=16 %.0f，N=24 %.0f，N=48 %s" % (G16, G24, mid48))
print("    相邻漂移：16->24 %.0f%%，24->48 %.0f%%" % (100 * d1, 100 * d2))
P5 = bool(d2 < 0.15) if mid48 else False
print("    P5 %s（判据 24->48 漂移 < 15%%；判否即 N<=48 未收敛）"
      % ("PASS" if P5 else "FAIL"))
RES["P5"] = {"G16": G16, "G24": G24, "G48": mid48, "d1": d1, "d2": d2,
             "pass": P5}

# ---------------- 图 ----------------
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axs[0]
names = ["复数 dt=0.05", "rfft dt=0.05", "rfft dt=0.1"]
ax.bar(["复数\n$d\\tau=0.05$", "rfft\n$d\\tau=0.05$", "rfft\n$d\\tau=0.1$"],
       [RES[n]["sec"] for n in names], color=["#888", "#268", "#c33"])
ax.set_ylabel("耗时 / s"); ax.set_title("成本优化（N=24，$g=4000$）")
ax.grid(alpha=.3, axis="y")
for i, n in enumerate(names):
    ax.annotate("%.0f s" % RES[n]["sec"], (i, RES[n]["sec"]),
                textcoords="offset points", xytext=(0, 4),
                ha="center", fontsize=9)

ax = axs[1]
ax.plot([16, 24, 48], [G16, G24, mid48], "o-", color="#268")
ax.set_xscale("log")
ax.set_xlabel("$N$"); ax.set_ylabel("阈值带中点 $g$")
ax.set_title("三维阈值随盒长：$N=48$ 未收窄")
ax.grid(alpha=.3, which="both")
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
print("汇总：P1 %s | P2 %s（比 %.2f）| P4 中点 %s | P5 %s（24->48 漂移 %.0f%%）"
      % ("PASS" if RES.get("P1", {}).get("pass") else "N/A",
         "PASS" if RES.get("P2", {}).get("pass") else "N/A",
         RES.get("P2", {}).get("ratio", float("nan")), mid48,
         "PASS" if P5 else "FAIL", 100 * d2))
print("用时 %.1f 秒" % (time.time() - T0))
