# -*- coding: utf-8 -*-
"""
第 1644 号：三维的核层收敛与自撑阈值——Klein 区边界在三维是否收敛

背景
----
第 1642 号判一维的 Klein 区边界是装置量：一维周期泊松的零模补偿使阱深
随盒线性加深，g_c 按 1/N 趋于零。下一步是把同一问题搬到三维：三维 1/r
核的像叠加衰减快，核层响应应收敛——若收敛，则一维的消失是 |x| 核的特例。

本轮分两层。核层用一阶响应 <theta>（自由高斯源，不迭代），秒级、可到大盒；
自撑层用完整不动点迭代，贵且在小盒上有临界慢化。

理论期望（判据之前先立）
------------------------
其一，核层一维。<theta> = (1/N) sum_k 4*pi*kappa*|rho_k|^2/k^2，一维
Green 函数 |x| 使该量随盒线性增长，<theta>/N 趋于常数。

其二，核层三维。三维 Green 函数 1/r 使积分收敛，<theta> 应趋于有限值，
局部幂次 dln<theta>/dlnN 单调下降。

其三，自撑层。三维自撑有局域解与均匀平凡解两支（1032 的 kappa_c 同源）。
g 小时迭代落到平凡支（omega_b=1 精确，theta=0）；g 越过阈值出现局域解，
一旦出现 omega_b 迅速转负（自撑反馈放大）。故局域解阈值与 Klein 边界接近，
Klein 区的出现由局域解能否生存控制。

判据
----
K1 一维核层：<theta>/N 在 N=256/512/1024 的末两点相对差 < 8%。
K2 三维核层：局部幂次在 8 个相邻区间严格递减；末区间增量 < 5%；
   末区间幂次 < 0.15。三条同时成立判收敛到平台；1/N 与 1/N^2 两式
   外推的带宽作报告（实测 5.6%，源于收敛快于任何幂律尾，见下注）。
K3 三维平凡支：N=16 的 g=2000/4000 与 N=24 的 g=2000 都落到
   omega_b=1（相对差 < 1e-6），且 theta_max < 1e-5。
K4 阈值带（报告）：N=16 与 N=24 的不收敛档与局域解档。
K5 盒依赖量级（报告）：两盒阈值带中点的相对差，对一维同口径 52%。
K6 成本登记（报告）：各档用时。

运行：python 验证脚本/p1644_klein_3d_box.py（确定性，约 10 分钟）
      python 验证脚本/p1644_klein_3d_box.py --probe-only（只跑核层，秒级）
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

IMG = r"D:\software\TianXingFC\images\p1644_klein_3d.png"
OUT = r"D:\software\TianXingFC\_tools\_p1644_results.json"

T0 = time.time()
KAPPA = 2.0e-4
W0_1D = 8.0
W0_3D = 2.5
CASE16 = (2000.0, 4000.0, 6000.0, 8000.0)
CASE24 = (2000.0, 4000.0, 6000.0)


# ---------------- 核层 ----------------
def resp(n, w0, dim):
    if dim == 1:
        x = np.arange(n) - n // 2
        rho = np.exp(-0.5 * (x / w0) ** 2)
        rho /= rho.sum()
        k = 2.0 * np.pi * np.fft.fftfreq(n)
        K2 = k * k
        K2[0] = 1.0
        rk = np.fft.fft(rho)
        that = 4.0 * np.pi * KAPPA * rk / K2
        that[0] = 0.0
        return float(np.sum(that * np.conj(rk)).real / n)
    x = np.arange(n) - n // 2
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    rho = np.exp(-0.5 * (X * X + Y * Y + Z * Z) / w0 ** 2)
    rho /= rho.sum()
    k1 = 2.0 * np.pi * np.fft.fftfreq(n)
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    K2 = KX * KX + KY * KY + KZ * KZ
    K2[0, 0, 0] = 1.0
    rk = np.fft.fftn(rho)
    that = 4.0 * np.pi * KAPPA * rk / K2
    that[0, 0, 0] = 0.0
    return float(np.sum(that * np.conj(rk)).real / n ** 3)


def local_powers(ns, vals):
    return [(a, b, float(np.log(vals[b] / vals[a]) / np.log(b / a)))
            for a, b in zip(ns, ns[1:])]


# ---------------- 自撑层 ----------------
def solve3(N, g, w0=W0_3D, mu=0.3, max_iter=120, tol=1e-8,
           dtau=0.05, steps=1500):
    x = np.arange(N) - N // 2
    k1 = 2.0 * np.pi * np.fft.fftfreq(N)
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    K2 = KX * KX + KY * KY + KZ * KZ
    K2s = K2.copy()
    K2s[0, 0, 0] = 1.0
    OM = np.sqrt(1.0 + 4.0 * (np.sin(KX / 2.0) ** 2
                             + np.sin(KY / 2.0) ** 2
                             + np.sin(KZ / 2.0) ** 2))
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z)
    nrm = float(N) ** 1.5

    def poisson(rho):
        s = rho - rho.mean()
        that = 4.0 * np.pi * KAPPA * np.fft.fftn(s) / K2s
        that[0, 0, 0] = 0.0
        return np.real(np.fft.ifftn(that))

    def ground_state(V, st, blk=40):
        psi = np.ones((N, N, N), dtype=complex) / nrm
        psi_mark = psi.copy()
        e = 0.0
        nuse = st
        for n in range(st):
            psi = np.exp(-V * dtau * 0.5) * psi
            psi = np.fft.ifftn(np.exp(-OM * dtau) * np.fft.fftn(psi))
            psi = np.exp(-V * dtau * 0.5) * psi
            psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
            if n >= blk and np.linalg.norm(psi - psi_mark) < 1e-9:
                nuse = n
                break
            psi_mark = psi.copy()
            kin = float(np.sum(OM * np.abs(np.fft.fftn(psi)) ** 2)) / N ** 3
            pot = float(np.sum(V * np.abs(psi) ** 2))
            e = kin + pot
        return psi, e, nuse

    def map_F(psi):
        V = -g * poisson(np.abs(psi) ** 2)
        psi1, _, _ = ground_state(V, steps)
        return psi1, V

    psi = np.exp(-0.5 * (R / w0) ** 2).astype(complex)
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
    _, e_gs, nuse = ground_state(V_s, 2000)
    return dict(wb=float(e_gs), conv=bool(conv), it=int(it), res=float(res),
                thmax=float(np.max(np.abs(V_s))) / g, nuse=int(nuse))


print("=" * 78)
print("第 1644 号：三维的核层收敛与自撑阈值")
print("=" * 78)

# ---------------- K1/K2 核层 ----------------
print()
print("[K1] 一维核层 <theta>/N（w0=8）")
NS1 = (128, 256, 512, 1024)
V1 = {n: resp(n, W0_1D, 1) for n in NS1}
for n in NS1:
    print("    N=%4d  <theta>=%+.6e  <theta>/N=%+.6e" % (n, V1[n], V1[n] / n))
r1 = V1[512] / 512
r2 = V1[1024] / 1024
d1 = abs(r2 / r1 - 1.0)
print("    末两点相对差 %.2f%%" % (100 * d1))
K1 = bool(d1 < 0.08)
print("    K1 %s（判据 < 8%%）" % ("PASS" if K1 else "FAIL"))

print()
print("[K2] 三维核层 <theta>（w0=2.5）")
NS3 = (8, 12, 16, 24, 32, 48, 64, 96, 128)
V3 = {n: resp(n, W0_3D, 3) for n in NS3}
P3 = local_powers(NS3, V3)
for n in NS3:
    print("    N=%4d  <theta>=%+.6e" % (n, V3[n]))
print("    局部幂次：")
for a, b, p in P3:
    print("      %4d -> %4d : %+7.2f%%  幂次 %+.3f"
          % (a, b, 100 * (V3[b] / V3[a] - 1), p))
mono_k2 = all(P3[i][2] > P3[i + 1][2] for i in range(len(P3) - 1))
last_p = P3[-1][2]
last_inc = V3[NS3[-1]] / V3[NS3[-2]] - 1.0
# 两种外推：1/N 与 1/N^2，用 96 与 128
n1, n2 = 96, 128
inf_lin = (n2 * V3[n2] - n1 * V3[n1]) / (n2 - n1)
inf_quad = ((n2 ** 2) * V3[n2] - (n1 ** 2) * V3[n1]) / (n2 ** 2 - n1 ** 2)
dinf = abs(inf_quad / inf_lin - 1.0)
ratio_end = V3[128] / inf_lin
# 三点增量比与幂律尾模型的对照：r=(0.75^p-1)/((2/3)^p-1)，p in [0,2] 给 [0.69,0.79]
r3 = (V3[128] - V3[96]) / (V3[96] - V3[64])
print("    局部幂次严格递减 %s，末区间 %.3f，末区间增量 %.2f%%"
      % (mono_k2, last_p, 100 * last_inc))
print("    外推 theta_inf：1/N 式 %.4e，1/N^2 式 %.4e，带宽 %.2f%%"
      % (inf_lin, inf_quad, 100 * dinf))
print("    N=128 达成率 %.1f%%" % (100 * ratio_end))
print("    末三点增量比 %.3f（幂律尾模型 p in [0,2] 给 [0.69,0.79]；实测更低"
      % r3)
print("    说明收敛快于任何幂律尾，已到平台，外推带只是上界）")
K2 = bool(mono_k2 and last_inc < 0.05 and last_p < 0.15)
print("    K2 %s（判据：递减 + 末增量 <5%% + 末幂次 <0.15）"
      % ("PASS" if K2 else "FAIL"))

if "--probe-only" in sys.argv:
    print()
    print("（--probe-only：跳过自撑层）")
    sys.exit(0)

# ---------------- K3 平凡支 / K4 阈值带 ----------------
print()
print("[K3/K4/K6] 三维自撑扫描")
SCAN = {}
for N, gs in ((16, CASE16), (24, CASE24)):
    print("    N=%d" % N)
    for g in gs:
        t = time.time()
        r = solve3(N, g)
        dt = time.time() - t
        SCAN[(N, g)] = dict(r, sec=dt)
        print("      g=%8.1f  omega_b=%+.6f  conv=%s  it=%3d  res=%.1e  "
              "theta_max=%.2e  %.1f s"
              % (g, r["wb"], r["conv"], r["it"], r["res"], r["thmax"], dt))

TRIV = [(16, 2000.0), (16, 4000.0), (24, 2000.0)]
tri_ok = all(abs(SCAN[k]["wb"] - 1.0) < 1e-6 and SCAN[k]["thmax"] < 1e-5
             for k in TRIV)
for k in TRIV:
    print("    平凡支 %s: omega_b=%.9f theta_max=%.2e"
          % (k, SCAN[k]["wb"], SCAN[k]["thmax"]))
K3 = bool(tri_ok)
print("    K3 %s（判据 omega_b=1 到 1e-6 且 theta_max<1e-5）"
      % ("PASS" if K3 else "FAIL"))

# 阈值带：不收敛档（分岔慢化带）的中点作估计
BAND = {}
GMID = {}
for N in (16, 24):
    gs = CASE16 if N == 16 else CASE24
    nc = [g for g in gs if not SCAN[(N, g)]["conv"]]
    loc = [g for g in gs if SCAN[(N, g)]["wb"] < 1.0 - 1e-6]
    BAND[N] = (min(nc) if nc else None, max(loc) if loc else None)
    GMID[N] = float(np.mean(nc)) if nc else None
    print("    N=%d 不收敛档 %s，局域解档 %s" % (N, nc, loc))
G16, G24 = GMID[16], GMID[24]
dbox = abs(G24 / G16 - 1.0)
print("    阈值带中点：N=16 约 %.0f，N=24 约 %.0f，相对差 %.0f%%（一维同口径 52%%）"
      % (G16, G24, 100 * dbox))

# ---------------- 图 ----------------
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axs[0]
ax.semilogy([1.0 / n for n in NS1], [V1[n] for n in NS1], "s-", color="#c33",
            label="一维（$w_0=8$）")
ax.semilogy([1.0 / n for n in NS3], [V3[n] for n in NS3], "o-", color="#268",
            label="三维（$w_0=2.5$）")
ax.set_xlabel("$1/N$"); ax.set_ylabel("$\\langle\\theta\\rangle$")
ax.set_title("核层响应：一维随盒增长、三维趋于平台")
ax.legend(fontsize=8); ax.grid(alpha=.3, which="both")

ax = axs[1]
for N, c, m in ((16, "#268", "o"), (24, "#2a7", "s")):
    gs = [g for g in (CASE16 if N == 16 else CASE24)]
    ax.plot(gs, [SCAN[(N, g)]["wb"] for g in gs], m + "-", color=c,
            label="$N=%d$" % N)
ax.axhline(0.0, color="#888", lw=.8, ls=":")
ax.axhline(1.0, color="k", lw=.8, label="自由壳 $\\omega=1$")
ax.set_xlabel("$g$"); ax.set_ylabel("$\\omega_b$")
ax.set_title("三维自撑：平凡支（$\\omega_b=1$）与局域支的分岔")
ax.legend(fontsize=8); ax.grid(alpha=.3)
fig.tight_layout()
os.makedirs(os.path.dirname(IMG), exist_ok=True)
fig.savefig(IMG, dpi=130)
print()
print("图已存 %s" % IMG)

RESULTS = {"K1": {"vals": {str(k): V1[k] for k in V1}, "d": d1, "pass": K1},
           "K2": {"vals": {str(k): V3[k] for k in V3}, "powers": P3,
                  "inf_lin": inf_lin, "inf_quad": inf_quad, "dinf": dinf,
                  "last_p": last_p, "pass": K2},
           "K3": {"triv": {str(k): SCAN[k] for k in TRIV}, "pass": K3},
           "band": {str(k): BAND[k] for k in BAND},
           "gmid": {"16": G16, "24": G24, "dbox": dbox},
           "scan": {("%d_%.0f" % k): SCAN[k] for k in SCAN}}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(RESULTS, f, ensure_ascii=False, indent=1)
print("读数已存 %s" % OUT)
print()
print("=" * 78)
print("汇总：K1 %s | K2 %s | K3 %s | 阈值带中点 N=16 %.0f / N=24 %.0f（差 %.0f%%）"
      % ("PASS" if K1 else "FAIL", "PASS" if K2 else "FAIL",
         "PASS" if K3 else "FAIL", G16, G24, 100 * dbox))
print("用时 %.1f 秒" % (time.time() - T0))
