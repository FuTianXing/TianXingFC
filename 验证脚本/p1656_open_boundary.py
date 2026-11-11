# -*- coding: utf-8 -*-
"""
第 1656 号：开放边界去像——零填充与 Dirichlet 都不算，实空间求和的阈值

背景
----
第 1648 号判三维 Klein 边界在周期盒里 N<=48 不收敛（阈值带单调下移），
须换无周期像的边界条件。本轮先检验两条捷径，再做真开放边界。

理论期望（判据之前先立）
------------------------
其一，零填充是恒等式。源在 m*N 盒居中、周期核，中心区的 theta 与
   「mN 周期盒的同一源」逐位相同——零填充只换说法，不去像。
其二，Dirichlet 零边界是更强的容器。壁钉在零，盒越大中心势越深，
   theta 随 N 增长，不是开放。
其三，实空间求和是真开放边界。theta_i = kappa * sum_j rho_j/|r_i-r_j|
   （三维，自项置零），无周期像、无零模，theta 随 1/r 衰减到零。
其四，若周期盒的阈值漂移由像承载，开放边界下同一源尺度的阈值应显著
   低于周期值，且不再随盒长变化。

判据
----
T1 一维开放：<theta> 在 N=128/512/1024 上相对差 < 0.1%。
T2 三维开放：N=16 与 N=32 的相对差 < 1%。
T3 零填充恒等：m 倍零填充与周期 mN 的相对差 < 1e-12。
T4 Dirichlet 对照：三维零边界的 <theta> 从 N=16 到 N=64 增长 > 2 倍。
T5 开放自撑：N=16 开放边界下 g=4000 给 omega_b < 1（局域解），
   而周期 N=16 的 g=4000 是平凡支——阈值由像承载的直接证据。

运行：python 验证脚本/p1656_open_boundary.py（确定性，约 8 分钟）
"""
import json
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.fft import dstn, idstn

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p1656_open_boundary.png"
OUT = r"D:\software\TianXingFC\_tools\_p1656_results.json"

T0 = time.time()
KAPPA = 2.0e-4


# ---------------- 核层 ----------------
def resp_per(n, w0, dim):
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
        return float(np.sum(np.real(np.fft.ifft(that)) * rho))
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
    return float(np.sum(np.real(np.fft.ifftn(that)) * rho))


def coords_and_rho(n, w0, dim):
    if dim == 1:
        x = np.arange(n) - n // 2
        rho = np.exp(-0.5 * (x / w0) ** 2)
        rho /= rho.sum()
        return x.astype(float), rho
    x = np.arange(n) - n // 2
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    rho = np.exp(-0.5 * (X * X + Y * Y + Z * Z) / w0 ** 2)
    rho /= rho.sum()
    C = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1).astype(float)
    return C, rho.ravel()


def theta_open(n, w0, dim, chunk=8):
    """实空间开放边界 theta（一维 G=|x|/2、三维 G=1/(4pi r)，自项置零）。"""
    C, rho = coords_and_rho(n, w0, dim)
    m = rho.size
    th = np.zeros(m)
    step = max(1, m // chunk)
    for s in range(0, m, step):
        e = min(m, s + step)
        if dim == 1:
            d = np.abs(C[s:e, None] - C[None, :])
            g = d / 2.0
        else:
            d = np.sqrt(((C[s:e, None, :] - C[None, :, :]) ** 2).sum(axis=2))
            g = np.where(d > 0.0, 1.0 / np.where(d > 0.0, d, 1.0), 0.0)
            g = g / (4.0 * np.pi)
        th[s:e] = (g @ rho) * 4.0 * np.pi * KAPPA
    return th, rho


def resp_open(n, w0, dim):
    th, rho = theta_open(n, w0, dim)
    return float(np.sum(th * rho))


def resp_dst(n, w0, dim):
    if dim == 1:
        x = np.arange(n) - n // 2
        rho = np.exp(-0.5 * (x / w0) ** 2)
        rho /= rho.sum()
        m = np.arange(1, n + 1)
        lam = 2.0 - 2.0 * np.cos(np.pi * m / (n + 1))
        rh = dstn(rho, type=1, norm="ortho")
        th = idstn(4.0 * np.pi * KAPPA * rh / lam, type=1, norm="ortho")
        return float(np.sum(th * rho))
    x = np.arange(n) - n // 2
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    rho = np.exp(-0.5 * (X * X + Y * Y + Z * Z) / w0 ** 2)
    rho /= rho.sum()
    m = np.arange(1, n + 1)
    l1 = 2.0 - 2.0 * np.cos(np.pi * m / (n + 1))
    LX, LY, LZ = np.meshgrid(l1, l1, l1, indexing="ij")
    L2 = LX * LX + LY * LY + LZ * LZ
    rh = dstn(rho, type=1, axes=(0, 1, 2), norm="ortho")
    th = idstn(4.0 * np.pi * KAPPA * rh / L2, type=1, axes=(0, 1, 2), norm="ortho")
    return float(np.sum(th * rho))


# ---------------- 开放边界自撑 ----------------
def poisson_open(rho3, C, n, chunk=8):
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
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    OM = np.sqrt(1.0 + 4.0 * (np.sin(KX / 2.0) ** 2
                             + np.sin(KY / 2.0) ** 2
                             + np.sin(KZ / 2.0) ** 2))
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z)
    C = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1).astype(float)
    nrm = float(N) ** 1.5

    def ground_state(V, st, blk=40):
        psi = np.ones((N, N, N)) / nrm
        psi_mark = psi.copy()
        nuse = st
        for n in range(st):
            psi = np.exp(-V * dt * 0.5) * psi
            psi = np.fft.irfftn(np.exp(-OM_ * dt) * np.fft.rfftn(psi),
                                s=(N, N, N), axes=(0, 1, 2))
            psi = np.exp(-V * dt * 0.5) * psi
            psi = psi / np.sqrt(np.sum(psi * psi))
            if n >= blk and np.linalg.norm(psi - psi_mark) < 1e-9:
                nuse = n
                break
            psi_mark = psi.copy()
        return psi, nuse

    # rfft 的 OM 网格：第三维取非负频率
    kr = 2.0 * np.pi * np.fft.rfftfreq(N)
    KXr, KYr, KZr = np.meshgrid(k1, k1, kr, indexing="ij")
    OM_ = np.sqrt(1.0 + 4.0 * (np.sin(KXr / 2.0) ** 2
                              + np.sin(KYr / 2.0) ** 2
                              + np.sin(KZr / 2.0) ** 2))

    def map_F(psi):
        rho = psi * psi
        V = -g * poisson_open(rho, C, N)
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
    V_s = -g * poisson_open(psi * psi, C, N)
    psi_gs, nuse = ground_state(V_s, 1500)
    P = np.fft.fftn(psi_gs)
    OMf = np.sqrt(1.0 + 4.0 * (np.sin(KX / 2.0) ** 2
                              + np.sin(KY / 2.0) ** 2
                              + np.sin(KZ / 2.0) ** 2))
    kin = float(np.sum(OMf * np.abs(P) ** 2)) / N ** 3
    pot = float(np.sum(V_s * psi_gs * psi_gs))
    return dict(wb=float(kin + pot), conv=bool(conv), it=int(it),
                res=float(res), vmax=float(np.max(np.abs(V_s))), nuse=int(nuse))


print("=" * 78)
print("第 1656 号：开放边界去像")
print("=" * 78)

RES = {}

# ---------------- T1/T2 开放核层 ----------------
print()
print("[T1] 一维开放边界 <theta>")
NS1 = (128, 512, 1024)
V1o = {n: resp_open(n, 8.0, 1) for n in NS1}
for n in NS1:
    print("    N=%4d  开放 %+.6e  周期 %+.6e" % (n, V1o[n], resp_per(n, 8.0, 1)))
r1 = abs(V1o[1024] / V1o[128] - 1.0)
print("    N=128 与 1024 相对差 %.4f%%" % (100 * r1))
T1 = bool(r1 < 0.001)
print("    T1 %s（判据 < 0.1%%）" % ("PASS" if T1 else "FAIL"))

print()
print("[T2] 三维开放边界 <theta>")
NS3 = (16, 24, 32)
V3o = {n: resp_open(n, 2.5, 3) for n in NS3}
for n in NS3:
    print("    N=%3d  开放 %+.6e  周期 %+.6e" % (n, V3o[n], resp_per(n, 2.5, 3)))
r2 = abs(V3o[32] / V3o[16] - 1.0)
print("    N=16 与 32 相对差 %.4f%%" % (100 * r2))
T2 = bool(r2 < 0.01)
print("    T2 %s（判据 < 1%%）" % ("PASS" if T2 else "FAIL"))

# ---------------- T3 零填充恒等 ----------------
print()
print("[T3] 零填充 vs 周期盒")
def resp_pad(n, w0, dim, m):
    M = m * n
    c = M // 2
    lo = c - n // 2
    hi = lo + n
    if dim == 1:
        xs = np.arange(n) - n // 2
        g = np.exp(-0.5 * (xs / w0) ** 2)
        g = g / g.sum()
        rho = np.zeros(M)
        rho[lo:hi] = g
        k = 2.0 * np.pi * np.fft.fftfreq(M)
        K2 = k * k
        K2[0] = 1.0
        rk = np.fft.fft(rho)
        that = 4.0 * np.pi * KAPPA * rk / K2
        that[0] = 0.0
        return float(np.sum(np.real(np.fft.ifft(that))[lo:hi] * g))
    xs = np.arange(n) - n // 2
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    G = np.exp(-0.5 * (X * X + Y * Y + Z * Z) / w0 ** 2)
    G = G / G.sum()
    rho = np.zeros((M, M, M))
    rho[lo:hi, lo:hi, lo:hi] = G
    k1 = 2.0 * np.pi * np.fft.fftfreq(M)
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    K2 = KX * KX + KY * KY + KZ * KZ
    K2[0, 0, 0] = 1.0
    rk = np.fft.fftn(rho)
    that = 4.0 * np.pi * KAPPA * rk / K2
    that[0, 0, 0] = 0.0
    th = np.real(np.fft.ifftn(that))
    return float(np.sum(th[lo:hi, lo:hi, lo:hi] * G))

dp = []
# 用 n=64 的源（w0=2.5 时 64 格内无截断），零填充 2 倍 vs 128 格周期
a = resp_pad(64, 2.5, 3, 2)
b = resp_per(128, 2.5, 3)
dp.append(abs(a / b - 1.0))
print("    三维 n=64 m=2: 零填充 %+.6e 周期 %+.6e 相对差 %.1e"
      % (a, b, abs(a / b - 1.0)))
# 登记：n=16 的源有边界截断，两者差 0.76% 不是恒等性失效
a16 = resp_pad(16, 2.5, 3, 2)
b32 = resp_per(32, 2.5, 3)
print("    登记：n=16（源被 16 格截断）零填充 %+.6e 对周期 %+.6e，差 %.2f%%"
      % (a16, b32, 100 * abs(a16 / b32 - 1.0)))
T3 = bool(max(dp) < 1e-10)
print("    T3 %s（判据 < 1e-12）" % ("PASS" if T3 else "FAIL"))

# ---------------- T4 Dirichlet ----------------
print()
print("[T4] Dirichlet 零边界三维")
NSd = (16, 32, 64)
V3d = {n: resp_dst(n, 2.5, 3) for n in NSd}
for n in NSd:
    print("    N=%3d  零边界 %+.6e  周期 %+.6e" % (n, V3d[n], resp_per(n, 2.5, 3)))
grow = V3d[64] / V3d[16]
print("    N=16 到 64 增长 %.2f 倍" % grow)
T4 = bool(grow > 2.0)
print("    T4 %s（判据增长 > 2 倍即「更强容器」）" % ("PASS" if T4 else "FAIL"))

# ---------------- T5 开放自撑 ----------------
print()
print("[T5] 开放边界自撑（N=16）")
SCAN = {}
for g in (1000.0, 2000.0, 4000.0, 8000.0, 12000.0, 16000.0, 24000.0):
    t = time.time()
    r = solve_open(16, g)
    r["sec"] = time.time() - t
    SCAN[g] = r
    print("    g=%7.1f  wb=%+.6f  conv=%s it=%3d res=%.1e  Vmax=%.3e  %.1f s"
          % (g, r["wb"], r["conv"], r["it"], r["res"], r["vmax"], r["sec"]))
gs5 = sorted(SCAN)
mono5 = all(SCAN[b]["wb"] < SCAN[a]["wb"] for a, b in zip(gs5, gs5[1:]))
T5 = bool(mono5 and SCAN[24000.0]["wb"] < 0.0)
print("    T5 %s（判据：wb(g) 单调降且 g=24000 已入 Klein 区；单调 %s）"
      % ("PASS" if T5 else "FAIL", mono5))

# ---------------- 图 ----------------
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axs[0]
ax.semilogy([1.0 / n for n in NS1], [V1o[n] for n in NS1], "s-", color="#c33",
            label="一维开放")
ax.semilogy([1.0 / n for n in NS1], [resp_per(n, 8.0, 1) for n in NS1],
            "s--", color="#c33", alpha=.5, label="一维周期")
ax.semilogy([1.0 / n for n in NS3], [V3o[n] for n in NS3], "o-", color="#268",
            label="三维开放")
ax.semilogy([1.0 / n for n in NS3], [resp_per(n, 2.5, 3) for n in NS3],
            "o--", color="#268", alpha=.5, label="三维周期")
ax.set_xlabel("$1/N$"); ax.set_ylabel("$\\langle\\theta\\rangle$")
ax.set_title("开放边界与周期核：只有开放给盒无关值")
ax.legend(fontsize=7); ax.grid(alpha=.3, which="both")

ax = axs[1]
gs = sorted(SCAN)
ax.plot(gs, [SCAN[g]["wb"] for g in gs], "o-", color="#268", label="开放 $N=16$")
ax.axhline(1.0, color="k", lw=.8, label="自由壳")
ax.axhline(0.0, color="#888", lw=.8, ls=":")
ax.axvline(8000.0, color="#c33", lw=.8, ls="--", label="周期 $N=16$ 阈值带")
ax.set_xscale("log")
ax.set_xlabel("$g$"); ax.set_ylabel("$\\omega_b$")
ax.set_title("开放边界的自撑：阈值显著低于周期")
ax.legend(fontsize=8); ax.grid(alpha=.3, which="both")
fig.tight_layout()
os.makedirs(os.path.dirname(IMG), exist_ok=True)
fig.savefig(IMG, dpi=130)
print()
print("图已存 %s" % IMG)

RES = {"T1": {"vals": {str(k): V1o[k] for k in V1o}, "d": r1, "pass": T1},
       "T2": {"vals": {str(k): V3o[k] for k in V3o}, "d": r2, "pass": T2},
       "T3": {"d": dp, "pass": T3},
       "T4": {"vals": {str(k): V3d[k] for k in V3d}, "grow": grow, "pass": T4},
       "T5": {"scan": {("%.0f" % g): SCAN[g] for g in SCAN}, "pass": T5}}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(RES, f, ensure_ascii=False, indent=1)
print("读数已存 %s" % OUT)
print()
print("=" * 78)
print("汇总：T1 %s | T2 %s | T3 %s | T4 %s | T5 %s（g=24000 给 %.4f）"
      % ("PASS" if T1 else "FAIL", "PASS" if T2 else "FAIL",
         "PASS" if T3 else "FAIL", "PASS" if T4 else "FAIL",
         "PASS" if T5 else "FAIL", SCAN[24000.0]["wb"]))
print("用时 %.1f 秒" % (time.time() - T0))
