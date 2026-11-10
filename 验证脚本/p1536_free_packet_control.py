# -*- coding: utf-8 -*-
"""
第 1536 号：自由包对照——c0 缺口归井装置还是归理论式的谱加权

背景
----
第 1520 号测出收缩井 D 组合的 c0 只有理论的 0.726 至 0.879（缺口 12% 至 27%）。
第 1530 号把缺口归为「两参数拟合吸收 xi^-2」，该归因被判否；随后又提出
「理论式用载波单点 f(k_mod)、真实应按谱加权 <f> 取值」作为主因候选。
第 842 号另有一条已判结论：外部阱档的相位推进率不遵循 1/gamma（v=0.30 时
读数比 1.0341、实测降幅与应有降幅之比 0.29），而自由包档在 10^-5 量级上给出
(1/gamma)(1+k_0^4/12)。

本轮用自由包作对照，把「缺口归井」与「缺口归理论式」做成可判的二分。

理论期望（写判据之前先立）
--------------------------
其一，自由包无井，格点色散 omega_lat = sqrt(1+p^2)（p = 2 sin(k/2)），
连续色散 omega_cont = sqrt(1+k^2)，两者之差 f(k) = 4 sin^2(k/2) - k^2。
相对偏差的一阶式即 |f|/(2 omega_cont^2)，这是本装置上的「理论式」。

其二，谱加权项的量级可先算。f'' = 2(cos k - 1) 恒为负，f 亦为负，故谱宽
使 <f> 更负、|f| 更大，方向是「dev 变大」，与井装置观测到的缺口方向相反。
本装置 sigma = 100 给谱宽 sigma_k = 1/(sqrt2 sigma) = 0.00707，谱加权相对量
约 0.08%，远小于缺口的 12% 至 27%。故包宽扫描若见不到同量级变化，
即可排除谱加权机制。

判据
----
M0 冒烟：k0 = 0.6，测频与格点色散理论值 omega_lat 的相对差 < 10^-4。
M1 主判据：四档 k0（0.4 至 1.0），自由包 dev 与 |f|/(2 omega_cont^2) 的比值
   落 [0.95, 1.05]。本项单看近于恒真（一阶展开），仅作对照基线，
   鉴别力来自与 M2、M3 的联合。
M2 包宽：k0 = 0.6，sigma = 100 与 200 两档，比值相对差 < 2%，判「谱加权
   机制排除」，并报实测方向。
M3 跨装置对照（报告项）：自由包缺口带与第 1520 号井装置缺口带（12% 至 27%）
   的并置。若自由包无缺口而井装置有，缺口归井装置（第 842 号的结论）。

运行：python 验证脚本/p1536_free_packet_control.py（确定性，约 1 分钟）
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

IMG = r"D:\software\TianXingFC\images\p1536_free_packet_control.png"
OUT = r"D:\software\TianXingFC\_tools\_p1536_results.json"

T0 = time.time()
N = 2048
WGAP2 = 1.0
DT = 0.02
TM = 1200.0
EVERY = 4
KS = (0.4, 0.6, 0.8, 1.0)
SIGMAS = (100.0, 200.0)

xs = np.arange(N) - N // 2
xf = xs.astype(float)

# 第 1520 号井装置的缺口带（可测窗口六档）
GAP20 = (-0.325, -0.132)


def free_dev(k0, sigma, T=TM, dt=DT, every=EVERY):
    """自由包（驻波包）：无井格点演化，初值 A(x)cos(kx)、速度为 0。

    驻波包两分量对称，x=0 处相位为 cos(omega t)，振幅随时间缓变但不移动，
    取频不受多普勒项污染。包宽变化只改谱宽，不改中心频率。
    """
    p0 = 2.0 * math.sin(k0 / 2.0)
    wlat = math.sqrt(1.0 + p0 * p0)
    wcont = math.sqrt(1.0 + k0 * k0)
    amp = np.exp(-(xf ** 2) / (4.0 * sigma * sigma))
    phi = amp * np.cos(k0 * xf)
    vel = np.zeros_like(phi)
    cs = []
    nst = int(T / dt)
    for s in range(nst):
        acc = (np.roll(phi, 1) + np.roll(phi, -1) - 2.0 * phi) - WGAP2 * phi
        phi = phi + dt * vel + .5 * dt * dt * acc
        acc2 = (np.roll(phi, 1) + np.roll(phi, -1) - 2.0 * phi) - WGAP2 * phi
        vel = vel + .5 * dt * (acc + acc2)
        if s % every == 0:
            cs.append(float(phi[N // 2]))
    wm, res = freq_refined(np.array(cs), dt * every, wlat)
    return abs(wm - wcont) / wcont, wm, wlat, wcont, res


def freq_refined(cs, dt_s, center, frac=0.05, ncoarse=2001, nfine=201, nstage=2):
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


def theo_free(k0):
    f = 4.0 * math.sin(k0 / 2.0) ** 2 - k0 ** 2
    wcont = math.sqrt(1.0 + k0 * k0)
    return abs(f) / (2.0 * wcont ** 2)


print("=" * 78)
print("第 1536 号：自由包对照（缺口归井还是归理论式）")
print("=" * 78)

# ---------------- M0 冒烟 ----------------
print()
print("[M0] 冒烟：k0=0.6, sigma=100，测频对格点色散理论值")
dev, wm, wlat, wcont, res = free_dev(0.6, 100.0)
rel = abs(wm - wlat) / wlat
print("    w_m=%.9f  omega_lat=%.9f  omega_cont=%.9f  残差比=%.2e"
      % (wm, wlat, wcont, res))
print("    |w_m - omega_lat|/omega_lat = %.2e（判据 < 1e-4）" % rel)
M0 = rel < 1e-4
print("    M0 %s" % ("PASS" if M0 else "FAIL"))
RESULTS = {"M0": {"rel": rel, "pass": bool(M0)}}

# ---------------- M1 四档 k0 ----------------
print()
print("[M1] 四档 k0（sigma=100）：自由包 dev 对理论 |f|/(2 omega_cont^2)")
rows = {}
for k0 in KS:
    dev, wm, wlat, wcont, res = free_dev(k0, 100.0)
    th = theo_free(k0)
    rows[k0] = {"dev": dev, "theo": th, "ratio": dev / th, "res": res,
                "wm": wm, "wlat": wlat, "wcont": wcont}
    print("    k0=%.1f  dev=%.4e  理论=%.4e  比值=%.3f  残差比=%.2e"
          % (k0, dev, th, dev / th, res))
r = np.array([rows[k0]["ratio"] for k0 in KS])
print("    比值带 = [%.3f, %.3f]（判据带 [0.95, 1.05]）" % (r.min(), r.max()))
M1 = bool(r.min() >= 0.95 and r.max() <= 1.05)
print("    M1 %s" % ("PASS" if M1 else "FAIL"))
RESULTS["M1"] = {"rows": {str(k): rows[k] for k in KS},
                 "band": [float(r.min()), float(r.max())], "pass": M1}

# ---------------- M2 包宽 ----------------
print()
print("[M2] 包宽扫描：k0=0.6，sigma=100 与 200")
ratio_s = {}
for sg in SIGMAS:
    dev, wm, wlat, wcont, res = free_dev(0.6, sg)
    ratio_s[sg] = dev / theo_free(0.6)
    print("    sigma=%-4.0f dev=%.4e  比值=%.4f  残差比=%.2e" % (sg, dev, ratio_s[sg], res))
rel_s = abs(ratio_s[200.0] / ratio_s[100.0] - 1)
print("    两档比值相对差 = %.2f%%（判据 < 2%%）" % (100 * rel_s))
M2 = bool(rel_s < 0.02)
print("    M2 %s：谱加权机制%s" % ("PASS" if M2 else "FAIL",
                                  "排除" if M2 else "未排除"))
RESULTS["M2"] = {"ratio": {str(k): v for k, v in ratio_s.items()},
                 "rel": float(rel_s), "pass": M2}

# ---------------- M3 跨装置对照 ----------------
print()
print("[M3] 跨装置对照（报告项）")
free_gap = 1.0 - r.mean()
print("    自由包缺口（1 - 比值均值）= %.2f%%；井装置缺口带 = %.1f%% 至 %.1f%%"
      % (100 * free_gap, 100 * GAP20[1], 100 * GAP20[0]))
print("    若自由包缺口远小于井装置缺口，缺口归井装置（第 842 号：外阱不承载钟慢）")
RESULTS["M3"] = {"free_gap": float(free_gap), "wall_gap": list(GAP20)}

# ---------------- 图 ----------------
fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.3))
kk = np.array(KS)
ax = axs[0]
ax.loglog(kk, [rows[k]["dev"] for k in KS], "o-", color="#268", label="自由包实测 dev")
ax.loglog(kk, [rows[k]["theo"] for k in KS], "s--", color="#c33", label="理论 $|f|/(2\\omega_{\\rm cont}^2)$")
ax.set_xlabel("$k_0$"); ax.set_ylabel("dev"); ax.set_title("自由包：dev 与理论")
ax.legend(fontsize=8); ax.grid(alpha=.3, which="both")

ax = axs[1]
ax.axhline(1.0, color="k", lw=.8)
ax.axhspan(0.95, 1.05, color="#ddf", alpha=.5)
ax.plot(kk, r, "o-", color="#268")
ax.set_xlabel("$k_0$"); ax.set_ylabel("比值"); ax.set_ylim(0.5, 1.2)
ax.set_title("自由包比值带"); ax.grid(alpha=.3)

ax = axs[2]
ax.axhline(1.0, color="k", lw=.8)
ax.plot(list(ratio_s.keys()), [ratio_s[s] for s in SIGMAS], "o-", color="#2a7")
ax.set_xlabel("包宽参数 $\\sigma$"); ax.set_ylabel("比值")
ax.set_title("包宽扫描：谱加权检验"); ax.grid(alpha=.3)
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
print("汇总：M0 %s | M1 %s（比值带 %.3f 至 %.3f）| M2 %s（相对差 %.2f%%）"
      % ("PASS" if M0 else "FAIL", "PASS" if M1 else "FAIL", r.min(), r.max(),
         "PASS" if M2 else "FAIL", 100 * rel_s))
print("用时 %.1f 秒" % (time.time() - T0))
