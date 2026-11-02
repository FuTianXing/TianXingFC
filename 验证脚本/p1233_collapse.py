# -*- coding: utf-8 -*-
"""固定临界距离的跨盒对照：κ_c 每盒自定位、W(δ) 数据坍缩与发散形态终判（判据第 1233 号）。

三维推广阶段 1 遗留二次收口（第 1223 号 T 混层第四态的正确工具轮）。判据设计见
[[内部草稿/判据设计-固定临界距离的跨盒对照：κ_c每盒自定位、W(δ)数据坍缩与发散形态终判（第1233号）]]。

  SV  协议桥：kappa=1.20@32 对 p1042（<=1%）。
  D1  data collapse 主判据：三盒 W(δ) 曲线相对散布 <=5%（预算：δ 定位 ±0.006
      x 低端弹性 1.6%/0.01κ 约 ±1%，门有 2 倍冗余）。
  D2  W(δ) 形态终判（三出口）：持续上升无平台（发散方向成立）/ 低端平台
      （有限宽度收官）/ 不收敛先于平台（慢化遮挡，登记）。
  D3  κ_c 自定位 vs p1221 曲线（0.7477+2.56/N）偏差表（预期 <=0.01）。

装置：p1042/p1130/p1223 逐字同源。三盒 N in {32,48,64}；δ in
{0.02,0.04,0.06,0.10}，kappa = κ_c(N) + δ（精确档）。检查点续跑
_tools/_p1233_collapse.json。预算约 2 小时。
"""
import json
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"

BOXES = (32, 48, 64)
DELTAS = (0.02, 0.04, 0.06, 0.10)
CKPT = "_tools/_p1233_collapse.json"
REF_1042 = dict(w=3.2711, E=0.845103, tloc=0.344755)
# p1221 曲线：κ_c(N) = 0.7477 + 2.56/N
KC_CURVE = lambda n: 0.7477 + 2.56 / n
BISECT = {32: (0.82, 0.87, 3), 48: (0.79, 0.81, 1), 64: (0.76, 0.81, 3)}


# ---------------- 装置（与 p1223_critical_band.py 逐字同源） ----------------

def build(N):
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
    return dict(N=N, K2s=K2s, OM=OM, R=R, k1=k1)


def poisson_zero(g, src, kappa):
    that = 4.0 * np.pi * kappa * np.fft.fftn(src) / g["K2s"]
    that[0, 0, 0] = 0.0
    return np.real(np.fft.ifftn(that))


def root_well(theta):
    return np.sqrt(np.maximum(1.0 - 2.0 * theta, 1e-14)) - 1.0


def grad_sq(psi, g):
    P = np.fft.fftn(psi)
    k1 = g["k1"].reshape(-1, 1, 1)
    gx = np.fft.ifftn(1j * k1 * P)
    k2 = g["k1"].reshape(1, -1, 1)
    gy = np.fft.ifftn(1j * k2 * P)
    k3 = g["k1"].reshape(1, 1, -1)
    gz = np.fft.ifftn(1j * k3 * P)
    return np.abs(gx) ** 2 + np.abs(gy) ** 2 + np.abs(gz) ** 2


def t00(psi, V, g):
    w = np.abs(psi) ** 2
    return 0.5 * grad_sq(psi, g) + w + V * w


def ground_imag(psi, V, g, dtau=0.1, n_iter=800):
    decay = np.exp(-g["OM"] * dtau)
    half = np.exp(-V * dtau * 0.5)
    for _ in range(n_iter):
        psi = half * psi
        psi = np.fft.ifftn(decay * np.fft.fftn(psi))
        psi = half * psi
        psi = psi / np.sqrt(np.sum(np.abs(psi) ** 2))
    E = float(np.real(np.sum(np.conj(psi) * np.fft.ifftn(
        g["OM"] * np.fft.fftn(psi)))) + np.sum(V * np.abs(psi) ** 2))
    return psi, E


def width(psi, g):
    return float(np.sqrt(np.sum(g["R"] ** 2 * np.abs(psi) ** 2)))


def theta_loc(theta, g):
    Nn = g["N"]
    c = Nn // 2
    t0 = float(theta[c, c, c])
    sh = (g["R"] >= 0.40 * Nn) & (g["R"] < 0.49 * Nn)
    far = float(theta[sh].mean()) if sh.any() else 0.0
    return t0 - far


def iterate(Nn, kappa, w_src=4.0, alpha=0.5, n_out=200, n_in=800,
            dtau=0.1, tol=1e-5):
    g = build(Nn)
    psi = np.exp(-0.5 * (g["R"] / w_src) ** 2).astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    V = np.zeros_like(g["R"])
    dhist, rhist = [], []
    dprev = None
    for it in range(n_out):
        rho_src = t00(psi, V, g)
        theta = poisson_zero(g, rho_src, kappa)
        V = root_well(theta)
        psi_new, E = ground_imag(psi, V, g, dtau=dtau, n_iter=n_in)
        d = float(np.sqrt(np.sum(np.abs(psi_new - psi) ** 2)))
        psi = (1 - alpha) * psi + alpha * psi_new
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        dhist.append(d)
        if dprev is not None and dprev > 1e-12:
            rhist.append(d / dprev)
        dprev = d
        if d < tol:
            break
    return dict(w=width(psi, g), E=E, dom=float(1.0 - E),
                tmax=float(theta.max()), tloc=theta_loc(theta, g),
                rho=float(np.mean(rhist[-10:])) if rhist else 1.0,
                n=len(dhist), conv=bool(dhist[-1] <= tol))


def load_ckpt():
    if os.path.exists(CKPT):
        with open(CKPT, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_ckpt(d):
    with open(CKPT, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1, default=float)


def run(key, Nn, kappa):
    ckpt = load_ckpt()
    if key in ckpt:
        return ckpt[key]
    t0 = time.time()
    r = iterate(Nn, kappa)
    r["wall"] = time.time() - t0
    ckpt = load_ckpt()
    ckpt[key] = r
    save_ckpt(ckpt)
    print("  %s: conv=%s(%d 轮) W=%.4f E=%.6f rho=%.4f（%.0f s）"
          % (key, r["conv"], r["n"], r["w"], r["E"], r["rho"], r["wall"]),
          flush=True)
    return r


# ================= SV（协议桥） =================

print("== SV：kappa=1.20@32 对 p1042 ==", flush=True)
r12 = run("1.20@32", 32, 1.20)
dev = max(abs(r12["w"] / REF_1042["w"] - 1.0),
          abs(r12["E"] / REF_1042["E"] - 1.0),
          abs(r12["tloc"] / REF_1042["tloc"] - 1.0))
print("  最大相对差 %.2e（门 1e-2）-> %s" % (dev, "PASS" if dev <= 1e-2 else "FAIL"),
      flush=True)
if dev > 1e-2:
    raise SystemExit("SV 未过，停止")

# ================= D3 前置：κ_c 每盒自定位（二分，收敛口径） =================

print("== κ_c 每盒自定位（收敛口径二分）==", flush=True)
kc = {}
for Nn in BOXES:
    lo, hi, n_iter_b = BISECT[Nn]
    for i in range(n_iter_b):
        mid = 0.5 * (lo + hi)
        r = run("kc@%.4f@%d" % (mid, Nn), Nn, round(mid, 4))
        if r["conv"]:
            hi = mid
        else:
            lo = mid
    kc[Nn] = hi
    print("  kappa_c(N=%d) ∈ (%.4f, %.4f]，取 %.4f；p1221 曲线 %.4f（差 %+.4f）"
          % (Nn, lo, hi, kc[Nn], KC_CURVE(Nn), kc[Nn] - KC_CURVE(Nn)), flush=True)

d3_dev = {Nn: kc[Nn] - KC_CURVE(Nn) for Nn in BOXES}
d3_ok = all(abs(v) <= 0.01 for v in d3_dev.values())
print("  D3 -> %s（各盒差 %s）"
      % ("PASS" if d3_ok else "超出带（读数呈现）",
         "  ".join("N=%d:%+.4f" % (n, d3_dev[n]) for n in BOXES)), flush=True)

# ================= 固定 δ 对照 =================

print("== 固定 δ 对照：kappa = κ_c(N) + δ ==", flush=True)
wmap = {}
for Nn in BOXES:
    for dl in DELTAS:
        kap = round(kc[Nn] + dl, 4)
        r = run("%.4f@%d" % (kap, Nn), Nn, kap)
        wmap["%d@%.2f" % (Nn, dl)] = dict(kappa=kap, w=r["w"], conv=r["conv"],
                                          rho=r["rho"])

# ================= D1（数据坍缩）与 D2（形态终判） =================

print("== D1：三盒 W(δ) 坍缩（基准 N=32）==", flush=True)
w32 = {dl: wmap["32@%.2f" % dl] for dl in DELTAS}
collapse_dev = {}
for Nn in (48, 64):
    devs = []
    for dl in DELTAS:
        cell = wmap["%d@%.2f" % (Nn, dl)]
        base = w32[dl]
        if cell["conv"] and base["conv"]:
            devs.append(abs(cell["w"] / base["w"] - 1.0))
    collapse_dev[Nn] = max(devs) if devs else float("nan")
    print("  N=%d 最大散布 %.3f（收敛档 %d/4）" % (Nn, collapse_dev[Nn], len(devs)),
          flush=True)
d1 = all(v == v and v <= 0.05 for v in collapse_dev.values())
print("  D1 -> %s（门 5%%）" % ("PASS（坍缩成立）" if d1 else "FAIL（坍缩不成立）"),
      flush=True)

print("== D2：W(δ) 形态终判 ==", flush=True)
seq32 = [(dl, w32[dl]["w"], w32[dl]["conv"]) for dl in DELTAS]
seq32_desc = list(reversed(seq32))     # δ 从大到小（→0 方向）
print("  W(δ) N=32：" + "  ".join("%.2f:%.3f%s" % (d, w, "" if c else "(未收敛)")
                                  for d, w, c in seq32), flush=True)
convs = [c for _, _, c in seq32_desc]
if not all(convs):
    slow_at = [d for (d, _, c), cc in zip(seq32_desc, convs) if not c][0]
    d2 = "SLOW（慢化遮挡：δ=%.2f 档先于平台出现不收敛，形态登记为遮挡）" % slow_at
else:
    # seq32_desc 是 δ 递减序（0.10→0.02）：δ→0 时 W 增大 ⇒ 序列值应递增。
    # 方向自检（防第三次反号）：首末两点直接对读打印。
    print("  方向核对：W(δ=0.02)=%.3f 对 W(δ=0.10)=%.3f（δ→0 端更大为升）"
          % (seq32_desc[-1][1], seq32_desc[0][1]), flush=True)
    rising = all(seq32_desc[i][1] < seq32_desc[i + 1][1]
                 for i in range(len(seq32_desc) - 1))
    if rising:
        d2 = "RISE（发散方向成立：W(δ) 随 δ→0 持续上升、无平台%s）"
        d2 = d2 % ("，坍缩成立下结论跨盒有效" if d1 else "，仅 N=32 口径")
    else:
        d2 = "PLAT（有限宽度收官：低端平台，G4 判否定案）"
print("  D2 -> %s" % d2, flush=True)

# ================= 结果落盘与图 =================

out = dict(sv=dev <= 1e-2, kc=kc, d3_dev=d3_dev, d3_ok=d3_ok, wmap=wmap,
           collapse_dev=collapse_dev, d1=d1, d2=d2)
with open("_tools/_p1233_results.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1, default=float)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
ax = axes[0]
for Nn, mk in zip(BOXES, "os^"):
    xs, ys, cs = [], [], []
    for dl in DELTAS:
        cell = wmap["%d@%.2f" % (Nn, dl)]
        xs.append(dl)
        ys.append(cell["w"])
        cs.append(cell["conv"])
    ax.plot(xs, ys, mk + "-", label=r"$N=%d$" % Nn)
    for x, y, c in zip(xs, ys, cs):
        if not c:
            ax.plot([x], [y], "x", ms=11, color="red")
ax.set_xlabel(r"$\delta=\kappa-\kappa_c(N)$")
ax.set_ylabel(r"$W$（rms 半径）")
ax.set_title(r"$W(\delta)$ 跨盒对照（×为未收敛档）")
ax.legend(fontsize=8)
ax = axes[1]
ns = sorted(BOXES)
ax.plot(ns, [kc[n] for n in ns], "o-", label=r"自定位 $\kappa_c(N)$")
xs = np.linspace(30, 66, 50)
ax.plot(xs, KC_CURVE(xs), "--", color="gray",
        label=r"p1221 曲线 $0.7477+2.56/N$")
ax.set_xlabel(r"$N$")
ax.set_ylabel(r"$\kappa_c$")
ax.set_title(r"$\kappa_c$ 自定位对表（最大差 $%.3f$）"
             % max(abs(v) for v in d3_dev.values()))
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("images/p1233_collapse.png", dpi=150)
print("图：images/p1233_collapse.png")
print("done", flush=True)
