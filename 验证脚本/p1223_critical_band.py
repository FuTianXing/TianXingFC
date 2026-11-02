# -*- coding: utf-8 -*-
"""自撑窄带临界行为：κ_c 侧发散方向终判、κ_max 定位与盒依赖对照（判据第 1223 号）。

三维推广阶段 1 遗留收口（第 1130 号移交）。判据设计见
[[内部草稿/判据设计-自撑窄带临界行为：κ_c侧发散方向终判、κ_max定位与盒依赖对照（第1223号）]]。

  SV  双桥对表：kappa=1.20 对 p1042（W/E/tloc = 3.2711/0.845103/0.344755，<=1%）；
      kappa=1.30 对 p1130 入库 JSON 全精度值（<=1%）。
  T   发散方向终判（唯一 PASS/FAIL 门）：W(0.90) 盒系列（N=32/48/64）1/N 外推
      修正后重算 W(0.90)/W(1.30) 比值，对 p1130 的 1.730 定量重判；三出口
      合取——比值>=2.0 翻案 / <2.0 但低端加密序列仍升（慢化区更深）/
      低端平台或回落（有限宽度收官）。
  C1  低端加密扫描（形态交付）：kappa in {0.87,0.88,0.89,0.90,0.92}，W 序列
      形态分类 + 局部弹性带（幂次不立门）。
  C2  κ_c 盒依赖（读数交付）：低端收敛边界在 N=48 复扫二分定位 κ_c(48)，
      对 p1032 的 κ_c(32)≈0.86 对表。
  C3  κ_max 定位（读数交付）：theta_max(kappa) 序列对根式边界 0.5 线性插值，
      kappa in {1.40,1.50,1.60}。

装置：p1042/p1130 逐字同源（build/poisson_zero/root_well/grad_sq/t00/
ground_imag/width/theta_loc/iterate，alpha=0.5、n_in=800、dtau=0.1、
tol=1e-5、n_out=200）。检查点续跑 _tools/_p1223_critical.json。
预算约 1 至 1.5 小时。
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

N32 = 32
LOW_GRID = [0.87, 0.88, 0.89, 0.90, 0.92]
MID_GRID = [1.00, 1.20, 1.30]
HIGH_GRID = [1.40, 1.50, 1.60]
W_BOX_GATE = lambda n: 0.25 * n
CKPT = "_tools/_p1223_critical.json"

REF_1042 = dict(w=3.2711, E=0.845103, tloc=0.344755)   # 第 1042 号 K1
D30 = json.load(open("_tools/_p1130_results.json"))
REF_1130 = D30["runs"]["1.3"]                          # 全精度（勿用注记打印值）
RATIO_1130 = 1.730                                     # 第 1130 号 G4 实测


# ---------------- 装置（与 p1130_family_power_3d.py 逐字同源） ----------------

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


def lin_extrap(vals, ns):
    """1/N 线性外推截距（p1189 同款）。"""
    x = 1.0 / np.array(ns, dtype=float)
    y = np.array(vals, dtype=float)
    b, a = np.polyfit(x, y, 1)
    return float(a)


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
    print("  %s: conv=%s(%d 轮) W=%.4f E=%.6f tmax=%.4f tloc=%.5f rho=%.4f（%.0f s）"
          % (key, r["conv"], r["n"], r["w"], r["E"], r["tmax"],
             r["tloc"], r["rho"], r["wall"]), flush=True)
    return r


# ================= SV（双桥对表） =================

print("== SV：kappa=1.20 对 p1042、kappa=1.30 对 p1130（全精度）==", flush=True)
r12 = run("1.20@32", N32, 1.20)
r13 = run("1.30@32", N32, 1.30)
dev42 = max(abs(r12["w"] / REF_1042["w"] - 1.0),
            abs(r12["E"] / REF_1042["E"] - 1.0),
            abs(r12["tloc"] / REF_1042["tloc"] - 1.0))
dev30 = max(abs(r13["w"] / REF_1130["w"] - 1.0),
            abs(r13["E"] / REF_1130["E"] - 1.0),
            abs(r13["tloc"] / REF_1130["tloc"] - 1.0))
print("  p1042 桥最大相对差 %.2e（门 1e-2）；p1130 桥最大相对差 %.2e"
      % (dev42, dev30), flush=True)
sv = (dev42 <= 1e-2) and (dev30 <= 1e-2)
print("  SV -> %s" % ("PASS" if sv else "FAIL"), flush=True)
if not sv:
    raise SystemExit("SV 未过：装置与上游不同源，停止")

# ================= C1（低端加密）与 C3（高端延展），N=32 =================

print("== C1 低端加密 + C3 高端延展（N=32）==", flush=True)
low = {}
for kap in LOW_GRID:
    low[kap] = run("%.2f@32" % kap, N32, kap)
high = {}
for kap in HIGH_GRID:
    high[kap] = run("%.2f@32" % kap, N32, kap)

w_seq = [(kap, low[kap]["w"], low[kap]["conv"]) for kap in LOW_GRID]
print("  W 低端序列：" + "  ".join("%.2f:%.3f%s" % (k, w, "" if c else "(未收敛)")
                                  for k, w, c in w_seq), flush=True)
# 物理方向：kappa 减小（向 kappa_c 逼近）时 W 增大——严格单调判（逐档同向，
# 不设倍数系数：1130 G4 与本脚本首版 1.02 系数同属无预算直觉系数，弃用）
rising = all(w_seq[i][1] > w_seq[i + 1][1] for i in range(len(w_seq) - 1))
print("  低端走向（0.92→0.87 方向）：%s"
      % ("严格单调上升" if rising else "非单调/平台"), flush=True)

th_seq = [(kap, high[kap]["tmax"], high[kap]["conv"], high[kap]["rho"],
           high[kap]["w"], high[kap]["E"]) for kap in HIGH_GRID]
print("  高端序列：" + "  ".join(
    "%.2f:tmax=%.4f conv=%s rho=%.3f W=%.3f E=%.4f"
    % t for t in th_seq), flush=True)
# 分支结构判读：theta_max(kappa) 非单调（强解在 kappa_c 之上若被弱解取代，
# 序列断裂）时 kappa_max 的机制是不动点分支消失（鞍结型）而非 theta=0.5
# 根式越界——定位「分支消失带」= 强慢化未收敛档与弱解档之间。
mono_th = all(th_seq[i + 1][1] >= th_seq[i][1] for i in range(len(th_seq) - 1))
if mono_th and th_seq[0][1] < 0.5:
    kmax_fit = float(np.interp(0.5, [t[1] for t in th_seq],
                               [t[0] for t in th_seq]))
    branch = "theta=0.5 根式越界型"
else:
    kmax_fit = float("nan")
    nconv = [t[0] for t in th_seq if not t[2]]
    branch = "分支消失型（强解于 %s 档强慢化、后档收敛到弱解）" % nconv
print("  C3 kappa_max 机制：%s；定位带 %s" % (branch, "%.3f" % kmax_fit
                                             if kmax_fit == kmax_fit else "见上"),
      flush=True)

# ================= T（盒系列外推对账）与 C2（κ_c 盒依赖） =================

print("== T：W(0.90) 盒系列 N=32/48/64 外推 ==", flush=True)
w90 = {N32: low[0.90]["w"]}
for Nn in (48, 64):
    if low[0.90]["conv"]:
        r = run("0.90@%d" % Nn, Nn, 0.90)
        w90[Nn] = r["w"]
w90_inf = lin_extrap(list(w90.values()), list(w90.keys()))
# 保守截距：末两点斜率外推（全点线性在增量骤减时过修的镜像——1/N 线性
# 假定增量比 0.5，实测增量比越小截距越被多拉）
ns2 = sorted(w90.keys())[-2:]
b2 = (w90[ns2[0]] - w90[ns2[1]]) / (1.0 / ns2[0] - 1.0 / ns2[1])
w90_cons = w90[ns2[1]] - b2 / ns2[1]
ratio = w90_inf / r13["w"]
ratio_cons = w90_cons / r13["w"]
print("  W(0.90)：N32=%.4f N48=%s N64=%s -> 外推 %.4f（保守 %.4f）"
      % (w90[N32], "%.4f" % w90[48] if 48 in w90 else "—",
         "%.4f" % w90[64] if 64 in w90 else "—", w90_inf, w90_cons), flush=True)
print("  修正后比值 %.4f（保守 %.4f）对 p1130 实测 %.3f"
      % (ratio, ratio_cons, RATIO_1130), flush=True)

print("== C2：κ_c(N=48) 二分定位 ==", flush=True)
kc48 = None
if low[0.87]["conv"]:
    lo, hi = 0.80, 0.87          # N=48 在 hi 收敛，向 lo 二分
    for _ in range(3):
        mid = 0.5 * (lo + hi)
        r = run("ksearch@%.3f@48" % mid, 48, round(mid, 3))
        if r["conv"]:
            hi = mid
        else:
            lo = mid
    kc48 = hi
    print("  kappa_c(N=48) ∈ (%.3f, %.3f]，取 %.3f（p1032 的 kappa_c(32)≈0.86）"
          % (lo, hi, kc48), flush=True)
else:
    print("  kappa=0.87 在 N=32 已不收敛，κ_c 盒依赖改由低端序列登记", flush=True)

# ---- T 终判（依赖 C2 的 kappa_c 漂移判混层）----
# 混层判：盒外推三点是否在同一「距临界距离」——kappa_c(N) 漂移使固定 kappa
# 网格跨越临界区（N=32 的 0.90 在临界区、N>=48 的 0.90 已远离），外推口径
# 自动标记混层，比值读数带混层口径登记。
mixed = (kc48 is not None) and abs(kc48 - 0.86) > 0.02

t_verdict = None
if mixed:
    t_verdict = ("MIXED（混层不可判：kappa_c(N) 漂移 %.2f->%.2f 使盒系列三点"
                 "跨临界距离不固定，比值 %.2f（保守 %.2f）带混层口径登记；"
                 "低端序列口径 %s——发散方向在 N=32 序列意义下 %s，定量形态"
                 "需要固定 kappa-kappa_c 的对照设计，移交后续）"
                 % (0.86, kc48, ratio, ratio_cons,
                    "严格单调上升" if rising else "非单调/平台",
                    "成立" if rising else "不成立"))
elif ratio_cons >= 2.0:
    t_verdict = "PASS（G4 翻案：发散方向成立——外推修正把比值推过 2.0）"
elif rising:
    t_verdict = ("PARTIAL（发散方向在序列口径成立但定量形态未定：低端加密序列"
                 "持续上升，比值 %.2f（保守 %.2f）低于 2.0）" % (ratio, ratio_cons))
else:
    t_verdict = "FAIL（有限宽度收官：低端平台或回落，G4 判否定案）"
print("  T -> %s" % t_verdict, flush=True)

# ================= 结果落盘与图 =================

out = dict(sv=sv, dev42=dev42, dev30=dev30, low=low, high=high,
           w90=w90, w90_inf=w90_inf, ratio=ratio, t_verdict=t_verdict,
           rising=rising, kmax_fit=kmax_fit, kc48=kc48,
           ratio_1130=RATIO_1130)
with open("_tools/_p1223_results.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1, default=float)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
ax = axes[0]
kk = [k for k, _, _ in w_seq]
ww = [w for _, w, _ in w_seq]
ax.plot(kk, ww, "o-", label=r"$W(\kappa)$ N=32")
if len(w90) > 1:
    ax.plot(list(w90.keys()), list(w90.values()), "s--", color="gray",
            label=r"$W(0.90)$ 盒系列")
    ax.plot([0], [w90_inf], "*", ms=13, color="red")
ax.axvline(0.86, ls=":", color="gray", lw=1)
ax.text(0.862, ax.get_ylim()[0] + 0.2, r"$\kappa_c(32)\approx0.86$", fontsize=8)
ax.set_xlabel(r"$\kappa$")
ax.set_ylabel(r"$W$（rms 半径）")
ax.set_title("低端加密序列与盒外推（星号为外推）")
ax.legend(fontsize=8)
ax = axes[1]
kh = [t[0] for t in th_seq]
th = [t[1] for t in th_seq]
rh = [t[3] for t in th_seq]
ax.plot(kh, th, "o-", label=r"$\theta_{\max}(\kappa)$")
ax.axhline(0.5, ls=":", color="gray", lw=1)
ax.text(1.41, 0.505, r"根式边界 $\theta=0.5$", fontsize=8)
ax2 = ax.twinx()
ax2.plot(kh, rh, "^--", color="orange", alpha=0.7, label=r"$\rho_{\rm iter}$")
ax2.set_ylabel(r"$\rho_{\rm iter}$", color="orange")
ax.set_xlabel(r"$\kappa$")
ax.set_ylabel(r"$\theta_{\max}$")
kmax_txt = (r"高端延展：$\kappa_{\max}$ 分支消失带（1.40 强慢化、1.50 弱解）"
            if kmax_fit != kmax_fit else
            r"高端延展：$\kappa_{\max}\approx%.2f$ 与上界慢化" % kmax_fit)
ax.set_title(kmax_txt)
ax.legend(fontsize=8, loc="upper left")
ax2.legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig("images/p1223_critical_band.png", dpi=150)
print("图：images/p1223_critical_band.png")
print("done", flush=True)
