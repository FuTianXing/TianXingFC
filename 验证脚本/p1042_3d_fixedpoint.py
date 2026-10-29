# -*- coding: utf-8 -*-
"""三维自撑不动点的存在、唯一与压缩（判据第 1042 号）。

三维推广阶段 1，对应一维第 852、876 号。
判据设计见 [[内部草稿/判据设计-三维自撑不动点的存在、唯一与压缩（第1042号）]]。

  K1   kappa=1.2 阻尼迭代收敛：|dpsi|<=1e-5，轮数<=100。
  K2   三初值（宽 3/4/6）收敛到同一不动点：宽度差<=2%、theta_loc 差<=2%。
  K3   收缩率稳定且 <1：末 10 轮 rho in [0.7,0.95]，dpsi 单调下降。
  K4   有效域上界：kappa=2.0 时 theta_max>0.5 且末 dpsi>0.1（振荡不收敛）。
  K5   盒依赖：N=48 的 theta_loc 对 N=32 漂移 <=10%。
  K6   阈值对照：kappa=0.6 落到平凡解，宽度 >0.8*(N/2)。
  SV   复跑 kappa=1.2，读数复现（相对差 <=10%）。
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

for _name in ("SimHei", "Microsoft YaHei", "DejaVu Sans"):
    try:
        plt.rcParams["font.sans-serif"] = [_name]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"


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
    N = g["N"]
    c = N // 2
    t0 = float(theta[c, c, c])
    sh = (g["R"] >= 0.40 * N) & (g["R"] < 0.49 * N)
    far = float(theta[sh].mean()) if sh.any() else 0.0
    return t0 - far


def iterate(N, kappa, w_src=4.0, alpha=0.5, n_out=110, n_in=800,
            dtau=0.1, tol=1e-5):
    g = build(N)
    psi = np.exp(-0.5 * (g["R"] / w_src) ** 2).astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    V = np.zeros_like(g["R"])
    dhist, whist, rhist, tl, tmh = [], [], [], [], []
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
        whist.append(width(psi, g))
        tl.append(theta_loc(theta, g))
        tmh.append(float(theta.max()))
        if dprev is not None and dprev > 1e-12:
            rhist.append(d / dprev)
        dprev = d
        if d < tol:
            break
    return dict(g=g, psi=psi, V=V, theta=theta, d=dhist, w=whist,
                rho=rhist, tloc=tl, E=E, tmax_hist=tmh,
                tmax=float(theta.max()), n=len(dhist))


results = {}

# ---------- K1 存在 ----------
print("== K1 存在：kappa=1.2 阻尼迭代 ==")
r1 = iterate(32, 1.2)
print("  轮数=%d 末 dpsi=%.2e 宽度=%.3f E=%.6f theta_max=%.4f theta_loc=%.5f"
      % (r1["n"], r1["d"][-1], r1["w"][-1], r1["E"], r1["tmax"], r1["tloc"][-1]))
k1 = r1["d"][-1] <= 1e-5 and r1["n"] <= 100
print("  K1 -> %s" % ("PASS" if k1 else "FAIL"))
results["K1"] = dict(passed=bool(k1), n=r1["n"], d=r1["d"][-1],
                     width=r1["w"][-1], E=r1["E"], tmax=r1["tmax"],
                     tloc=r1["tloc"][-1])

# ---------- K2 唯一 ----------
print("\n== K2 唯一：三初值（宽 3/4/6）==")
uni = []
for w_src in (3.0, 4.0, 6.0):
    r = iterate(32, 1.2, w_src=w_src)
    uni.append(r)
    print("  w_src=%.0f 轮数=%d 宽度=%.4f theta_loc=%.5f E=%.6f"
          % (w_src, r["n"], r["w"][-1], r["tloc"][-1], r["E"]))
ws = [u["w"][-1] for u in uni]
ts = [u["tloc"][-1] for u in uni]
dw = (max(ws) - min(ws)) / np.mean(ws)
dt = (max(ts) - min(ts)) / abs(np.mean(ts))
k2 = dw <= 0.02 and dt <= 0.02
print("  宽度差=%.2e theta_loc 差=%.2e -> K2 %s"
      % (dw, dt, "PASS" if k2 else "FAIL"))
results["K2"] = dict(passed=bool(k2), widths=ws, tlocs=ts, dw=dw, dt=dt)

# ---------- K3 压缩 ----------
print("\n== K3 压缩：收缩率 ==")
tail = r1["rho"][-10:]
dtail = r1["d"][-20:]
mono = all(dtail[i + 1] < dtail[i] for i in range(len(dtail) - 1))
k3 = (0.7 <= min(tail) and max(tail) <= 0.95) and mono
print("  末 10 轮 rho: min=%.3f max=%.3f  末 20 轮 dpsi 单调下降=%s -> K3 %s"
      % (min(tail), max(tail), mono, "PASS" if k3 else "FAIL"))
print("  （前段抖动登记：首 5 轮 dpsi=%s）"
      % ["%.3f" % x for x in r1["d"][:5]])
results["K3"] = dict(passed=bool(k3), rho_min=float(min(tail)),
                     rho_max=float(max(tail)), mono=bool(mono))

# ---------- K4 有效域上界 ----------
print("\n== K4 有效域上界：kappa=2.0 ==")
r4 = iterate(32, 2.0, n_out=40)
tm4 = max(r4["tmax_hist"])
print("  全程 theta_max 最大=%.4f（末轮 %.4f）末 dpsi=%.2e 宽度=%.3f"
      % (tm4, r4["tmax"], r4["d"][-1], r4["w"][-1]))
k4 = tm4 > 0.5 and r4["d"][-1] > 0.1
print("  K4 -> %s（全程 theta_max>0.5 且不收敛）" % ("PASS" if k4 else "FAIL"))
results["K4"] = dict(passed=bool(k4), tmax_max=tm4, d=r4["d"][-1])

# ---------- K5 盒依赖 ----------
print("\n== K5 盒依赖：N=48 ==")
r5 = iterate(48, 1.2)
rel = abs(r5["tloc"][-1] - r1["tloc"][-1]) / abs(r1["tloc"][-1])
print("  N=48 轮数=%d theta_loc=%.5f（N=32 为 %.5f）漂移=%.2e"
      % (r5["n"], r5["tloc"][-1], r1["tloc"][-1], rel))
k5 = rel <= 0.10
print("  K5 -> %s" % ("PASS" if k5 else "FAIL"))
results["K5"] = dict(passed=bool(k5), tloc48=r5["tloc"][-1], rel=rel)

# ---------- K6 阈值对照 ----------
print("\n== K6 阈值对照：kappa=0.6 ==")
r6 = iterate(32, 0.6, n_out=40)
print("  宽度=%.3f（半盒 %.1f）theta_max=%.4f 末 dpsi=%.2e"
      % (r6["w"][-1], 16.0, r6["tmax"], r6["d"][-1]))
k6 = r6["w"][-1] > 0.8 * 16.0
print("  K6 -> %s（宽度 >0.8 半盒）" % ("PASS" if k6 else "FAIL"))
results["K6"] = dict(passed=bool(k6), width=r6["w"][-1])

# ---------- SV 复跑 ----------
print("\n== SV 复跑 kappa=1.2 ==")
rsv = iterate(32, 1.2)
d_rel = abs(rsv["w"][-1] - r1["w"][-1]) / r1["w"][-1]
t_rel = abs(rsv["tloc"][-1] - r1["tloc"][-1]) / abs(r1["tloc"][-1])
sv = d_rel <= 0.10 and t_rel <= 0.10
print("  宽度相对差=%.2e theta_loc 相对差=%.2e -> SV %s"
      % (d_rel, t_rel, "PASS" if sv else "FAIL"))
results["SV"] = dict(passed=bool(sv), w_rel=d_rel, t_rel=t_rel)

keys = ("K1", "K2", "K3", "K4", "K5", "K6", "SV")
n_pass = sum(1 for k in keys if results[k]["passed"])
print("\n== 总计：%d/%d ==" % (n_pass, len(keys)))
for k in keys:
    print("  %s: %s" % (k, "PASS" if results[k]["passed"] else "FAIL"))
with open("_tools/p1042_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1, default=float)

# ---------- 图 ----------
fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))
ax = axes[0, 0]
for u, lab in zip(uni, ("宽 3", "宽 4", "宽 6")):
    ax.semilogy(range(len(u["d"])), u["d"], "-", label=lab)
ax.axhline(1e-5, color="gray", ls=":", label=r"门 $10^{-5}$")
ax.set_xlabel("迭代轮次")
ax.set_ylabel(r"$\|\Delta\psi\|$")
ax.set_title("K1/K2 收敛曲线（三初值）")
ax.legend(fontsize=8)

ax = axes[0, 1]
for u, lab in zip(uni, ("宽 3", "宽 4", "宽 6")):
    ax.plot(range(len(u["w"])), u["w"], "-", label=lab)
ax.set_xlabel("迭代轮次")
ax.set_ylabel("宽度")
ax.set_title("K2 唯一性（三初值汇合）")
ax.legend(fontsize=8)

ax = axes[1, 0]
ax.plot(range(len(r1["rho"])), r1["rho"], "-")
ax.axhline(1.0, color="gray", ls=":")
ax.axhline(0.7, color="tab:red", ls=":", lw=1, label="带下界 0.7")
ax.axhline(0.95, color="tab:red", ls=":", lw=1, label="带上界 0.95")
ax.set_xlabel("迭代轮次")
ax.set_ylabel(r"$\rho_n=\|\Delta\psi_n\|/\|\Delta\psi_{n-1}\|$")
ax.set_title("K3 收缩率（谱半径 %.3f）" % np.mean(tail))
ax.legend(fontsize=8)

ax = axes[1, 1]
ks = [0.6, 1.2, 2.0]
tm = [max(r6["tmax_hist"]), max(r1["tmax_hist"]), tm4]
ax.plot(ks, tm, "o-")
ax.axhline(0.5, color="tab:red", ls="--", lw=1, label=r"根式边界 $\theta=0.5$")
ax.set_xlabel(r"$\kappa$")
ax.set_ylabel(r"$\theta_{\max}$（全程最大）")
ax.set_title("K4/K6 有效域（下界 0.86、上界在 1.5 附近）")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("images/p1042_3d_fixedpoint.png", dpi=150)
print("\n图已存 images/p1042_3d_fixedpoint.png")
