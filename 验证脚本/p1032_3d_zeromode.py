# -*- coding: utf-8 -*-
"""三维推广装置侦察：周期泊松零模、自撑阈值与盒依赖（判据第 1032 号）。

阶段 0（装置与口径）的定量侦察，为立项文档的 D1 裁决给读数依据。
判据设计见 [[内部草稿/判据设计-三维推广装置侦察：周期泊松零模、自撑阈值与盒依赖（第1032号）]]。

  J1  单点源 theta*r 对 1 的比值 r=1/2/4 在 [0.6,0.85]，N=48 不低于 N=32。
  J2  宽比 w1/w0 随 kappa 单调下降，且扫描区间同时出现 >1 与 <1。
  J3  二分定位 kappa_c，末区间宽度 <=0.05。
  J4  kappa=kappa_c 下 |theta(边界)/theta(中心)| <=2%，且随 N 单调下降。
  J5  theta 中心从 N=32 到 64 漂移 <=25%。
  J6  kappa_c 从 N=48 到 64 变化 <=0.01。
  SV  临界慢化登记：宽度漂移率随轮次单调递减（趋向不动点），首轮漂移量级登记。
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

DTYPE = np.float64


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
    """k=0 置零。+4*pi*kappa 在三维给 theta=kappa*int(rho/|r-r'|)>0，
    与一维同号（两者都解 grad^2 theta = -4*pi*kappa*rho）。"""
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


def ground_imag(psi, V, g, dtau=0.05, n_iter=1200):
    """虚时演化（分裂算符：势能半包 - 动能 - 势能半包）。"""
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


def one_map(N, kappa, w_src=4.0, n_iter=1200):
    g = build(N)
    psi = np.exp(-0.5 * (g["R"] / w_src) ** 2).astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    w0 = width(psi, g)
    rho = t00(psi, np.zeros_like(g["R"]), g)
    theta = poisson_zero(g, rho, kappa)
    V = root_well(theta)
    psi2, E = ground_imag(psi, V, g, n_iter=n_iter)
    return dict(g=g, theta=theta, w0=w0, w1=width(psi2, g), E=E,
                V=V, psi2=psi2)


results = {}

# ---------- J1 单点源格林函数核对 ----------
print("== J1 单点源格林函数核对 ==")
j1_rows = {}
for N in (32, 48):
    g = build(N)
    rho = np.zeros((N, N, N))
    rho[N // 2, N // 2, N // 2] = 1.0
    that = 4.0 * np.pi * np.fft.fftn(rho) / g["K2s"]
    that[0, 0, 0] = 0.0
    th = np.real(np.fft.ifftn(that))
    rows = []
    for r in (1, 2, 4):
        sh = (g["R"] > r - 0.5) & (g["R"] < r + 0.5)
        m = float(th[sh].mean())
        rows.append((r, m, m * r))
        print("  N=%d r=%d theta=%.5f theta*r=%.3f" % (N, r, m, m * r))
    j1_rows[N] = rows
ok_rng = all(0.6 <= x[2] <= 0.85 for rows in j1_rows.values() for x in rows)
ok_mono = all(j1_rows[48][i][2] >= j1_rows[32][i][2] - 0.02 for i in range(3))
j1 = ok_rng and ok_mono
print("  J1 -> %s（三档比值 in [0.6,0.85] 且 N=48 不低于 N=32）"
      % ("PASS" if j1 else "FAIL"))
results["J1"] = dict(passed=bool(j1),
                     rows={str(k): v for k, v in j1_rows.items()})

# ---------- J2 kappa 扫描 ----------
print("\n== J2 kappa 扫描（N=32，单步宽比）==")
kappas = (0.3, 0.5, 0.7, 0.9, 1.1, 1.5)
ratios = []
for kappa in kappas:
    r = one_map(32, kappa)
    rr = r["w1"] / r["w0"]
    ratios.append(rr)
    print("  k=%.2f w1/w0=%.4f theta_max=%.4f"
          % (kappa, rr, float(r["theta"].max())))
mono = all(ratios[i + 1] < ratios[i] for i in range(len(ratios) - 1))
cross = max(ratios) > 1.0 > min(ratios)
j2 = mono and cross
print("  J2 -> %s（单调下降且穿越 1）" % ("PASS" if j2 else "FAIL"))
results["J2"] = dict(passed=bool(j2), kappas=list(kappas), ratios=ratios)

# ---------- J3 二分 ----------
print("\n== J3 阈值二分（N=32）==")
lo, hi = 0.7, 1.1
for _ in range(4):
    mid = 0.5 * (lo + hi)
    r = one_map(32, mid)
    rr = r["w1"] / r["w0"]
    print("  k=%.4f 比=%.4f" % (mid, rr))
    if rr > 1.0:
        lo = mid
    else:
        hi = mid
kc32 = 0.5 * (lo + hi)
j3 = (hi - lo) <= 0.05
print("  kappa_c=%.4f 区间宽=%.4f（<=0.05）-> %s"
      % (kc32, hi - lo, "PASS" if j3 else "FAIL"))
results["J3"] = dict(passed=bool(j3), kc=kc32, lo=lo, hi=hi)


# ---------- J4/J5/J6 各 N 的 kappa_c 与盒依赖 ----------
def kc_of(N, lo=0.6, hi=1.3, n=4):
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        r = one_map(N, mid)
        if r["w1"] / r["w0"] > 1.0:
            lo = mid
        else:
            hi = mid
    kc = 0.5 * (lo + hi)
    r = one_map(N, kc)
    c = N // 2
    return dict(kc=kc, t0=float(r["theta"][c, c, c]),
                tb=float(r["theta"][0, c, c]), ratio=r["w1"] / r["w0"])


print("\n== J4/J5/J6 各 N 的 kappa_c、theta0 与边界比 ==")
box = []
for N in (32, 48, 64):
    d = kc_of(N)
    box.append(dict(N=N, **d))
    print("  N=%2d kc=%.4f theta0=%.5f theta_b=%+.5f 边界比=%+.2e"
          % (N, d["kc"], d["t0"], d["tb"], d["tb"] / d["t0"]))
br = [abs(d["tb"] / d["t0"]) for d in box]
j4 = max(br) <= 0.02 and all(br[i + 1] < br[i] for i in range(len(br) - 1))
drift = (box[-1]["t0"] - box[0]["t0"]) / box[0]["t0"]
j5 = abs(drift) <= 0.25
dkc = abs(box[-1]["kc"] - box[1]["kc"])
j6 = dkc <= 0.01
print("  J4 边界比最大=%.2e（<=2%%）且单调下降 -> %s"
      % (max(br), "PASS" if j4 else "FAIL"))
print("  J5 theta0 漂移=%+.1f%%（<=25%%）-> %s"
      % (100 * drift, "PASS" if j5 else "FAIL"))
print("  J6 kc 变化 N=48->64=%.4f（<=0.01）-> %s"
      % (dkc, "PASS" if j6 else "FAIL"))
results["J4"] = dict(passed=bool(j4), ratios=br)
results["J5"] = dict(passed=bool(j5), drift=drift)
results["J6"] = dict(passed=bool(j6), dkc=dkc)
results["box"] = box

# ---------- SV 临界慢化 ----------
print("\n== SV 临界慢化登记（N=32, kappa=kc 附近 8 轮）==")
g = build(32)
psi = np.exp(-0.5 * (g["R"] / 4.0) ** 2).astype(complex)
psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
V = np.zeros_like(g["R"])
ws = []
for it in range(8):
    rho = t00(psi, V, g)
    theta = poisson_zero(g, rho, kc32)
    V = root_well(theta)
    psi_new, E = ground_imag(psi, V, g, n_iter=1200)
    psi = 0.6 * psi + 0.4 * psi_new
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    ws.append(width(psi, g))
rates = [abs(ws[i + 1] - ws[i]) / ws[i] for i in range(len(ws) - 1)]
print("  宽度序列: %s" % ["%.3f" % w for w in ws])
print("  逐轮相对漂移: %s" % ["%.2e" % r for r in rates])
sv = all(rates[i + 1] < rates[i] for i in range(len(rates) - 1))
print("  SV 漂移率单调递减 -> %s（首轮 %.2e 登记为临界慢化量级）"
      % ("PASS" if sv else "FAIL", rates[0]))
results["SV"] = dict(passed=bool(sv), widths=ws, rates=rates)

keys = ("J1", "J2", "J3", "J4", "J5", "J6", "SV")
n_pass = sum(1 for k in keys if results[k]["passed"])
print("\n== 总计：%d/%d ==" % (n_pass, len(keys)))
for k in keys:
    print("  %s: %s" % (k, "PASS" if results[k]["passed"] else "FAIL"))
with open("_tools/p1032_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1, default=float)

# ---------- 图 ----------
fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))
ax = axes[0, 0]
for N, rows in j1_rows.items():
    ax.plot([x[0] for x in rows], [x[2] for x in rows], "o-", label="N=%d" % N)
ax.axhline(1.0, color="gray", ls=":", label="连续极限")
ax.set_xlabel("r（格）")
ax.set_ylabel(r"$\theta\cdot r$（单位荷）")
ax.set_title("J1 格林函数核对（格点修正）")
ax.legend(fontsize=8)

ax = axes[0, 1]
ax.plot(kappas, ratios, "o-")
ax.axhline(1.0, color="gray", ls=":")
ax.axvline(kc32, color="tab:red", ls="--", lw=1,
           label=r"$\kappa_c=%.3f$" % kc32)
ax.set_xlabel(r"$\kappa$")
ax.set_ylabel(r"$w_1/w_0$")
ax.set_title("J2 三维自撑阈值（一维无此阈值）")
ax.legend(fontsize=8)

ax = axes[1, 0]
Ns = [d["N"] for d in box]
ax.plot(Ns, [d["t0"] for d in box], "o-")
ax.set_xlabel("N（盒长，格）")
ax.set_ylabel(r"$\theta$ 中心")
ax.set_title("J5 盒依赖（漂移 %+.1f%%）" % (100 * drift))

ax = axes[1, 1]
ax.plot(Ns, br, "o-")
ax.axhline(0.02, color="gray", ls=":", label="门 2%")
ax.set_xlabel("N（盒长，格）")
ax.set_ylabel(r"$|\theta_{\rm 边界}/\theta_{\rm 中心}|$")
ax.set_title("J4 零模裁决依据（边界比）")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("images/p1032_3d_zeromode.png", dpi=150)
print("\n图已存 images/p1032_3d_zeromode.png")
