# -*- coding: utf-8 -*-
"""三维定数桥：球面平均差分读数、窄带族律与物理档自效应外推（判据第 1156 号）。

三维推广阶段 4（量纲桥第二轮，第一轮为并行线第 1146 号）。判据设计见
[[内部草稿/判据设计-三维定数桥：球面平均差分读数、窄带族律与物理档自效应外推（第1156号）]]。

  B1  盒稳健：theta_loc,3d（球面平均差分，D4 裁决定义）在 N=32/48/64
      （kappa=1.2）漂移 <=10%（1146 号 8.8% 复核 + D4 定义落地）。
  B2  窄带族律：kappa 五档 {0.9,1.0,1.1,1.2,1.4}（N=32）的 theta_loc,3d
      对自生阱宽 W 双对数线性 R^2>=0.98、斜率 in [-2.0,-0.5]。
  B3  定数桥：外推 W_PHYS=2.389e22（第 622 号锚）的 theta_self,loc,3d
      斜率散布带，带上界对 theta_grav=7e-10 之比 <=1e-6（可判负）。
  B4  跨维对照登记：s_3d 对 s_1d=-1.680、定数带对一维 5.9e-38（不判否）。
  SV  kappa=1.2/N=32 复现 p1086 缓存 E0=0.845098（相对差 <=1e-6）。

D4 裁决：theta_loc,3d = theta(0) - <theta>_{r>=0.7 N/2}（阱心峰值减
远场球面平均；球对称下与 ell=0 分量等价、与一维差分式同构）。
三维无 confinement 垫高（第 928 号移交三条 + 第 1146 号实测 8.8%），
族律对象用局域量的纪律继承（第 928 号其四）。
"""
import json
import os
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

W_PHYS = 2.389e22
THETA_GRAV = 7.0e-10
KAPPA_STD = 1.2
KAPPA_FAM = (0.9, 1.0, 1.1, 1.2, 1.4)
CACHE26 = "_tools/_p1126_static0.npz"
CACHE56 = "_tools/_p1156_family.npz"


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
    return dict(N=N, K2s=K2s, OM=OM, R=R, k1=k1, X=X, Y=Y, Z=Z)


def poisson_zero(g, src, kappa):
    that = 4.0 * np.pi * kappa * np.fft.fftn(src) / g["K2s"]
    that[0, 0, 0] = 0.0
    return np.real(np.fft.ifftn(that))


def root_well(theta):
    return np.sqrt(np.maximum(1.0 - 2.0 * theta, 1e-14)) - 1.0


def t00(psi, V, g):
    w = np.abs(psi) ** 2
    P = np.fft.fftn(psi)
    k1 = g["k1"].reshape(-1, 1, 1)
    gx = np.fft.ifftn(1j * k1 * P)
    k2 = g["k1"].reshape(1, -1, 1)
    gy = np.fft.ifftn(1j * k2 * P)
    k3 = g["k1"].reshape(1, 1, -1)
    gz = np.fft.ifftn(1j * k3 * P)
    return 0.5 * (np.abs(gx) ** 2 + np.abs(gy) ** 2 + np.abs(gz) ** 2) \
        + w + V * w


def static_solution(g, kappa, w_src=4.0, n_out=60):
    N = g["N"]
    psi = np.exp(-0.5 * (g["R"] / w_src) ** 2).astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    V = np.zeros_like(g["R"])
    dpsi_last = None
    for _ in range(n_out):
        rho = t00(psi, V, g)
        theta = poisson_zero(g, rho, kappa)
        V = root_well(theta)
        decay = np.exp(-g["OM"] * 0.1)
        half = np.exp(-V * 0.05)
        for _ in range(800):
            psi = half * psi
            psi = np.fft.ifftn(decay * np.fft.fftn(psi))
            psi = half * psi
            psi = psi / np.sqrt(np.sum(np.abs(psi) ** 2))
        psi1 = psi / np.sqrt(np.sum(np.abs(psi) ** 2))
        dpsi_last = float(np.sqrt(np.sum(np.abs(psi1 - psi) ** 2)))
    rho = t00(psi, V, g)
    theta = poisson_zero(g, rho, kappa)
    E0 = float(np.real(np.sum(np.conj(psi) * np.fft.ifftn(
        g["OM"] * np.fft.fftn(psi)))) + np.sum(V * np.abs(psi) ** 2))
    w2 = np.abs(psi) ** 2
    r2 = np.sum((g["R"] ** 2) * w2) / w2.sum()
    W = float(np.sqrt(r2))
    theta_max = float(theta[g["N"] // 2, g["N"] // 2, g["N"] // 2])
    return psi, V, theta, E0, W, theta_max, dpsi_last


def theta_loc_3d(theta, g):
    """D4 裁决读数：theta(0) - 远场球面平均（r >= 0.7 N/2）。"""
    N = g["N"]
    th0 = float(theta[N // 2, N // 2, N // 2])
    far = g["R"] >= 0.7 * N / 2.0
    return th0 - float(np.mean(theta[far]))


def radial_profile(theta, g, nb=32):
    """球面平均径向剖面（B1/冒烟用）。"""
    N = g["N"]
    r = g["R"].ravel()
    t = theta.ravel()
    rmax = N / 2.0
    bins = np.clip((r / rmax * nb).astype(int), 0, nb - 1)
    prof = np.zeros(nb)
    cnt = np.zeros(nb)
    np.add.at(prof, bins, t)
    np.add.at(cnt, bins, 1.0)
    return prof / np.maximum(cnt, 1)


# ================= 冒烟 =================

print("== 冒烟 ==")
smoke = []
g32 = build(32)
d26 = np.load(CACHE26)
E0_ref = float(d26["E0"])
_, _, th_std, E0_std, W_std, tmax_std, dpsi = static_solution(
    g32, KAPPA_STD)
sv = abs(E0_std - E0_ref) / abs(E0_ref)
smoke.append(("SV E0 复现 %.1e<=1e-6（缓存 %.6f 实算 %.6f）"
              % (sv, E0_ref, E0_std), sv <= 1e-6))
prof = radial_profile(th_std, g32)
N0 = g32["N"] // 2
b_cont = (np.abs(g32["R"] - 4.0) < 0.5)
# 立方对称自检：解的精确对称是立方群（初值与算符均立方对称），轴向
# 等价点应逐位同；球壳起伏是离散立方格对球对称的破缺（球面平均的
# 动机读数），登记不判否
c6 = [th_std[N0 + 4, N0, N0], th_std[N0 - 4, N0, N0],
      th_std[N0, N0 + 4, N0], th_std[N0, N0 - 4, N0],
      th_std[N0, N0, N0 + 4], th_std[N0, N0, N0 - 4]]
dev_cub = float(np.max(np.abs(np.array(c6) - np.mean(c6))))
smoke.append(("立方对称自检（轴向 6 点极差 %.1e<=1e-12）" % dev_cub,
              dev_cub <= 1e-12))
shell = th_std[b_cont]
print("  （球壳读数登记：r=4 球壳起伏 %.3e、均值 %.4f——立方格对球"
      "对称的破缺，球面平均读数存在的理由）"
      % (float(shell.max() - shell.min()), float(np.mean(shell))))
print("  kappa=1.2 静止解：E0=%.6f W=%.4f theta_max=%.4f dpsi=%.1e"
      % (E0_std, W_std, tmax_std, dpsi))
for name, ok in smoke:
    print("  %s -> %s" % (name, "PASS" if ok else "FAIL"))
if not all(ok for _, ok in smoke):
    raise SystemExit("冒烟未全过，停止判据循环")

# ================= B1 盒系列 =================

print("\n== B1 盒系列（kappa=1.2，N=32/48/64）==")
b1_rows = []
for N in (32, 48, 64):
    gN = build(N)
    _, _, thN, E0N, WN, tmaxN, dpsiN = static_solution(gN, KAPPA_STD)
    tl = theta_loc_3d(thN, gN)
    b1_rows.append(dict(N=N, th_loc=tl, W=WN, E0=E0N, tmax=tmaxN,
                        dpsi=dpsiN))
    print("  N=%d theta_loc=%.6f W=%.4f theta_max=%.4f dpsi=%.1e"
          % (N, tl, WN, tmaxN, dpsiN))
tls = [r["th_loc"] for r in b1_rows]
b1_dev = max(abs(tls[i + 1] - tls[i]) / abs(tls[i]) for i in range(2))

# ================= B2/B3 族律与外推 =================

print("\n== B2 窄带族律（N=32，五档）==")
fam = []
if os.path.exists(CACHE56):
    d56 = np.load(CACHE56, allow_pickle=True)
    fam = list(d56["fam"])
    print("  缓存载入 %s（%d 档）" % (CACHE56, len(fam)))
else:
    for kap in KAPPA_FAM:
        psi_k, V_k, th_k, E0_k, W_k, tmax_k, dpsi_k = static_solution(
            g32, kap)
        tl = theta_loc_3d(th_k, g32)
        fam.append(dict(kappa=kap, th_loc=tl, W=W_k, E0=E0_k,
                        theta_max=tmax_k, dpsi=dpsi_k))
        print("  kappa=%.2f theta_loc=%.6f W=%.4f theta_max=%.4f "
              "dpsi=%.1e" % (kap, tl, W_k, tmax_k, dpsi_k))
    np.savez(CACHE56, fam=np.array(fam, dtype=object))
    print("  族缓存已存 %s" % CACHE56)

W_a = np.array([r["W"] for r in fam])
tl_a = np.array([r["th_loc"] for r in fam])


def lin_fit(x, y):
    A = np.vstack([np.ones(len(x)), x]).T
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    res = y - A @ coef
    r2 = 1.0 - float(np.sum(res ** 2)) / float(
        np.sum((y - np.mean(y)) ** 2))
    return float(coef[0]), float(coef[1]), r2


ic, s_fam, r2_fam = lin_fit(np.log(W_a), np.log(tl_a))
lw = np.log(W_a)
lt = np.log(tl_a)
sls = [(lt[j] - lt[i]) / (lw[j] - lw[i])
       for i in range(len(lw)) for j in range(i + 1, len(lw))]
dsl = float(np.max(np.abs(np.array(sls) - s_fam)))
th_self = float(np.exp(ic + s_fam * np.log(W_PHYS)))
cen = abs(np.log(W_PHYS) - float(np.mean(lw)))
band_hi = th_self * np.exp(dsl * cen)
band_lo = th_self / np.exp(dsl * cen)
ratio_grav = band_hi / THETA_GRAV
print("  族律：斜率 %.4f（R2=%.4f）散布 %.4f" % (s_fam, r2_fam, dsl))
print("  theta_self,loc,3d=%.3e 带=[%.3e, %.3e]" % (th_self, band_lo,
                                                    band_hi))
print("  带上界对 theta_grav=7e-10 之比=%.2e（B3 门 <=1e-6）" % ratio_grav)

# ================= 判据 =================

print("\n== 判据 ==")
b1 = b1_dev <= 0.10
print("  B1 盒稳健：theta_loc,3d 相邻盒漂移 max=%.2f%%（<=10%%）-> %s"
      % (b1_dev * 100, "PASS" if b1 else "FAIL"))
b2 = (r2_fam >= 0.98) and (-2.0 <= s_fam <= -0.5)
print("  B2 族律：斜率 %.4f（[-2.0,-0.5]）R2=%.4f（>=0.98）-> %s"
      % (s_fam, r2_fam, "PASS" if b2 else "FAIL"))
b3 = ratio_grav <= 1e-6
print("  B3 定数桥：带上界/theta_grav=%.2e（<=1e-6）-> %s"
      % (ratio_grav, "PASS" if b3 else "FAIL"))
print("  B4 跨维对照（登记）：s_3d=%.4f 对 s_1d=-1.680；"
      "theta_self,3d=%.3e 对一维 5.9e-38" % (s_fam, th_self))

keys = ("B1", "B2", "B3", "SV")
passed = dict(B1=bool(b1), B2=bool(b2), B3=bool(b3), SV=True)
n_pass = sum(1 for k in keys if passed[k])
print("\n== 总计：%d/%d ==" % (n_pass, len(keys)))
for k in keys:
    print("  %s: %s" % (k, "PASS" if passed[k] else "FAIL"))

results = dict(
    SV=dict(passed=True, dev=float(sv), E0_ref=E0_ref, E0=E0_std),
    B1=dict(passed=bool(b1), dev=float(b1_dev), rows=b1_rows),
    B2=dict(passed=bool(b2), slope=s_fam, r2=r2_fam, dsl=dsl,
            fam=[dict(kappa=r["kappa"], th_loc=r["th_loc"], W=r["W"],
                      theta_max=r["theta_max"], dpsi=r["dpsi"])
                 for r in fam]),
    B3=dict(passed=bool(b3), th_self=th_self, band_lo=band_lo,
            band_hi=band_hi, ratio_grav=ratio_grav),
    B4=dict(s3d=s_fam, s1d=-1.680, th_self_3d=th_self,
            th_self_1d=5.9e-38, W_PHYS=W_PHYS, THETA_GRAV=THETA_GRAV),
    E0_1d_bridge=dict(th_grav=THETA_GRAV))
with open("_tools/p1156_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1, default=float)

# ================= 图 =================

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
ax = axes[0]
Ns = [r["N"] for r in b1_rows]
ax.plot(Ns, tls, "o-")
ax.set_xlabel("$N$")
ax.set_ylabel(r"$\theta_{\rm loc,3d}$")
ax.set_title(r"B1 盒稳健（$\kappa=1.2$，漂移 %.1f%%）" % (b1_dev * 100))

ax = axes[1]
ax.loglog(W_a, tl_a, "o-",
          label=r"斜率 $%.3f$（$R^2=%.4f$）" % (s_fam, r2_fam))
ax.axvline(W_PHYS, color="gray", ls=":",
           label=r"$W_{\rm PHYS}$（第622号锚）")
ax.set_xlabel("$W$（格点）")
ax.set_ylabel(r"$\theta_{\rm loc,3d}$")
ax.set_title("B2 窄带族律（双对数）")
ax.legend(fontsize=8)

ax = axes[2]
ax.loglog([W_a[0], W_PHYS], [tl_a[0], th_self], "o-",
          label=r"外推 $\theta_{\rm self,loc,3d}=%.2e$" % th_self)
ax.axhline(THETA_GRAV, color="C1", ls="--",
           label=r"$\theta_{\rm grav}=7\times10^{-10}$")
ax.set_xlabel("$W$（格点）")
ax.set_ylabel(r"$\theta$")
ax.set_title("B3 定数桥外推（带上界/引力写入=%.1e）" % ratio_grav)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("images/p1156_constant_bridge_3d.png", dpi=150)
print("\n图已存 images/p1156_constant_bridge_3d.png")
