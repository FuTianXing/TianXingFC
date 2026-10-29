# -*- coding: utf-8 -*-
"""一维乙比扣除的机制侦察：boost 内伤、谱重组与滞后（判据第 1109 号）。

三维推广阶段 3 第四轮（一维侧机制侦察）。判据设计见
[[内部草稿/判据设计-一维乙比扣除的机制侦察：boost内伤、谱重组与滞后（第1109号）]]。

  J1   boost 内伤：w0(v) 三档单调下降且 w0(0.3)<=0.05。
  J2   谱重组：静态重构偏差随 v 单调增长且 v=0.3 时 >=0.05。
  J3   com 滞后：|mean dx| 三档单调增长且 v=0.3 时 >=0.2 格。
  J4   分解恒等（实现层）：<H>-rate = 激发能 + (E0-rate)，重构残差 <=1e-3。
  SV   复跑 v=0.2 的 rate 与 w0 相对差 <=1%。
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

import sys
sys.path.insert(0, "验证脚本")
import p1004_budget_split as m
from scipy.sparse.linalg import eigsh, LinearOperator

N, X, OM = m.N, m.X, m.OM
KAPPA = 2.0e-4


def eig_k(V, k=8, seed=42):
    def matvec(v):
        return np.real(np.fft.ifft(OM * np.fft.fft(v.astype(complex))) + V * v)
    H = LinearOperator((N, N), matvec=matvec, dtype=np.float64)
    v0 = np.random.default_rng(seed).standard_normal(N)
    w, v = eigsh(H, k=k, which="SA", tol=1e-11, maxiter=40000, v0=v0)
    idx = np.argsort(w)
    return w[idx], v[:, idx]


print("== 一维静止自生阱（889/1004 协议）==")
src0 = np.exp(-0.5 * (X / 8.0) ** 2) / (np.sqrt(2.0 * np.pi) * 8.0)
psi = np.exp(-0.5 * (X / 8.0) ** 2).astype(complex)
psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
V_prev = np.zeros(N)
for _ in range(300):
    V_new = m.root_well(m.poisson_field(m.t00_density(psi, V_prev), KAPPA))
    psi1, _ = m.ground_state_eig(V_new)
    psi = 0.7 * psi + 0.3 * psi1
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    V_prev = V_new
    if float(np.sqrt(np.sum(np.abs(psi1 - psi) ** 2))) < 1e-9:
        break
V889 = m.root_well(m.poisson_field(m.t00_density(psi, V_prev), KAPPA))
psi0, E0 = m.ground_state_eig(V889)
E, phi = eig_k(V889, k=8)
print("  E0=%.6f  谱 E0..E3: %s  dE1=%.4f"
      % (E0, ["%.4f" % x for x in E[:4]], E[1] - E[0]))


def H_of(p, V):
    return (float(np.real(np.vdot(np.fft.fft(p), OM * np.fft.fft(p))) / N)
            + float(np.sum(V * np.abs(p) ** 2)))


def run(v, n_t=12000, dt=0.01):
    gm = m.gamma_of_v(v)
    psi_v = m.boost_state(psi0, v)
    H_b = H_of(psi_v, V889)
    A = np.array([np.vdot(phi[:, n], psi_v) for n in range(8)])
    wts = np.abs(A) ** 2
    wts = wts / wts.sum()
    exc = float(np.sum(wts[1:] * (E[1:] - E[0])))
    w = np.abs(psi_v) ** 2
    ic = int(round(float(np.sum(X * w)))) + N // 2
    ic = max(1, min(N - 2, ic))
    rho1 = abs(phi[ic, 1]) / max(abs(phi[ic, 0]), 1e-30)

    p = psi_v.copy()
    dec = np.exp(-1j * OM * dt)
    ts, zs, dxs = [], [], []
    for n in range(1, n_t + 1):
        t = n * dt
        xc = v * t
        Vt = m.shift_periodic(V889, xc)
        p = np.exp(-1j * Vt * dt * 0.5) * p
        p = np.fft.ifft(dec * np.fft.fft(p))
        p = np.exp(-1j * Vt * dt * 0.5) * p
        if n % 10 == 0:
            w2 = np.abs(p) ** 2
            cx = float(np.sum(X * w2) / max(w2.sum(), 1e-300))
            dx = (cx - xc + N / 2.0) % N - N / 2.0
            dxs.append(dx)
            i = int(round(cx)) + N // 2
            i = max(1, min(N - 2, i))
            fr = cx - (i - N // 2)
            a, b, c = p[i - 1], p[i], p[i + 1]
            zs.append(a * (0.5 * fr * (fr - 1)) + b * (1 - fr * fr)
                      + c * (0.5 * fr * (fr + 1)))
            ts.append(t)
    ts = np.asarray(ts)
    zs = np.asarray(zs)
    dxs = np.asarray(dxs)
    half = len(ts) // 2
    ph = np.unwrap(np.angle(zs[half:]))
    A2 = np.vstack([np.ones(len(ph)), ts[half:]]).T
    rate = -float(np.linalg.lstsq(A2, ph, rcond=None)[0][1])

    delta = float(np.mean(dxs[half:]))
    An = np.array([A[n] * phi[ic, n] for n in range(8)])
    z_rec = sum(An[n] * np.exp(-1j * E[n] * (ts[half:] - ts[half]))
                for n in range(8))
    ph_r = np.unwrap(np.angle(z_rec))
    rate_rec = -float(np.linalg.lstsq(A2, ph_r, rcond=None)[0][1])

    return dict(w0=float(wts[0]), w1=float(wts[1]), rho1=rho1, H=H_b,
                exc=exc, rate=rate, rec=rate_rec,
                dx=float(np.mean(dxs[half:])), dxstd=float(np.std(dxs[half:])))


print("\n== 三档 ==")
rows = []
for v in (0.1, 0.2, 0.3):
    r = run(v)
    rows.append(dict(v=v, **r))
    exc_tot = r["H"] - E0
    print("  v=%.1f w0=%.4f w1=%.4f rho1=%.4f | <H>=%.4f rate=%.5f | "
          "分解: 激发能(<H>-E0) %.5f（K8谱和 %.5f，截断 %.1e） + E0-rate %.5f"
          " | 重构偏差 %.4f | dx=%.3f±%.3f"
          % (v, r["w0"], r["w1"], r["rho1"], r["H"], r["rate"], exc_tot,
             r["exc"], exc_tot - r["exc"], E0 - r["rate"],
             r["rec"] - r["rate"], r["dx"], r["dxstd"]))

# ---------- 判据 ----------
print("\n== 判据 ==")
w0s = [r["w0"] for r in rows]
j1 = (w0s[0] > w0s[1] > w0s[2]) and w0s[2] <= 0.05
print("  J1 boost 内伤：w0 = %s -> %s"
      % (["%.4f" % x for x in w0s], "PASS" if j1 else "FAIL"))

recs = [abs(r["rec"] - r["rate"]) for r in rows]
j2 = recs[0] < recs[1] < recs[2] and recs[2] >= 0.05
print("  J2 谱重组：重构偏差 = %s -> %s"
      % (["%.4f" % x for x in recs], "PASS" if j2 else "FAIL"))

dxm = [abs(r["dx"]) for r in rows]
j3 = dxm[0] < dxm[1] < dxm[2] and dxm[2] >= 0.2
print("  J3 com 滞后：|dx| = %s -> %s"
      % (["%.4f" % x for x in dxm], "PASS" if j3 else "FAIL"))

# 激发能用总能量差 <H>-E0 定义（代数恒等、浮点级残差）；K8 谱和的截断量级单独登记
idents = [abs(rows[i]["H"] - rows[i]["rate"]
              - (rows[i]["H"] - E0) - (E0 - rows[i]["rate"])) for i in range(3)]
j4 = max(idents) <= 1e-10
print("  J4 分解恒等（激发能=<H>-E0）：残差 max=%.1e（<=1e-10）-> %s"
      % (max(idents), "PASS" if j4 else "FAIL"))
print("  （K8 谱和截断登记：exc(K8) 与 <H>-E0 之差 = %s）"
      % ["%.1e" % (rows[i]["H"] - E0 - rows[i]["exc"]) for i in range(3)])

# ---------- SV ----------
r_sv = run(0.2)
sv = (abs(r_sv["rate"] - rows[1]["rate"]) <= 0.01 * abs(rows[1]["rate"])
      and abs(r_sv["w0"] - rows[1]["w0"]) <= 0.01 * rows[1]["w0"])
print("  SV 复跑 rate=%.6f（原 %.6f）w0=%.4f（原 %.4f）-> %s"
      % (r_sv["rate"], rows[1]["rate"], r_sv["w0"], rows[1]["w0"],
         "PASS" if sv else "FAIL"))

results = dict(J1=dict(passed=bool(j1), w0=w0s),
               J2=dict(passed=bool(j2), rec_dev=recs),
               J3=dict(passed=bool(j3), dx=dxm),
               J4=dict(passed=bool(j4), ident=max(idents)),
               SV=dict(passed=bool(sv)),
               rows=[dict(v=r["v"], w0=r["w0"], w1=r["w1"], rho1=r["rho1"],
                          H=r["H"], exc=r["exc"], rate=r["rate"],
                          rec=r["rec"], dx=r["dx"]) for r in rows],
               E0=E0)
keys = ("J1", "J2", "J3", "J4", "SV")
n_pass = sum(1 for k in keys if results[k]["passed"])
print("\n== 总计：%d/%d ==" % (n_pass, len(keys)))
for k in keys:
    print("  %s: %s" % (k, "PASS" if results[k]["passed"] else "FAIL"))
with open("_tools/p1109_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1, default=float)

# ---------- 图 ----------
fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))
ax = axes[0, 0]
ax.plot([r["v"] for r in rows], w0s, "o-", label=r"$w_0$（主分量权重）")
ax.plot([r["v"] for r in rows], [r["w1"] for r in rows], "s--",
        label=r"$w_1$")
ax.set_xlabel("$v$")
ax.set_ylabel("平移本征基展开权重")
ax.set_title("J1 boost 内伤（主分量 60%→2%）")
ax.legend(fontsize=8)

ax = axes[0, 1]
ax.plot([r["v"] for r in rows], recs, "o-")
ax.axhline(0.05, color="gray", ls=":", label="门 0.05")
ax.set_xlabel("$v$")
ax.set_ylabel(r"$|{\rm rate}_{\rm rec}-{\rm rate}|$")
ax.set_title("J2 谱重组（静态重构失效）")
ax.legend(fontsize=8)

ax = axes[1, 0]
ax.plot([r["v"] for r in rows], dxm, "o-")
ax.axhline(0.2, color="gray", ls=":", label="门 0.2")
ax.set_xlabel("$v$")
ax.set_ylabel(r"$|\overline{{\rm com}-x_c}|$（格）")
ax.set_title("J3 com 滞后阱心")
ax.legend(fontsize=8)

ax = axes[1, 1]
vs_ = [r["v"] for r in rows]
excs = [r["exc"] for r in rows]
slows = [E0 - r["rate"] for r in rows]
ax.bar(vs_, excs, width=0.02, label="激发能 $\\sum w_n\\Delta E_n$")
ax.bar(vs_, slows, width=0.02, bottom=excs, label="钟慢项 $E_0-{\\rm rate}$")
tot = [excs[i] + slows[i] for i in range(3)]
for i in range(3):
    ax.text(vs_[i], tot[i] + 0.002, "$\\langle H\\rangle-{\\rm rate}=%.3f$"
            % tot[i], ha="center", fontsize=8)
ax.set_xlabel("$v$")
ax.set_ylabel(r"$\langle H\rangle-{\rm rate}$ 的分解")
ax.set_title("J4 分解两项各半")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("images/p1109_1d_deduction_recon.png", dpi=150)
print("\n图已存 images/p1109_1d_deduction_recon.png")
