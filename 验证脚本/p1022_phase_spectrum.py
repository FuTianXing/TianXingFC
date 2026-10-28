# -*- coding: utf-8 -*-
"""相位率的谱展开与组合式降级（判据第 1022 号）。

源模分离第五轮，承接第 1004 号 SV 遗留。判据设计见
[[内部草稿/判据设计-源模分离第五轮：相位率的谱展开与组合式降级（第1022号）]]。

  J1  <H>-相位率 对 (gamma^2-1) 拟合：斜率/<OM>_0 in [0.95,1.05]、
      R^2>=0.999，且 R^2 高于 v^2 拟合。
  J2  谱恒等收敛：K=8/16/24/32 单调下降，K=32 相对偏差 <=1e-3。
  J3a 帧内谱恒等：|s + E0 - <H>_dir|/|<H>_dir| <=1e-3（三档各三帧）。
  J3b 后程定常性：|<H>_dir - <H>|/|<H>| <=5e-3（三档各三帧）。
  J4  两项份额各 in [0.3,0.7]（无单一主导项）。
  J5  帧内分解残差与组合式残差之比 >=10。
  SV  本轮 v^2 拟合的斜率比与 R^2 复现第 1004 号登记（1.078、0.99885）。
"""
import sys
import json
import numpy as np
from scipy.sparse.linalg import eigsh, LinearOperator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "验证脚本")
import p1004_budget_split as m

for _name in ("SimHei", "Microsoft YaHei", "DejaVu Sans"):
    try:
        plt.rcParams["font.sans-serif"] = [_name]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"


def _log_fmt(y, pos):
    """log 轴刻度用 mathtext 显式写出，避开缺字形的 U+2212。"""
    if y <= 0:
        return ""
    e = int(round(np.log10(y)))
    return r"$10^{%d}$" % e


def _log_axes(ax):
    from matplotlib.ticker import FuncFormatter
    ax.yaxis.set_major_formatter(FuncFormatter(_log_fmt))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda y, pos: ""))

N, X, OM = m.N, m.X, m.OM
KAPPA = 2.0e-4
KS = (8, 16, 24, 32)
K_MAIN = 32


def eig_k(V, k, seed=42):
    def matvec(v):
        return np.real(np.fft.ifft(OM * np.fft.fft(v.astype(complex))) + V * v)
    H = LinearOperator((N, N), matvec=matvec, dtype=np.float64)
    v0 = np.random.default_rng(seed).standard_normal(N)
    w, v = eigsh(H, k=k, which="SA", tol=1e-11, maxiter=60000, v0=v0)
    idx = np.argsort(w)
    return w[idx], v[:, idx]


def decompose(psi, V, k):
    """瞬时阱下展开，返回 <H>_spec、<H>_dir、谱项 sum w dE、E0、w0。"""
    E, phi = eig_k(V, k)
    A = np.array([np.vdot(phi[:, n], psi) for n in range(k)])
    wts = np.abs(A) ** 2
    wts = wts / wts.sum()
    Hspec = float(np.sum(wts * E))
    ph = np.fft.fft(psi)
    Hdir = float(np.real(np.vdot(ph, OM * ph)) / N) + float(np.sum(V * np.abs(psi) ** 2))
    s = float(np.sum(wts[1:] * (E[1:] - E[0])))
    return dict(Hspec=Hspec, Hdir=Hdir, s=s, E0=float(E[0]), w0=float(wts[0]))


# ---------- 阱构造（与 1004 同款）----------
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
psi889, om889 = m.ground_state_eig(V889)
th_ext = m.poisson_field(src0, KAPPA)
V_ext = m.root_well(th_ext)
psi_ext, om_ext = m.ground_state_eig(V_ext)
om0_om = float(np.real(np.vdot(np.fft.fft(psi_ext), OM * np.fft.fft(psi_ext))) / N)
print("== 阱构造 ==")
print("  自生阱 omega_b=%.6f | 外置阱 omega_b=%.6f | <OM>_0=%.6f"
      % (om889, om_ext, om0_om))

# ---------- 臂 A' 三档 ----------
vs = (0.1, 0.2, 0.3)
table = {}
print("\n== 臂 A' 三档（carried 平移静止阱）==")
for v in vs:
    psi_v0 = m.boost_state(psi889, v)
    series, coms, ts, ws, oms, vps = m.evolve_budget(
        psi_v0, V889, v, KAPPA, mode="carried")
    half = len(ts) // 2
    om_l = float(np.mean(oms[half:]))
    v_l = float(np.mean(vps[half:]))
    z = m.phase_at_com(series[half:], coms[half:])
    rate = m.rate_of(ts[half:], z)
    H = om_l + v_l
    # 后程三帧分解
    frames = []
    for q in (0.25, 0.5, 0.75):
        i = half + int((len(ts) - half - 1) * q)
        Vt = m.shift_periodic(V889, v * ts[i])
        frames.append(decompose(series[i], Vt, K_MAIN))
    table[v] = dict(om=om_l, vp=v_l, H=H, rate=rate, frames=frames,
                    series=series, ts=ts)
    print("  v=%.1f <H>=%.6f rate=%.6f H-rate=%.6f | 帧谱项 %s | 帧E0 %s"
          % (v, H, rate, H - rate,
             ["%.5f" % f["s"] for f in frames],
             ["%.5f" % f["E0"] for f in frames]))

# ---------- J1：拟合变量 ----------
print("\n== J1 拟合变量对比 ==")
fit = {}
for name, xf in (("v^2", lambda v: v * v),
                 ("gamma^2-1", lambda v: m.gamma_of_v(v) ** 2 - 1.0)):
    xs = np.array([xf(v) for v in vs])
    ds = np.array([table[v]["H"] - table[v]["rate"] for v in vs])
    sl = float(np.polyfit(xs, ds, 1)[0])
    r2 = 1.0 - float(np.sum((ds - sl * xs) ** 2)) / float(np.sum((ds - ds.mean()) ** 2))
    fit[name] = dict(slope=sl, ratio=sl / om0_om, r2=r2)
    print("  对 %-10s：斜率/<OM>_0=%.4f  R^2=%.6f" % (name, sl / om0_om, r2))
j1 = (0.95 <= fit["gamma^2-1"]["ratio"] <= 1.05
      and fit["gamma^2-1"]["r2"] >= 0.999
      and fit["gamma^2-1"]["r2"] > fit["v^2"]["r2"])
print("  J1 -> %s（gamma^2-1 带 [0.95,1.05]、R^2>=0.999 且高于 v^2）"
      % ("PASS" if j1 else "FAIL"))

# ---------- J2：K 收敛 ----------
print("\n== J2 谱恒等收敛（v=0.3 后程中段帧）==")
v = 0.3
tb = table[v]
i_mid = len(tb["ts"]) // 2 + (len(tb["ts"]) - len(tb["ts"]) // 2) // 2
psi_mid = tb["series"][i_mid]
V_mid = m.shift_periodic(V889, v * tb["ts"][i_mid])
converge = []
for k in KS:
    d = decompose(psi_mid, V_mid, k)
    rel = (d["Hspec"] - d["Hdir"]) / abs(d["Hdir"])
    converge.append(dict(k=k, rel=rel, s=d["s"], w0=d["w0"]))
    print("  K=%2d 相对偏差=%+.3e 谱项=%.6f w0=%.6f" % (k, rel, d["s"], d["w0"]))
mono = all(abs(converge[i + 1]["rel"]) < abs(converge[i]["rel"])
           for i in range(len(converge) - 1))
j2 = mono and abs(converge[-1]["rel"]) <= 1e-3
print("  J2 -> %s（单调下降且 K=32 相对偏差<=1e-3）" % ("PASS" if j2 else "FAIL"))

# ---------- J3 / J4 / J5 ----------
print("\n== J3a/J3b/J4 分解核对与份额（三档各三帧）==")
resid, drift, shares = [], [], []
for v in vs:
    tb = table[v]
    d = tb["H"] - tb["rate"]
    for f in tb["frames"]:
        resid.append(abs(f["s"] + f["E0"] - f["Hdir"]) / abs(f["Hdir"]))
        drift.append(abs(f["Hdir"] - tb["H"]) / abs(tb["H"]))
        shares.append((f["s"] / d, (f["E0"] - tb["rate"]) / d))
    sp = [f["s"] / d for f in tb["frames"]]
    cl = [(f["E0"] - tb["rate"]) / d for f in tb["frames"]]
    print("  v=%.1f 帧内残差 %s | 定常漂移 %s | 谱份额 %s | 钟慢份额 %s"
          % (v, ["%+.2e" % ((f["s"] + f["E0"] - f["Hdir"]) / f["Hdir"])
                 for f in tb["frames"]],
             ["%.2e" % (abs(f["Hdir"] - tb["H"]) / tb["H"]) for f in tb["frames"]],
             ["%.3f" % x for x in sp], ["%.3f" % x for x in cl]))
j3a = max(resid) <= 1e-3
j3b = max(drift) <= 5e-3
j4 = all(0.3 <= s <= 0.7 for pair in shares for s in pair)
print("  J3a 最大帧内残差=%.2e（<=1e-3）-> %s" % (max(resid), "PASS" if j3a else "FAIL"))
print("  J3b 最大定常漂移=%.2e（<=5e-3）-> %s" % (max(drift), "PASS" if j3b else "FAIL"))
print("  J4 份额范围=[%.3f,%.3f]（各 in [0.3,0.7]）-> %s"
      % (min(min(p) for p in shares), max(max(p) for p in shares),
         "PASS" if j4 else "FAIL"))

# 组合式残差（三档，对 gamma^2-1 归一）
comb = [abs((table[v]["H"] - table[v]["rate"]) / ((m.gamma_of_v(v) ** 2 - 1.0) * om0_om) - 1.0)
        for v in vs]
comb_max = max(comb)
dec_max = max(resid)
ratio_res = comb_max / dec_max
j5 = ratio_res >= 10.0
print("\n== J5 两提法精度比较 ==")
print("  组合式残差最大=%.2e（三档 %s）" % (comb_max, ["%.2e" % x for x in comb]))
print("  分解残差最大=%.2e  比值=%.1f 倍（>=10）-> %s"
      % (dec_max, ratio_res, "PASS" if j5 else "FAIL"))

# ---------- SV：复现 1004 登记 ----------
sv = (abs(fit["v^2"]["ratio"] - 1.078) <= 1e-3
      and abs(fit["v^2"]["r2"] - 0.99885) <= 1e-3)
print("\n== SV 复现第 1004 号登记 ==")
print("  v^2 拟合：斜率/<OM>_0=%.4f（登记 1.078）、R^2=%.5f（登记 0.99885）-> %s"
      % (fit["v^2"]["ratio"], fit["v^2"]["r2"], "PASS" if sv else "FAIL"))

results = dict(J1=dict(passed=bool(j1), **fit),
               J2=dict(passed=bool(j2), converge=converge),
               J3a=dict(passed=bool(j3a), max_resid=dec_max),
               J3b=dict(passed=bool(j3b), max_drift=max(drift)),
               J4=dict(passed=bool(j4), shares=shares),
               J5=dict(passed=bool(j5), comb_max=comb_max, dec_max=dec_max,
                       ratio=ratio_res),
               SV=dict(passed=bool(sv), **fit["v^2"]),
               table={str(v): {k: table[v][k] for k in ("om", "vp", "H", "rate")}
                      for v in vs},
               om889=om889, om_ext=om_ext, om0=om0_om)
keys = ("J1", "J2", "J3a", "J3b", "J4", "J5", "SV")
n_pass = sum(1 for k in keys if results[k]["passed"])
print("\n== 总计：%d/%d ==" % (n_pass, len(keys)))
for k in keys:
    print("  %s: %s" % (k, "PASS" if results[k]["passed"] else "FAIL"))
with open("_tools/p1022_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1, default=float)

# ---------- 图 ----------
fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))
ax = axes[0, 0]
xs1 = np.array([v * v for v in vs])
xs2 = np.array([m.gamma_of_v(v) ** 2 - 1.0 for v in vs])
ds = np.array([table[v]["H"] - table[v]["rate"] for v in vs])
ax.plot(xs1, ds, "o", label="对 $v^2$：R²=%.5f" % fit["v^2"]["r2"])
ax.plot(xs2, ds, "s", label="对 $\\gamma^2-1$：R²=%.5f" % fit["gamma^2-1"]["r2"])
for name, xs, mk in (("v^2", xs1, "-"), ("gamma^2-1", xs2, "--")):
    sl = fit[name]["slope"]
    ax.plot(np.sort(xs), sl * np.sort(xs), mk, lw=1)
ax.set_xlabel("自变量")
ax.set_ylabel(r"$\langle H\rangle-$相位率")
ax.set_title("J1 拟合变量对比")
ax.legend(fontsize=8)

ax = axes[0, 1]
ks = [c["k"] for c in converge]
rels = [abs(c["rel"]) for c in converge]
ax.semilogy(ks, rels, "o-")
ax.axhline(1e-3, color="gray", ls=":", label="门 $10^{-3}$")
ax.set_xlabel("展开态数 $K$")
ax.set_ylabel(r"$|\langle H\rangle_{\mathrm{spec}}-\langle H\rangle_{\mathrm{dir}}|/|\langle H\rangle|$")
ax.set_title("J2 谱恒等收敛")
ax.legend(fontsize=8)
_log_axes(ax)

ax = axes[1, 0]
sp_mean = [np.mean([f["s"] for f in table[v]["frames"]]) / (table[v]["H"] - table[v]["rate"]) for v in vs]
cl_mean = [np.mean([(f["E0"] - table[v]["rate"]) for f in table[v]["frames"]]) / (table[v]["H"] - table[v]["rate"]) for v in vs]
ax.bar(range(3), sp_mean, label="谱激发项")
ax.bar(range(3), cl_mean, bottom=sp_mean, label="钟慢项")
ax.axhline(1.0, color="k", ls=":", lw=1, label="合计=1")
ax.set_xticks(range(3))
ax.set_xticklabels(["v=%.1f" % v for v in vs])
ax.set_ylabel(r"占 $\langle H\rangle-$相位率 的份额")
ax.set_title("J4 两项份额（各约一半）")
ax.legend(fontsize=8)

ax = axes[1, 1]
ax.bar([0], [comb_max], color="tab:red", label="组合式残差")
ax.bar([1], [dec_max], color="tab:blue", label="分解残差")
ax.set_yscale("log")
ax.set_xticks([0, 1])
ax.set_xticklabels(["组合式", "分解式"])
ax.set_ylabel("最大相对残差")
ax.set_title("J5 两提法精度（比值 %.1f 倍）" % ratio_res)
ax.legend(fontsize=8)
_log_axes(ax)
fig.tight_layout()
fig.savefig("images/p1022_phase_spectrum.png", dpi=150)
print("\n图已存 images/p1022_phase_spectrum.png")
