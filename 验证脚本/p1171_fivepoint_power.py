# -*- coding: utf-8 -*-
"""五点幂次定案：结合能干净标度的次线性判定与形式依赖收紧（判据第 1171 号）。

三维推广阶段 4（量纲桥第四轮，第 1158 号大盒外推的精度收口）。判据设计见
[[内部草稿/判据设计-五点幂次定案：结合能干净标度的次线性判定与形式依赖收紧（第1171号）]]。

  SV   kappa=0.13,0.24 的 N=64 读数对 p1146 JSON 逐位（<=1e-8）。
  SV2  p1158 检查点 12 组合载入完整性。
  P1   五点 log-log 线性拟合 R^2>=0.97。
  P2   次线性判定：p_inf5 + d_sl < 1.00 判「次线性定案」；
       带跨 1.00 登记「线性不可排除」（可判负路径）。
  P3   新增档 1/N 对 1/N^2 截距差 <=20%。

数据：p1158 检查点 12 组合 + p1146 JSON 两档 N=64 + 新增六组合
（kappa=0.13,0.24 x N=96,128,192，p1146 协议原样），检查点存
_tools/_p1171_ext.json。成本约 2.3 小时。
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

NS_EXT = (96, 128, 192)
KAPPAS_NEW = (0.13, 0.24)
KAPPA_CB = 0.09545
CKPT58 = "_tools/_p1158_box_series.json"
CKPT71 = "_tools/_p1171_ext.json"
REF = "_tools/_p1146_results.json"


def build3(N):
    x = np.arange(N) - N // 2
    k1 = 2.0 * np.pi * np.fft.fftfreq(N)
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    K2s = (KX * KX + KY * KY + KZ * KZ).copy()
    K2s[0, 0, 0] = 1.0
    OM = np.sqrt(1.0 + 4.0 * (np.sin(KX / 2.0) ** 2 + np.sin(KY / 2.0) ** 2
                              + np.sin(KZ / 2.0) ** 2))
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z)
    return dict(N=N, K2s=K2s, OM=OM, R=R, X=X)


def poisson_zero(g, src, kappa):
    that = 4.0 * np.pi * kappa * np.fft.fftn(src) / g["K2s"]
    that[0, 0, 0] = 0.0
    return np.real(np.fft.ifftn(that))


def root_well(theta):
    return np.sqrt(np.maximum(1.0 - 2.0 * theta, 1e-14)) - 1.0


def ground_imag(psi, V, g, dtau=0.1, n_iter=3000):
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


def run3(kappa, N, w=4.0, n_iter=3000):
    g = build3(N)
    shape = np.exp(-0.5 * (g["R"] / w) ** 2)
    src = shape / shape.sum()
    theta = poisson_zero(g, src, kappa)
    V = root_well(theta)
    psi = np.exp(-0.5 * (g["R"] / w) ** 2).astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    psi, E = ground_imag(psi, V, g, n_iter=n_iter)
    W = float(np.sqrt(np.sum(g["R"] ** 2 * np.abs(psi) ** 2)))
    return dict(E=E, W=W, bound=bool(E < 1.0))


# ================= SV2/SV =================

print("== SV2：p1158 检查点载入 ==")
d58 = json.load(open(CKPT58, encoding="utf-8"))
smoke = [("SV2 检查点 12/12", len(d58) == 12)]

print("== SV：新增两档 N=64 复现 p1146 ==")
d46 = json.load(open(REF, encoding="utf-8"))
for kap in KAPPAS_NEW:
    r = run3(kap, 64)
    ref = d46["runs"][str(kap)]["E"]
    dev = abs(r["E"] - ref) / abs(ref)
    smoke.append(("SV kappa=%.2f 偏差 %.1e<=1e-8" % (kap, dev),
                  dev <= 1e-8))
    print("  kappa=%.2f E=%.8f（p1146 %.8f，偏差 %.1e）"
          % (kap, r["E"], ref, dev))
for name, ok in smoke:
    print("  %s -> %s" % (name, "PASS" if ok else "FAIL"))
if not all(ok for _, ok in smoke):
    raise SystemExit("冒烟未全过，停止判据循环")

# ================= 新增六组合（检查点续跑） =================

ckpt = {}
if os.path.exists(CKPT71):
    ckpt = json.load(open(CKPT71, encoding="utf-8"))
for kap in KAPPAS_NEW:
    for N in NS_EXT:
        key = "%s@%d" % (kap, N)
        if key in ckpt:
            print("  [跳过已完成] %s E=%.8f" % (key, ckpt[key]["E"]))
            continue
        r = run3(kap, N)
        ckpt[key] = r
        with open(CKPT71, "w", encoding="utf-8") as f:
            json.dump(ckpt, f, indent=1, default=float)
        print("  [完成] %s E=%.8f W=%.4f bound=%s"
              % (key, r["E"], r["W"], r["bound"]))

# ================= 组装五点数据 =================

print("\n== 五点组装与外推 ==")
NS_FULL = (64, 96, 128, 192)
KAPPAS_ALL = (0.11, 0.13, 0.17, 0.24, 0.35)
extrap = {}
for kap in KAPPAS_ALL:
    es = []
    for N in NS_FULL:
        key = "%s@%d" % (kap, N)
        if key in d58:
            es.append(d58[key]["E"])
        elif key in ckpt:
            es.append(ckpt[key]["E"])
        else:
            es.append(d46["runs"][str(kap)]["E"])
    es = np.array(es)
    be = np.abs(es - 1.0)
    inv = 1.0 / np.array(NS_FULL, dtype=float)
    A = np.vstack([np.ones(4), inv]).T
    c_lin = np.linalg.lstsq(A, be, rcond=None)[0]
    A2 = np.vstack([np.ones(4), inv, inv ** 2]).T
    c_q = np.linalg.lstsq(A2, be, rcond=None)[0]
    extrap[kap] = dict(inf_lin=float(c_lin[0]), inf_quad=float(c_q[0]),
                       be=be.tolist(),
                       dev_form=abs(c_lin[0] - c_q[0]) / abs(c_lin[0]))
    print("  kappa=%.2f |E-1|(N)=%s -> 截距=%.5e（形式差 %.1f%%）"
          % (kap, ["%.2e" % x for x in be], c_lin[0],
             extrap[kap]["dev_form"] * 100))

# ================= 五点幂次与判据 =================

kcb = np.array([k - KAPPA_CB for k in KAPPAS_ALL])
inf_lin = np.array([extrap[k]["inf_lin"] for k in KAPPAS_ALL])
p_inf, log_ic = np.polyfit(np.log(kcb), np.log(inf_lin), 1)
p_inf = float(p_inf)
pred = np.exp(log_ic + p_inf * np.log(kcb))
ss_res = float(np.sum((np.log(inf_lin) - np.log(pred)) ** 2))
ss_tot = float(np.sum((np.log(inf_lin)
                       - np.mean(np.log(inf_lin))) ** 2))
r2_5 = 1.0 - ss_res / ss_tot
sls = [(np.log(inf_lin[j]) - np.log(inf_lin[i]))
       / (np.log(kcb[j]) - np.log(kcb[i]))
       for i in range(5) for j in range(i + 1, 5)]
dsl = float(np.max(np.abs(np.array(sls) - p_inf)))
print("\n  五点幂次：p_inf5=%.4f  R2=%.4f  散布带 d_sl=%.4f"
      % (p_inf, r2_5, dsl))
print("  逐对斜率范围：[%.3f, %.3f]"
      % (min(sls), max(sls)))

p1 = r2_5 >= 0.97
print("  P1 线性度：R2=%.4f（>=0.97）-> %s" % (r2_5,
                                              "PASS" if p1 else "FAIL"))
p2 = (p_inf + dsl) < 1.00
verdict2 = "次线性定案" if p2 else "线性不可排除（带跨 1.00）"
print("  P2 次线性判定：p_inf5+d_sl=%.4f（<1.00）-> %s（%s）"
      % (p_inf + dsl, "PASS" if p2 else "FAIL", verdict2))
p3 = all(extrap[k]["dev_form"] <= 0.20 for k in KAPPAS_NEW)
print("  P3 形式依赖（新增档）：max=%.1f%%（<=20%%）-> %s"
      % (max(extrap[k]["dev_form"] for k in KAPPAS_NEW) * 100,
         "PASS" if p3 else "FAIL"))

keys = ("SV2", "P1", "P2", "P3")
passed = dict(SV2=True, P1=bool(p1), P2=bool(p2), P3=bool(p3))
n_pass = sum(1 for k in keys if passed[k])
print("\n== 总计：%d/%d ==" % (n_pass, len(keys)))
for k in keys:
    print("  %s: %s" % (k, "PASS" if passed[k] else "FAIL"))

results = dict(
    SV2=dict(passed=True),
    P1=dict(passed=bool(p1), r2=r2_5),
    P2=dict(passed=bool(p2), verdict=verdict2, p_inf5=p_inf, dsl=dsl,
            pair_range=[float(min(sls)), float(max(sls))],
            inf_lin={str(k): extrap[k]["inf_lin"]
                     for k in KAPPAS_ALL}),
    P3=dict(passed=bool(p3),
            dev_form={str(k): extrap[k]["dev_form"]
                      for k in KAPPAS_ALL}),
    runs_ext=ckpt, KAPPA_CB=KAPPA_CB)
with open("_tools/p1171_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1, default=float)

# ================= 图 =================

fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
ax = axes[0]
for kap in KAPPAS_ALL:
    be = extrap[kap]["be"]
    ax.plot(NS_FULL, be, "o-", label=r"$\kappa=%.2f$" % kap)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("$N$")
ax.set_ylabel(r"$|E-1|$")
ax.set_title("五档盒系列（新增 $\\kappa=0.13/0.24$）")
ax.legend(fontsize=8)

ax = axes[1]
ax.loglog(kcb, inf_lin, "o-",
          label=r"$p_{\mathrm{inf},5}=%.3f$（$R^2=%.4f$）" % (p_inf, r2_5))
ax.loglog(kcb, np.exp(log_ic + 1.0 * np.log(kcb)), "s--",
          label=r"线性参考（$p=1$）")
ax.loglog(kcb, np.exp(log_ic + 2.0 * np.log(kcb)), "^:",
          label=r"平方参考（$p=2$）")
ax.set_xlabel(r"$\kappa-\kappa_{cb}$")
ax.set_ylabel(r"$|E-1|_\infty$（外推截距）")
ax.set_title("P2 五点幂次定案（%s）" % verdict2)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("images/p1171_fivepoint_power.png", dpi=150)
print("\n图已存 images/p1171_fivepoint_power.png")
