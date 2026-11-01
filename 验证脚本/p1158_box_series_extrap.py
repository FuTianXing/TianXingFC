# -*- coding: utf-8 -*-
"""量纲桥大盒外推：结合能标度的盒误差定案与频移机制的干净判据化（判据第 1158 号）。

三维推广阶段 4（量纲桥第三轮）。判据设计见
[[内部草稿/判据设计-量纲桥大盒外推：结合能标度的盒误差定案与频移机制的干净判据化（第1158号）]]。

  SV  N=64 三档复现 p1146 读数（E 相对差 <=1e-8，同协议逐位）。
  G1  外推合法性：每档四盒 |E-1|(N) 单调不减；|E-1|(192) 对 1/N 线性
      拟合值之差 / 外推截距 <=30%。
  G2  干净幂次：外推截距 |E-1|_inf 三档对 (kappa-kappa_cb) 幂次
      p_inf > 1.40（可判负；p_bare=1.69 关系登记，平方律不设门）。
  G3  登记（机制桥）：p_inf 对第 1137 号频移份额 -0.754/-0.523 的
      归因更新（登记不判否）。
  E3  形式依赖：1/N 线性与 1/N^2 二次外推截距差 / 截距（<=30% 门，
      超门幂次降级为形式依赖登记）。

装置：p1146 协议原样（外置高斯源 w=4、theta 泊松一次给出、根式阱、
虚时流 dtau=0.1 n_iter=3000）。盒系列 N in {64,96,128,192}、
kappa in {0.11,0.17,0.35}。检查点续跑：每完成一组合 append 至
_tools/_p1158_box_series.json，启动时跳过已完成。成本约 5.5 小时。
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

NS = (64, 96, 128, 192)
KAPPAS = (0.11, 0.17, 0.35)
KAPPA_CB = 0.09545
P_N64 = 1.33
P_BARE = 1.69
CKPT = "_tools/_p1158_box_series.json"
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


def load_ckpt():
    if os.path.exists(CKPT):
        with open(CKPT, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_ckpt(d):
    with open(CKPT, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1, default=float)


# ================= SV（N=64 复现） =================

print("== SV：N=64 三档复现 p1146 ==")
d46 = json.load(open(REF, encoding="utf-8"))
smoke = []
for kap in KAPPAS:
    r = run3(kap, 64)
    ref = d46["runs"][str(kap)]["E"]
    dev = abs(r["E"] - ref) / abs(ref)
    smoke.append((kap, r, ref, dev))
    print("  kappa=%.2f E=%.8f（p1146 %.8f，相对差 %.1e）W=%.4f"
          % (kap, r["E"], ref, dev, r["W"]))
sv = all(dev <= 1e-8 for _, _, _, dev in smoke)
print("  SV -> %s" % ("PASS" if sv else "FAIL"))
if not sv:
    raise SystemExit("SV 未过，协议与 p1146 不同源，停止")

# ================= 盒系列（检查点续跑） =================

ckpt = load_ckpt()
for kap in KAPPAS:
    for N in NS:
        key = "%s@%d" % (kap, N)
        if key in ckpt:
            print("  [跳过已完成] %s E=%.8f" % (key, ckpt[key]["E"]))
            continue
        r = run3(kap, N)
        ckpt[key] = r
        save_ckpt(ckpt)
        print("  [完成] %s E=%.8f W=%.4f bound=%s"
              % (key, r["E"], r["W"], r["bound"]))

# ================= 外推与判据 =================

print("\n== 外推与判据 ==")
extrap = {}
for kap in KAPPAS:
    es = np.array([ckpt["%s@%d" % (kap, N)]["E"] for N in NS])
    be = np.abs(es - 1.0)
    inv = 1.0 / np.array(NS, dtype=float)
    A = np.vstack([np.ones(4), inv]).T
    c_lin = np.linalg.lstsq(A, be, rcond=None)[0]
    res_lin = float(be[-1] - (c_lin[0] + c_lin[1] * inv[-1]))
    A2 = np.vstack([np.ones(4), inv, inv ** 2]).T
    c_q = np.linalg.lstsq(A2, be, rcond=None)[0]
    mono = bool(np.all(np.diff(be) >= -1e-12))
    gate1_res = abs(res_lin) / abs(c_lin[0]) if c_lin[0] != 0 else 9.9
    dev_form = abs(c_lin[0] - c_q[0]) / abs(c_lin[0])
    extrap[kap] = dict(be=be.tolist(), inf_lin=float(c_lin[0]),
                       slope=float(c_lin[1]), inf_quad=float(c_q[0]),
                       mono=mono, gate1_res=gate1_res,
                       dev_form=dev_form, W192=ckpt["%s@192" % kap]["W"])
    print("  kappa=%.2f |E-1|(N)=%s 单调=%s" % (kap, ["%.2e" % x for x in be],
                                                mono))
    print("    1/N 线性截距=%.6e 残差门=%.1f%% 1/N^2 截距=%.6e "
          "形式差=%.1f%%" % (c_lin[0], gate1_res * 100, c_q[0],
                             dev_form * 100))

kcb = np.array([k - KAPPA_CB for k in KAPPAS])
inf_lin = np.array([extrap[k]["inf_lin"] for k in KAPPAS])
ok_mask = kcb > 0
p_inf, log_ic = np.polyfit(np.log(kcb[ok_mask]), np.log(inf_lin[ok_mask]),
                           1)
p_inf = float(p_inf)
sls = [(np.log(inf_lin[j]) - np.log(inf_lin[i]))
       / (np.log(kcb[j]) - np.log(kcb[i]))
       for i in range(3) for j in range(i + 1, 3)]
dsl = float(np.max(np.abs(np.array(sls) - p_inf))) if sls else 0.0
print("  幂次：p_inf=%.4f（门 >1.40；p_N64=%.2f p_bare=%.2f）"
      " 逐对散布 %.4f" % (p_inf, P_N64, P_BARE, dsl))
print("  三档外推截距：%s"
      % ["%.4e" % x for x in inf_lin])

g1 = all(extrap[k]["mono"] and extrap[k]["gate1_res"] <= 0.30
         for k in KAPPAS)
print("  G1 外推合法性：单调与残差门（<=30%%）逐档 -> %s"
      % ("PASS" if g1 else "FAIL"))
g2 = p_inf > 1.40
print("  G2 干净幂次：p_inf=%.4f（>1.40）-> %s" % (p_inf,
                                                   "PASS" if g2 else "FAIL"))
e3 = all(extrap[k]["dev_form"] <= 0.30 for k in KAPPAS)
print("  E3 形式依赖：1/N 对 1/N^2 截距差 max=%.1f%%（<=30%%）-> %s"
      % (max(extrap[k]["dev_form"] for k in KAPPAS) * 100,
         "PASS" if e3 else "FAIL（幂次降级为形式依赖登记）"))
g3_txt = ("p_inf=%.3f 落于 p_N64=1.33 与 p_bare=1.69 之%s，"
          "第 1137 号频移份额 -0.754/-0.523 的浅束缚超线性机制方向%s"
          % (p_inf, "间" if 1.33 < p_inf < 1.69 else "外",
             "获定量支持" if p_inf > 1.40 else "不足"))
print("  G3 登记：%s" % g3_txt)

keys = ("SV", "G1", "G2", "E3")
passed = dict(SV=bool(sv), G1=bool(g1), G2=bool(g2), E3=bool(e3))
n_pass = sum(1 for k in keys if passed[k])
print("\n== 总计：%d/%d ==" % (n_pass, len(keys)))
for k in keys:
    print("  %s: %s" % (k, "PASS" if passed[k] else "FAIL"))

results = dict(
    SV=dict(passed=bool(sv), devs={str(k): d for k, _, _, d in smoke}),
    G1=dict(passed=bool(g1)),
    G2=dict(passed=bool(g2), p_inf=p_inf, dsl=dsl, p_n64=P_N64,
            p_bare=P_BARE, inf_lin={str(k): float(x) for k, x in
                                    zip(KAPPAS, inf_lin)}),
    E3=dict(passed=bool(e3), dev_form={str(k): extrap[k]["dev_form"]
                                       for k in KAPPAS}),
    G3=dict(text=g3_txt, share_3d=-0.754, share_1d=-0.523),
    extrap={k: {kk: vv for kk, vv in extrap[k].items()} for k in KAPPAS},
    runs=ckpt, KAPPA_CB=KAPPA_CB)
with open("_tools/p1158_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1, default=float)

# ================= 图 =================

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
ax = axes[0]
for kap in KAPPAS:
    be = extrap[kap]["be"]
    ax.plot(NS, be, "o-", label=r"$\kappa=%.2f$" % kap)
ax.set_xlabel("$N$")
ax.set_ylabel(r"$|E-1|$")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_title("盒系列的结合能（单调上升方向）")
ax.legend(fontsize=8)

ax = axes[1]
for kap in KAPPAS:
    be = np.array(extrap[kap]["be"])
    inv = 1.0 / np.array(NS, dtype=float)
    ax.plot(inv, be, "o-", label=r"$\kappa=%.2f$" % kap)
    A = np.vstack([np.ones(4), inv]).T
    c = np.linalg.lstsq(A, be, rcond=None)[0]
    ax.plot(inv, c[0] + c[1] * inv, ":", color="gray")
ax.set_xlabel("$1/N$")
ax.set_ylabel(r"$|E-1|$")
ax.set_title("G1 $1/N$ 线性外推（虚线）与截距")
ax.legend(fontsize=8)

ax = axes[2]
ax.loglog(kcb[ok_mask], inf_lin[ok_mask], "o-",
          label=r"$p_\infty=%.3f$" % p_inf)
ax.loglog(kcb[ok_mask], np.exp(log_ic + P_BARE
                               * np.log(kcb[ok_mask])), "s--",
          label=r"$p_{\rm bare}=1.69$ 参考")
ax.set_xlabel(r"$\kappa-\kappa_{cb}$")
ax.set_ylabel(r"$|E-1|_\infty$（外推截距）")
ax.set_title("G2 干净幂次（外推后）")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("images/p1158_box_series_extrap.png", dpi=150)
print("\n图已存 images/p1158_box_series_extrap.png")
