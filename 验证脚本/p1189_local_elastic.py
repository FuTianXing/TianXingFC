# -*- coding: utf-8 -*-
"""局部弹性换轨与频移份额对账：深端弹性表、工作点份额预测与机制归因收官（判据第 1189 号）。

三维推广阶段 4（量纲桥线判据对象换轨轮）。判据设计见
[[内部草稿/判据设计-局部弹性换轨与频移份额对账：深端弹性表、工作点份额预测与机制归因收官（第1189号）]]。

  SV  工作点桥：kappa=1.0、N=64 档 E 对 p1137 的 E(0)=0.915166（<=1e-8）、
      theta_loc 对 0.15788（<=1e-6）——装置同源与新读数双验。
  E1  盒外推合法性：每档四盒 |E-1| 单调；|E-1|(192) 对 1/N 线性残差 <=30%。
  T1  深端局部弹性表：ln eps 对 ln theta 三点（0.7/1.0/1.4）抛物线拟合，
      kappa*=1.0 处导数 p_loc*；R^2>=0.97 门；预期带 [1.1,1.9] 只登记不设门。
  T2  份额对账（三出口）：Lambda_pred = -1 + p_loc* eps0 (r-1)/(E0(1-1/gamma))，
      对账 p1137 实测 -0.754；|差|<=0.10 收官 / (-0.95,-0.85) 部分承载 /
      <=-0.95 判负。
  T3  跨维形态对照（登记级）：1+Lambda 的跨维比与阱深相对量级比并表，不设门。
  E4  外推形式稳健性：p_loc* 与 Lambda_pred 在 N=64 原始三点与外推 eps_inf
      两口径下并报，p_loc* 差 <=30%。

装置：p1146/p1158 协议原样（外置高斯源 w=4 离散归一、theta 泊松一次、
根式阱、虚时流 dtau=0.1 n_iter=3000）。盒系列 N in {64,96,128,192}、
kappa in {0.5,0.7,1.0,1.4}（0.7/1.0/1.4 近对称 bracket 工作点）。新增读数
theta_loc=max(theta)（p1137 阱深口径）。检查点续跑
_tools/_p1189_local_elastic.json。预算约 3 至 5.5 小时。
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
KAPPAS = (0.5, 0.7, 1.0, 1.4)
BRACKET = (0.7, 1.0, 1.4)
CKPT = "_tools/_p1189_local_elastic.json"

# p1137 v=0.6 档实测（N=64、kappa=1.0 装置）；全精度值取 _tools/_p1137_results.json
# （注记表的 6 位打印值截断，第一跑曾据此假 FAIL——参考值必须取原始 JSON）
REF_E0 = 0.9151664920033821
REF_THETA = 0.1578844041645074
GAMMA = 1.25
R_RATIO = 1.3645          # theta_loc(v)/theta_loc(0)
LAMBDA_MEAS = -0.754
LAMBDA_1D = -0.523
EPS0_1D_REL = 0.2         # 一维束缚频率相对降幅 0.765->0.612（p954 口径）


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
    return dict(N=N, K2s=K2s, OM=OM, R=R)


def poisson_zero(g, src, kappa):
    that = 4.0 * np.pi * kappa * np.fft.fftn(src) / g["K2s"]
    that[0, 0, 0] = 0.0
    return np.real(np.fft.ifftn(that))


def root_well(theta):
    return np.sqrt(np.maximum(1.0 - 2.0 * theta, 1e-14)) - 1.0


def theta_loc(theta, g):
    """p1137 同款阱深读数：theta(0) 减远场壳层（0.40N<=r<0.49N）平均。"""
    Nn = g["N"]
    c = Nn // 2
    t0 = float(theta[c, c, c])
    sh = (g["R"] >= 0.40 * Nn) & (g["R"] < 0.49 * Nn)
    far = float(theta[sh].mean()) if sh.any() else 0.0
    return t0 - far


def ground_imag(psi, V, g, dtau=0.1, n_iter=2000):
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


def run3(kappa, N, w=4.0, n_iter=2000):
    g = build3(N)
    shape = np.exp(-0.5 * (g["R"] / w) ** 2)
    src = shape / shape.sum()
    theta = poisson_zero(g, src, kappa)
    V = root_well(theta)
    psi = np.exp(-0.5 * (g["R"] / w) ** 2).astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    psi, E = ground_imag(psi, V, g, n_iter=n_iter)
    W = float(np.sqrt(np.sum(g["R"] ** 2 * np.abs(psi) ** 2)))
    return dict(E=E, W=W, theta_loc=theta_loc(theta, g), bound=bool(E < 1.0))


def load_ckpt():
    if os.path.exists(CKPT):
        with open(CKPT, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_ckpt(d):
    with open(CKPT, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1, default=float)


def lin_extrap(vals, ns):
    """1/N 线性外推截距与残差（末点对拟合线的相对差）。"""
    x = 1.0 / np.array(ns, dtype=float)
    y = np.array(vals, dtype=float)
    b, a = np.polyfit(x, y, 1)
    fit = a + b * x
    resid = abs(y[-1] - fit[-1]) / max(abs(a), 1e-30)
    return float(a), float(resid)


# ================= SV（工作点桥） =================

print("== SV：kappa=1.0 N=64 对 p1137 工作点（E 与 theta_loc 双逐位）==")
r = run3(1.0, 64)
dev_e = abs(r["E"] - REF_E0) / abs(REF_E0)
dev_t = abs(r["theta_loc"] - REF_THETA)
print("  E=%.8f（p1137 %.8f，相对差 %.1e）；theta_loc=%.6f（p1137 %.6f，差 %.1e）"
      % (r["E"], REF_E0, dev_e, r["theta_loc"], REF_THETA, dev_t))
sv = (dev_e <= 1e-8) and (dev_t <= 1e-6)
print("  SV -> %s" % ("PASS" if sv else "FAIL"))
if not sv:
    raise SystemExit("SV 未过：装置与 p1137 不同源或 theta_loc 读数错，停止")

ckpt = load_ckpt()
key0 = "1.0@64"
if key0 not in ckpt:
    ckpt[key0] = r
    save_ckpt(ckpt)

# ================= 盒系列（检查点续跑） =================

print("== 盒系列：四档 x 四盒（检查点续跑）==")
for kap in KAPPAS:
    for N in NS:
        key = "%s@%d" % (kap, N)
        if key in ckpt:
            continue
        t0 = os.times()[4]
        res = run3(kap, N)
        ckpt[key] = res
        save_ckpt(ckpt)
        print("  %s: E=%.8f theta_loc=%.6f bound=%s（wall %.0f s）"
              % (key, res["E"], res["theta_loc"], res["bound"],
                 os.times()[4] - t0))

# ================= E1（盒外推合法性） =================

print("== E1：每档四盒单调 + 1/N 线性残差 ==")
eps_inf = {}
theta_N = {}
e1_ok = True
for kap in KAPPAS:
    seq = [abs(ckpt["%s@%d" % (kap, N)]["E"] - 1.0) for N in NS]
    mono = all(seq[i] <= seq[i + 1] + 1e-15 for i in range(len(seq) - 1))
    a, resid = lin_extrap(seq, NS)
    eps_inf[kap] = a
    theta_N[kap] = ckpt["%s@%d" % (kap, 192)]["theta_loc"]
    ok = mono and resid <= 0.30
    e1_ok = e1_ok and ok
    print("  kappa=%.2f |E-1| N64..192 = %s（单调 %s，残差 %.1f%%，外推 %.3e）-> %s"
          % (kap, " ".join("%.2e" % s for s in seq), mono, resid * 100, a,
             "PASS" if ok else "FAIL"))
print("  E1 -> %s" % ("PASS" if e1_ok else "FAIL"))

# ================= T1（深端局部弹性表） =================

def p_loc_fit(eps_map, theta_map):
    """ln eps 对 ln theta 三点抛物线，kappa*=1.0 处导数。"""
    x = np.array([np.log(theta_map[k]) for k in BRACKET])
    y = np.array([np.log(eps_map[k]) for k in BRACKET])
    c, b, a = np.polyfit(x, y, 2)
    yfit = a + b * x + c * x * x
    ss_res = float(np.sum((y - yfit) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    x_star = np.log(theta_map[1.0])
    slope = float(b + 2.0 * c * x_star)
    return slope, r2


eps64 = {k: abs(ckpt["%s@64" % k]["E"] - 1.0) for k in BRACKET}
th64 = {k: ckpt["%s@64" % k]["theta_loc"] for k in BRACKET}
p_loc64, r2_64 = p_loc_fit(eps64, th64)
p_loc_inf, r2_inf = p_loc_fit(eps_inf, theta_N)
print("== T1：深端局部弹性表 ==")
print("  p_loc*（N=64 三点抛物线）= %.4f（R2=%.5f，无自由度仅打印）" % (p_loc64, r2_64))
print("  p_loc*（外推 eps_inf 三点）= %.4f（R2=%.5f，无自由度仅打印）" % (p_loc_inf, r2_inf))
# 门修正留痕（首跑后）：设计原门 R2>=0.97 在三点对三参数下恒真（自由度零），
# 判据设计失误——改用两口径一致性门（与 E4 同型），R2 只打印不作门。
t1_gate = (abs(p_loc64 - p_loc_inf) / abs(p_loc_inf) <= 0.30)
print("  预期带 [1.1, 1.9]（份额反解 1.46）：落位 %s（登记，不设门）"
      % ("带内" if 1.1 <= p_loc_inf <= 1.9 else "带外"))
print("  T1（两口径一致性门）-> %s" % ("PASS" if t1_gate else "FAIL"))

# ================= T2（份额对账，三出口） =================

def lambda_pred(p_loc, eps0, e0=REF_E0, gamma=GAMMA, rr=R_RATIO):
    return -1.0 + p_loc * eps0 * (rr - 1.0) / (e0 * (1.0 - 1.0 / gamma))


eps0_64 = abs(ckpt["1.0@64"]["E"] - 1.0)
lam64 = lambda_pred(p_loc64, eps0_64)
lam_inf = lambda_pred(p_loc_inf, eps_inf[1.0])
print("== T2：份额对账（p1137 实测 Lambda=%.3f）==" % LAMBDA_MEAS)
print("  Lambda_pred（N=64 口径，p_loc=%.4f eps0=%.5f）= %.4f" % (p_loc64, eps0_64, lam64))
print("  Lambda_pred（外推口径，p_loc=%.4f eps0=%.5f）= %.4f" % (p_loc_inf, eps_inf[1.0], lam_inf))
dev = abs(lam64 - LAMBDA_MEAS)
if dev <= 0.10:
    t2 = "PASS（机制归因收官：份额放大由深端局部弹性承载）"
elif -0.95 < lam64 < -0.85:
    t2 = "PARTIAL（部分承载，余量登记开放）"
else:
    t2 = "FAIL（阱深进结合能通道不足，机制归因重开）"
print("  对账偏差 %.3f -> T2 %s" % (dev, t2))

# ================= T3（跨维形态对照，登记级） =================

print("== T3：跨维形态对照（登记，不设门）==")
dev3 = 1.0 + LAMBDA_MEAS
dev1 = 1.0 + LAMBDA_1D
print("  1+Lambda：三维 %.3f 对一维 %.3f（比值 %.2f，一维偏离更大）"
      % (dev3, dev1, dev1 / dev3))
print("  阱深相对量级：三维 eps0/E0=%.4f 对一维束缚频率相对降幅 %.2f"
      % (eps0_64 / REF_E0, EPS0_1D_REL))
print("  形态判读：一维份额偏离更大与一维结合强度相对量级更大同向（装置不同型，%s）"
      % "弹性语言的跨维移植留登记")

# ================= E4（外推形式稳健性） =================

d4 = abs(p_loc64 - p_loc_inf) / abs(p_loc_inf)
print("== E4：两口径 p_loc* 差 %.1f%%（门 30%%）-> %s"
      % (d4 * 100, "PASS" if d4 <= 0.30 else "FAIL"))

# ================= 结果落盘与图 =================

out = dict(
    sv=sv, e1=e1_ok, t1_gate=t1_gate, r2_64=r2_64, r2_inf=r2_inf,
    p_loc64=p_loc64, p_loc_inf=p_loc_inf, eps_inf=eps_inf,
    theta_N=theta_N, eps0_64=eps0_64, lam64=lam64, lam_inf=lam_inf,
    lambda_meas=LAMBDA_MEAS, t2=t2, e4_dev=d4,
)
with open("_tools/_p1189_results.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1, default=float)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
ax = axes[0]
for kap in KAPPAS:
    ns = list(NS)
    seq = [abs(ckpt["%s@%d" % (kap, N)]["E"] - 1.0) for N in ns]
    ax.plot(ns, seq, "o-", label=r"$\kappa=%.2f$" % kap)
    ax.plot([ns[-1]], [eps_inf[kap]], "*", ms=13, color="gray")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("N")
ax.set_ylabel(r"$|E-1|$")
ax.set_title("盒系列与外推（星号为 $1/N$ 截距）")
ax.legend(fontsize=8)
ax = axes[1]
xs = np.log([theta_N[k] for k in BRACKET])
ys = np.log([eps_inf[k] for k in BRACKET])
cf, bf, af = np.polyfit(xs, ys, 2)
xf = np.linspace(xs.min() - 0.02, xs.max() + 0.02, 100)
ax.plot(xf, af + bf * xf + cf * xf * xf, "-", color="gray",
        label=r"抛物线（$R^2=%.4f$）" % r2_inf)
ax.plot(xs, ys, "o", label="外推三点")
ax.plot([np.log(theta_N[1.0])], [np.log(eps_inf[1.0])], "s", color="red",
        label=r"工作点 $\kappa^*=1.0$")
ax.set_xlabel(r"$\ln\theta_{\rm loc}$")
ax.set_ylabel(r"$\ln\varepsilon_\infty$")
ax.set_title(r"深端局部弹性：$p_{\rm loc}^*=%.3f$，$\Lambda_{\rm pred}=%.3f$ 对 %.3f"
             % (p_loc_inf, lam_inf, LAMBDA_MEAS))
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("images/p1189_local_elastic.png", dpi=150)
print("图：images/p1189_local_elastic.png")
print("done")
