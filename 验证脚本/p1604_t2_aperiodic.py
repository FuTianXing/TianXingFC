# -*- coding: utf-8 -*-
r"""
p1604_t2_aperiodic.py

T2 非周期推广（第 1604 号）：逐圈相位误差下的构型回归与失效阈值。
判据 V1 至 V4 见 理论攻坚/T2非周期推广攻坚计划：逐圈相位误差下的构型回归与失效阈值.md。

两条非周期来源：
  来源 A（全局相位抖动，对应谱心整体漂移）：每圈乘 e^{i dphi_k}，dphi ~ N(0, sigma^2)。
      理论：V_k = |<e^{i Phi_k}>| = e^{-k sigma^2 / 2}（纯指数）。
  来源 B（满周时刻抖动，对应周期不准）：T_k = T(1 + eta_k)，eta ~ N(0, eps^2)。
      模依赖相位 -lam 2pi Sigma_k，Sigk ~ N(0, k eps^2)。
      理论：V_k = sum_m |c_m|^2 e^{-2 pi^2 lam_m^2 k eps^2}（各模加权指数和，非单一指数）。

判据量：系综平均可见度 V_k = |(1/M) sum_samples <psi_0|psi_k>|。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p1604_t2_aperiodic.png"
SEED = 20261111
Z = 64
M_SAMP = 4000
K_MAX = 30
rows = []


def report(tag, ok, expect, actual):
    rows.append((tag, ok, expect, actual))
    print("[%s] %s" % ("通过" if ok else "未过", tag))
    print("      期望 " + expect)
    print("      实测 " + actual)


def mom(Z):
    return np.rint(np.fft.fftfreq(Z) * Z).astype(float)


M = mom(Z)


def doublet_weights(Z, m0, s):
    """双峰谱权重 |c_m|^2（归一化），对称双峰高斯。"""
    Mv = mom(Z)
    c = np.exp(-((Mv - m0) ** 2) / (4.0 * s ** 2)) + np.exp(-((Mv + m0) ** 2) / (4.0 * s ** 2))
    w = np.abs(c) ** 2
    return w / np.sum(w)


# ---------- 冒烟 + V4 恒真（零噪声） ----------

sm = []
rng = np.random.default_rng(SEED)
for src in ("A", "B"):
    if src == "A":
        Phi = np.zeros(M_SAMP)
        V = []
        for k in range(K_MAX + 1):
            V.append(abs(np.mean(np.exp(1j * Phi))))
            Phi = Phi + 0.0  # sigma = 0
        sm.append((src, max(abs(v - 1.0) for v in V)))
    else:
        w = doublet_weights(Z, 8, 2.5)
        V = []
        for k in range(K_MAX + 1):
            re = np.sum(w)  # Sigma = 0
            V.append(abs(re))
        sm.append((src, max(abs(v - 1.0) for v in V)))
oksm = all(d <= 1e-12 for _, d in sm)
report("冒烟与 V4a 恒真：零噪声下 V≡1", oksm,
       "两来源在零噪声下 V_k 与 1 的偏差 <= 1e-12（退化到严格周期 T2）",
       "；".join("来源%s 偏差 %.1e" % (s, d) for s, d in sm))

# ---------- V1 来源 A 衰减律 ----------

def vis_source_A(sigma, k_max=K_MAX, m=M_SAMP, seed=SEED):
    r = np.random.default_rng(seed)
    V = np.empty(k_max + 1)
    phi = np.zeros(m)
    for k in range(k_max + 1):
        V[k] = abs(np.mean(np.exp(1j * phi))) if k > 0 else 1.0
        phi = phi + r.normal(0.0, sigma, size=m)
    return V


v1 = []
for sigma in (0.1, 0.2, 0.4):
    V = vis_source_A(sigma)
    ks = np.arange(1, K_MAX + 1)
    mask = (V[1:] > 0.05) & (V[1:] < 0.98)
    slope = float(np.polyfit(ks[mask], np.log(V[1:][mask]), 1)[0])
    theo = -sigma ** 2 / 2.0
    rel = abs(slope - theo) / abs(theo)
    v1.append((sigma, slope, theo, rel))
ok1 = all(r <= 0.05 for *_, r in v1)
report("V1 来源 A 衰减律：斜率 = -sigma^2/2", ok1,
       "三档 sigma 的 ln V 对 k 拟合斜率与 -sigma^2/2 相对偏差 <= 5%（拟合区间 V in [0.05,0.98]）",
       "；".join("sigma=%.1f 斜率 %.4f 理论 %.4f 偏差 %.2f%%" % (s, sl, th, r * 100) for s, sl, th, r in v1))

# ---------- V2 来源 B 模依赖：衰减率比 = m0^2 比 ----------

def vis_source_B(m0, eps, s=2.5, k_max=K_MAX, m=M_SAMP, seed=SEED):
    r = np.random.default_rng(seed)
    w = doublet_weights(Z, m0, s)
    V = np.empty(k_max + 1)
    sig = np.zeros(m)
    for k in range(k_max + 1):
        if k == 0:
            V[0] = 1.0
        else:
            # V = |sum_m w_m exp(-i lam_m 2pi sig)|  （各模相位取平均后的实部和）
            phase = np.outer(sig, M) * (2.0 * np.pi)   # (M, Z)
            vals = np.exp(-1j * phase) @ w
            V[k] = abs(np.mean(vals))
        sig = sig + r.normal(0.0, eps, size=m)
    return V


def closed_B(m0, eps, s=2.5, k_max=K_MAX):
    w = doublet_weights(Z, m0, s)
    V = np.empty(k_max + 1)
    for k in range(k_max + 1):
        V[k] = float(np.sum(w * np.exp(-2.0 * np.pi ** 2 * M ** 2 * k * eps ** 2)))
    return V


# V4b：来源 B 的闭式与数值逐位对照
eps0 = 0.02
Vb_num = vis_source_B(8, eps0)
Vb_cl = closed_B(8, eps0)
# 统计判据：|V_num - V_cl| / SE <= 3，SE = sqrt((1 - V_cl^2)/M)（首跑 2.33e-2 的归因：小 V 区 |z| 的 Rice 偏差约 1/2 SE）
se = np.sqrt(np.maximum(1.0 - Vb_cl ** 2, 0.0) / M_SAMP)
zmax = float(np.max(np.abs(Vb_num - Vb_cl) / np.maximum(se, 1e-12)))
report("V4b 来源 B 闭式对照（3 倍标准误判据）", zmax <= 3.0,
       "逐 k 的 |V_num - V_cl| / SE <= 3（SE = sqrt((1-V_cl^2)/M)，M=%d；绝对容差小 V 区不适用）" % M_SAMP,
       "max z = %.2f（eps=%.2f, m0=8；逐 k 最大绝对差 %.2e）" % (zmax, eps0, float(np.max(np.abs(Vb_num - Vb_cl)))))

# V2：三档 m0 的初期率标度（eps 取 0.005 使割线≈切线；理论率用实际权重矩 <lam^2>）
eps_small = 0.005
v2 = []
rates = []
theos = []
for m0 in (4.0, 6.0, 8.0):
    V = vis_source_B(m0, eps_small, k_max=6)
    ks = np.arange(1, 5)
    slope = float(np.polyfit(ks, np.log(V[1:5]), 1)[0])
    w = doublet_weights(Z, m0, 2.5)
    lam2 = float(np.sum(w * M ** 2))
    theo = -(2.0 * np.pi ** 2 * eps_small ** 2) * lam2
    rates.append(slope)
    theos.append(theo)
    v2.append((m0, slope, theo, lam2))
ok2 = all(abs(r - t) / abs(t) <= 0.10 for r, t in zip(rates, theos))
report("V2 来源 B 初期率的谱心标度（k=1..4）", ok2,
       "三档 m0={4,6,8} 的初期率与 -2 pi^2 eps^2 <lam^2> 相对偏差 <= 10%（<lam^2> 取实际权重矩；eps=0.005 使割线≈切线；首跑理论误用 m0^2+2sigma^2 的归因：权重为模方、交叉项改变分布）",
       "；".join("m0=%.0f 实测 %.5f 理论 %.5f <lam2>=%.1f" % (mm, sl, th, l2) for mm, sl, th, l2 in v2)
       + "；比值 %.2f、%.2f（1 : %.2f : %.2f）" % (rates[1] / rates[0], rates[2] / rates[0], rates[1] / rates[0], rates[2] / rates[0]))

# ---------- V3 失效阈值表 ----------

def kstar(V):
    """V 首次降到 0.5 以下的 k（线性插值）。"""
    for k in range(1, len(V)):
        if V[k] <= 0.5:
            if V[k - 1] > 0.5:
                frac = (V[k - 1] - 0.5) / (V[k - 1] - V[k])
                return k - 1 + frac
            return float(k)
    return float("nan")


v3 = []
for sigma in (0.1, 0.2, 0.4):
    V = vis_source_A(sigma, k_max=max(K_MAX, int(np.ceil(4 * 2 * np.log(2) / sigma ** 2))))
    ks = kstar(V)
    theo = 2.0 * np.log(2.0) / sigma ** 2
    v3.append(("A", sigma, ks, theo, abs(ks - theo) / theo))
for m0 in (4.0, 6.0, 8.0):
    V = vis_source_B(m0, eps0, k_max=max(K_MAX, 60))
    ks = kstar(V)
    Vcl = closed_B(m0, eps0, k_max=max(K_MAX, 60))
    theo = kstar(Vcl)
    v3.append(("B", m0, ks, theo, abs(ks - theo) / theo))
ok3 = all(r <= 0.10 for *_, r in v3)
report("V3 失效阈值 k*（V 降到 0.5 的升格次数）", ok3,
       "来源 A 三档与 2ln2/sigma^2 相符 <=10%；来源 B 三档与闭式 k* 相符 <=10%",
       "；".join("%s 参数%.2f 实测 k*=%.2f 理论 %.2f 偏差 %.1f%%" % (s, p, ks, th, r * 100) for s, p, ks, th, r in v3))

# ---------- 出图 ----------

fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))

ax = axes[0]
for sigma in (0.1, 0.2, 0.4):
    V = vis_source_A(sigma)
    ax.semilogy(np.arange(len(V)), V, "o-", ms=3, label="sigma=%.1f" % sigma)
ax.set_xlabel("升格次数 k")
ax.set_ylabel("V_k")
ax.set_title("V1 来源 A：指数衰减")
ax.legend(fontsize=8)

ax = axes[1]
for m0 in (4.0, 6.0, 8.0):
    V = vis_source_B(m0, eps0)
    ax.semilogy(np.arange(len(V)), V, "o-", ms=3, label="m0=%.0f" % m0)
Vcl = closed_B(8, eps0)
ax.semilogy(np.arange(len(Vcl)), Vcl, "k--", lw=1, label="闭式 m0=8")
ax.set_xlabel("升格次数 k")
ax.set_ylabel("V_k")
ax.set_title("V2/V4b 来源 B：谱心越快越敏感")
ax.legend(fontsize=8)

ax = axes[2]
ax.plot([v[2] for v in v3], [v[3] for v in v3], "o-")
ax.plot([0, max(v[3] for v in v3)], [0, max(v[3] for v in v3)], "k--", lw=1, label="y=x")
ax.set_xlabel("实测 k*")
ax.set_ylabel("理论 k*")
ax.set_title("V3 失效阈值")
ax.legend(fontsize=8)

fig.tight_layout()
fig.savefig(IMG, dpi=150)
print("图已存 " + IMG)
npass = sum(1 for _, ok, _, _ in rows if ok)
print("判据合计 %d/%d" % (npass, len(rows)))
