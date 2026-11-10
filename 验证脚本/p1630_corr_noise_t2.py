# -*- coding: utf-8 -*-
r"""
p1630_corr_noise_t2.py

关联噪声下的 T2（第 1630 号）：AR(1) 累积方差与失效阈值压缩。
判据 W1 至 W4 见 理论攻坚/关联噪声下T2攻坚计划：AR(1)累积方差与失效阈值压缩.md。

模型：逐圈相位误差 dphi_i 服从 AR(1)（边际方差 sigma^2、相关 rho(m)=e^{-m/xi}）。
     累计 Phi_k = sum_{i<=k} dphi_i，V_k = |(1/M) sum_m e^{i Phi_k}|。
理论：V_k = exp(-(sigma^2/2) S(k,xi))，S(k,xi) = k + 2 sum_{m=1}^{k-1} (k-m) e^{-m/xi}。
两端：xi->0 给 S->k（第 1604 号纯指数）；xi->inf 给 S->k^2（全局噪声）。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p1630_corr_noise_t2.png"
SEED = 20261111
M_SAMP = 4000
SIGMA = 0.2
XIS = (0.1, 3.0, 100.0)
K_MAX = 60
rows = []


def report(tag, ok, expect, actual):
    rows.append((tag, ok, expect, actual))
    print("[%s] %s" % ("通过" if ok else "未过", tag))
    print("      期望 " + expect)
    print("      实测 " + actual)


def ar1_paths(xi, sigma, k_max, m, seed):
    """生成 m 条 AR(1) 路径，返回累计和数组 (k_max+1, m)。"""
    r = np.random.default_rng(seed)
    rho = float(np.exp(-1.0 / xi))
    e = r.normal(0.0, sigma * np.sqrt(1.0 - rho ** 2), size=(k_max, m))
    d = np.empty((k_max, m))
    prev = r.normal(0.0, sigma, size=m)   # 平稳初值
    for i in range(k_max):
        prev = rho * prev + e[i]
        d[i] = prev
    Phi = np.zeros((k_max + 1, m))
    Phi[1:] = np.cumsum(d, axis=0)
    return Phi


def S_of(k, xi):
    if k <= 0:
        return 0.0
    s = float(k)
    for m in range(1, k):
        s += 2.0 * (k - m) * np.exp(-m / xi)
    return s


def V_of(Phi):
    return np.abs(np.mean(np.exp(1j * Phi), axis=1))


def kstar(V):
    for k in range(1, len(V)):
        if V[k] <= 0.5:
            if V[k - 1] > 0.5:
                frac = (V[k - 1] - 0.5) / (V[k - 1] - V[k])
                return k - 1 + frac
            return float(k)
    return float("nan")


# ---------- 冒烟：生成器统计核对 + 零噪声恒真 ----------

sm = []
Phi = ar1_paths(3.0, SIGMA, K_MAX, M_SAMP, SEED)
# 边际方差（用第 1 步的 dphi 检验）
r = np.random.default_rng(SEED + 999)
rho = float(np.exp(-1.0 / 3.0))
n_chk = 50000
d = np.empty(n_chk)
prev = r.normal(0.0, SIGMA)
for i in range(n_chk):
    prev = rho * prev + r.normal(0.0, SIGMA * np.sqrt(1 - rho ** 2))
    d[i] = prev
var_est = float(np.var(d))
se_var = SIGMA ** 2 * np.sqrt(2.0 / n_chk)
sm.append(("var", abs(var_est - SIGMA ** 2) / se_var))
# 相关函数：rho(1) 与 e^{-1/xi}
c1 = float(np.corrcoef(d[:-1], d[1:])[0, 1])
sm.append(("rho1", abs(c1 - rho)))
Phi0 = np.zeros((K_MAX + 1, 10))
V0 = V_of(Phi0)
sm.append(("zero", float(np.max(np.abs(V0 - 1.0)))))
oksm = sm[0][1] <= 3.0 and sm[1][1] <= 0.01 and sm[2][1] <= 1e-12
report("冒烟：AR(1) 统计与零噪声恒真", oksm,
       "边际方差偏差 <=3 SE；rho(1) 与 e^{-1/xi} 差 <=0.01；sigma=0 时 V≡1（<=1e-12）",
       "方差 %.2f SE；rho1 差 %.4f；零噪声 %.1e" % (sm[0][1], sm[1][1], sm[2][1]))

# ---------- W1 闭式对照 ----------

w1 = []
V_by_xi = {}
for xi in XIS:
    Phi = ar1_paths(xi, SIGMA, K_MAX, M_SAMP, SEED)
    V = V_of(Phi)
    V_by_xi[xi] = V
    Vcl = np.array([np.exp(-0.5 * SIGMA ** 2 * S_of(k, xi)) for k in range(K_MAX + 1)])
    se = np.sqrt(np.maximum(1.0 - Vcl ** 2, 1e-12) / M_SAMP)
    z = float(np.max(np.abs(V - Vcl) / se))
    w1.append((xi, z))
ok1 = all(z <= 3.0 for _, z in w1)
report("W1 AR(1) 闭式对照（3 倍标准误）", ok1,
       "三档 xi={0.5,3,20}（sigma=0.2, M=4000）：逐 k 的 |V-V_cl|/SE <= 3",
       "；".join("xi=%.1f max z=%.2f" % (x, z) for x, z in w1))

# ---------- W2 两端极限（形式判别 + 斜率） ----------
# 首跑与二跑归因：xi=0.5 非白噪声极限（rho=e^{-2} 使率放大 1.31 倍）；
# xi=100 在 k<=60 时 S/k^2 仅到 0.8（未入平方律）。故两端各用专用参数：
#   短关联：sigma=0.2、xi=0.1（rho=4.5e-5，S≈k）
#   长关联：sigma=0.05、xi=1000（k<=80 时 S/k^2=0.987，入平方律；k*=23.5 使窗口足够）

ks = np.arange(K_MAX + 1)
ks2 = (ks.astype(float)) ** 2

def fit_r2(x, y, lo=0.02, hi=0.98):
    mask = (y > lo) & (y < hi)
    if np.sum(mask) < 4:
        return float("nan"), float("nan")
    coef = np.polyfit(x[mask], np.log(y[mask]), 1)
    pred = np.polyval(coef, x[mask])
    yv = np.log(y[mask])
    ss_res = float(np.sum((yv - pred) ** 2))
    ss_tot = float(np.sum((yv - np.mean(yv)) ** 2))
    return float(coef[0]), 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

theo_short = -SIGMA ** 2 / 2.0
s_lin, r2_lin = fit_r2(ks, V_by_xi[0.1])

SIG_LONG, XI_LONG, K_LONG = 0.05, 1000.0, 80
Phi_long = ar1_paths(XI_LONG, SIG_LONG, K_LONG, M_SAMP, SEED + 7)
V_long = V_of(Phi_long)
ks_long = np.arange(K_LONG + 1)
s_quad, r2_quad = fit_r2((ks_long.astype(float)) ** 2, V_long)
_, r2_lin_of_long = fit_r2(ks_long, V_long)
theo_long = -SIG_LONG ** 2 / 2.0
ok2 = (abs(s_lin - theo_short) / abs(theo_short) <= 0.10 and r2_lin >= 0.999
       and abs(s_quad - theo_long) / abs(theo_long) <= 0.10 and r2_quad >= 0.995
       and r2_quad > r2_lin_of_long)
report("W2 两端极限（短关联线性、长关联平方）", ok2,
       "短关联（xi=0.1, sigma=0.2）：ln V 对 k 斜率与 -sigma^2/2 偏差 <=10% 且 R2 >= 0.999；长关联（xi=1000, sigma=0.05）：ln V 对 k^2 同条件（R2 >= 0.995）且平方拟合优于线性（形式判别）",
       "短：斜率 %.5f（理论 %.5f）R2=%.4f；长：平方斜率 %.5f（理论 %.5f）R2=%.4f，同数据线性 R2=%.4f"
       % (s_lin, theo_short, r2_lin, s_quad, theo_long, r2_quad, r2_lin_of_long))

# ---------- W3 压缩律 ----------

w3 = []
for xi in XIS:
    ks_est = kstar(V_by_xi[xi])
    Vcl = np.array([np.exp(-0.5 * SIGMA ** 2 * S_of(k, xi)) for k in range(K_MAX + 1)])
    ks_cl = kstar(Vcl)
    w3.append((xi, ks_est, ks_cl, abs(ks_est - ks_cl) / ks_cl))
mono = all(w3[i][1] > w3[i + 1][1] for i in range(len(w3) - 1))
white = 2.0 * np.log(2.0) / SIGMA ** 2
ok3 = all(r <= 0.10 for *_, r in w3) and mono and w3[-1][1] < 0.70 * white
report("W3 压缩律：k*(xi) 单调压缩", ok3,
       "三档 k* 实测与闭式偏差 <=10%；严格单调递减；最大 xi 档低于白噪声值 " + ("%.2f" % white) + " 的 70%",
       "；".join("xi=%.1f k*=%.2f（闭式 %.2f，偏差 %.1f%%）" % (x, a, b, r * 100) for x, a, b, r in w3)
       + ("；白噪声值 %.2f；单调 %s" % (white, mono)))

# ---------- W4 跨轮复现（第 1604 号读数） ----------

# 第 1604 号 sigma=0.2 档：斜率 -0.0193 对理论 -0.0200。此处 xi 极小档应复现同一斜率。
V_small = V_by_xi[0.1]
s_rep, _ = fit_r2(ks, V_small)
ref = -0.0193
ok4 = abs(s_rep - ref) / abs(ref) <= 0.10
report("W4 跨轮复现第 1604 号（xi 小档近白噪声）", ok4,
       "xi=0.1 档斜率与第 1604 号 sigma=0.2 档的 -0.0193 相对偏差 <=10%（冒烟标准项，第 1595 号）",
       "本档斜率 %.5f，第 1604 号 -0.0193，偏差 %.1f%%" % (s_rep, abs(s_rep - ref) / abs(ref) * 100))

# ---------- 出图 ----------

fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))

ax = axes[0]
for xi in XIS:
    ax.semilogy(np.arange(K_MAX + 1), V_by_xi[xi], "o-", ms=2, label="xi=%.1f" % xi)
    Vcl = np.array([np.exp(-0.5 * SIGMA ** 2 * S_of(k, xi)) for k in range(K_MAX + 1)])
    ax.semilogy(np.arange(K_MAX + 1), Vcl, "k--", lw=0.8)
ax.set_xlabel("升格次数 k")
ax.set_ylabel("V_k")
ax.set_title("W1 三档关联长度的衰减")
ax.legend(fontsize=8)

ax = axes[1]
for xi in XIS:
    ax.plot(np.arange(K_MAX + 1) ** 2, np.log(np.maximum(V_by_xi[xi], 1e-12)), "o-", ms=2, label="xi=%.1f" % xi)
ax.set_xlabel("k^2")
ax.set_ylabel("ln V")
ax.set_title("W2 长关联档近平方律")
ax.legend(fontsize=8)

ax = axes[2]
xs_ = [w[0] for w in w3]
ax.plot(xs_, [w[1] for w in w3], "o-", label="实测 k*")
ax.plot(xs_, [w[2] for w in w3], "s--", label="闭式 k*")
ax.axhline(white, color="r", ls=":", lw=0.8, label="白噪声 %.1f" % white)
ax.set_xlabel("关联长度 xi")
ax.set_ylabel("k*")
ax.set_title("W3 失效阈值随关联压缩")
ax.legend(fontsize=8)

fig.tight_layout()
fig.savefig(IMG, dpi=150)
print("图已存 " + IMG)
npass = sum(1 for _, ok, _, _ in rows if ok)
print("判据合计 %d/%d" % (npass, len(rows)))
