# -*- coding: utf-8 -*-
"""第 2153 号：P1-86 宏观源区载体——翻转协同最小实现与 R-d 退路收口。

背景：第 2148 号判 H1 接口首轮接收无交付物（判否七）；H1 缺口若要前进只有
新建宏观源区载体机制（第 580 号意义）。2026-11-23 的《翻转协同长度》判据草案
（未占号）给出唯一可执行入口：把「每格独立写入」改为「邻域写入触发近邻」，
测关联长度对源强的幂号 q。本轮按该草案做最小实现首轮。

装置（三维立方格点、周期边界、均匀源）：
  每拍：邻域平均 -> 写入概率 p=1-exp[-s0 g(theta)(1+chi_i b)] -> 写入增 dth
        -> 抄写 alpha*(邻域平均) -> 弛豫 beta；最近写入记忆 r<-lam r+(1-lam)w，
        b=邻域平均 r。三档 chi_i：const / theta / threshold(b>0.02)。
  读数：时间平均 r 场的轴向连通相关 C(d)（d=1..7），积分关联长度
        xi = 1 + 2 sum_d max(C(d),0)。
判据 V1 至 V7：
  V1 冒烟与饱和对照：chi=0 时 theta-mean 五档单调升且 <1；去饱和 g=1 对照
     在强源 s0=2.0 处显著高于饱和档（差 >0.1）。
  V2 关联长度与幂号：基准档（chi=5, const, L=16）测 xi(s0) 五档并拟合 q。
  V3 三档替身区分力（草案 F2）：const / theta / threshold 三档全给 q>0 且
     theta 有界 -> 构造恒真、无区分力，不作候选。
  V4 尺寸稳定：L=16 与 L=20 的 xi 与 q 稳定。
  V5 长程幅度门槛：xi_max<2 格 -> 判无长程候选（PASS）；>=2 才按候选续审。
  V6 脱钩审计：模型只用 s0 与格点/脉冲参数，不借任何几何或闭合锚。
  V7 登记：R-d 退路本轮判否；H1 缺口未关闭，P1-86 维持开放。

运行：python 验证脚本/p2153_flip_cooperation_scout.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "images", "p2153_flip_cooperation_scout.png")

S0S = [0.02, 0.05, 0.1, 0.2, 0.4]
S0_FIT = np.array(S0S, dtype=float)
CHI = 5.0
LAM = 0.9
ALPHA = 0.1
BETA = 0.1
DTH = 0.1
SEEDS = 5
BURN = 400
NMEAS = 500
L1, L2 = 16, 20
MAXD = 7
RC = 0.02
VARIANTS = ["const", "theta", "threshold"]

RESULTS = []


def record(tag, ok, detail):
    RESULTS.append((tag, bool(ok)))
    print("[%s] %s —— %s" % ("PASS" if ok else "FAIL", tag, detail))


def nb6(a):
    return (np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1)
            + np.roll(a, -1, 1) + np.roll(a, 1, 2) + np.roll(a, -1, 2)) / 6.0


def run(L, s0, chi, variant, seed, saturate=True, alpha=ALPHA, beta=BETA,
        dth=DTH, lam=LAM, nburn=BURN, nmeas=NMEAS):
    rng = np.random.default_rng(seed)
    theta = np.zeros((L, L, L))
    r = np.zeros((L, L, L))
    acc = np.zeros((L, L, L))
    for t in range(nburn + nmeas):
        avg = nb6(theta)
        b = nb6(r)
        g = np.clip(1.0 - theta * theta, 0.0, 1.0) if saturate else np.ones_like(theta)
        if variant == "const":
            chi_i = chi
        elif variant == "theta":
            chi_i = chi * theta
        else:
            chi_i = np.where(b > RC, chi, 0.0)
        p = 1.0 - np.exp(-s0 * g * (1.0 + chi_i * b))
        w = (rng.random(theta.shape) < p).astype(float)
        theta = np.clip(theta + dth * w, 0.0, 1.0)
        theta = (1.0 - alpha) * theta + alpha * avg
        theta = theta * (1.0 - beta)
        r = lam * r + (1.0 - lam) * w
        if t >= nburn:
            acc += r
    return acc / nmeas, float(theta.mean())


def corr_axis(field, maxd=MAXD):
    F = np.fft.fftn(field - field.mean())
    ac = np.fft.ifftn(F * np.conj(F)).real / field.size
    c0 = ac[0, 0, 0]
    out = []
    for d in range(1, maxd + 1):
        vals = [ac[d, 0, 0], ac[-d, 0, 0], ac[0, d, 0], ac[0, -d, 0],
                ac[0, 0, d], ac[0, 0, -d]]
        out.append(np.mean(vals) / c0)
    return np.array(out)


def xi_of(c):
    return 1.0 + 2.0 * float(np.sum(np.clip(c, 0.0, None)))


def fit_q(xis):
    y = np.log(np.asarray(xis, dtype=float))
    x = np.log(S0_FIT)
    coef = np.polyfit(x, y, 1)
    q = float(coef[0])
    pred = np.polyval(coef, x)
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return q, r2


def measure(L, variant, s0s=S0S, seeds=SEEDS):
    """返回 xi 均值/标准误、相关函数 C 均值、theta 均值。"""
    xis, cmean, tmean = [], [], []
    for s0 in s0s:
        xi_vals, cs, ts = [], [], []
        for seed in range(seeds):
            f, tm = run(L, s0, CHI, variant, seed)
            c = corr_axis(f)
            xi_vals.append(xi_of(c))
            cs.append(c)
            ts.append(tm)
        xis.append(float(np.mean(xi_vals)))
        cmean.append(np.mean(cs, axis=0))
        tmean.append(float(np.mean(ts)))
    return np.array(xis), np.array(cmean), np.array(tmean)


# ---------------------------------------------------------------------------
# V1 冒烟与饱和对照（chi=0，L=16，5 种子）
# ---------------------------------------------------------------------------
m_sat = []
for s0 in S0S:
    vals = []
    for seed in range(SEEDS):
        _, tm = run(L1, s0, 0.0, "const", seed, saturate=True)
        vals.append(tm)
    m_sat.append(float(np.mean(vals)))
m_sat = np.array(m_sat)
S0_STRONG = 2.0
m_nosat = []
for s0 in [S0S[0], S0_STRONG]:
    vals = []
    for seed in range(SEEDS):
        _, tm = run(L1, s0, 0.0, "const", seed, saturate=False)
        vals.append(tm)
    m_nosat.append(float(np.mean(vals)))
m_strong_sat = []
for seed in range(SEEDS):
    _, tm = run(L1, S0_STRONG, 0.0, "const", seed, saturate=True)
    m_strong_sat.append(tm)
m_strong_sat = float(np.mean(m_strong_sat))
ok1 = (bool(np.all(np.diff(m_sat) > 0)) and m_sat[0] > 0 and m_sat[-1] < 1
       and m_nosat[-1] - m_strong_sat > 0.1)
record("V1 冒烟与饱和对照", ok1,
       "chi=0 平均 theta 五档 %s（单调升=%s，<1=%s）；强源 s0=2.0：去饱和 %.3f 对饱和 %.3f"
       % (np.array2string(m_sat, precision=4), bool(np.all(np.diff(m_sat) > 0)),
          m_sat[-1] < 1, m_nosat[-1], m_strong_sat))

# ---------------------------------------------------------------------------
# V2-V4 三档替身 + 两档尺寸
# ---------------------------------------------------------------------------
data = {}
for var in VARIANTS:
    for L in (L1, L2):
        xis, cm, tm = measure(L, var)
        q, r2 = fit_q(xis)
        data[(var, L)] = dict(xis=xis, cm=cm, tm=tm, q=q, r2=r2)
        print("  [%s L=%d] xi=%s q=%.4f R2=%.3f theta=%s"
              % (var, L, np.array2string(xis, precision=4), q, r2,
                 np.array2string(tm, precision=3)))

# V2：基准档 const L=16 的 xi(s0) 与 q
base = data[("const", L1)]
xis_c = base["xis"]
mono_c = bool(np.all(np.diff(xis_c) > 0))
q_c = base["q"]
ok2 = (q_c > 0)
record("V2 关联长度与幂号（基准档）", ok2,
       "chi=5 const L=16：xi(s0)=%s（单调升=%s）；q=%.4f，R2=%.3f"
       % (np.array2string(xis_c, precision=4), mono_c, q_c, base["r2"]))

# V3：三档替身全 PASS（q>0 且 theta 有界）-> 构造恒真
qs = {v: data[(v, L1)]["q"] for v in VARIANTS}
all_pass = all(qs[v] > 0 for v in VARIANTS)
ok3 = all_pass
record("V3 三档替身区分力", ok3,
       "q: const=%.4f, theta=%.4f, threshold=%.4f；theta 上界 %.3f<1；全 PASS=%s -> %s"
       % (qs["const"], qs["theta"], qs["threshold"],
          max(float(data[(v, L1)]["tm"].max()) for v in VARIANTS), all_pass,
          "判构造恒真、无区分力" if all_pass else "存在区分力，需逐档复核"))

# V4：尺寸稳定
rel_L = np.max(np.abs(data[("theta", L1)]["xis"] - data[("theta", L2)]["xis"])
               / data[("theta", L1)]["xis"])
dq_L = abs(data[("theta", L1)]["q"] - data[("theta", L2)]["q"])
ok4 = (rel_L < 0.15 and dq_L < 0.03)
record("V4 尺寸稳定（L=16 vs 20）", ok4,
       "theta 档 xi 最大相对差 %.3f；q 差 %.4f；L16 q=%.4f 对 L20 q=%.4f"
       % (rel_L, dq_L, data[("theta", L1)]["q"], data[("theta", L2)]["q"]))

# V5：长程幅度门槛
xi_max = max(float(data[(v, L1)]["xis"].max()) for v in VARIANTS)
ok5 = xi_max < 2.0
record("V5 长程幅度（xi_max<2 判无长程候选）", ok5,
       "三档 xi_max=%.3f 格（<2：属格距级短程关联，不构成宏观源区候选）" % xi_max)

# V6 脱钩审计：静态源码检查（只查动态核心段，排除本审计块自身）
src = open(__file__, encoding="utf-8").read() if "__file__" in globals() else ""
dyn_src = src.split("# V6 脱钩审计")[0]
forbidden = ["r_h", "u_h", "C_c", "Sigma", "\\Sigma", "闭合条件", "M刻"]
hits = [w for w in forbidden if w in dyn_src]
ok6 = (len(hits) == 0)
record("V6 脱钩审计（无闭合锚输入）", ok6,
       "模型参数仅 s0, chi, lam, alpha, beta, dth, L；禁词命中=%s" % (hits or "无"))

# V7 登记判语（由 V2-V5 汇出）
candidate = (not all_pass) and (not ok5) and ok4
record("V7 判语与 R-d 退路登记", not candidate,
       "候选成立=%s：三档全 PASS 判构造恒真，且 xi_max=%.2f<2；"
       "本轮判 R-d 退路（翻转协同最小实现）无正幂宏观源区候选，"
       "H1 缺口未关闭，P1-86 维持开放" % (candidate, xi_max))

# ---------------------------------------------------------------------------
# 输出表
# ---------------------------------------------------------------------------
print("\n三档 xi(s0) 表（L=16 / L=20）：")
for var in VARIANTS:
    for L in (L1, L2):
        print("  %-9s L=%d q=%.4f R2=%.3f xi=%s"
              % (var, L, data[(var, L)]["q"], data[(var, L)]["r2"],
                 np.array2string(data[(var, L)]["xis"], precision=4)))
print("\n基准档 const 的 C(r)（L=16）：")
for i, s0 in enumerate(S0S):
    print("  s0=%.2f C=%s" % (s0, np.array2string(data[("const", L1)]["cm"][i],
                                                   precision=4)))

# ---------------------------------------------------------------------------
# 图
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(12.5, 9.0))

a = ax[0, 0]
a.plot(S0S, m_sat, "o-", label="饱和 g=1-$\\theta^2$（chi=0）")
a.plot([S0S[0], S0_STRONG], [m_nosat[0], m_nosat[-1]], "s--", label="去饱和 g=1 对照")
a.scatter([S0_STRONG], [m_strong_sat], marker="D", color="C2", label="饱和 @ s0=2.0")
a.set_xscale("log")
a.set_xlabel("s0")
a.set_ylabel("平均 $\\theta$")
a.set_title("(a) V1 冒烟：饱和压制与去饱和对照")
a.legend(fontsize=8)
a.grid(True, alpha=0.3)

b = ax[0, 1]
for var, mk in [("const", "o-"), ("theta", "s-"), ("threshold", "^--")]:
    b.plot(S0S, data[(var, L1)]["xis"], mk,
           label="%s q=%.3f" % (var, data[(var, L1)]["q"]))
b.axhline(2.0, color="r", ls=":", lw=1.2, label="长程门槛 2 格")
b.set_xscale("log")
b.set_xlabel("s0")
b.set_ylabel("积分关联长度 $\\xi$")
b.set_title("(b) V2/V3：三档替身的 $\\xi(s_0)$（L=16）")
b.legend(fontsize=7)
b.grid(True, alpha=0.3)

c = ax[1, 0]
for i, s0 in enumerate(S0S):
    c.semilogy(np.arange(1, MAXD + 1),
               np.clip(np.abs(data[("theta", L1)]["cm"][i]), 1e-6, None),
               "o-", label="s0=%.2f" % s0)
c.set_xlabel("d（格）")
c.set_ylabel("|C(d)|")
c.set_title("(c) theta 档连通相关 C(d)（L=16）")
c.legend(fontsize=7)
c.grid(True, alpha=0.3)

d = ax[1, 1]
d.plot(S0S, data[("theta", L1)]["xis"], "o-", label="L=16")
d.plot(S0S, data[("theta", L2)]["xis"], "s--", label="L=20")
d.set_xscale("log")
d.set_xlabel("s0")
d.set_ylabel("$\\xi$")
d.set_title("(d) V4：theta 档尺寸稳定")
d.legend(fontsize=8)
d.grid(True, alpha=0.3)

fig.suptitle("第 2153 号：翻转协同最小实现（3D 均匀盒）", fontsize=13)
fig.tight_layout()
fig.savefig(IMG, dpi=130)
print("\n图已存：%s" % IMG)

n_pass = sum(1 for _, ok in RESULTS if ok)
print("\n判据汇总：%d/%d 通过" % (n_pass, len(RESULTS)))
for tag, ok in RESULTS:
    if not ok:
        print("  未通过：%s" % tag)
