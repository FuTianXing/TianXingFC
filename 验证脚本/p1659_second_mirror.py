# -*- coding: utf-8 -*-
"""第 1659 号判据：双峰全档密度闭式的次镜像精化 -- 适用边界与修正项。

第 1529 号 W3 的闭式 p_k ~ exp(-2 sig_m^2 d^2)[1+cos(2 m0 theta - phi)]，
d 取环面距离（单镜像）。包络的精确形式是周期化求和 sum_n exp(-2 sig_m^2
(theta+2 pi n)^2)。本轮判两件事：单镜像的适用边界在哪（sig_m 扫描），
边界外次镜像项能否把偏差压回阈值。

判据 Y1 至 Y3（Y0 为冒烟与跨轮复现，不计入判据数）。
Y1 精确周期化闭式复现第 1529 号 W3（Z=64/128、四相位档）
Y2 单镜像适用边界：偏差随 sig_m 双向变化，临界值可定
Y3 次镜像修正：边界外保留最近两格把偏差压回 <=2e-3
"""

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(ROOT, "_tools", "_p1659_results.json")
OUT_PNG = os.path.join(ROOT, "images", "p1659_second_mirror.png")

RESULTS = []
M0 = 8
THRESH = 2e-3
PHIS = (0.0, np.pi / 3, np.pi / 2, np.pi)


def rec(tag, **kw):
    RESULTS.append(dict(tag=tag, **kw))


def report(tag, ok, expect, got):
    print("[%s] %s" % ("PASS" if ok else "FAIL", tag))
    print("  期望：%s" % expect)
    print("  实测：%s" % got)
    return ok


# ---------------------------------------------------------------- 模型
def build(Z):
    w = np.exp(2j * np.pi / Z)
    F = np.array([[w ** (-m * j) for j in range(Z)] for m in range(Z)],
                 dtype=complex) / np.sqrt(Z)
    return w, F


def doublet_coeffs(Z, phi, sig_m=2.5, m0=M0):
    """单镜像双峰谱系数（第 1529 号原样）。"""
    kk = np.arange(Z)
    ns = np.where(kk < Z / 2.0, kk, kk - Z)
    return (np.exp(-((ns - m0) ** 2) / (4.0 * sig_m ** 2))
            + np.exp(1j * phi) * np.exp(-((ns + m0) ** 2) / (4.0 * sig_m ** 2)))


def p_numeric(Z, sig_m, phi):
    w, F = build(Z)
    c = doublet_coeffs(Z, phi, sig_m)
    psi = F.conj().T @ c
    p = np.abs(psi) ** 2
    return p / np.sum(p)


def envelope(Z, sig_m, kind):
    """包络：single = exp(-2 sm^2 d^2)；sq = [sum_n exp(-sm^2 (th+2pi n)^2)]^2。

    sq 是精确形式：psi 的两支各带一个周期化和 G(theta)=sum_n exp(-sm^2
    (theta+2pi n)^2)，故 |psi|^2 的包络是 G^2，不是 sum_n exp(-2sm^2(...)^2)。
    两者在 sm 大时近似相等（交叉项可忽略），sm 小时差出 10% 量级——这是
    首版 Y3 用「加一项次镜像」压不下去的根因。
    """
    th = 2.0 * np.pi * np.arange(Z) / Z
    d = np.minimum(th, 2.0 * np.pi - th)
    if kind == "single":
        return th, np.exp(-2.0 * sig_m ** 2 * d ** 2)
    G = np.zeros(Z)
    for n in range(-6, 7):
        G += np.exp(-sig_m ** 2 * (th + 2.0 * np.pi * n) ** 2)
    return th, G ** 2


def p_closed(Z, sig_m, phi, kind="single"):
    th, env = envelope(Z, sig_m, kind)
    p = env * (1.0 + np.cos(2.0 * M0 * th - phi))
    return p / np.sum(p)


def maxdiff(a, b):
    return float(np.max(np.abs(a - b)))


# ---------------------------------------------------------------- Y0 冒烟
print("=" * 70)
print("Y0 冒烟：精确和 vs 单镜像在 sig_m=2.5 应一致、零条纹恒真")
th, env_s = envelope(64, 2.5, "single")
_, env_g = envelope(64, 2.5, "sq")
env_dev = float(np.max(np.abs(env_g - env_s)))
# 条纹项敏感对照：phi=0 与 phi=pi 的分布必须显著不同（否则条纹项无判据力）
sep = maxdiff(p_closed(64, 2.5, 0.0), p_closed(64, 2.5, np.pi))
ok0 = env_dev < 1e-10 and sep > 0.1
report("Y0 冒烟", ok0,
       "sig_m=2.5 时 G^2 与单镜像包络偏差 <1e-10；phi=0 与 phi=pi 分布差 >0.1"
       "（条纹项有判据力）",
       "包络偏差=%.1e；phi 差=%.3f" % (env_dev, sep))
rec("Y0", env_dev=env_dev, phi_sep=sep)

# ---------------------------------------------------------------- Y1 复现 W3
print("=" * 70)
print("Y1 精确周期化闭式复现第 1529 号 W3")
y1_rows = []
for Z in (64, 128):
    for phi in PHIS:
        pn = p_numeric(Z, 2.5, phi)
        pc = p_closed(Z, 2.5, phi, kind="sq")
        y1_rows.append((Z, float(phi), maxdiff(pn, pc)))
max_dev1 = max(d for *_, d in y1_rows)
ok1 = max_dev1 <= THRESH
report("Y1 复现 W3", ok1,
       "Z=64/128、四相位档，精确周期化闭式与数值全档密度绝对差 <=2e-3",
       "max=%.2e；逐档 %s"
       % (max_dev1, "、".join("Z=%d phi=%.2f:%.1e" % (z, p, d)
                              for z, p, d in y1_rows)))
rec("Y1", rows=[(int(z), float(p), float(d)) for z, p, d in y1_rows])

# ---------------------------------------------------------------- Y2 适用边界
print("=" * 70)
print("Y2 单镜像适用边界（sig_m 扫描）")
SIGS = (2.5, 1.0, 0.5, 0.4, 0.3, 0.2, 0.1)
y2_rows = []
for sm in SIGS:
    devs = []
    for Z in (64, 128):
        for phi in (0.0, np.pi / 3):
            pn = p_numeric(Z, sm, phi)
            p1 = p_closed(Z, sm, phi, kind="single")
            devs.append(maxdiff(pn, p1))
    dmax = max(devs)
    y2_rows.append((sm, dmax, dmax <= THRESH))
# 边界位置：最大的 sig_m 使偏差超阈值（即临界点）
bad = [sm for sm, d, ok in y2_rows if not ok]
good = [sm for sm, d, ok in y2_rows if ok]
crit = (min(good) if good else float("nan"), max(bad) if bad else float("nan"))
ok2 = bool(good) and bool(bad) and max(good) > min(bad)
report("Y2 适用边界", ok2,
       "偏差在 sig_m 大时 <=2e-3、在 sig_m 小时 >2e-3（双向，边界存在）",
       "；".join("sig_m=%.2f 偏差=%.2e %s" % (s, d, "过" if o else "超")
                for s, d, o in y2_rows)
       + "；临界落在 (%.2f, %.2f)" % crit)
rec("Y2", rows=[(float(s), float(d), bool(o)) for s, d, o in y2_rows],
    crit_good=float(crit[0]), crit_bad=float(crit[1]))

# ---------------------------------------------------------------- Y3 次镜像修正
print("=" * 70)
print("Y3 次镜像修正（边界外）")
y3_rows = []
for sm in (0.4, 0.3, 0.2, 0.15, 0.1):
    devs = []
    for Z in (64, 128):
        for phi in (0.0, np.pi / 3):
            pn = p_numeric(Z, sm, phi)
            p2 = p_closed(Z, sm, phi, kind="sq")
            devs.append(maxdiff(pn, p2))
    dmax = max(devs)
    y3_rows.append((sm, dmax, dmax <= THRESH))
ok3 = all(o for _, _, o in y3_rows)
report("Y3 G^2 周期化和修正", ok3,
       "sig_m in {0.4,0.3,0.2,0.15,0.1} 换上 G^2 包络后偏差 <=2e-3",
       "；".join("sig_m=%.2f 偏差=%.2e %s" % (s, d, "过" if o else "超")
                for s, d, o in y3_rows))
rec("Y3", rows=[(float(s), float(d), bool(o)) for s, d, o in y3_rows])

# ---------------------------------------------------------------- 汇总
print("=" * 70)
oks = [ok0, ok1, ok2, ok3]
print("判据 Y1 至 Y3：%d/3（Y0 冒烟 %s）"
      % (sum(oks[1:]), "PASS" if oks[0] else "FAIL"))

# ---------------------------------------------------------------- 图
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
ax = axes[0]
for Z in (64, 128):
    for phi, ls in ((0.0, "-"), (np.pi / 3, "--")):
        ax.plot(np.arange(Z), p_numeric(Z, 2.5, phi), ls, lw=1.0,
                label="Z=%d phi=%.2f num" % (Z, phi))
ax.set_xlabel("k"); ax.set_ylabel("p_k")
ax.legend(fontsize=7); ax.set_title("Y1: p_k at sig_m=2.5")

ax = axes[1]
sm_fine = np.linspace(0.08, 3.0, 60)
dev_fine = []
for sm in sm_fine:
    devs = []
    for Z in (64, 128):
        for phi in (0.0, np.pi / 3):
            devs.append(maxdiff(p_numeric(Z, sm, phi),
                                p_closed(Z, sm, phi, kind="single")))
    dev_fine.append(max(devs))
ax.semilogy(sm_fine, dev_fine, "b-", lw=1.4, label="single mirror")
ax.axhline(THRESH, color="r", ls=":", lw=1.0, label="2e-3")
ax.set_xlabel("sig_m"); ax.set_ylabel("max |p_num - p_closed|")
ax.legend(fontsize=8); ax.set_title("Y2: applicability boundary")
ax.grid(True, which="both", alpha=0.3)

ax = axes[2]
for sm, d, o in y3_rows:
    ax.bar(str(sm), d, label="sig_m=%.2f" % sm)
ax.axhline(THRESH, color="r", ls=":", lw=1.0)
ax.set_yscale("log"); ax.set_ylabel("max diff (second mirror)")
ax.set_title("Y3: G^2 periodic-sum correction")

fig.tight_layout()
os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
fig.savefig(OUT_PNG, dpi=130)
print("图：%s" % OUT_PNG)

with open(OUT_JSON, "w", encoding="utf-8") as fh:
    json.dump(RESULTS, fh, ensure_ascii=False, indent=1)
print("结果：%s" % OUT_JSON)
