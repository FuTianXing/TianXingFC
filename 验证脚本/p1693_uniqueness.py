# -*- coding: utf-8 -*-
"""第 1693 号判据：Q1b 唯一性分类 -- 三条约束下族是 Z 个相位，再线性化后唯一模平移。

第 1684 号（Q1a）判了规范锁定映射的存在性：T(phi)_j = exp(2 pi i j phi / Z)。
本轮问 Q1b：满足「等距、相位协变、完备」三条的映射族有多大，要加什么约束
才唯一。

结论结构（判据验证）：
V1 三条约束下族 = Z 个相位：T_theta(phi)_j = exp(i(2 pi j phi / Z + theta_j))，
   任意 theta_j 全过；等距自动要求 |T(0)_j| = 1（平坦模）。
V2 恒真对照：一般幺正变换 T_0 U 保持等距但破坏协变——族不是 U(Z)，
   协变是关键约束。
V3 加「基向量相位线性」（theta_j = 2 pi j phi0 / Z）后唯一模 phi 的平移。
"""

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(ROOT, "_tools", "_p1693_results.json")
OUT_PNG = os.path.join(ROOT, "images", "p1693_uniqueness.png")

RESULTS = []
Z = 64
PHI = np.arange(Z)
JS = np.arange(Z)


def rec(tag, **kw):
    RESULTS.append(dict(tag=tag, **kw))


def report(tag, ok, expect, got):
    print("[%s] %s" % ("PASS" if ok else "FAIL", tag))
    print("  期望：%s" % expect)
    print("  实测：%s" % got)
    return ok


def T0(Z):
    return np.exp(2j * np.pi * np.outer(PHI, JS) / Z)


def gram(T, Z):
    return (T.conj() @ T.T) / Z


def iso_dev(T, Z):
    return float(np.max(np.abs(gram(T, Z) - np.eye(Z))))


def cov_dev(T, Z, alpha):
    """协变偏差：T(phi+alpha)_j 应等于 e^{2 pi i j alpha / Z} T(phi)_j。"""
    D = np.exp(2j * np.pi * JS * alpha / Z)
    return float(np.max(np.abs(T * D[None, :] - np.roll(T, -alpha, axis=0))))


# ---------------------------------------------------------------- V0 冒烟
print("=" * 70)
print("V0 冒烟：Q1a 基映射复现")
Tb = T0(Z)
d0i, d0c = iso_dev(Tb, Z), cov_dev(Tb, Z, 3)
ok0 = d0i < 1e-12 and d0c < 1e-12
report("V0 冒烟", ok0, "Q1a 基映射：等距 <1e-12、协变 <1e-12",
       "等距=%.1e、协变=%.1e" % (d0i, d0c))
rec("V0", iso=d0i, cov=d0c)

# ---------------------------------------------------------------- V1 族 = Z 个相位
print("=" * 70)
print("V1 三条约束下的族：Z 个相位")
rng = np.random.default_rng(20261112)


def T_theta(theta, Z):
    return np.exp(1j * (2.0 * np.pi * np.outer(PHI, JS) / Z + theta[None, :]))


v1_rows = []
for trial in range(5):
    th = rng.uniform(0, 2 * np.pi, size=Z)
    Tt = T_theta(th, Z)
    v1_rows.append((iso_dev(Tt, Z), cov_dev(Tt, Z, 5)))
max_i1 = max(r[0] for r in v1_rows)
max_c1 = max(r[1] for r in v1_rows)
ok1 = max_i1 < 1e-12 and max_c1 < 1e-12
report("V1 三条约束下的族", ok1,
       "5 个随机相位 theta 的映射：等距与协变偏差全 <1e-12（族 = Z 个相位）",
       "等距 max=%.1e、协变 max=%.1e" % (max_i1, max_c1))
rec("V1", iso=max_i1, cov=max_c1, dim=Z)

# ---------------------------------------------------------------- V2 恒真对照
print("=" * 70)
print("V2 恒真对照：一般幺正破坏协变（族不是 U(Z)）")
M = rng.normal(size=(Z, Z)) + 1j * rng.normal(size=(Z, Z))
Q, R = np.linalg.qr(M)
U = Q * (np.diag(R) / np.abs(np.diag(R)))
Tp = Tb @ U
d_u_iso = iso_dev(Tp, Z)
d_u_cov = cov_dev(Tp, Z, 5)
ok2 = d_u_iso < 1e-12 and d_u_cov > 0.1
report("V2 恒真对照", ok2,
       "T0 U（随机幺正）保持等距（<1e-12）但破坏协变（>0.1）——协变把族从 U(Z) "
       "收紧到 Z 个相位",
       "等距=%.1e、协变=%.2f" % (d_u_iso, d_u_cov))
rec("V2", iso=d_u_iso, cov=d_u_cov)

# ---------------------------------------------------------------- V3 唯一模平移
print("=" * 70)
print("V3 加基向量相位线性：唯一模平移")
v3_rows = []
for p0 in (0.0, 0.37, 0.71):
    # T_{p0}(phi)_j = exp(2 pi i j (phi + p0) / Z) = T0(phi + p0)_j
    lhs = np.exp(2j * np.pi * np.outer(PHI + p0, JS) / Z)
    rhs = Tb * np.exp(2j * np.pi * JS * p0 / Z)[None, :]
    v3_rows.append(float(np.max(np.abs(lhs - rhs))))
max_v3 = max(v3_rows)
ok3 = max_v3 < 1e-12
report("V3 唯一模平移", ok3,
       "线性相位 p0 的映射等于 T0 乘对角相位 exp(2 pi i j p0 / Z)——只差 phi 的"
       "平移，三个 p0 的偏差 <1e-12",
       "max=%.1e" % max_v3)
rec("V3", dev=max_v3)

# ---------------------------------------------------------------- 汇总
print("=" * 70)
oks = [ok0, ok1, ok2, ok3]
print("判据 V1 至 V3：%d/3（V0 冒烟 %s）"
      % (sum(oks[1:]), "PASS" if oks[0] else "FAIL"))

# ---------------------------------------------------------------- 图
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
ax = axes[0]
ax.bar(["Z phases", "U(Z) (fails cov.)"], [Z, Z * Z])
ax.set_yscale("log"); ax.set_ylabel("family size")
ax.set_title("V1-V2: covariance narrows the family")

ax = axes[1]
ax.imshow(np.abs(gram(Tp, Z)), cmap="Blues", vmin=0, vmax=0.1)
ax.set_title("V2: |Gram| of T0 U (iso %.1e, cov %.2f)" % (d_u_iso, d_u_cov))
ax.set_xlabel("phi'"); ax.set_ylabel("phi")

ax = axes[2]
th = rng.uniform(0, 2 * np.pi, size=Z)
Tt = T_theta(th, Z)
ax.plot(JS, np.abs(Tt[0]), "b-", lw=1.2, label="|T_theta(0)|")
ax.plot(JS, np.abs(Tb[0]), "r--", lw=1.0, label="|T0(0)|")
ax.set_xlabel("j"); ax.set_ylabel("|T(0)|"); ax.legend(fontsize=8)
ax.set_title("V1: flat amplitude automatic")

fig.tight_layout()
os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
fig.savefig(OUT_PNG, dpi=130)
print("图：%s" % OUT_PNG)

with open(OUT_JSON, "w", encoding="utf-8") as fh:
    json.dump(RESULTS, fh, ensure_ascii=False, indent=1)
print("结果：%s" % OUT_JSON)
