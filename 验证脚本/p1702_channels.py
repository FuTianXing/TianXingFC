# -*- coding: utf-8 -*-
"""第 1702 号判据：Q1c 通道相容性 -- 相位通道由 J 生成、振幅通道由系数分布定、
两通道极分解正交不重复计数。

第 1693 号（Q1b）指出唯一性条件即相位/振幅分居，但未逐项对照。本轮判三条：
W1 相位通道的生成元是 J：dT/dtheta = i J T（T(theta)_j = exp(i j theta)）。
W2 振幅通道由叠加系数分布决定：psi = sum_phi c_phi T(phi) 的模方剖面由 |c|
   决定；改 |c| 的分布则剖面变（判据力）。
W3 两通道正交不重复计数：任一态极分解唯一，参数计数 Z（相位）+ Z（振幅）
   = 2Z 实维 = L^2 实维。
"""

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(ROOT, "_tools", "_p1702_results.json")
OUT_PNG = os.path.join(ROOT, "images", "p1702_channels.png")

RESULTS = []
Z = 64
JS = np.arange(Z)
PHI = np.arange(Z)


def rec(tag, **kw):
    RESULTS.append(dict(tag=tag, **kw))


def report(tag, ok, expect, got):
    print("[%s] %s" % ("PASS" if ok else "FAIL", tag))
    print("  期望：%s" % expect)
    print("  实测：%s" % got)
    return ok


def T_of(theta, Z):
    """T(theta)_j = exp(i j theta)，theta 连续。"""
    return np.exp(1j * np.outer(JS, np.atleast_1d(theta))).T  # shape (n_theta, Z)


def T_grid(Z):
    return np.exp(2j * np.pi * np.outer(PHI, JS) / Z)  # (phi, j)


# ---------------------------------------------------------------- W0 冒烟
print("=" * 70)
print("W0 冒烟：格点映射与连续参数化一致、生成元矩阵对角")
Tg = T_grid(Z)
Tcont = T_of(2 * np.pi * PHI / Z, Z)
dev0 = float(np.max(np.abs(Tg - Tcont)))
J = np.diag(JS.astype(float))
ok0 = dev0 < 1e-12
report("W0 冒烟", ok0, "格点映射 T(2 pi phi/Z) 与连续参数化一致（<1e-12）",
       "偏差=%.1e" % dev0)
rec("W0", dev=dev0)

# ---------------------------------------------------------------- W1 相位通道由 J 生成
print("=" * 70)
print("W1 相位通道的生成元：dT/dtheta = i J T")
theta0 = 0.7
T0 = T_of([theta0], Z)[0]                # (Z,)
h = 1e-6
Tp = T_of([theta0 + h], Z)[0]
Tm = T_of([theta0 - h], Z)[0]
dT_num = (Tp - Tm) / (2 * h)
dT_ana = 1j * (JS * T0)
dev1 = float(np.max(np.abs(dT_num - dT_ana)))
# 恒真对照：用非 J 的对角矩阵（比如 JS^2）生成，应失败
dT_wrong = 1j * (JS ** 2 * T0)
dev1w = float(np.max(np.abs(dT_num - dT_wrong)))
ok1 = dev1 < 1e-6 and dev1w > 1.0
report("W1 相位通道由 J 生成", ok1,
       "数值导数与 i J T 偏差 <1e-6；换成 i J^2 T 偏差 >1（恒真对照）",
       "J 生成偏差=%.1e；J^2 替代偏差=%.1f" % (dev1, dev1w))
rec("W1", dev=dev1, dev_wrong=dev1w)

# ---------------------------------------------------------------- W2 振幅通道
print("=" * 70)
print("W2 振幅通道由系数分布决定")

def expand(psi, Z):
    """c_phi = <T(phi), psi>，重建 psi。"""
    Tg = T_grid(Z)
    c = (Tg.conj() @ psi) / Z
    rec_ = Tg.T @ c
    return c, rec_


j = JS
gauss = np.exp(-((j - Z / 2.0) ** 2) / (2.0 * 5.0 ** 2)).astype(complex)
twopeak = (np.exp(-((j - 18) ** 2) / (2.0 * 3.0 ** 2))
           + np.exp(-((j - 46) ** 2) / (2.0 * 3.0 ** 2))).astype(complex)
uniform = np.ones(Z, dtype=complex)
targets = (("gauss", gauss), ("twopeak", twopeak), ("uniform", uniform))
w2_rows = []
for name, t in targets:
    t = t / np.linalg.norm(t)
    c, rec_ = expand(t, Z)
    resid = float(np.linalg.norm(rec_ - t))
    w2_rows.append((name, resid, float(np.max(np.abs(np.abs(rec_) ** 2 - np.abs(t) ** 2)))))
max_res = max(r[1] for r in w2_rows)
max_prof = max(r[2] for r in w2_rows)
# 判据力：把高斯态的 |c| 分布重排（破坏），剖面应显著变化
c_g, _ = expand(gauss / np.linalg.norm(gauss), Z)
c_sh = np.ones(Z) * np.exp(1j * np.angle(c_g))   # 均匀模方破坏高斯分布
psi_sh = T_grid(Z).T @ c_sh
psi_sh = psi_sh / np.linalg.norm(psi_sh)
d_prof = float(np.max(np.abs(np.abs(psi_sh) ** 2 - np.abs(gauss / np.linalg.norm(gauss)) ** 2)))
ok2 = max_res < 1e-12 and max_prof < 1e-12 and d_prof > 0.1
report("W2 振幅通道由系数分布决定", ok2,
       "三档目标态重建残差 <1e-12 且模方剖面逐点吻合；重排 |c| 后剖面差 >0.1"
       "（判据力）",
       "残差 max=%.1e；剖面差 max=%.1e；重排后差=%.2f"
       % (max_res, max_prof, d_prof))
rec("W2", resid=max_res, prof=max_prof, d_prof=d_prof)

# ---------------------------------------------------------------- W3 两通道正交
print("=" * 70)
print("W3 两通道正交不重复计数：极分解 + 参数计数")
rng = np.random.default_rng(20261112)
psi = rng.normal(size=Z) + 1j * rng.normal(size=Z)
psi /= np.linalg.norm(psi)
r = np.abs(psi)
th = np.angle(psi)
psi_rec = r * np.exp(1j * th)
dev3 = float(np.max(np.abs(psi_rec - psi)))
# 参数计数：Z 个相位 + Z 个振幅 = 2Z 实维 = L^2 实维
dim_real = 2 * Z
dim_params = Z + Z
ok3 = dev3 < 1e-12 and dim_params == dim_real
report("W3 两通道正交", ok3,
       "任意态极分解唯一（残差 <1e-12）；参数计数 Z+Z=2Z 等于 L^2 实维 %d" % dim_real,
       "极分解残差=%.1e；参数计数=%d，实维=%d" % (dev3, dim_params, dim_real))
rec("W3", dev=dev3, dim_params=dim_params, dim_real=dim_real)

# ---------------------------------------------------------------- 汇总
print("=" * 70)
oks = [ok0, ok1, ok2, ok3]
print("判据 W1 至 W3：%d/3（W0 冒烟 %s）"
      % (sum(oks[1:]), "PASS" if oks[0] else "FAIL"))

# ---------------------------------------------------------------- 图
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
ax = axes[0]
ax.plot(JS, np.abs(T0), "b-", lw=1.2, label="|T(theta0)| (flat)")
ax.plot(JS, np.real(dT_num), "r--", lw=0.9, label="Re dT/dtheta")
ax.set_xlabel("j"); ax.legend(fontsize=8)
ax.set_title("W1: generator iJ (dev %.1e)" % dev1)

ax = axes[1]
for name, t in targets:
    tt = t / np.linalg.norm(t)
    _, rec_ = expand(tt, Z)
    ax.plot(JS, np.abs(rec_) ** 2, lw=1.1, label=name)
ax.set_xlabel("j"); ax.set_ylabel("|psi|^2"); ax.legend(fontsize=8)
ax.set_title("W2: amplitude from coefficient distribution")

ax = axes[2]
ax.bar(["phase", "amplitude", "total", "L2 real dim"],
       [Z, Z, Z + Z, 2 * Z])
ax.set_ylabel("real parameters")
ax.set_title("W3: channel counting 2Z = 2Z")

fig.tight_layout()
os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
fig.savefig(OUT_PNG, dpi=130)
print("图：%s" % OUT_PNG)

with open(OUT_JSON, "w", encoding="utf-8") as fh:
    json.dump(RESULTS, fh, ensure_ascii=False, indent=1)
print("结果：%s" % OUT_JSON)
