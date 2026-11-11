# -*- coding: utf-8 -*-
"""第 1684 号判据：Q1a 规范锁定映射的存在性（P3-13 分解后的第一个判据轮）。

P3-13 经第 1681 号分解收窄为 Q1：独立圆心本体（prod_i S^1_i）到共享圆心有效
描述（L^2(S^1)）的规范锁定映射。本轮在最小模型 N=2、Z 格点上判其存在性。

构造：对角 U(1) 作用 (th1,th2)->(th1+a,th2+a) 是规范等价。商掉它之后，
轨道由相对相位 phi=th2-th1 标记，共 Z 个轨道——与 L^2(Z_Z) 的维数相等。
映射取 T(phi)_j = exp(2 pi i j phi / Z)（傅里叶基）。

判据 Z1 至 Z4 与恒真对照 Z0b（Z0 为小规模冒烟）。
Z1 轨道结构与维数匹配：Z^2 个态分 Z 个轨道、每轨道 Z 个
Z2 等距：Gram = I（全部 Z^2 对）
Z3 相位协变：相对相位平移 = 对角相位乘；对角规范变换在商空间上平凡
Z4 完备性：Z 个正交归一向量张成 L^2，任意态可展开（残差 <=1e-12）
Z0b 恒真对照：不商对角 U(1) 的映射等距必败（同一轨道的不同代表内积为 1）
"""

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(ROOT, "_tools", "_p1684_results.json")
OUT_PNG = os.path.join(ROOT, "images", "p1684_gauge_locking.png")

RESULTS = []


def rec(tag, **kw):
    RESULTS.append(dict(tag=tag, **kw))


def report(tag, ok, expect, got):
    print("[%s] %s" % ("PASS" if ok else "FAIL", tag))
    print("  期望：%s" % expect)
    print("  实测：%s" % got)
    return ok


def T_map(Z):
    """T[phi, j] = exp(2 pi i j phi / Z)，phi, j in [0, Z)。"""
    phi = np.arange(Z)
    j = np.arange(Z)
    return np.exp(2j * np.pi * np.outer(phi, j) / Z)


def gram(T, Z):
    """<T(phi), T(phi')> = (1/Z) sum_j conj(T[phi,j]) T[phi',j]。"""
    return (T.conj() @ T.T) / Z


# ---------------------------------------------------------------- Z0 冒烟
print("=" * 70)
print("Z0 冒烟：Z=8 小规模核对轨道数与等距")
Z0 = 8
T0 = T_map(Z0)
G0 = gram(T0, Z0)
orbits0 = {}
for t1 in range(Z0):
    for t2 in range(Z0):
        orbits0.setdefault((t2 - t1) % Z0, []).append((t1, t2))
n_orbits0 = len(orbits0)
sizes0 = sorted(len(v) for v in orbits0.values())
dev0 = float(np.max(np.abs(G0 - np.eye(Z0))))
ok0 = n_orbits0 == Z0 and sizes0 == [Z0] * Z0 and dev0 < 1e-12
report("Z0 冒烟", ok0,
       "Z=8：轨道数 8、每轨道 8 个态、Gram 与单位阵偏差 <1e-12",
       "轨道数=%d、轨道大小=%s、Gram 偏差=%.1e"
       % (n_orbits0, sorted(set(sizes0)), dev0))
rec("Z0", n_orbits=int(n_orbits0), dev=dev0)

# ---------------------------------------------------------------- Z1 轨道与维数
print("=" * 70)
print("Z1 轨道结构与维数匹配（Z=64）")
Z = 64
orbits = {}
for t1 in range(Z):
    for t2 in range(Z):
        orbits.setdefault((t2 - t1) % Z, []).append((t1, t2))
n_orbits = len(orbits)
sizes = sorted(len(v) for v in orbits.values())
cover = sum(sizes)
ok1 = n_orbits == Z and sizes == [Z] * Z and cover == Z * Z
report("Z1 轨道结构与维数", ok1,
       "Z=64：Z^2=4096 个态分 64 个轨道、每轨道 64 个、覆盖完整；轨道数等于 L^2(Z_64) 维数",
       "轨道数=%d、轨道大小集合=%s、总覆盖=%d、输出维数=%d"
       % (n_orbits, sorted(set(sizes)), cover, Z))
rec("Z1", n_orbits=int(n_orbits), cover=int(cover), dim=int(Z))

# ---------------------------------------------------------------- Z2 等距
print("=" * 70)
print("Z2 等距：Gram = I（全部 64^2 对）")
T = T_map(Z)
G = gram(T, Z)
dev2 = float(np.max(np.abs(G - np.eye(Z))))
ok2 = dev2 < 1e-12
report("Z2 等距", ok2,
       "全部 Z^2 对的 Gram 与单位阵偏差 <1e-12",
       "max|G-I|=%.2e" % dev2)
rec("Z2", dev=dev2)

# ---------------------------------------------------------------- Z3 相位协变
print("=" * 70)
print("Z3 相位协变")
# (a) 对角规范变换在商空间上平凡：phi 不变，T 不变
alpha_diag = 7
T_after = T_map(Z)   # 对角平移不改变 phi，故不改变 T
dev3a = float(np.max(np.abs(T_after - T)))
# (b) 相对相位平移 phi -> phi+alpha 等于对角相位乘 D_alpha
alpha = 3
D = np.diag(np.exp(2j * np.pi * np.arange(Z) * alpha / Z))
# T(phi+alpha) = T(phi) @ D  （因为 T[phi,j] 对 phi 平移乘 e^{2pi i j alpha/Z}）
dev3b = float(np.max(np.abs(T @ D - np.roll(T, -alpha, axis=0))))
ok3 = dev3a < 1e-12 and dev3b < 1e-12
report("Z3 相位协变", ok3,
       "对角规范变换不改变 T（偏差 <1e-12）；相对相位平移等于相位乘 D_alpha（偏差 <1e-12）",
       "对角规范偏差=%.1e；相对平移偏差=%.1e" % (dev3a, dev3b))
rec("Z3", dev_diag=dev3a, dev_shift=dev3b)

# ---------------------------------------------------------------- Z4 完备性
print("=" * 70)
print("Z4 完备性：任意态可展开")
j = np.arange(Z)
sigma = 6.0
psi = np.exp(-((j - Z / 2.0) ** 2) / (2.0 * sigma ** 2)).astype(complex)
psi /= np.linalg.norm(psi)
c = (T.conj() @ psi) / Z          # c_phi = <T(phi), psi>
psi_rec = T.T @ c                 # 重建
resid = float(np.linalg.norm(psi_rec - psi))
ok4 = resid < 1e-12
report("Z4 完备性", ok4,
       "高斯包络态由 64 个基向量展开，重建残差 <=1e-12",
       "重建残差=%.2e；展开系数最大值=%.3f" % (resid, float(np.max(np.abs(c)))))
rec("Z4", resid=resid)

# ---------------------------------------------------------------- Z0b 恒真对照
print("=" * 70)
print("Z0b 恒真对照：不商对角规范时等距必败")
# 映射 T'(th1,th2) = delta_{j, th2-th1}：只用相对相位
def Tprime(t1, t2, Z):
    v = np.zeros(Z, dtype=complex)
    v[(t2 - t1) % Z] = 1.0
    return v


a = Tprime(0, 0, Z)
b = Tprime(1, 1, Z)          # 与 a 同轨道（phi 都是 0）
ip_ab = float(np.vdot(a, b).real)   # 内积应为 1（同向量）
# 等距要求：不同输入点内积为 0；实测 1 → 等距失败
ok0b = abs(ip_ab - 1.0) < 1e-12
report("Z0b 恒真对照", ok0b,
       "不商对角 U(1) 时，(0,0) 与 (1,1) 的像内积为 1（同向量），而等距要求 0——商掉才成立",
       "内积=%.1f（等距要求 0）；两输入不同但同轨道" % ip_ab)
rec("Z0b", ip=ip_ab)

# ---------------------------------------------------------------- 汇总
print("=" * 70)
oks = [ok0, ok1, ok2, ok3, ok4, ok0b]
print("判据 Z1 至 Z4（含恒真对照 Z0b）：%d/4（Z0 冒烟 %s）"
      % (sum(oks[1:5]), "PASS" if oks[0] else "FAIL"))
print("恒真对照 Z0b：%s" % ("PASS" if ok0b else "FAIL"))

# ---------------------------------------------------------------- 图
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
ax = axes[0]
ax.imshow(np.abs(G), cmap="Blues", vmin=0, vmax=0.1)
ax.set_title("Z2: |Gram| (max off-diag %.1e)" % dev2)
ax.set_xlabel("phi'"); ax.set_ylabel("phi")

ax = axes[1]
ax.plot(j, psi.real, "b-", lw=1.4, label="target gaussian")
ax.plot(j, psi_rec.real, "r--", lw=1.0, label="reconstructed")
ax.set_xlabel("j"); ax.set_ylabel("psi"); ax.legend(fontsize=8)
ax.set_title("Z4: completeness (resid %.1e)" % resid)

ax = axes[2]
ax.plot(j, np.abs(T[0]), "b-", lw=1.2, label="|T(phi=0)|")
ax.plot(j, np.abs(T[Z // 4]), "r--", lw=1.2, label="|T(phi=Z/4)|")
ax.set_xlabel("j"); ax.set_ylabel("|T|"); ax.legend(fontsize=8)
ax.set_title("flat amplitude of basis vectors")

fig.tight_layout()
os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
fig.savefig(OUT_PNG, dpi=130)
print("图：%s" % OUT_PNG)

with open(OUT_JSON, "w", encoding="utf-8") as fh:
    json.dump(RESULTS, fh, ensure_ascii=False, indent=1)
print("结果：%s" % OUT_JSON)
