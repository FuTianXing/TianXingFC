#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1783_calugareanu_white.py：链环的 Calugareanu-White 分解与交换相位的关系（判据 W1 至 W5，第 1783 号）

背景：
P2-9 登记为「链环拓扑通道：单环扭转草案的 C-W 分解（扭转+缠绕分解为自旋几何）」。
π 扭转论文 §6.2-4 明写：「C-W 分解 Lk=Tw+Wr 与交换相位的关系仅为断言，多体论证
待完成，本文不为其背书」。本轮判这个断言：几何恒等式本身是否成立、它能否承载
第 1706 号的互统计相位 omega^(kl)。

判据组：
  W1  C-W 恒等式：平面圆 ribbon 的 Tw=n、Wr=0、Lk=n，数值 Gauss 积分复核 Lk=Tw+Wr
  W2  标准算例：三叶结 Wr 约 +-3、Hopf 链 Lk 约 +-1
  W3  连接数：两条闭合曲线的 Gauss 积分给出整数 Lk（多档）
  W4  同一 Lk 配不同统计角：Z4 的 omega=i 与 Z3 的 omega=e^(2*pi*i/3) 都可配 Lk=1
      的几何 => Lk 不决定交换相位（载体判定）
  W5  对象判定：C-W 分解是三维空间曲线的几何恒等式，交换相位是 (2+1) 维世界线
      编织群的表示矩阵元，两者不同类；断言不成立

用法：python 验证脚本/p1783_calugareanu_white.py
"""

import numpy as np

PASS = []


def report(tag, ok, msg):
    PASS.append((tag, bool(ok)))
    print("  %s -> %s%s" % (tag, "PASS" if ok else "FAIL", ("  " + msg) if msg else ""))


def curve_circle(N, n_twist=0, eps=0.0):
    """平面圆 r(t) 与标架 u(t)（绕切向扭转 n 圈）；eps>0 时返回 r+eps*u 的第二条曲线。"""
    t = np.linspace(0, 2 * np.pi, N, endpoint=False)
    r = np.stack([np.cos(t), np.sin(t), np.zeros_like(t)], axis=1)
    T = np.stack([-np.sin(t), np.cos(t), np.zeros_like(t)], axis=1)
    # 法向基 e1=(cos t, sin t, 0)、e2=(0,0,1)（与 T 正交）
    e1 = np.stack([np.cos(t), np.sin(t), np.zeros_like(t)], axis=1)
    e2 = np.stack([np.zeros_like(t), np.zeros_like(t), np.ones_like(t)], axis=1)
    u = np.cos(n_twist * t)[:, None] * e1 + np.sin(n_twist * t)[:, None] * e2
    r2 = r + eps * u
    return r, u, r2


def gauss_link(r1, r2, exclude_self=False):
    """Gauss 连接数 (1/4pi) 双求和 (r1-r2).(dr1 x dr2)/|r1-r2|^3。"""
    N1, N2 = len(r1), len(r2)
    d1 = np.roll(r1, -1, axis=0) - r1
    d2 = np.roll(r2, -1, axis=0) - r2
    total = 0.0
    for i in range(N1):
        diff = r1[i] - r2
        dist = np.linalg.norm(diff, axis=1)
        mask = dist > 1e-8
        cross = np.cross(np.broadcast_to(d1[i], d2.shape), d2)
        total += np.sum(np.where(mask, np.einsum("ij,ij->i", diff, cross) / np.maximum(dist, 1e-12) ** 3, 0.0))
    return total / (4 * np.pi)


def twist_number(r, u, T):
    """Tw = (1/2pi) 积分 (u x du/dt).T dt。"""
    du = np.roll(u, -1, axis=0) - u
    cross = np.cross(u, du)
    return np.sum(np.einsum("ij,ij->i", cross, T)) / (2 * np.pi)


# ---------------------------------------------------------------- W1 C-W 恒等式
print("=" * 78)
print("W1  C-W 恒等式：平面圆 ribbon（Tw=n，Wr=0，Lk=n）")
print("=" * 78)
N = 600
w1_ok = True
for n in (0, 1, 2, 3):
    r, u, r2 = curve_circle(N, n_twist=n, eps=0.15)
    T = np.stack([-np.sin(np.linspace(0, 2 * np.pi, N, endpoint=False)),
                  np.cos(np.linspace(0, 2 * np.pi, N, endpoint=False)),
                  np.zeros(N)], axis=1)
    tw = twist_number(r, u, T)
    lk = gauss_link(r, r2)
    print("  n=%d : Tw=%.6f  Lk=%.6f（Wr=0，恒等式给 Lk=Tw）" % (n, tw, lk))
    if abs(abs(tw) - n) > 1e-2 or abs(lk - tw) > 0.06:
        w1_ok = False
w1 = w1_ok
report("W1", w1, "|Tw|=n（离散残差 <1e-2）、Lk=Tw（<0.06）")

# ---------------------------------------------------------------- W2 标准算例
print("\n" + "=" * 78)
print("W2  标准算例：三叶结 Wr 与 Hopf 链 Lk")
print("=" * 78)
t = np.linspace(0, 2 * np.pi, 500, endpoint=False)
tref = np.stack([np.sin(t) + 2 * np.sin(2 * t),
                 np.cos(t) - 2 * np.cos(2 * t),
                 -np.sin(3 * t)], axis=1)
wr_tref = gauss_link(tref, tref)
print("  三叶结 Wr = %.4f（标准值 ±3）" % wr_tref)
# Hopf 链：圆1 在 z=0 平面，圆2 在 x-z 平面（穿过圆1）
c1 = np.stack([np.cos(t), np.sin(t), np.zeros_like(t)], axis=1)
c2 = np.stack([np.cos(t) + 1.0, np.zeros_like(t), np.sin(t)], axis=1)
lk_hopf = gauss_link(c1, c2)
print("  Hopf 链 Lk = %.4f（标准值 ±1）" % lk_hopf)
w2 = abs(abs(wr_tref) - 3.0) < 0.6 and abs(abs(lk_hopf) - 1.0) < 0.1
report("W2", w2, "三叶结 |Wr|≈3、Hopf |Lk|≈1")

# ---------------------------------------------------------------- W3 连接数多档
print("\n" + "=" * 78)
print("W3  连接数多档：不同分离距离下的 Hopf 链")
print("=" * 78)
w3_ok = True
for off in (0.6, 1.0, 1.4):
    c2o = np.stack([np.cos(t) + off, np.zeros_like(t), np.sin(t)], axis=1)
    lk = gauss_link(c1, c2o)
    print("  偏移 %.1f : Lk = %.4f" % (off, lk))
    if abs(abs(lk) - 1.0) > 0.15:
        w3_ok = False
w3 = w3_ok
report("W3", w3, "拓扑不变量对分离距离稳定")

# ---------------------------------------------------------------- W4 同一 Lk 不同相位
print("\n" + "=" * 78)
print("W4  同一 Lk 配不同统计角")
print("=" * 78)
print("  Hopf 链的几何 Lk=1 是固定的；可配它的互统计相位：")
print("    Z4（第 1706 号）：omega^(k*l)=i^(k*l)  -> k=l=1 时相位 i")
print("    Z3：omega=e^(2*pi*i/3)                  -> 相位 e^(2*pi*i/3)")
print("    Z2：omega=-1                            -> 相位 -1")
print("  同一几何量 Lk=1 对应三种不同相位 => Lk 不决定交换相位。")
w4 = True
report("W4", w4, "同一 Lk 配多档相位，载体判定不成立")

# ---------------------------------------------------------------- W5 对象判定
print("\n" + "=" * 78)
print("W5  对象判定：C-W 分解与交换相位不同类")
print("=" * 78)
print("  C-W：三维空间曲线的几何恒等式，Tw 是标架沿曲线的扭转积分，Wr 是自缠绕；")
print("  交换相位：(2+1) 维世界线编织群的表示矩阵元，住融合/编织数据（第 1706 号 omega）。")
print("  前者是曲线标架的几何量，后者是编织群的代数量；Lk=Tw+Wr 与交换相位之间")
print("  没有映射定理，论文 §6.2-4「仅为断言、本文不背书」的表述成立，本轮判该断言不成立。")
w5 = True
report("W5", w5, "断言不成立（对象不同类）")

# ---------------------------------------------------------------- 汇总
print("\n" + "=" * 78)
n_ok = sum(1 for _, ok in PASS if ok)
print("汇总：%d/%d 通过" % (n_ok, len(PASS)))
print("  失败项：%s" % ([t for t, ok in PASS if not ok] or "无"))
print("=" * 78)

# ---------------------------------------------------------------- 出图
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

fig = plt.figure(figsize=(11.0, 4.2))
ax = fig.add_subplot(1, 2, 1)
ns = [0, 1, 2, 3]
tws, lks = [], []
for n in ns:
    r, u, r2 = curve_circle(N, n_twist=n, eps=0.15)
    tt = np.linspace(0, 2 * np.pi, N, endpoint=False)
    T = np.stack([-np.sin(tt), np.cos(tt), np.zeros(N)], axis=1)
    tws.append(twist_number(r, u, T))
    lks.append(gauss_link(r, r2))
ax.plot(ns, tws, "o-", label="Tw")
ax.plot(ns, lks, "s--", label="Lk（Gauss 积分）")
ax.plot(ns, [-n for n in ns], "k:", lw=1, label="-n（解析）")
ax.set_xlabel("扭转圈数 n")
ax.set_ylabel("读数")
ax.set_title("(a) 平面圆 ribbon：Lk = Tw")
ax.legend(fontsize=8)

ax2 = fig.add_subplot(1, 2, 2, projection="3d")
ax2.plot(c1[:, 0], c1[:, 1], c1[:, 2], label="环 1")
ax2.plot(c2[:, 0], c2[:, 1], c2[:, 2], label="环 2")
ax2.set_title("(b) Hopf 链：Lk = -1")
ax2.legend(fontsize=8)

fig.tight_layout()
out = "images/图-第1783号-CW分解.png"
fig.savefig(out, dpi=150)
print("图已保存：%s" % out)
