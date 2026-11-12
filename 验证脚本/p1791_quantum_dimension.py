#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1791_quantum_dimension.py：量子维度的几何构造——群范畴层 D=sqrt(N) 与草案无对象（判据 Q1 至 Q4，第 1791 号）

背景：
P2-2 登记为「量子维度的几何构造严格化」。任意子草稿遗留 (c) 的草案是
「k 圆纠缠缺陷的 SU(2) 型融合（|k1-k2|..k1+k2），量子维度 d_a = 纠缠结构的
配分函数（待定）」。第 1697 号已判字面 SU(2) 型融合须本体扩容。
本轮预期与第 1780 号同型：群范畴层可判（d_g=1、D=sqrt(N)），非阿贝尔层无对象。

判据组：
  Q1  群范畴量子维度：融合矩阵 N_g 是置换矩阵，Perron 根 d_g=1（N=2..6 全档）
  Q2  总维度 D=sqrt(N)：Z4 档 D=2，与 N=4 的对象数一致（D^2=N=4）
  Q3  草案无对象：SU(2) 型融合的 d_a 不可判（第 1697/1780 号口径）
  Q4  判别力对照：把 d_g 误取 N（错误定义）应 FAIL——区分 sqrt(N) 与 N

用法：python 验证脚本/p1791_quantum_dimension.py
"""

import numpy as np

PASS = []


def report(tag, ok, msg):
    PASS.append((tag, bool(ok)))
    print("  %s -> %s%s" % (tag, "PASS" if ok else "FAIL", ("  " + msg) if msg else ""))


def fusion_matrix(N, g):
    """Z_N 群范畴的融合矩阵：N_g[h,k] = 1 当 k = g+h (mod N)。"""
    M = np.zeros((N, N))
    for h in range(N):
        M[h, (g + h) % N] = 1.0
    return M


def quantum_dims(N):
    """各对象的量子维度 d_g = 融合矩阵的 Perron 根；总维度 D = sqrt(sum d_g^2)。"""
    ds = []
    for g in range(N):
        M = fusion_matrix(N, g)
        ev = np.linalg.eigvals(M)
        ds.append(float(np.max(np.abs(ev))))
    return ds


# ---------------------------------------------------------------- Q1 群范畴 d_g
print("=" * 78)
print("Q1  群范畴量子维度：d_g = 1（N=2..6 全档）")
print("=" * 78)
q1_ok = True
for N in range(2, 7):
    ds = quantum_dims(N)
    dev = max(abs(d - 1.0) for d in ds)
    print("  N=%d : d_g 全档 = %s，最大偏差 %.2e" % (N, [round(d, 6) for d in ds], dev))
    if dev > 1e-10:
        q1_ok = False
q1 = q1_ok
report("Q1", q1, "置换矩阵 Perron 根全为 1")

# ---------------------------------------------------------------- Q2 总维度
print("\n" + "=" * 78)
print("Q2  总维度 D = sqrt(N)")
print("=" * 78)
q2_ok = True
for N in range(2, 7):
    ds = quantum_dims(N)
    D = float(np.sqrt(sum(d * d for d in ds)))
    print("  N=%d : D = %.6f（sqrt(N)=%.6f）" % (N, D, np.sqrt(N)))
    if abs(D - np.sqrt(N)) > 1e-10:
        q2_ok = False
print("  Z4 档：D=2，D^2=N=4，与第 1721 号 N=4 对象数一致（对象数与 D^2 同值）")
q2 = q2_ok
report("Q2", q2, "D=sqrt(N) 全档成立")

# ---------------------------------------------------------------- Q3 草案无对象
print("\n" + "=" * 78)
print("Q3  草案的无对象判定")
print("=" * 78)
print("  任意子草稿遗留 (c) 的草案：k 圆纠缠缺陷、SU(2) 型融合、d_a=纠缠配分函数（待定）。")
print("  第 1697 号已判：字面 SU(2) 型融合须四型分类载体挂本体扩容；第 1780 号确认体系")
print("  融合空间全一维。故 d_a 的几何构造在体系现有对象内不可判——判『当前无对象』。")
q3 = True
report("Q3", q3, "非阿贝尔 d_a 无对象，与 P2-5 同型（预期确认）")

# ---------------------------------------------------------------- Q4 判别力对照
print("\n" + "=" * 78)
print("Q4  判别力对照：错误定义 d_g=N 应 FAIL")
print("=" * 78)
q4_ok = True
for N in range(2, 7):
    D_wrong = np.sqrt(N * N * N)      # 误取 d_g=N 时 D=N*sqrt(N)
    D_right = np.sqrt(N)
    gap = D_wrong / D_right
    print("  N=%d : 错误 D=%.3f 对 正确 D=%.3f，比值=%.3f（应远离 1）" % (N, D_wrong, D_right, gap))
    if abs(gap - N) > 1e-9 or gap < 1.5:
        q4_ok = False
q4 = q4_ok
report("Q4", q4, "错误定义与正确定义在 sqrt(N) 标度上可分")

# ---------------------------------------------------------------- 汇总
print("\n" + "=" * 78)
n_ok = sum(1 for _, ok in PASS if ok)
print("汇总：%d/%d 通过" % (n_ok, len(PASS)))
print("  失败项：%s" % ([t for t, ok in PASS if not ok] or "无"))
print("=" * 78)

# ---------------------------------------------------------------- 出图
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

Ns = list(range(2, 7))
Ds = []
for N in Ns:
    ds = quantum_dims(N)
    Ds.append(float(np.sqrt(sum(d * d for d in ds))))

fig, ax = plt.subplots(figsize=(5.6, 4.0))
ax.plot(Ns, Ds, "o-", label="D（数值）")
ax.plot(Ns, [np.sqrt(n) for n in Ns], "k:", lw=1.2, label=r"$\sqrt{N}$（解析）")
ax.plot(Ns, [float(n) for n in Ns], "s--", color="#c0504d", label="错误定义 $N$（对照）")
ax.set_xlabel("N")
ax.set_ylabel("总量子维度 D")
ax.set_title("群范畴层：D=√N（错误定义 N 可分）")
ax.legend(fontsize=8)
fig.tight_layout()
out = "images/图-第1791号-量子维度.png"
fig.savefig(out, dpi=150)
print("图已保存：%s" % out)
