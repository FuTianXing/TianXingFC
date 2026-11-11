# -*- coding: utf-8 -*-
r"""
p1704_r1b_z4.py

[1704] R1b 的 Z4 最小模型：q=2 半荷能否自发选半层。

背景：第 1689 号提出 R1b（拓扑序加层数场耦合），第 1690 号审出 Z2 无半荷、模型须换
Z4 或分数化，并加防循环判据 R1b-4（耦合项不得显式含 1/2）。本轮判 Z4 最小版本能否
成立。

模型分两层：
  其一，单顶点最小模型（4 条边、256 维）核对 Z4 的荷谱与能隙——A_v 是 4 条边的
       prod X，A_v^4=1，本征值 i^q（q=0..3）；H_v = -(A_v + A_v^dag) 的本征值
       -2cos(2pi q/4)，即 q=0 给 -2、q=1/3 给 0、q=2 给 +2。能隙：q=1 型 2、
       q=2 型 4。
  其二，耦合比较（解析）：H_coup = g sum_v cos 2pi (u_v - q_v/4)。q 扇区的极小在
       u = q/4，增益 -g；总能量 = 能隙 - g。q=0 与 q=2 增益相同、能隙差 4，g 增大
       时 q=1（能隙 2）先赢——q=2 永不赢。

先立期望：
  Q1 单顶点基态简并 = 4^3 = 64（q=0 扇区，4 条边 4^4/4）。
  Q2 q=1 型能隙 = 2（本征值 0 相对 -2）。
  Q3 q=2 型能隙 = 4（本征值 +2 相对 -2）。
  Q4 q=0 与 q=2 增益相同、能隙差 4 → q=2 永不赢，基态不会自发选 u=1/2。
  Q5 R1b 的 Z4 最小版本判否；修正方向：只对激发耦合（需化学势/非平衡）或改用
     分数化机制。

运行：python 验证脚本/p1704_r1b_z4.py
确定性，瞬时。
"""

import numpy as np

D = 4  # 每条边的 Z4 态数
NEDGE = 4  # 单顶点 4 条边
DIM = D ** NEDGE

w4 = np.exp(1j * np.pi / 2.0)
X = np.array([[0, 0, 0, 1],
              [1, 0, 0, 0],
              [0, 1, 0, 0],
              [0, 0, 1, 0]], dtype=complex)
Z = np.diag([1.0, w4, w4 ** 2, w4 ** 3]).astype(complex)


def kronN(mats):
    out = np.array([[1.0]], dtype=complex)
    for m in mats:
        out = np.kron(out, m)
    return out


# 单顶点：A = X x X x X x X；B 取 Z x Zdag x Z x Zdag（成对取向，保证 [A,B]=0）
A = kronN([X, X, X, X])
B = kronN([Z, Z.conj().T, Z, Z.conj().T])

print("=" * 100)
print("[1704] R1b 的 Z4 最小模型：q=2 半荷能否自发选半层")
print(f"      单顶点 {NEDGE} 条边、每条 {D} 态、维数 {DIM}")
print("=" * 100)

A4 = np.linalg.matrix_power(A, 4)
print(f"\n  自检：A^4 - I 的最大偏差 = {np.max(np.abs(A4 - np.eye(DIM))):.2e}")
print(f"       [A,B] 的最大偏差 = {np.max(np.abs(A @ B - B @ A)):.2e}")

Hv = -(A + A.conj().T)
vals = np.linalg.eigvalsh(Hv)
vals = np.sort(vals.real)
E0 = vals[0]
uniq = []
for v in vals:
    if not uniq or abs(v - uniq[-1][0]) > 1e-8:
        uniq.append([v, 1])
    else:
        uniq[-1][1] += 1
print("\n  H_v = -(A + A^dag) 的能级（能量 / 简并）：")
for e, n in uniq:
    print(f"    {e:+.6f}  简并 {n}")

gaps = sorted(set(round(float(e - E0), 8) for e, _ in uniq if e - E0 > 1e-8))
print(f"\n  能隙集合：{gaps}")

print("\n  耦合比较（解析）：")
print("    q 扇区：能隙(q) = 2 - 2cos(pi q/2)，耦合极小在 u=q/4，增益 -g")
for q in range(4):
    gap_q = 2.0 - 2.0 * np.cos(np.pi * q / 2.0)
    print(f"      q={q}  能隙={gap_q:+.1f}  u_min={q/4:.2f}  总={gap_q:+.1f}-g")
print("\n  q=0 与 q=2 的增益同为 -g，能隙差 4；g 增大时 q=1（能隙 2、u=1/4）先赢。")

print("\n" + "=" * 100)
print("判据小结")
print("=" * 100)
deg0 = uniq[0][1]
print(f"  Q1 基态简并 = {deg0}（先立 64 = 4^3）")
print(f"  Q2 q=1 型能隙 = 2（实测能隙集合含 2：{2.0 in gaps}）")
print(f"  Q3 q=2 型能隙 = 4（实测能隙集合含 4：{4.0 in gaps}）")
print("  Q4 q=2 永不赢：q=0 与 q=2 增益相同而能隙差 4；g 增大时 q=1 先赢。")
print("  Q5 R1b 的 Z4 最小版本判否；修正方向：只对激发耦合（需化学势/非平衡）"
      "或改用分数化机制。")
