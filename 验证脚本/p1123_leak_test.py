# -*- coding: utf-8 -*-
"""第 1123 号：Phi 变量内积泄漏检验（1122 号残余 26% 的候选一）。

三检验：
  T1  离散正交矩阵：M_ij = Σ Y_i Y_j w（L=0,2,4），非对角/对角 泄漏率
  T2  纯模输入泄漏：A=Y_20 过投影管线，a0/a4 的混入比
  T3  理论合成复算：sin^4θ 的解析展开（含远场 1/r 与 j_L 权重）过投影
      管线，看 a2/a0 是否复现实测 -0.577——复现则残余在源模型/演化，
      不复现则管线泄漏主责

判据：
  L1  T1 泄漏率 <5% → 内积泄漏排除（该候选出局）
  L2  T2 纯模混入 <5% → 投影管线线性自洽
  L3  T3 读数登记：理论合成的 a2/a0 对实测的偏差
运行：python 验证脚本/p1123_leak_test.py
确定性（无随机数）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
from scipy.special import spherical_jn, lpmv

print("=" * 78)
print("第 1123 号：Phi 变量内积泄漏检验")
print("=" * 78)

H, NR = 0.1, 800
NTH = 24
W0, A_SRC = 1.0, 2.2
FAIL = []


def make_grid(nth):
    th = (np.arange(nth) + 0.5) * (np.pi / nth)
    dth = np.pi / nth
    return th, dth, np.sin(th), np.sin(th + dth / 2), np.sin(th - dth / 2)


def proj(v, basis, w):
    return np.sum(v * basis * w) / np.sum(basis ** 2 * w)


def ylm(ell, th):
    return np.sqrt((2 * ell + 1) / (4 * np.pi)) * lpmv(0, ell, np.cos(th))


g = make_grid(NTH)
th, dth = g[0], g[1]
w = dth * np.sin(th)
Y = {L: ylm(L, th) for L in (0, 2, 4)}

# ---------------- T1 离散正交矩阵 ----------------
print()
print("  [T1] 离散正交矩阵（L=0,2,4，Nθ=%d）" % NTH)
M = np.zeros((3, 3))
Ls = [0, 2, 4]
for i, Li in enumerate(Ls):
    for j, Lj in enumerate(Ls):
        M[i, j] = np.sum(Y[Li] * Y[Lj] * w)
for i in range(3):
    for j in range(3):
        if i != j:
            leak = abs(M[i, j]) / abs(M[i, i])
            print("    M[%d%d]/M[%d%d] = %.3e" % (Ls[i], Ls[j], Ls[i], Ls[i],
                                                  leak))
max_leak = max(abs(M[i, j]) / abs(M[i, i])
               for i in range(3) for j in range(3) if i != j)
print("    最大泄漏率 %.3e（限 5%%）" % max_leak)
ok1 = max_leak < 0.05
if not ok1:
    FAIL.append("L1")
print("  [L1] %s  %s" % ("PASS" if ok1 else "FAIL",
      "内积泄漏排除（候选一出局）" if ok1 else "内积泄漏显著——候选一实锤"))

# ---------------- T2 纯模输入泄漏 ----------------
print()
print("  [T2] 纯模输入泄漏：A=Y_20 过投影管线")
a_of_y2 = {L: proj(Y[2], Y[L], w) for L in (0, 2, 4)}
print("    Y_20 输入 → a0=%+.4e a2=%+.4e a4=%+.4e" % (
    a_of_y2[0], a_of_y2[2], a_of_y2[4]))
mix0 = abs(a_of_y2[0]) / abs(a_of_y2[2])
mix4 = abs(a_of_y2[4]) / abs(a_of_y2[2])
print("    混入比：a0/a2=%.3e ｜ a4/a2=%.3e（限 5%%）" % (mix0, mix4))
ok2 = max(mix0, mix4) < 0.05
if not ok2:
    FAIL.append("L2")
print("  [L2] %s  %s" % ("PASS" if ok2 else "FAIL",
      "投影管线线性自洽" if ok2 else "投影管线泄漏显著"))

# ---------------- T3 理论合成复算 ----------------
print()
print("  [T3] 理论合成复算：sin^4θ 源的解析远场剖面过同一投影管线")
# sin^4θ 的 Y_L0 展开系数（数值积分，与代码同口径）
s_coef = {L: proj(np.sin(th) ** 4, Y[L], w) for L in (0, 2, 4)}
print("    源展开系数 s_L: L0=%+.6e L2=%+.6e L4=%+.6e" % (
    s_coef[0], s_coef[2], s_coef[4]))
# 远场剖面（r=R_PROBE 处，含 1/r 稀释与 j_L 权重，剥相位后为实部同相）
A_th = sum(s_coef[L] * spherical_jn(L, W0 * A_SRC) * Y[L] for L in (0, 2, 4))
aL_th = {L: proj(A_th, Y[L], w) for L in (0, 2, 4)}
q2_th = aL_th[2] / aL_th[0]
q4_th = aL_th[4] / aL_th[0]
print("    理论剖面投影：a2/a0=%+.6f ｜ a4/a0=%+.6e" % (q2_th, q4_th))
print("    实测（1122 号 Nθ=24）：a2/a0=-0.577175 ｜ a4/a0=-8.117e-02")
d2 = abs(q2_th - (-0.577175))
print("    理论 vs 实测（a2/a0）差 %.4f——差值即演化层残余（r→0 放大、"
      "源离散）承担的部分" % d2)
if d2 > 0.10:
    FAIL.append("L3")
print("  [L3] %s  %s" % ("PASS" if d2 <= 0.10 else "FAIL（登记）",
      "理论合成与实测的差值已分离（>0.10 为演化层残余主责）"
      if d2 > 0.10 else "理论合成复现实测——残余在投影管线"))

# ---------------- 收尾 ----------------
print()
print("判据 %d/3" % (3 - len(FAIL)) + ("，FAIL: %s" % FAIL if FAIL else ""))
if FAIL:
    sys.exit(1)
print("第 1123 号：检验执行完成。")
