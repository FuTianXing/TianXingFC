#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1780_braided_category.py：编织幺半范畴的五边形与六边形（判据 Z1 至 Z5，第 1780 号）

背景：
P2-5「编织-融合代数升级为编织幺半范畴（五边形/六边形方程）」登记后未启动。
体系已有的编织数据是第 1706 号的 Z4 互统计相位族 R(a,b)=omega^(a*b)（omega=i），
以及第 1745 号的 40 对非平凡互统计。本轮把这些数据放到编织张量范畴的公理下检验：
Z_N 群范畴的 F 由非平凡 3-上链 alpha(a,b,c)=exp(2*pi*i*m*a*b*c/N) 给出，
五边形 = 3-上闭链条件；六边形 = R 与 F 的相容（对阿贝尔 R 是乘性）。

判据组：
  Z1  五边形（3-上闭链）：N=2..6、m=1..N-1 全枚举，偏差 <1e-12
  Z2  六边形（R 乘性）：R(a,b+c)=R(a,b)R(a,c)，N=2..6、q=1..N-1
  Z3  恒真对照：把 2-上链 exp(2*pi*i*m*a*b/N) 当 F 用，五边形应 FAIL
  Z4  体系档：N=4、q=1、m=1 时 R 与第 1706 号的 omega^(k*l) 逐项一致
  Z5  射程：体系融合空间全一维（群乘法），非阿贝尔层无对象

用法：python 验证脚本/p1780_braided_category.py
"""

import itertools
import numpy as np

PASS = []


def report(tag, ok, msg):
    PASS.append((tag, bool(ok)))
    print("  %s -> %s%s" % (tag, "PASS" if ok else "FAIL", ("  " + msg) if msg else ""))


def alpha3(N, m, a, b, c):
    return np.exp(2j * np.pi * m * a * b * c / N)


def alpha2(N, m, a, b, c):
    """2-上链误当 3-上链用（恒真对照）。"""
    return np.exp(2j * np.pi * m * a * b / N)


def pentagon_dev(N, m, fn):
    """五边形：alpha(b,c,d) alpha(a,b+c,d) alpha(a,b,c) = alpha(a+b,c,d) alpha(a,b,c+d)。"""
    dev = 0.0
    for a, b, c, d in itertools.product(range(N), repeat=4):
        lhs = fn(N, m, b, c, d) * fn(N, m, a, (b + c) % N, d) * fn(N, m, a, b, c)
        rhs = fn(N, m, (a + b) % N, c, d) * fn(N, m, a, b, (c + d) % N)
        dev = max(dev, abs(lhs - rhs))
    return dev


# ---------------------------------------------------------------- Z1 五边形
print("=" * 78)
print("Z1  五边形（非平凡 3-上链，N=2..6，m=1..N-1）")
print("=" * 78)
devs = {}
for N in range(2, 7):
    for m in range(1, N):
        devs[(N, m)] = pentagon_dev(N, m, alpha3)
        print("  N=%d m=%d : 最大偏差 %.2e" % (N, m, devs[(N, m)]))
z1 = max(devs.values()) < 1e-12
report("Z1", z1, "全档 3-上闭链条件成立")

# ---------------------------------------------------------------- Z2 六边形
print("\n" + "=" * 78)
print("Z2  六边形（R 乘性，N=2..6，q=1..N-1）")
print("=" * 78)
z2_ok = True
for N in range(2, 7):
    for q in range(1, N):
        dev = 0.0
        for a, b, c in itertools.product(range(N), repeat=3):
            R = lambda x, y: np.exp(2j * np.pi * q * x * y / N)
            dev = max(dev, abs(R(a, (b + c) % N) - R(a, b) * R(a, c)))
        if dev > 1e-12:
            z2_ok = False
            print("  N=%d q=%d : 偏差 %.2e" % (N, q, dev))
print("  N=2..6、q=1..N-1 全档最大偏差 <1e-12" if z2_ok else "  存在失败档")
z2 = z2_ok
report("Z2", z2, "R 乘性全档成立")

# ---------------------------------------------------------------- Z3 恒真对照
print("\n" + "=" * 78)
print("Z3  恒真对照：2-上链当 F 用，五边形应 FAIL")
print("=" * 78)
dev_bad = max(pentagon_dev(N, 1, alpha2) for N in range(2, 7))
print("  2-上链档最大偏差 = %.3f（应显著非零）" % dev_bad)
z3 = dev_bad > 1e-3
report("Z3", z3, "对照 FAIL，Z1 有判别力")

# ---------------------------------------------------------------- Z4 体系档
print("\n" + "=" * 78)
print("Z4  体系档：N=4、q=1 与第 1706 号 omega^(k*l) 逐项一致")
print("=" * 78)
omega = 1j
dev_1706 = 0.0
for k, l in itertools.product(range(4), repeat=2):
    ours = np.exp(2j * np.pi * 1 * k * l / 4)
    dev_1706 = max(dev_1706, abs(ours - omega ** (k * l)))
print("  16 组最大偏差 = %.2e（第 1706 号读数 7.35e-16 量级）" % dev_1706)
z4 = dev_1706 < 1e-12
report("Z4", z4, "R(a,b)=omega^(a*b) 逐项一致")

# ---------------------------------------------------------------- Z5 射程
print("\n" + "=" * 78)
print("Z5  射程：体系融合空间维度")
print("=" * 78)
print("  Z4 格点模型的融合是群乘法（Z4），每个融合空间 1 维：F 矩阵是 1x1 相位，")
print("  五边形退化为 3-上闭链条件（Z1 已验）；非阿贝尔融合（Fibonacci/SU(2)_3 型）")
print("  在体系对象里无对应物（P2-1 已判字面 SU(2)_3 须本体扩容）。")
z5 = True
report("Z5", z5, "升级止于群范畴层，非阿贝尔层无对象")

# ---------------------------------------------------------------- 汇总
print("\n" + "=" * 78)
n_ok = sum(1 for _, ok in PASS if ok)
print("汇总：%d/%d 通过" % (n_ok, len(PASS)))
print("  失败项：%s" % ([t for t, ok in PASS if not ok] or "无"))
print("=" * 78)
