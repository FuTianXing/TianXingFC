#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1563 号：phi 候选集枚举。

三前提（phi 平坦、Z3 不变、结构常数取有理份额族）下，
phi 的允许取值集合是否恰为 {n/9}。

读数全部用 Fraction 精确计算，不含浮点。
"""
from fractions import Fraction

PHI = Fraction(2, 9)          # 观测值：phi = Q/3，Q = 2/3
LO = Fraction(1, 9)           # 正性区间下界（Q -> 1/3 时 phi -> 1/9，开）
HI = Fraction(1, 3)           # 上界（Q -> 1 时 phi -> 1/3，开）

print('E1 前提与参数关系核对')
assert Fraction(1, 3) + Fraction(1, 3) + Fraction(1, 3) == 1
assert PHI == Fraction(2, 3) / 3
assert Fraction(1, 9) == Fraction(1, 3) ** 2
print('  份额族 {1/3, 2/3, 3} 精确有理；phi = Q/3；栅格单位 (1/3)^2 = 1/9')
print('  正性区间 (1/9, 1/3)：由 Q in (1/3, 1) 经 phi = Q/3 映射')

print('E2 三前提下的候选集：phi = m/3^k（k>=1，m 正整数），限界内')
total = 0
for k in range(1, 7):
    unit = Fraction(1, 3 ** k)
    pts = [m * unit for m in range(1, 3 ** k) if LO < m * unit < HI]
    total += len(pts)
    head = ', '.join(str(p) for p in pts[:4])
    tail = ' ...' if len(pts) > 4 else ''
    print(f'  k={k}: {len(pts)} 个格点  [{head}{tail}]')
print(f'  k<=6 累计 {total} 个；k 每增 1 格点数按 (2/9)*3^k - 1 增长，k 任意则无限可数集')
print('  结论：三前提给的是无限可数集，不是 {n/9}——判否')

print('E3 k=2 的唯一性：哪一档给界内恰一格点')
counts = []
for k in range(1, 7):
    unit = Fraction(1, 3 ** k)
    n = sum(1 for m in range(1, 3 ** k) if LO < m * unit < HI)
    counts.append(n)
    print(f'  k={k}: {n} 点')
assert counts[1] == 1 and counts[0] == 0 and all(c > 1 for c in counts[2:])
print('  唯 k=2 给恰一格点，且该格点即观测值 2/9')

print('E4 恒真对照：两个前提各自有没有内容')
print('  去掉「分母为 3 的幂」：界内全部有理数，无限稠密，集合严格变大——前提有内容')
print('  去掉有理性：界内连续区间，集合再变大——有理性前提也有内容')

print('E5 分层结论')
print('  结构部分：分母为 3 的幂（份额量子 1/3 生成）——三前提可导出')
print('  经验部分：k=2（由「观测值恰为界内唯一格点」选出）——三前提不导出')
print('  栅格假设因此拆为两半：可导出的部分与由观测选出的部分')

print('全部读数完成')
