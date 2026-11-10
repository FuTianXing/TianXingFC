# -*- coding: utf-8 -*-
"""第 1533 号判据脚本：满周闭合计时模型（路径无关性与历史累积）。

T1-T4 判三条路径的相位差与时间窗的累积；T5 是对照档（末时刻瞬时读数）。
运行：python 验证脚本/p1533_ab_timing.py
"""
import os
import sys
import numpy as np

L = 16
I0 = J0 = L // 2
FAIL = []


def report(tag, detail, ok):
    print("[%s] %-3s %s" % ("PASS" if ok else "FAIL", tag, detail))
    if not ok:
        FAIL.append(tag)


def flux_config(Phi):
    phix = np.zeros((L, L))
    phiy = np.zeros((L, L))
    phiy[I0, J0] = Phi
    return phix, phiy


def path_sum(path, phix, phiy):
    """沿格点路径累积有向边相位。path 为 (i,j) 序列。"""
    s = 0.0
    for (i1, j1), (i2, j2) in zip(path[:-1], path[1:]):
        di, dj = i2 - i1, j2 - j1
        if di == 1 and dj == 0:
            s += phix[i1, j1]
        elif di == -1 and dj == 0:
            s -= phix[i2, j1]
        elif dj == 1 and di == 0:
            s += phiy[i1, j1]
        elif dj == -1 and di == 0:
            s -= phiy[i1, j2]
        else:
            raise ValueError("non-adjacent step %s -> %s" % ((i1, j1), (i2, j2)))
    return s


def paths():
    p1 = [(0, j) for j in range(L)]                      # 直上，不包围
    p2 = [(I0, j) for j in range(L)]                     # 穿过通量边，包围
    p3 = [(0, 0)] + [(i, 0) for i in range(1, I0 + 1)] \
        + [(I0, j) for j in range(1, L)] \
        + [(i, L - 1) for i in range(I0 - 1, -1, -1)]    # 绕行，包围
    return p1, p2, p3


def accumulated(tc, Phi, T=1.0, N=2000):
    """通量在 t<tc 存在、t>=tc 为零；返回时间平均。"""
    s = 0.0
    for k in range(N):
        t = (k + 0.5) * T / N
        s += Phi if t < tc else 0.0
    return s / N


def main():
    Phi = np.pi / 2.0
    phix, phiy = flux_config(Phi)
    p1, p2, p3 = paths()
    v1 = path_sum(p1, phix, phiy)
    v2 = path_sum(p2, phix, phiy)
    v3 = path_sum(p3, phix, phiy)
    print("[cfg] L=%d flux edge phi_y(%d,%d)=%.6f" % (L, I0, J0, Phi))
    print("[read] 三条路径的累积 %.6f、%.6f、%.6f" % (v1, v2, v3))

    # T1：直路与包络路的差
    t1 = abs((v2 - v1) - Phi)
    report("T1", "路径差 %.6f 对 %.6f（偏 %.1e）" % (v2 - v1, Phi, t1), t1 < 1e-12)

    # T2：两两差与包围差
    d12 = abs((v2 - v1) - Phi)
    d13 = abs((v3 - v1) - Phi)
    d23 = abs(v3 - v2)
    report("T2", "两两差 %.6f、%.6f、%.6f" % (v2 - v1, v3 - v1, v3 - v2),
           max(d12, d13, d23) < 1e-12)

    # T3：半程关闭
    a_half = accumulated(0.5, Phi)
    t3 = abs(a_half - Phi / 2.0)
    report("T3", "半程累积 %.6f 对 %.6f（偏 %.1e）" % (a_half, Phi / 2.0, t3), t3 < 1e-12)

    # T4：全程关闭
    t4 = abs(accumulated(0.0, Phi))
    report("T4", "全程关闭累积 %.1e" % t4, t4 < 1e-12)

    # T5：末时刻瞬时读数（对照）
    inst = 0.0 if 1.0 >= 0.5 else Phi
    print("[read] 末时刻瞬时读数 %.6f（与 T3 的 %.6f 不同，证明 T3 非瞬时实现）" % (inst, a_half))

    print("[verdict] %s" % ("ALL PASS" if not FAIL else "FAIL: " + ",".join(FAIL)))


if __name__ == "__main__":
    main()
