# -*- coding: utf-8 -*-
"""第 1550 号判据脚本：三维晶格各向异性的复算与跨线一致性。

U1-U5 判三组取向的 delta 比是否由 Sigma_4/k^4 统一给出。
运行：python 验证脚本/p1550_lattice_anisotropy.py
"""
import os
import sys
import numpy as np

M = 64
FAIL = []


def report(tag, detail, ok):
    print("[%s] %-3s %s" % ("PASS" if ok else "FAIL", tag, detail))
    if not ok:
        FAIL.append(tag)


def kd2(mm, n):
    ka = 2.0 * np.pi * np.asarray(n, dtype=float) / mm
    return float(4.0 * mm * mm * np.sum(np.sin(ka / 2.0) ** 2))


def k2v(n):
    return float(np.sum((2.0 * np.pi * np.asarray(n, dtype=float)) ** 2))


def delta(mm, n):
    return abs(kd2(mm, n) - k2v(n))


def main():
    print("[cfg] M=%d" % M)
    dirs = {"100": (1, 0, 0), "111": (1, 1, 1), "500": (5, 0, 0), "340": (3, 4, 0)}
    d = {}
    for name, n in dirs.items():
        d[name] = delta(M, n)
        print("[read] n=%-4s |delta|=%.6e  |delta|/(a^2k^2/12)=%.6f"
              % (name, d[name], d[name] / ((1.0 / M) ** 2 * k2v(n) ** 2 / 12.0)))

    r100 = d["100"] / ((1.0 / M) ** 2 * k2v(dirs["100"]) ** 2 / 12.0)
    r111 = d["111"] / ((1.0 / M) ** 2 * k2v(dirs["111"]) ** 2 / 12.0)
    report("U1", "[100] 归一 %.6f（对 1 偏 %.2f%%）" % (r100, abs(r100 - 1) * 100), abs(r100 - 1) < 5e-3)
    report("U2", "[111] 归一 %.6f（对 1/3 偏 %.2f%%）" % (r111, abs(r111 / (1.0 / 3.0) - 1) * 100),
           abs(r111 / (1.0 / 3.0) - 1) < 5e-3)

    ratio3 = r100 / r111
    report("U3", "[100]/[111]=%.4f（对 3 偏 %.2f%%，旧读数 2.9965）"
           % (ratio3, abs(ratio3 / 3.0 - 1) * 100), abs(ratio3 / 3.0 - 1) < 5e-3)

    ratio4 = d["500"] / d["340"]
    report("U4", "(5,0,0)/(3,4,0)=%.4f（对 625/337=%.4f 偏 %.2f%%，1503 读数 1.8655）"
           % (ratio4, 625.0 / 337.0, abs(ratio4 / (625.0 / 337.0) - 1) * 100),
           abs(ratio4 / (625.0 / 337.0) - 1) < 6e-3)

    r32 = delta(32, dirs["340"]) / delta(M, dirs["340"])
    report("U5", "a^2 标度 M=32/M=64 的 delta 比 %.4f 对 4" % r32, abs(r32 / 4.0 - 1) < 0.02)

    print("[verdict] %s" % ("ALL PASS" if not FAIL else "FAIL: " + ",".join(FAIL)))


if __name__ == "__main__":
    main()
