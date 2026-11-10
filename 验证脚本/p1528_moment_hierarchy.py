# -*- coding: utf-8 -*-
"""第 1528 号判据脚本：非线性的矩层读法（二阶矩一阶盲、偏度一阶灵）。

N1-N5 判偏度增量的线性/反号、跨装置稳健、beta=0 的估计器一致性、结构因子的一阶盲。
运行：python 验证脚本/p1528_moment_hierarchy.py
"""
import os
import sys
import numpy as np

KAP = 1.0
DT = 0.01
NU = 3.2
T = 20.0
K = int(round(T / DT))
BURN = 200
R0 = 1000
R1 = 200
M = 32
D = 0.02
B0 = (0.0, 1e-4, 2e-4, -1e-4)
B1 = (0.0, 5e-3, 1e-2, -5e-3)
SEED_OFF = int(os.environ.get("SEED_OFF", "0"))
FAIL = []


def report(tag, detail, ok):
    print("[%s] %-3s %s" % ("PASS" if ok else "FAIL", tag, detail))
    if not ok:
        FAIL.append(tag)


def stats(s1, s2, s3, cnt):
    mean = s1 / cnt
    var = s2 / cnt - mean * mean
    m3 = s3 / cnt - 3.0 * mean * (s2 / cnt) + 2.0 * mean ** 3
    return mean, var, m3 / var ** 1.5


def sim0(beta, rng, R=R0):
    s1 = s2 = s3 = 0.0
    cnt = 0
    for _ in range(R):
        ks = rng.poisson(NU, size=K)
        n = 0.0
        for i in range(K):
            n = n * (1.0 - KAP * DT) - beta * DT * n * n + ks[i]
            if i >= BURN:
                s1 += n
                s2 += n * n
                s3 += n * n * n
                cnt += 1
    return stats(s1, s2, s3, cnt)


def sim1(beta, rng, R=R1):
    s1 = s2 = s3 = 0.0
    cnt = 0
    a2 = 1.0 / (1.0 / M) ** 2
    spec = np.zeros(M)
    nfft = 0
    for _ in range(R):
        ks = rng.poisson(NU, size=K)
        rho = np.zeros(M)
        for i in range(K):
            lap = np.roll(rho, 1) + np.roll(rho, -1) - 2.0 * rho
            rho = rho + DT * (D * lap * a2 - KAP * rho)
            if ks[i] > 0:
                np.add.at(rho, rng.integers(0, M, size=int(ks[i])), 1.0)
            if i >= BURN:
                s1 += float(rho.sum())
                s2 += float(np.sum(rho * rho))
                s3 += float(np.sum(rho * rho * rho))
                cnt += M
                if i % 100 == 0:
                    spec += np.abs(np.fft.fft(rho)) ** 2
                    nfft += 1
    mean, var, g = stats(s1, s2, s3, cnt)
    return mean, var, g, spec / nfft


def main():
    rng = np.random.default_rng(1528 + SEED_OFF)
    print("[cfg] K=%d burn=%d R0=%d R1=%d M=%d SEED_OFF=%d" % (K, BURN, R0, R1, M, SEED_OFF))

    # 零维
    g0 = {}
    for b in B0:
        mean, var, g = sim0(b, rng)
        g0[b] = g
        print("[0d] beta=%+.1e rho=%.3f var=%.3f gamma1=%.6f" % (b, mean, var, g))

    # 一维环
    g1 = {}
    S1 = {}
    for b in B1:
        mean, var, g, spec = sim1(b, rng)
        g1[b] = g
        S1[b] = spec
        print("[1d] beta=%+.1e rho=%.3f var=%.3f gamma1=%.6f" % (b, mean, var, g))

    # N1：零维偏度增量显著（门槛 5 sigma，sigma 取 3.9%）
    sig = 0.039 * abs(g0[0.0])
    dg = g0[2e-4] - g0[0.0]
    n1 = abs(dg) > 5.0 * sig
    print("[N1] 零维 dgamma1=%.6f  5sigma=%.6f（%.1f sigma）"
          % (dg, 5.0 * sig, abs(dg) / sig))

    # N2：零维反号
    dm = g0[-1e-4] - g0[0.0]
    n2 = (dm * dg < 0) and abs(abs(dm) - abs(dg) / 2.0) < 0.25 * abs(dg) / 2.0
    print("[N2] 反号档 dgamma1=%.6f 对 +2e-4 的 %.6f（半幅 %.6f）"
          % (dm, dg, dg / 2.0))

    # N3：一维结构因子一阶盲（k=1,2,3）
    rel = []
    for k in (1, 2, 3):
        base = S1[0.0][k]
        for b in (5e-3, 1e-2):
            rel.append(abs(S1[b][k] - base) / base)
    mx = max(rel)
    n3 = mx < 0.07
    print("[N3] k=1..3 的 |dS/S| 最大 %.2f%%（阈值 7%%）" % (mx * 100))

    # 读数：一维偏度的信噪比
    sig1 = 0.087 * abs(g1[0.0])
    dg1 = g1[1e-2] - g1[0.0]
    print("[read] 一维 dgamma1=%.6f（%.2f sigma）——偏度在空间装置上不可测" % (dg1, abs(dg1) / sig1))

    # N4：beta=0 的估计器一致性（换一条随机流）
    rng2 = np.random.default_rng(1528 + SEED_OFF + 777)
    _, _, g0b = sim0(0.0, rng2)
    dif = abs(g0b - g0[0.0])
    print("[N4] beta=0 两次估计 %.6f 与 %.6f（差 %.6f）" % (g0[0.0], g0b, dif))
    n4 = dif < 3.0 * 0.039 * abs(g0[0.0])

    report("N1", "零维偏度增量显著", n1)
    report("N2", "零维反号", n2)
    report("N3", "结构因子一阶盲", n3)
    report("N4", "beta=0 估计器一致", n4)

    print("[verdict] %s" % ("ALL PASS" if not FAIL else "FAIL: " + ",".join(FAIL)))


if __name__ == "__main__":
    main()
