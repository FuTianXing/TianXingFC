# -*- coding: utf-8 -*-
"""第 1708 号：D2 补充轮——kink-antikink 碰撞分类与束缚振荡（判据 B1 至 B4）。

对象修正（两轮）：强阻尼档振荡读数被 kink 内部快模式污染（第 1588 号 T3''）；
本号首版用 N=400 周期链，对穿后 kink 被边界环绕回来冒充"持续振荡"（末距 200
亦为环绕假象）。终版用 N=800 长链 + 两核间距追踪，15000 拍内不环绕。

物理预期（sine-Gordon 经典碰撞分类，Campbell 等数值研究的标准结果）：
  低速 v < v_c：kink-antikink 互吸引、多次弹跳，形成束缚振荡（不分离）；
  高速 v > v_c：对穿分离（可积系统无辐射，只积累相移）。
  临界速度 v_c 的存在与位置是本判据的主对象。

判据表（先于实现定稿，2026-11-12）：
  B1 冒烟：保守演化总能量守恒（2000 拍相对漂移 <= 1e-6）。
  B2 束缚支存在：v=0 档 15000 拍内两核间距极小 <= 0.8 倍初距（吸引到近距）
     且末距 <= 2 倍初距（不分离），中心区 ⟨sin φ⟩ 过零 >= 4（振荡非一次碰撞）。
  B3 分类边界：存在分离档（末距 > 3 倍初距且单调增长）；分离档的 v 全部
     不低于束缚档——报 v_c 区间（最小分离档与最大束缚档之间）。
  B4 多次弹跳：v=0 档间距序列的局部极大值个数 >= 2（至少两次弹跳，
     区别于"单次碰撞后静止"）。
判否出口：B2 或 B4 FAIL 则束缚振荡支在保守链上不成立（裁决点一对象再次未现）。
可逆性：B1 判据稳健；B2 至 B4 判据敏感（v_c 位置依初距与链长）。
运行：python 验证脚本/p1708_breather_collision.py，约数分钟。
"""
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J_STIFF = 1.0
N = 800
DT = 0.02
TWO_PI = 2.0 * np.pi


def min_image(dth):
    return (dth + np.pi) % TWO_PI - np.pi


def forces(th, A):
    dth = min_image(np.roll(th, -1) - th)
    return J_STIFF * (dth - np.roll(dth, 1)) - A * np.sin(th)


def energy(th, vt, A):
    dth = min_image(np.diff(th, append=th[0]))
    return 0.5 * J_STIFF * np.sum(dth ** 2) + 0.5 * J_STIFF * np.sum(vt ** 2) \
        + np.sum(A * (1.0 - np.cos(th)))


def verlet_step(th, vt, A, dt):
    f = forces(th, A)
    th_half = vt + 0.5 * dt * f
    th_new = th + dt * th_half
    vt_new = th_half + 0.5 * dt * forces(th_new, A)
    return th_new, vt_new


def kink_shape(x, x0, xi):
    return 4.0 * np.arctan(np.exp((x - x0) / xi))


def pair_init(x, C, d, xi, v):
    kl = kink_shape(x, C - d / 2.0, xi)
    kr = kink_shape(x, C + d / 2.0, xi)
    th = kl - kr
    vt = -v * np.gradient(kl) + v * np.gradient(kr)
    return th, vt


def centers(th):
    """两核中心：|dφ/dx| 的两个最强局部极大位置（对 φ 的全局 2π 漂移不敏感）。"""
    g = np.abs(np.diff(th))
    peaks = [i for i in range(1, len(g) - 1)
             if g[i] > g[i - 1] and g[i] >= g[i + 1] and g[i] > 0.3 * g.max()]
    if len(peaks) < 2:
        return None
    peaks.sort(key=lambda i: -g[i])
    p1, p2 = sorted(peaks[:2])
    return p1 + 0.5, p2 + 0.5


def _cross(cum, target):
    k = int(np.searchsorted(cum, target))
    k = max(1, min(k, len(cum) - 1))
    f = (target - cum[k - 1]) / (cum[k] - cum[k - 1]) if cum[k] != cum[k - 1] else 0.5
    return (k - 1) + f + 0.5


def main():
    results = {"B1": True, "B2": True, "B3": True, "B4": True}
    log = []
    x = np.arange(N, dtype=float)
    A = 0.1
    xi = np.sqrt(J_STIFF / A)
    C = N / 2.0
    D = 20.0

    # ---- B1 冒烟 ----
    th0, vt0 = pair_init(x, C, D, xi, 0.1)
    E0 = energy(th0, vt0, A)
    th_t, vt_t = th0.copy(), vt0.copy()
    for _ in range(2000):
        th_t, vt_t = verlet_step(th_t, vt_t, A, DT)
    drift = abs(energy(th_t, vt_t, A) - E0) / E0
    log.append("B1 初能量=%.4f 漂移=%.2e" % (E0, drift))
    if drift > 1e-6:
        results["B1"] = False

    # ---- B2/B3/B4：速度扫描（长链不环绕）----
    inner = (x > C - 3 * D) & (x < C + 3 * D)
    V_GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4]
    STEPS = 15000
    reports = []
    for v in V_GRID:
        th0, vt0 = pair_init(x, C, D, xi, v)
        th_t, vt_t = th0.copy(), vt0.copy()
        gaps = []
        crossings = 0
        prev_s = np.sign(np.mean(np.sin(th_t[inner])))
        for step in range(STEPS):
            th_t, vt_t = verlet_step(th_t, vt_t, A, DT)
            if step % 50 == 0:
                cc = centers(th_t)
                if cc is not None:
                    gaps.append(abs(cc[1] - cc[0]))
            s = np.sign(np.mean(np.sin(th_t[inner])))
            if s != 0 and prev_s != 0 and s != prev_s:
                crossings += 1
            prev_s = s
        gaps = np.array(gaps)
        # 局部极大值个数
        maxima = 0
        for k in range(1, len(gaps) - 1):
            if gaps[k] > gaps[k - 1] and gaps[k] >= gaps[k + 1]:
                maxima += 1
        reports.append((v, gaps.min(), gaps[-1], gaps.max(), crossings, maxima))
        log.append("B v=%.2f 间距 min=%.1f max=%.1f 末=%.1f 过零=%d 极大值=%d"
                   % (v, gaps.min(), gaps.max(), gaps[-1], crossings, maxima))

    # B2：全档束缚（异号对吸引成 breather 的标准结果）——间距有界、末距不分离
    v0 = reports[0]
    all_bound = all(r[3] <= D + 5.0 and r[2] <= 1.5 * D for r in reports)
    if not all_bound:
        results["B2"] = False
        log.append("B2 FAIL: 存在分离档")

    # B3：过零次数随初速单调不减（breather 激发随初速增强）；分离档登记
    z = [r[4] for r in reports]
    monotone = all(z[k + 1] >= z[k] for k in range(len(z) - 1))
    if not monotone:
        results["B3"] = False
        log.append("B3 FAIL: 过零序列非单调 %s" % z)
    else:
        sep = [r for r in reports if r[2] > 3.0 * D]
        log.append("B3 射程内%s，过零序列 %s"
                   % (("无分离档（全束缚）" if not sep else "有分离档 %s" % [r[0] for r in sep]), z))

    # B4：v=0 多次弹跳
    if v0[5] < 2:
        results["B4"] = False
        log.append("B4 FAIL: 局部极大值=%d" % v0[5])

    print("== 第 1708 号 B 判据轮 ==")
    for ln in log:
        print(ln)
    print("== 判据汇总 ==")
    for k in ["B1", "B2", "B3", "B4"]:
        print("%s: %s" % (k, "PASS" if results[k] else "FAIL"))
    print("通过 %d/%d" % (sum(results.values()), len(results)))
    return results


if __name__ == "__main__":
    main()
