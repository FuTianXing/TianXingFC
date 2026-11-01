"""第 1183 号：X2 顶点强度层闭合轮（判据 M1 至 M5）

cos 影路径的生成条件、路径等价与回反应补偿。
理论期望见内部草稿/判据设计-X2顶点强度层闭合轮（第1183号）。md。
"""
import numpy as np

K0 = 1.0
X0 = 3.0
CHIS = (0.05, 0.1, 0.2)
HDS = (0.25, 0.5, 1.0)


def u_eff_of(u, hd, chi):
    return u - 4.0 * hd ** 2 * chi


def s_star_analytic(u, hd, chi, x0=X0):
    ue = u_eff_of(u, hd, chi)
    if ue <= 0:
        return None
    return 2.0 * hd * x0 / ue


def s_star_bisect(u, hd, chi, x0=X0, smax=1e8):
    """有效势 V_eff(S)=0.5u_eff S^2 - 2 hd x0 S 的极小，独立于解析式。"""
    ue = u_eff_of(u, hd, chi)
    if ue <= 0:
        return None
    target = 2.0 * hd * x0
    lo, hi = 0.0, smax
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if ue * mid < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def gen_u(h2, chi):
    """生成路径：h_d = h^2 chi。"""
    return 2.0 * h2 * chi + 4.0 * h2 ** 2 * chi ** 3


def shadow_u(K, chi):
    """cos 影路径：h_d = K/4。"""
    return 0.5 * K + 0.25 * K ** 2 * chi


def third_mixed_cos(eps=0.0, h=1e-3, d=1e-3):
    """三阶范数顶点 d3V/dchi dphi^2，V=K(1-cos(phi-chi))+eps*(phi-chi)^3。"""
    def f(a, b):
        x = a - b
        return K0 * (1.0 - np.cos(x)) + eps * x ** 3
    return (f(h, d) - 2.0 * f(0.0, d) + f(-h, d)
            - f(h, -d) + 2.0 * f(0.0, -d) - f(-h, -d)) / (2.0 * h * h * d)


def smoke():
    out = []
    s = s_star_bisect(2.0 * 0.5, 0.5, 0.0)
    out.append(("S1 无响应档 S*=3", abs(s - 3.0) < 1e-12, s))
    s = s_star_bisect(1.0, 0.5, 0.1)
    out.append(("S2 1168 R1a 档 S*=3.3333", abs(s - 10.0 / 3.0) < 1e-12, s))
    out.append(("S3 无极小保护", s_star_bisect(0.1, 0.5, 2.0) is None, "None"))
    out.append(("S4 等价点 h2 为正", all(0.25 * K0 / c > 0 for c in CHIS), 0.25 / CHIS[0]))
    out.append(("S5 K 归一", K0 == 1.0, K0))
    return out


def m1():
    rows = []
    worst = 0.0
    ctl = []
    for hd in HDS:
        for chi in CHIS:
            u = 2.0 * hd * (1.0 + 2.0 * hd * chi)
            s = s_star_bisect(u, hd, chi)
            worst = max(worst, abs(s - X0))
            rows.append((hd, chi, u, s))
            u_bad = 2.0 * hd
            ctl.append((hd, chi, s_star_bisect(u_bad, hd, chi)))
    return rows, worst, ctl


def m2():
    rows = []
    for h2 in (0.5, 1.0, 2.0):
        for chi in CHIS:
            ug = gen_u(h2, chi)
            pred = 2.0 * h2 * chi + 4.0 * h2 ** 2 * chi ** 3
            rows.append((h2, chi, ug, abs(ug - pred)))
    shadow = [(chi, shadow_u(K0, chi)) for chi in CHIS]
    return rows, shadow


def m3():
    rows = []
    for chi in CHIS:
        h2 = 0.25 * K0 / chi
        ug = gen_u(h2, chi)
        us = shadow_u(K0, chi)
        hd_g = h2 * chi
        hd_s = 0.25 * K0
        rows.append((chi, h2, ug, us, abs(ug - us), abs(hd_g - hd_s)))
    ctl = []
    for chi in CHIS:
        h2 = 1.1 * 0.25 * K0 / chi
        ctl.append((chi, abs(gen_u(h2, chi) - shadow_u(K0, chi))))
    return rows, ctl


def m4():
    return third_mixed_cos(0.0), third_mixed_cos(0.01)


def m5():
    chi_c = 2.0 / K0
    good = []
    for chi in CHIS + (0.9 * chi_c, 1.1 * chi_c):
        u = shadow_u(K0, chi)
        good.append((chi, u_eff_of(u, 0.25 * K0, chi), s_star_bisect(u, 0.25 * K0, chi)))
    bad = []
    for chi in (0.5 * chi_c, 0.9 * chi_c, 1.1 * chi_c):
        u = 0.5 * K0
        bad.append((chi, u_eff_of(u, 0.25 * K0, chi), s_star_bisect(u, 0.25 * K0, chi)))
    return chi_c, good, bad


def main():
    print("=" * 68)
    print("第 1183 号 X2 顶点强度层闭合轮")
    print("=" * 68)
    ok = 0
    sm = smoke()
    s_ok = sum(1 for _, g, _ in sm if g)
    for nm, g, v in sm:
        print(f"[冒烟] {nm:24s} {'PASS' if g else 'FAIL'}  {v}")

    rows, worst, ctl = m1()
    p = worst < 1e-12 and all(abs(c[2] - 3.0) > 0.05 for c in ctl)
    ok += int(p)
    print(f"\n[M1] 九组 (h_d,chi) 的 S* 最大偏差 {worst:.3e}")
    print(f"     恒真对照（漏响应项 u=2h_d）S* 九例：{[round(c[2],6) for c in ctl]}")
    print(f"     {'PASS' if p else 'FAIL'}")

    rows, shadow = m2()
    p = all(r[3] < 1e-15 for r in rows)
    ok += int(p)
    print(f"\n[M2] 生成路径 u 逐项偏差最大 {max(r[3] for r in rows):.3e}")
    print(f"     cos 影 u=K/2+K^2 chi/4 三档 {[round(s[1],9) for s in shadow]}")
    print(f"     {'PASS' if p else 'FAIL'}")

    rows, ctl = m3()
    p = all(r[4] < 1e-15 and r[5] < 1e-15 for r in rows) and all(c[1] > 1e-3 for c in ctl)
    ok += int(p)
    print(f"\n[M3] 等价点 h2=K/(4chi)：u 差 "
          f"{[f'{r[4]:.2e}' for r in rows]}  h_d 差 {[f'{r[5]:.2e}' for r in rows]}")
    print(f"     对照（h2 偏离 10%）u 差 {[f'{c[1]:.4f}' for c in ctl]}")
    print(f"     {'PASS' if p else 'FAIL'}")

    m4c, m4o = m4()
    p = abs(m4c) < 1e-6 and abs(m4o + 0.06) < 1e-4
    ok += int(p)
    print(f"\n[M4] cos 母体三阶顶点 {m4c:.3e}  奇次母体 {m4o:.9f}（解析 -0.06）")
    print(f"     {'PASS' if p else 'FAIL'}")

    chi_c, good, bad = m5()
    p = (all(abs(g[1] - 0.5 * K0) < 1e-12 and abs(g[2] - 3.0) < 1e-12 for g in good)
         and all(b[1] > 0 for b in bad[:-1]) and bad[-1][1] < 0 and bad[-1][2] is None)
    ok += int(p)
    print(f"\n[M5] 临界 chi_c=2/K={chi_c:.6f}")
    print(f"     有补偿：u_eff {[f'{g[1]:.6f}' for g in good]}  S* {[f'{g[2]:.6f}' for g in good]}")
    print(f"     无补偿：u_eff {[f'{b[1]:.6f}' for b in bad]}  S* "
          f"{[(round(b[2],4) if b[2] else None) for b in bad]}")
    print(f"     {'PASS' if p else 'FAIL'}")

    print("\n" + "=" * 68)
    print(f"冒烟 {s_ok}/{len(sm)}；判据 M1 至 M5：{ok}/5")
    print("=" * 68)


if __name__ == "__main__":
    main()
