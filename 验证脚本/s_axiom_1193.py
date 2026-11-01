"""第 1193 号：s 微观规则的公理选择轮（判据 S1 至 S5）

三候选份额表、分辨精度与灵敏度不对称。
理论期望见内部草稿/判据设计-s微观规则的公理选择轮（第1193号）。md。
"""
import numpy as np

OMEGA_P = 1.0
TP = 2.0 * np.pi / OMEGA_P
CAND = (("A2 半周", 0.5), ("A1 满周", 1.0), ("A3 双转", 2.0))


def s_amp(gamma, tp=TP):
    return 1.0 - np.exp(-gamma * tp)


def s_energy(gamma, tp=TP):
    return 1.0 - np.exp(-2.0 * gamma * tp)


def rel_sens(gamma, tp=TP):
    x = gamma * tp
    return x * np.exp(-x) / (1.0 - np.exp(-x))


def smoke():
    out = []
    out.append(("S1 s(0)=0", abs(s_amp(0.0)) < 1e-15, s_amp(0.0)))
    out.append(("S2 s(inf)->1", abs(s_amp(1e3) - 1.0) < 1e-12, s_amp(1e3)))
    out.append(("S3 能量=幅度(2gamma)", abs(s_energy(1.0) - s_amp(2.0)) < 1e-15, s_energy(1.0)))
    out.append(("S4 tP=2pi/wP", abs(TP * OMEGA_P - 2 * np.pi) < 1e-15, TP))
    order = [s_amp(g) for _, g in CAND]
    out.append(("S5 排序 A2<A1<A3", order == sorted(order), order))
    return out


def s1():
    rows = []
    for nm, g in CAND:
        rows.append((nm, g, s_amp(g), s_energy(g)))
    return rows


def s2():
    sa = dict((nm, s_amp(g)) for nm, g in CAND)
    d12 = abs(sa["A1 满周"] - sa["A2 半周"])
    d13 = abs(sa["A1 满周"] - sa["A3 双转"])
    return d12, d12 / 2.0, d13, d13 / 2.0


def s3():
    return [(nm, rel_sens(g)) for nm, g in CAND]


def s4():
    lhs = OMEGA_P * TP
    return lhs, 2 * np.pi, abs(lhs - 2 * np.pi)


def s5():
    devs = (0.1, 0.2, 0.5)
    rows = []
    for d in devs:
        s0 = s_amp(1.0)
        s1v = s_amp(1.0 + d)
        rows.append((d, abs(s1v - s0) / s0))
    return rows


def main():
    print("=" * 68)
    print("第 1193 号 s 微观规则的公理选择轮")
    print("=" * 68)
    ok = 0
    sm = smoke()
    s_ok = sum(1 for _, g, _ in sm if g)
    for nm, g, v in sm:
        print(f"[冒烟] {nm:22s} {'PASS' if g else 'FAIL'}  {v}")

    rows = s1()
    p = (abs(rows[1][2] - 0.998132557) < 1e-9 and abs(rows[0][2] - 0.956786082) < 1e-9
         and abs(rows[2][2] - 0.999996513) < 1e-9)
    ok += int(p)
    print("\n[S1] 三候选公理与份额（幅度口径 / 能量口径）：")
    for nm, g, sa, se in rows:
        print(f"     {nm}  gamma={g:.2f}wP  s_amp={sa:.9f}  s_energy={se:.9f}")
    print(f"     {'PASS' if p else 'FAIL'}")

    d12, h12, d13, h13 = s2()
    p = abs(h12 - 0.0207) < 5e-4 and abs(h13 - 0.000932) < 5e-5
    ok += int(p)
    print(f"\n[S2] 分辨所需份额精度：A1 vs A2 差 {d12:.6f}（半差 {h12:.6f}，约 2%）")
    print(f"     A1 vs A3 差 {d13:.7f}（半差 {h13:.7f}，约 0.1%）  {'PASS' if p else 'FAIL'}")

    rows = s3()
    p = abs(rows[1][1] - 0.011755) < 1e-5 and abs(rows[0][1] - 0.141892) < 1e-5
    ok += int(p)
    print(f"\n[S3] 相对灵敏度 (ds/s)/(dgamma/gamma)：")
    for nm, v in rows:
        print(f"     {nm}  {v:.6f}")
    print(f"     {'PASS' if p else 'FAIL'}")

    lhs, rhs, dev = s4()
    p = dev < 1e-15
    ok += int(p)
    print(f"\n[S4] 满周锚点：wP*tP={lhs:.12f}  vs 2pi={rhs:.12f}  偏差 {dev:.2e}  {'PASS' if p else 'FAIL'}")

    rows = s5()
    p = all(v < 0.05 for _, v in rows)
    ok += int(p)
    print(f"\n[S5] 份额对 gamma 的响应（A1 处）：")
    for d, v in rows:
        print(f"     gamma 偏 {d*100:.0f}%  ->  s 偏 {v*100:.3f}%")
    print(f"     判语：份额是量级尺，不是精尺  {'PASS' if p else 'FAIL'}")

    print("\n" + "=" * 68)
    print(f"冒烟 {s_ok}/{len(sm)}；判据 S1 至 S5：{ok}/5")
    print("=" * 68)


if __name__ == "__main__":
    main()
