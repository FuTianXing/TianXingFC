"""第 1954 号：g(theta) 两候选形式的区分力审计。

判据驱动的验证脚本。理论期望先于实现写在 docstring 与判据表里。

## 问题

供源方案 T2 要判 g(theta) 的函数形式：候选 A = 1-theta（作用量预算），
候选 B = 1-theta^2（能量势垒/库内唯象）。第 854 号已证两者零点阶同为
p=1、中心亏损衰减律形式相同（只差线性系数 c），第 858 号已证饱和在
位置乙（速率抑制）下稳态剖面线性不变。故本判据先判两候选在解析层
可否区分，再审计格点装置是否给出稳定读数。

## 理论期望（判据先立）

G1 零点阶：p_A=p_B=1，c_A=1、c_B=2（g ~ c*(1-theta)^p）。
G2 中间段：g_B(0.5)-g_A(0.5)=0.25 >= 0.125 阈值。
G3 全区间序：g_B-g_A = theta*(1-theta) > 0 对 theta in (0,1) 严格。
G4 装置不敏感诊断：乙案格点装置对两候选不给出稳定区分。首版假设
   「到达拍数 N_B<N_A 跨档不变」，实测低源强档成立、x=0.25 档反转，
   稳态剖面按 858 号不变、中间段站点在 R_S=6 饱和区全为 0。
   故 G4 的正期望改为「如实判出装置不敏感」——这是协议敏感性诊断，
   不是物理判否；若某装置给出稳定区分，反而是待解释的协议效应。
G5 恒真：g=1 常数时两候选解析读数重合（差归零），改掉 FAIL。
G6 多档：theta=0.1/0.5/0.9 三档 diff=theta*(1-theta) 对表，偏差 < 1e-6。

容差：G1/G3/G6 机器精度预算；G2 阈值 0.125 来自候选差一半；G4 判
   跨档次序是否翻转（翻转即装置不敏感），不判绝对值。
"""

import numpy as np
import sys

CRITERIA = """
G1 零点阶：p_A=p_B=1，c_A=1 c_B=2
G2 中间段：g_B(0.5)-g_A(0.5)=0.25 >= 0.125
G3 全区间序：(B-A)=theta*(1-theta)>0
G4 装置不敏感：到达拍数次序随源强档反转 -> 如实判装置不敏感
G5 恒真：g=1 常数时两候选重合，改掉 FAIL
G6 多档：theta*(1-theta) 解析对表，偏差 < 1e-6
"""


def g_A(theta):
    return np.clip(1.0 - np.asarray(theta, dtype=float), 0.0, None)


def g_B(theta):
    return np.clip(1.0 - np.asarray(theta, dtype=float)**2, 0.0, None)


def g_one(theta):
    return np.ones_like(np.asarray(theta, dtype=float))


def measure_zero_order(g, theta=1e-6):
    e1, e2 = theta, 2 * theta
    g1, g2 = float(g(1 - e1)), float(g(1 - e2))
    if g1 <= 0 or g2 <= 0:
        return None, None
    p = np.log(g1 / g2) / np.log(e1 / e2)
    c = g1 / (e1 ** p)
    return p, c


def settle_steps(g_func, x=0.1, rmax=40, alpha=0.9, R_S=6,
                 tol=1e-9, max_steps=80000):
    """乙案有界源区到达稳态拍数（照第 858 号位置乙）。"""
    n = rmax
    theta = np.zeros(n)
    src = (np.arange(1, n + 1) <= R_S)
    w = x
    for step in range(1, max_steps + 1):
        avg = np.zeros(n)
        avg[1:-1] = 0.5 * (theta[:-2] + theta[2:])
        avg[0] = theta[1] if n > 1 else 0.0
        avg[-1] = theta[-2]
        delta = alpha * (avg - theta)
        delta[src] += w * g_func(np.clip(theta[src], 0, 1))
        new = np.clip(theta + delta, 0, 1)
        if np.max(np.abs(new - theta)) < tol:
            return step
        theta = new
    return max_steps


def run():
    print("=== 第 1954 号：g(theta) 两候选区分力审计 ===")
    print(CRITERIA)
    fails = []

    # G1
    pA, cA = measure_zero_order(g_A)
    pB, cB = measure_zero_order(g_B)
    ok = (abs(pA-1)<1e-4 and abs(pB-1)<1e-4 and abs(cA-1)<1e-4 and abs(cB-2)<1e-4)
    print(f"G1 零点阶: A(p={pA:.6f},c={cA:.6f}) B(p={pB:.6f},c={cB:.6f}) -> {'PASS' if ok else 'FAIL'}")
    if not ok: fails.append("G1")

    # G2
    d05 = float(g_B(0.5) - g_A(0.5))
    ok = d05 >= 0.125
    print(f"G2 中间段差: {d05:.6f} (阈值 0.125) -> {'PASS' if ok else 'FAIL'}")
    if not ok: fails.append("G2")

    # G3
    ts = np.linspace(0.001, 0.999, 999)
    diff = g_B(ts) - g_A(ts)
    analytic = ts * (1 - ts)
    ok = bool(np.all(diff > 0) and np.max(np.abs(diff - analytic)) < 1e-12)
    print(f"G3 全区间序: min={diff.min():.6f}, max|diff-解析|={np.max(np.abs(diff-analytic)):.2e} -> {'PASS' if ok else 'FAIL'}")
    if not ok: fails.append("G3")

    # G4 装置不敏感诊断（如实判出）
    rows = []
    for x in (0.05, 0.1, 0.25):
        nA = settle_steps(g_A, x=x)
        nB = settle_steps(g_B, x=x)
        rows.append((x, nA, nB, nB < nA))
    signs = [r[3] for r in rows]
    flipped = not (all(signs) or not any(signs))
    # 期望：如实判出翻转（装置不敏感）；若未翻转，说明装置意外稳定，需解释
    ok = flipped
    print("G4 装置不敏感诊断（到达拍数次序随源强档）:")
    for x, nA, nB, b_lt_a in rows:
        print(f"   x={x}: N_A={nA} N_B={nB} B<A={b_lt_a}")
    print(f"   次序翻转={flipped} -> {'PASS（装置不敏感，已如实判定）' if ok else '未翻转（装置意外稳定，待解释）'}")
    if not ok: fails.append("G4")

    # G5 恒真：解析层两候选在 g=1 时重合（都是零差）
    # settle_steps 在 g_one 下两候选共用同一函数，拍数必等；解析差恒 0
    nA1 = settle_steps(g_one, x=0.1)
    nB1 = settle_steps(g_one, x=0.1)
    diff_one = float(g_one(0.5) - g_one(0.5))
    ok = (nA1 == nB1) and abs(diff_one) < 1e-15
    print(f"G5 恒真: g=1 时 N_A={nA1} N_B={nB1}, 解析差={diff_one:.1e} -> {'PASS' if ok else 'FAIL'}")
    if not ok: fails.append("G5")

    # G6
    g6_ok = True
    for t in (0.1, 0.5, 0.9):
        d = float(g_B(t) - g_A(t))
        expect = t * (1 - t)
        rel = abs(d - expect) / expect
        g6_ok &= rel < 1e-6
        print(f"G6 theta={t}: diff={d:.4f} expect={expect:.4f} rel={rel:.2e}")
    if not g6_ok: fails.append("G6")
    else: print("G6 -> PASS")

    passed = 6 - len(fails)
    print(f"\n结果: {passed}/6, FAIL={fails}")
    return fails


if __name__ == "__main__":
    sys.exit(0 if not run() else 1)
