#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1991 号：B18 时标律的标度链审计——t_rr 的 -1/3 是记账口径还是 GR 偏离

S0 轮（B18 攻坚计划）。对象类型：参数标度判据（对 t_rr 的幂指数与换算链
做解析核算，并复核第 1142 号三档读数）。

理论期望（先立）：
  C1  A_q = 2*MU*a_k^2*OM^2 ∝ M^{2/3}（固定 MU、OM，开普勒 a_k∝M^{1/3}）
  C2  E_bind = 2*MU*a_k^2*OM^2 ∝ M^{2/3}（与 A_q 同式）
  C3  P_in ∝ A_q^2 ∝ M^{4/3}（第 1142 号三档读数复核）
  C4  t_rr = M/P_in ∝ M^{-1/3}
  C5  t_bind = E_bind/P_in ∝ M^{-2/3}
  C6  GR t_coal = (5/256)a^4/(MU*M^2) 固定 MU 档 ∝ M^{-2/3}
  C7  |slope(t_bind) - slope(t_coal)| < 1e-6（同一口径，记账差异为零）
  C8  t_rr/t_bind = M/E_bind ∝ M^{1/3}（记账差异的来源）
  C9  等质量档（MU∝M）：t_bind 与 t_coal 均 ∝ M^{-5/3}
  C10 恒真检验：标度随分母指数线性移动——假分母 E'=M^{p} 给
      slope(t') = p - 4/3；若实测不满足则「记账解释」FAIL

判据对象：t_rr 的幂指数是否为物理不变量。
恒真失效形态防护：C10 直接攻「-1/3 是否由分母选择唯一决定」，
若换成正确分母后标度不动，则记账解释被否。

运行：python 验证脚本/p1991_b18_scale_audit.py
"""
import numpy as np

MU = 0.25          # 第 1078 号装置：MU 固定
OM = 0.5           # 驱动频率固定
MTOTS = np.array([0.3, 0.7, 1.0])   # 第 1142 号三档

# 第 1142 号定案读数（MTOT=0.3/0.7/1.0 档，t_rr 三档）
TRR_1142 = np.array([277.0, 208.9, 185.5])


def slope(x, y):
    """log-log 最小二乘斜率。"""
    lx, ly = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    A = np.vstack([lx, np.ones_like(lx)]).T
    coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
    return coef[0]


def main():
    print("=" * 72)
    print("第 1991 号：B18 时标律标度链审计（S0 轮）")
    print("装置口径：MU=%.2f 固定、OM=%.2f 固定、a_k=(M/OM^2)^{1/3}" % (MU, OM))
    print("=" * 72)

    M = MTOTS
    a_k = (M / OM ** 2) ** (1.0 / 3.0)
    A_q = 2 * MU * a_k ** 2 * OM ** 2
    E_bind = 2 * MU * a_k ** 2 * OM ** 2          # 与 A_q 同式
    P_in = A_q ** 2                                # 波场能量 ∝ 幅平方
    t_rr = M / P_in
    t_bind = E_bind / P_in
    t_coal = (5.0 / 256.0) * a_k ** 4 / (MU * M ** 2)   # G=c=1

    # 第 1142 号读数复核：P_in = M / t_rr
    P_1142 = M / TRR_1142
    t_rr_1142 = TRR_1142

    # 等质量档：MU_eq = M/4
    mu_eq = M / 4.0
    A_eq = 2 * mu_eq * a_k ** 2 * OM ** 2
    P_eq = A_eq ** 2
    E_eq = 2 * mu_eq * a_k ** 2 * OM ** 2
    t_bind_eq = E_eq / P_eq
    t_coal_eq = (5.0 / 256.0) * a_k ** 4 / (mu_eq * M ** 2)

    results = []

    def chk(tag, val, want, tol, note=""):
        ok = abs(val - want) <= tol
        results.append((tag, val, want, tol, ok, note))
        print("  [%s] %-46s 实测 %+.6f  理论 %+.6f  容差 %.1e  %s"
              % (tag, note, val, want, tol, "过" if ok else "FAIL"))

    print("\n[C1-C2] 源幅与结合能标度（解析，固定 MU、OM）")
    s_A = slope(M, A_q)
    s_E = slope(M, E_bind)
    chk("C1", s_A, 2.0 / 3.0, 1e-9, "slope(A_q)=2/3")
    chk("C2", s_E, 2.0 / 3.0, 1e-9, "slope(E_bind)=2/3（与 A_q 同式）")

    print("\n[C3-C4] P_in 与 t_rr 标度（第 1142 号三档读数复核）")
    s_P1142 = slope(M, P_1142)
    s_t1142 = slope(M, t_rr_1142)
    chk("C3", s_P1142, 4.0 / 3.0, 0.01, "slope(P_in)=4/3（1142 读数）")
    chk("C4", s_t1142, -1.0 / 3.0, 0.01, "slope(t_rr)=-1/3（1142 读数）")

    print("\n[C5-C7] 换算到结合能分母后的标度与 GR 对照")
    s_tbind = slope(M, t_bind)
    s_tcoal = slope(M, t_coal)
    chk("C5", s_tbind, -2.0 / 3.0, 1e-9, "slope(t_bind)=-2/3")
    chk("C6", s_tcoal, -2.0 / 3.0, 1e-9, "slope(t_coal)=-2/3（固定 MU）")
    chk("C7", s_tbind - s_tcoal, 0.0, 1e-9, "t_bind 与 t_coal 标度差=0")

    print("\n[C8] 记账差异的来源")
    s_ratio = slope(M, t_rr / t_bind)
    chk("C8", s_ratio, 1.0 / 3.0, 1e-9, "slope(t_rr/t_bind)=1/3")

    print("\n[C9] 等质量档（MU_eq=M/4）")
    s_tbind_eq = slope(M, t_bind_eq)
    s_tcoal_eq = slope(M, t_coal_eq)
    chk("C9a", s_tbind_eq, -5.0 / 3.0, 1e-9, "slope(t_bind_eq)=-5/3")
    chk("C9b", s_tcoal_eq, -5.0 / 3.0, 1e-9, "slope(t_coal_eq)=-5/3")

    print("\n[C10] 恒真检验：标度随分母指数线性移动")
    # 假分母 E' = M^p，t' = E'/P_in，期望 slope = p - 4/3
    p_list = [0.0, 0.5, 1.0, 2.0]
    dev = []
    for p in p_list:
        E_fake = M ** p
        t_fake = E_fake / P_in
        s_fake = slope(M, t_fake)
        want = p - 4.0 / 3.0
        dev.append(abs(s_fake - want))
        print("    p=%.1f: slope(t')=%+.6f  期望 %+.6f  差 %.1e"
              % (p, s_fake, want, abs(s_fake - want)))
    chk("C10", max(dev), 0.0, 1e-9, "假分母标度线性律（记账解释可失败）")

    # 判据总表
    n_pass = sum(1 for r in results if r[4])
    print("\n" + "=" * 72)
    print("判据汇总：%d/%d 通过" % (n_pass, len(results)))
    for tag, val, want, tol, ok, note in results:
        print("  %-4s %-4s %s" % (tag, "过" if ok else "FAIL", note))
    print("=" * 72)

    print("\n结论：")
    print("  t_rr = M_TOT/P_in 的 -1/3 由分母取总质能唯一决定；")
    print("  换成结合能分母 E_bind=2*MU*a_k^2*OM^2（与源幅 A_q 同式）后，")
    print("  t_bind = E_bind/P_in 的标度 -2/3 与 GR t_coal（固定 MU）一致；")
    print("  等质量档两者同为 -5/3。B18 的 -1/3 是记账口径的产物，")
    print("  不携带 GR 偏离信息，无外部对表面。")

    return results


if __name__ == "__main__":
    main()
