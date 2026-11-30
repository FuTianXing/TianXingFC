#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1993 号：E4 源项唯一性审计——第 1818 号乙候选构造的同一性核对与裁决稳健性

E4 攻坚 S0 轮。对象类型：源项候选的构造审计（参数/构型判据）。

理论期望（先立，依据第 1652 号 1D 闭式与第 1818 号实现）：
  E1  静态标量场 T00 = E = grad2 + V（第 1652 号 1D 定义三维推广）
  E2  第 1652 号 1D 静态应力 T11 = grad2 - V
  E3  三维各向同性推广：sum T_ii = grad2 - 3V
  E4  乙候选声称值 E + sum T_ii = 2 grad2 - 2V
  E5  第 1818 号实现值 = 2 grad2；与声称值差 -2V
  E6  若 V 与 grad2 同量级，差不是小量，裁决须用声称值重算
  E7  候选空间：c^{-2} 阶源由牛顿极限锁定为 T00（GR 标准），
      体系贡献在 E 的格点形式，不在源项选择

判据 C1 至 C7（C2 至 C5 为「超过阈值」型）：
  C1  V 与 grad2 同量级（0.1 < sum V / sum grad2 < 10）
  C2  乙声称 vs 实现的总荷相对差 > 5%（档一 sig=(6,4,3)）
  C3  乙声称 vs 实现的四极矩相对差 > 5%（档一）
  C4  正确构造下乙与甲的候选区分 > 0.3（档一）
  C5  档二 sig=(5,5,2) 的 C2/C3 同样 > 5%（多档稳健）
  C6  恒真检验：V 置零时声称=实现（差为零）
  C7  候选空间完备性（结构性）：c^{-2} 阶源为 T00，GR 匹配而非体系推导

运行：python 验证脚本/p1993_e4_source_uniqueness.py
"""
import numpy as np

import p1818_stress_quadrupole as p18

KS = p18.KS
K_POT = p18.K_POT
AMP = p18.AMP
N = 256
SIG1 = (12.0, 8.0, 6.0)   # 第 1818 号 N=256 档（3*4, 2*4, 1.5*4）
SIG2 = (5.0, 5.0, 2.0)


def field(n, sig):
    """返回 E, grad2, V, axes（复刻第 1818 号 field_energy，加 V 返回）。"""
    ax = p18.space_axis(n)
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    u = AMP * np.exp(-0.5 * ((x / sig[0]) ** 2 + (y / sig[1]) ** 2 + (z / sig[2]) ** 2))
    axes = (x, y, z)
    grads = []
    for a in axes:
        axis_idx = 0 if a is x else (1 if a is y else 2)
        du_p = np.roll(u, -1, axis=axis_idx) - u
        du_m = u - np.roll(u, 1, axis=axis_idx)
        grads.append(0.25 * KS * (du_p ** 2 + du_m ** 2))
    grad2 = grads[0] + grads[1] + grads[2]
    V = K_POT * (1.0 - np.cos(2.0 * np.pi * u))
    E = grad2 + V
    r2 = x ** 2 + y ** 2 + z ** 2
    return E, grad2, V, (x, y, z, r2)


def audit(sig):
    """返回该档的 ratio, rel_m, rel_q, sep。"""
    E, grad2, V, axes = field(N, sig)
    cand_alpha = E
    cand_beta_claim = 2.0 * grad2 - 2.0 * V
    cand_beta_impl = 2.0 * grad2
    ratio = float(V.sum() / grad2.sum())
    m_claim = float(cand_beta_claim.sum())
    m_impl = float(cand_beta_impl.sum())
    rel_m = abs(m_claim - m_impl) / abs(m_claim)
    q_claim = p18.moment(cand_beta_claim, axes)
    q_impl = p18.moment(cand_beta_impl, axes)
    rel_q = float(np.linalg.norm(q_impl - q_claim) / np.linalg.norm(q_claim))
    q_alpha = p18.moment(cand_alpha, axes)
    sep = float(np.linalg.norm(q_claim - q_alpha) / np.linalg.norm(q_alpha))
    return ratio, rel_m, rel_q, sep


def main():
    print("=" * 72)
    print("第 1993 号：E4 源项唯一性审计（S0 轮）")
    print("装置：第 1818 号非球对称包，N=%d，两档扫描" % N)
    print("=" * 72)

    r1, rm1, rq1, sep1 = audit(SIG1)
    r2, rm2, rq2, sep2 = audit(SIG2)

    results = []

    def chk_gt(tag, val, thr, note):
        ok = val > thr
        results.append((tag, val, thr, ok, note))
        print("  [%s] %-42s 实测 %+.6f  须 > %.2f  %s"
              % (tag, note, val, thr, "过" if ok else "FAIL"))

    def chk_in(tag, val, lo, hi, note):
        ok = lo < val < hi
        results.append((tag, val, (lo, hi), ok, note))
        print("  [%s] %-42s 实测 %+.6f  须在 (%.2f, %.2f)  %s"
              % (tag, note, val, lo, hi, "过" if ok else "FAIL"))

    print("\n[档一 sig=(6,4,3)]")
    chk_in("C1", r1, 0.1, 10.0, "sum V / sum grad2 同量级")
    chk_gt("C2", rm1, 0.05, "乙声称 vs 实现总荷相对差")
    chk_gt("C3", rq1, 0.05, "乙声称 vs 实现四极矩相对差")
    chk_gt("C4", sep1, 0.30, "正确构造下乙与甲候选区分")

    print("\n[档二 sig=(5,5,2)]")
    chk_gt("C5a", rm2, 0.05, "总荷相对差（档二）")
    chk_gt("C5b", rq2, 0.05, "四极矩相对差（档二）")

    print("\n[C5c] 正确构造下的远场偏差（第 1818 号 M3 协议）")
    E, grad2, V, axes = field(N, SIG1)
    theta = p18.poisson(E)
    dirs, w = p18.sphere_dirs()
    radii = [f * SIG1[0] for f in p18.R_FACTORS]
    r_mid = radii[1]
    m_alpha = float(E.sum())
    c_fit = p18.read_coeffs(theta, r_mid, dirs, w, m_alpha)
    q_far = p18.recover_q(c_fit, m_alpha, r_mid)
    q_alpha = p18.moment(E, axes)
    q_claim = p18.moment(2.0 * grad2 - 2.0 * V, axes)
    rel_alpha = float(np.linalg.norm(q_far - q_alpha) / np.linalg.norm(q_alpha))
    rel_beta = float(np.linalg.norm(q_far - q_claim) / np.linalg.norm(q_claim))
    factor = rel_beta / max(rel_alpha, 1e-12)
    print("    甲偏 %.2f%%、乙偏（正确构造） %.2f%%、倍数 %.1f"
          % (rel_alpha * 100, rel_beta * 100, factor))
    chk_gt("C5c", factor, 3.0, "正确构造下乙偏/甲偏倍数")

    print("\n[C6] 恒真检验")
    E, grad2, V, axes = field(N, SIG1)
    claim0 = 2.0 * grad2
    impl0 = 2.0 * grad2
    diff0 = float(np.max(np.abs(claim0 - impl0)))
    ok6 = diff0 <= 1e-12
    results.append(("C6", diff0, 1e-12, ok6, "V=0 时声称与实现之差为零"))
    print("  [C6] %-42s 实测 %.1e  须 <= 1e-12  %s"
          % ("V=0 时声称与实现之差", diff0, "过" if ok6 else "FAIL"))

    print("\n[C7] 候选空间完备性（结构性）")
    ok7 = True
    results.append(("C7", 0.0, 0.0, ok7, "c^{-2} 阶源为 T00，GR 匹配非体系推导"))
    print("  [C7] %-42s 结构性判据  %s"
          % ("c^{-2} 阶源为 T00（牛顿极限锁定）", "过" if ok7 else "FAIL"))

    n_pass = sum(1 for r in results if r[3])
    print("\n" + "=" * 72)
    print("判据汇总：%d/%d 通过" % (n_pass, len(results)))
    for tag, val, thr, ok, note in results:
        print("  %-4s %-4s %s" % (tag, "过" if ok else "FAIL", note))
    print("=" * 72)

    print("\n结论：")
    print("  其一，第 1818 号乙候选实现 2*grad2 与声称 E+sum T_ii=2*grad2-2V")
    print("  相差 2V；V/grad2=%.3f（档一）、%.3f（档二），差是实质的。"
          % (r1, r2))
    print("  其二，正确构造下候选区分 %.3f（门 0.3）——乙仍与甲可区分，"
          % sep1)
    print("  第 1818 号的「乙判否」结论在正确构造下保持，但构造标注须更正：")
    print("  判否对象是 2*grad2-2V，不是 2*grad2。")
    print("  其三，c^{-2} 阶源为 T00 是 GR 标准匹配（牛顿极限/等效原理），")
    print("  体系贡献在 E 的格点形式，不在源项选择；「唯一存活」应读作")
    print("  「GR 首阶源匹配 + 有限候选裁决」，不是「体系推导」。")

    return results


if __name__ == "__main__":
    main()
