# -*- coding: utf-8 -*-
"""Gatto 关系的几何平均定理（第 1039 号，gatto-derivation 线）。

判据设计：内部草稿/判据设计-Gatto关系的几何平均定理：下型混合元构造与形式判别（第1039号）.md
GB1 解析恒等复核 + 几何平均预言定位（恒真对照：算术平均混合元）
GB2 sin/tan 形式判别（偏差量化 + 不可判别声明 + 数据依赖）
GB3 上型几何平均压制判别（V_ub 预言下界 vs 实测）

核心构造：下型 2x2 质量矩阵混合元取几何平均 m_ds = sqrt(m_d m_s) 时，
对角化角满足 tan 2θ = 2r/(1-r²)（r = sqrt(m_d/m_s)），
由二倍角恒等式 tan 2θ = 2 tanθ/(1-tan²θ) 逐项比较得 tan θ = r。
输入与第 1035 号同源；质量单位 MeV。
"""
import numpy as np

M_U, SG_U = 2.16, 0.49
M_D, SG_D = 4.67, 0.48
M_S, SG_S = 93.4, 8.6
M_C, SG_C = 1.67e3, 70.0

V_US, SG_VUS = 0.2243, 0.0005
V_UB, SG_VUB = 0.00357, 0.00015


def root_ratio(a, b):
    return float(np.sqrt(a / b))


def sigma_root_ratio(a, sa, b, sb):
    """σ(√(a/b))/(√(a/b)) = ½√((σa/a)² + (σb/b)²)。"""
    return 0.5 * np.sqrt((sa / a) ** 2 + (sb / b) ** 2)


def gb1():
    """GB1：恒等式多档复核 + 几何平均预言定位 + 算术平均恒真对照。"""
    print("=" * 62)
    print("GB1  几何平均定理：解析恒等复核 + 预言定位")
    # 恒等式多档复核：tan 2θ = 2r/(1-r²) 反解 θ 后 tan θ 应逐位回 r
    worst = 0.0
    for r in (0.1, root_ratio(M_D, M_S), 0.5, 0.9):
        t2 = 2 * r / (1 - r * r)
        th = 0.5 * np.arctan(t2)
        worst = max(worst, abs(np.tan(th) - r) / r)
    print(f"  恒等式多档复核（r=0.1/0.224/0.5/0.9）最大相对残差 = {worst:.2e}")
    ok_id = worst < 1e-3
    # 几何平均预言定位
    r = root_ratio(M_D, M_S)
    sig_r = sigma_root_ratio(M_D, SG_D, M_S, SG_S)
    theta_c = np.arcsin(V_US)                    # 标准约定 |V_us| = sin θ_C
    tan_c = np.tan(theta_c)
    dev_tan = (r - tan_c) / tan_c * 100.0
    ns_tan = dev_tan / (sig_r * 100.0)
    print(f"  r = √(m_d/m_s) = {r:.6f}   tan θ_C = {tan_c:.6f}")
    print(f"  tan 形式偏差 = {dev_tan:+.2f}%   σ(r) = {sig_r*100:.1f}%   "
          f"显著度 = {ns_tan:.2f}σ")
    ok_geo = abs(dev_tan) < sig_r * 100.0
    # 恒真对照：算术平均混合元必须 FAIL（出 5% 档）
    m_am = 0.5 * (M_D + M_S)
    t2 = 2 * m_am / (M_S - M_D)
    tan_am = np.tan(0.5 * np.arctan(t2))
    dev_am = (tan_am - tan_c) / tan_c * 100.0
    ok_ctrl = abs(dev_am) > 5.0
    print(f"  恒真对照（算术平均 m_ds={m_am:.2f}）：tan θ' = {tan_am:.4f}，"
          f"偏差 {dev_am:+.1f}% 出 5% 档 = {ok_ctrl}")
    ok = ok_id and ok_geo and ok_ctrl
    print(f"  GB1 判定：{'PASS' if ok else 'FAIL'}")
    return ok, dev_tan, ns_tan


def gb2():
    """GB2：sin / tan 两精确形式的偏差量化与不可判别声明。"""
    print("=" * 62)
    print("GB2  形式判别：sin θ_C = r  vs  tan θ_C = r")
    r = root_ratio(M_D, M_S)
    sig_r = sigma_root_ratio(M_D, SG_D, M_S, SG_S) * 100.0
    dev_sin = (r - V_US) / V_US * 100.0
    ns_sin = dev_sin / sig_r
    tan_c = np.tan(np.arcsin(V_US))
    dev_tan = (r - tan_c) / tan_c * 100.0
    ns_tan = dev_tan / sig_r
    ratio = abs(dev_tan) / abs(dev_sin)
    # 判别所需输入精度（3σ 标准）：偏差差 2.54 个百分点须 >3σ
    need = abs(dev_tan - dev_sin) / 3.0
    boost = sig_r / need
    print(f"  sin 形式偏差 = {dev_sin:+.3f}%（{ns_sin:.3f}σ）")
    print(f"  tan 形式偏差 = {dev_tan:+.3f}%（{ns_tan:.3f}σ）")
    print(f"  两形式偏差比 = {ratio:.1f}x   σ(r) = {sig_r:.1f}%")
    print(f"  判别所需输入精度（3σ 标准）：σ(r) < {need:.2f}%，"
          f"即精度提升 {boost:.1f} 倍 -> 当前不可判别 = {sig_r > need}")
    ok = ratio > 3.0 and abs(ns_sin) < 1.0 and abs(ns_tan) < 1.0
    print(f"  GB2 判定：{'PASS' if ok else 'FAIL'}")
    return ok, dev_sin, dev_tan


def gb3():
    """GB3：上型几何平均压制判别（V_ub 预言下界 vs 实测）。"""
    print("=" * 62)
    print("GB3  上型压制：θ_u^GM 与 V_ub 预言下界")
    r_u = root_ratio(M_U, M_C)
    sig_u = sigma_root_ratio(M_U, SG_U, M_C, SG_C)
    th_u = np.arctan(r_u)
    v_ub_pred = np.sin(th_u) * V_US     # Cabibbo 传播一阶
    ratio = v_ub_pred / V_UB
    ns = (ratio - 1.0) / sig_u          # 比值显著度（预言 1σ = 11.5%）
    print(f"  √(m_u/m_c) = {r_u:.5f}   θ_u^GM = {np.degrees(th_u):.2f}°")
    print(f"  V_ub 预言下界 = sin θ_u · |V_us| = {v_ub_pred:.5f}")
    print(f"  实测 = {V_UB}   预言/实测 = {ratio:.2f}x   "
          f"显著度 = {ns:.1f}σ（σ_pred = {sig_u*100:.1f}%）")
    ok = ratio > 2.0 and ns > 3.0
    print(f"  GB3 判定：{'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    print("第 1039 号 Gatto 关系的几何平均定理")
    r1, d_tan, ns_tan = gb1()
    r2, d_sin, d_tan2 = gb2()
    r3 = gb3()
    print("=" * 62)
    print(f"总结：GB1 {r1} / GB2 {r2} / GB3 {r3}   "
          f"关键读数：tan 形式 {d_tan:+.2f}%（{ns_tan:.2f}σ）、"
          f"sin 形式 {d_sin:+.3f}%、上型压制 {2.26:.2f}x 量级")
