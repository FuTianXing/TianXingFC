# -*- coding: utf-8 -*-
"""几何平均律的体系来源：投影外积构造与 2/9 汇合读数（第 1044 号，gatto-origin 线）。

判据设计：内部草稿/判据设计-几何平均律的体系来源：投影外积构造与2-9汇合读数（第1044号）.md
GD1 外积构造：投影公式 -> v v^T 非对角元 = sqrt(m_i m_j)（几何平均 = 投影的自动内容）
GD2 两构造语言归属：份额比（sin²θ = m_d/m_s）vs 源方向（tan θ = sqrt(m_d/m_s)）
GD3 2/9 汇合读数：|V_us| 对 φ=2/9 的显著分离近邻关系 + 邻近数对照

输入与第 1035/1039 号同源；质量单位 MeV。
"""
import numpy as np

M_U, SG_U = 2.16, 0.49
M_D, SG_D = 4.67, 0.48
M_S, SG_S = 93.4, 8.6
M_C, SG_C = 1.67e3, 70.0

V_US, SG_VUS = 0.2243, 0.0005
PHI = 2.0 / 9.0            # 判据第 909/1015 号，10^-6 rad 级


def sigma_ratio(a, sa, b, sb):
    return np.sqrt((sa / a) ** 2 + (sb / b) ** 2)


def gd1():
    """GD1：外积构造恒等复核 + CKM 反演定位 + 算术平均对照。"""
    print("=" * 62)
    print("GD1  投影外积构造：几何平均 = 投影公式自动内容")
    v = np.sqrt(np.array([M_D, M_S]))       # 投影向量（两代）
    off = v[0] * v[1]                        # 外积非对角元
    worst = abs(off - np.sqrt(M_D * M_S)) / (M_D * M_S) ** 0.5
    print(f"  v = (√m_d, √m_s) = ({v[0]:.4f}, {v[1]:.4f})")
    print(f"  外积非对角元 v_d·v_s = {off:.4f}  vs √(m_d·m_s) 恒等残差 {worst:.1e}")
    ok_id = worst < 1e-3
    # CKM 反演定位
    th_c = np.arcsin(V_US)
    m_inv = (M_S - M_D) * np.tan(2 * th_c) / 2
    sig_inv = np.tan(2 * th_c) / 2 * np.sqrt(SG_S ** 2 + SG_D ** 2)
    dev = (off - m_inv) / sig_inv
    print(f"  CKM 反演 m_ds = {m_inv:.3f} ± {sig_inv:.2f} MeV")
    print(f"  外积预言 {off:.3f} MeV   偏差 {dev:+.2f}σ")
    ok_geo = abs(dev) < 1.0
    # 算术平均对照
    m_am = 0.5 * (M_D + M_S)
    dev_am = (m_am - m_inv) / m_inv * 100.0
    ok_ctrl = abs(dev_am) > 100.0
    print(f"  恒真对照（算术平均 {m_am:.2f}）：偏差 {dev_am:+.0f}% 出档 = {ok_ctrl}")
    ok = ok_id and ok_geo and ok_ctrl
    print(f"  GD1 判定：{'PASS' if ok else 'FAIL'}")
    return ok, dev


def gd2():
    """GD2：份额比构造 vs 源方向构造的语言归属对照。"""
    print("=" * 62)
    print("GD2  两构造：份额比（份额定理语言） vs 源方向（振幅语言）")
    th_c = np.arcsin(V_US)
    r = np.sqrt(M_D / M_S)
    sig_rel = sigma_ratio(M_D, SG_D, M_S, SG_S) * 100.0
    dev_share = (M_D / M_S - np.sin(th_c) ** 2) / np.sin(th_c) ** 2 * 100.0
    ns_share = dev_share / sig_rel
    tan_c = np.tan(th_c)
    dev_dir = (r - tan_c) / tan_c * 100.0
    ns_dir = dev_dir / (sig_rel / 2.0)     # 根比传播 σ(√比例) = σ(比例)/2
    ratio = abs(dev_dir / dev_share)
    print(f"  份额构造 sin²θ_C = m_d/m_s：偏差 {dev_share:+.3f}%（{ns_share:.3f}σ）")
    print(f"  源方向构造 tan θ_C = √(m_d/m_s)：偏差 {dev_dir:+.3f}%（{ns_dir:.2f}σ）")
    print(f"  偏差比 = {ratio:.1f}x   σ(m_d/m_s) = {sig_rel:.1f}%")
    ok = ratio > 3.0 and abs(ns_share) < 1.0 and abs(ns_dir) < 1.0
    verdict = "份额构造更近但不判别（8 倍精度依赖接第 1039 号 GB2）" if ok else "FAIL"
    print(f"  GD2 判定：{'PASS' if ok else 'FAIL'}  {verdict}")
    return ok, ns_share, ns_dir


def gd3():
    """GD3：|V_us| 与 φ=2/9 的汇合读数（显著分离近邻 + 邻近数对照）。"""
    print("=" * 62)
    print("GD3  汇合读数：|V_us| 与 φ = 2/9")
    dev = (V_US - PHI) / PHI * 100.0
    ns = dev / (SG_VUS / V_US * 100.0)
    th_c_deg = np.degrees(np.arcsin(V_US))
    dev_deg = (np.radians(th_c_deg) - PHI) / PHI * 100.0
    tan_c = np.tan(np.arcsin(V_US))
    dev_tan = (tan_c - PHI) / PHI * 100.0
    print(f"  |V_us| = {V_US}  vs  φ = 2/9 = {PHI:.6f}")
    print(f"  sin 口径偏差 {dev:+.3f}%（{ns:.1f}σ——显著分离但近邻）")
    print(f"  角度口径 θ_C = {th_c_deg:.3f}° vs 2/9 rad = {np.degrees(PHI):.3f}°：偏差 {dev_deg:+.2f}%")
    print(f"  tan 口径偏差 {dev_tan:+.2f}%")
    ref = 0.2
    dev_ref = (V_US - ref) / ref * 100.0
    ok_ctrl = abs(dev_ref) > 5.0
    print(f"  判别对照 0.2：偏差 {dev_ref:+.1f}% 出 5% 档 = {ok_ctrl}")
    ok = abs(dev) < 5.0 and ns > 3.0 and ok_ctrl
    print(f"  GD3 判定：{'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    print("第 1044 号 几何平均律的体系来源")
    r1, d1 = gd1()
    r2, ns_s, ns_d = gd2()
    r3 = gd3()
    print("=" * 62)
    print(f"总结：GD1 {r1} / GD2 {r2} / GD3 {r3}   "
          f"关键：外积偏差 {d1:+.2f}σ、份额构造 {ns_s:.3f}σ、"
          f"源方向 {ns_d:.2f}σ、汇合读数近邻 1% 级")
