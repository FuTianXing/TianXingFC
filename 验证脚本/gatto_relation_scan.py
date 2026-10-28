# -*- coding: utf-8 -*-
"""Gatto 关系家族扫描（第 1035 号，gatto-scan 线）。

判据设计：内部草稿/判据设计-Gatto关系家族扫描：成立范围与层级定位（第1035号）.md
GA1 支 1 符合度（√(m_d/m_s) vs |V_us|，多档扫描 + 不确定度传播 + 恒真对照）
GA2 家族推广（支 2 s-b、支 3 u-c 的阶梯失效 + 判别性交叉）
GA3 轻子对照（√(m_mu/m_tau)、√(m_e/m_mu) vs sin θ12，全出档）

输入与第 1019 号同源（quark_koide_review.py 的 M_POLE / M_MS2）。
纯数据对照，无格点装置；质量单位 MeV，质量比无量纲。
"""
import numpy as np

# ---- 输入口径（与 1019 号同源） -------------------------------------------
M_POLE = {"u": 2.16, "d": 4.67, "s": 93.4,
          "c": 1.67e3, "b": 5.03e3, "t": 172.57e3}
M_MS = {"u": 2.16, "d": 4.67, "s": 93.4,
        "c": 1.093e3, "b": 4.18e3, "t": None}
SIG_POLE = {"u": 0.49, "d": 0.48, "s": 8.6,
            "c": 70.0, "b": 80.0, "t": 1200.0}
M_LEP = {"e": 0.510999, "mu": 105.6583755, "tau": 1776.86}  # 968 号同源

V_US, SIG_VUS = 0.2243, 0.0005
V_CB, SIG_VCB = 0.0410, 0.0014
V_UB, SIG_VUB = 0.00357, 0.00015
SIN_T12 = 0.5505          # PMNS sin θ12
SIG_SIN_T12 = 0.0045

BANDS = (0.1, 0.5, 1.0, 5.0)   # 百分档扫描


def root_ratio(m1, m2):
    return float(np.sqrt(m1 / m2))


def band_of(dev_pct):
    """偏差落在哪个档（百分比）；超出全部档返回 None。"""
    for b in BANDS:
        if abs(dev_pct) <= b:
            return b
    return None


def ratio_of_deviation(x, ref):
    """x 偏离 ref 的倍数（>1 即偏离）。"""
    return abs(x - ref) / ref


def ga1():
    """GA1：支 1 √(m_d/m_s) vs |V_us|，多档 + σ 传播 + 恒真对照。"""
    print("=" * 62)
    print("GA1  支1：sqrt(m_d/m_s) vs |V_us|")
    g = root_ratio(M_POLE["d"], M_POLE["s"])
    dev = ratio_of_deviation(g, V_US) * 100.0
    # 不确定度传播：σ(g)/g = ½√((σd/d)² + (σs/s)²)
    sig_rel = 0.5 * np.sqrt((SIG_POLE["d"] / M_POLE["d"]) ** 2
                            + (SIG_POLE["s"] / M_POLE["s"]) ** 2) * 100.0
    n_sigma = dev / sig_rel
    print(f"  sqrt(m_d/m_s) = {g:.6f}   |V_us| = {V_US}")
    print(f"  相对偏差 = {dev:+.3f}%   （pole 与 MS 轻夸克同值 -> 零方案依赖）")
    print(f"  σ传播 = {sig_rel:.2f}%   偏差/σ = {n_sigma:.3f}")
    b = band_of(dev)
    ok_main = b is not None
    # 恒真对照：同式换 |V_cb| 必须 FAIL
    dev_cb = ratio_of_deviation(g, V_CB) * 100.0
    ok_ctrl = band_of(dev_cb) is None     # 对照须出档
    print(f"  档位 = {b}%   恒真对照 vs|V_cb| 偏差 {dev_cb:.1f}% 出档 = {ok_ctrl}")
    print(f"  GA1 判定：{'PASS' if ok_main and ok_ctrl else 'FAIL'}")
    return ok_main and ok_ctrl, g, dev, n_sigma


def ga2():
    """GA2：支 2、支 3 阶梯失效 + 判别性交叉（支 1 须不偏离）。"""
    print("=" * 62)
    print("GA2  家族推广：支2 (s-b)、支3 (u-c)")
    res = {}
    for tag, (m1p, m2p, m1m, m2m), ref in [
        ("支2 √(m_s/m_b) vs |V_cb|", ("s", "b", "s", "b"), V_CB),
        ("支3 √(m_u/m_c) vs |V_ub|", ("u", "c", "u", "c"), V_UB),
    ]:
        gp = root_ratio(M_POLE[m1p], M_POLE[m2p])
        gm = root_ratio(M_MS[m1m], M_MS[m2m])
        rp, rm = gp / ref, gm / ref
        res[tag] = (rp, rm)
        print(f"  {tag}:  pole {gp:.5f}/{ref} = {rp:.2f}x   "
              f"MS {gm:.5f} = {rm:.2f}x")
    # 支 1 方案依赖读数（dsb Q 值方向反转命题的对照面）
    d_s_pole = root_ratio(M_POLE["d"], M_POLE["s"])
    d_s_ms = root_ratio(M_MS["d"], M_MS["s"])
    print(f"  支1 方案依赖读数：pole {d_s_pole:.6f} / MS {d_s_ms:.6f} "
          f"（逐位同值 -> {d_s_pole == d_s_ms}）")
    # 判别性交叉：支 1 代入「偏离>2 倍」判据必须 FAIL
    cross_dev = d_s_pole / V_US
    cross_ok = cross_dev < 2.0
    ok = all(min(rp, rm) > 2.0 for rp, rm in res.values()) and cross_ok
    print(f"  交叉：支1 比值 {cross_dev:.3f}x <2 -> 判据在成立支上正确 FAIL = {cross_ok}")
    print(f"  GA2 判定：{'PASS' if ok else 'FAIL'}")
    return ok


def ga3():
    """GA3：轻子对照——两支均须出 5% 档。"""
    print("=" * 62)
    print("GA3  轻子对照（vs sin θ12 = %.4f）" % SIN_T12)
    g1 = root_ratio(M_LEP["mu"], M_LEP["tau"])
    g2 = root_ratio(M_LEP["e"], M_LEP["mu"])
    d1 = ratio_of_deviation(g1, SIN_T12) * 100.0
    d2 = ratio_of_deviation(g2, SIN_T12) * 100.0
    print(f"  √(m_mu/m_tau) = {g1:.5f}  偏差 {d1:.1f}%  档位 {band_of(d1)}")
    print(f"  √(m_e/m_mu)   = {g2:.5f}  偏差 {d2:.1f}%  档位 {band_of(d2)}")
    ok = band_of(d1) is None and band_of(d2) is None
    print(f"  GA3 判定：{'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    print("第 1035 号 Gatto 关系家族扫描")
    r1, g1, dev1, ns1 = ga1()
    r2 = ga2()
    r3 = ga3()
    print("=" * 62)
    print(f"总结：GA1 {r1} / GA2 {r2} / GA3 {r3}"
          f"   支1 精确读数：√(m_d/m_s)={g1:.6f} 偏差 {dev1:+.3f}%（{ns1:.3f}σ）")
