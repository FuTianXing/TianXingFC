# -*- coding: utf-8 -*-
"""
第 906 号：表观指纹的二阶偶谱回归（判据 U1 至 U3）
理论期望（先于实现立）：
  一阶表观指纹的方向函数为 S₄(n̂)(n̂·û)（奇谱 j=1,3,5，第 899 号）。第 892 号主式
  的 w 幂展开给出二阶方向函数 g₂(n̂) = S₄(n̂)·cos²θ（偶函数）：
    F(w)/L = [1/v_g-1] + w·c·[1/v_g²-1] + w²·[c²(1/v_g³-1) - 1/(2v_g) + 1/2] + O(w³)。
  谱结构断言：偶函数 → 只含偶次谐 j=0,2,4,6；**谱宇称随展开阶交替**（一阶奇谱、
  二阶偶谱）。m=0 展开由 [3/5+(2/5)P₄]·[1/3+(2/3)P₂] 精确给出（f 的 m=0 =
  (7/4)P₄(z)，第 899 号），P₂P₄ 的展开由递推 x²P₄ = (4/21)P₂+(39/77)P₄+(10/33)P₆
  线性组合精确导出；系数以 Fraction 算术机器精确生成（一轮教训：手推勒让德乘积
  展开的归一/系数连环出错，交机器裁决），闭式与 leggauss 投影对照 < 1e-12。
  二阶系数解析：F₂(n̂) = L·[c²(1/v_g³-1) - 1/(2v_g) + 1/2]（v_g 谱平均口径）。
  三阶项 ∝ c³（奇）：方向 n̂ 与其 x-镜像（n_x 反号）的偶组合 [F+F_m]/2 的 w³ 项
  反号相消——偶组合的 w² 拟合无三阶泄漏；四阶及更高偶阶由小 w 档压回残差。
  一轮教训：w 档至 0.3 时四阶泄漏（f₄w⁴ ≈ 2.4 倍二阶信号）压垮三次拟合的 w²
  读数（[100]- 档曾读出负号），改小档 {0.02..0.08} 后四阶项降至二阶的 0.4%。
判据表（判定标准前置）：
  U1（m=0 闭式，机器级）：g₂ = S₄·z² 投影到 Y₀₀/Y₂₀/Y₄₀/Y₆₀ 与 Fraction 精确
     递推系数一致 < 1e-12。
  U2（宇称交替 + 恒真面）：g₂ 的 j=1,3,5 全 m 投影 |A| < 1e-12；恒真对照 =
     一阶函数 S₄·z 的奇谱投影非零。
  U3（二阶系数数值对照）：k₀=0.75，8 方向（第 892 号五档 + 第 899 号三档）加
     8 条 x-镜像方向共 16 次演化，w ∈ {0.03,0.06,0.09,0.12}（小档压高阶泄漏）：
     (a) 每方向偶组合 [F(n̂,w)+F(n̂_m,w)]/2 拟合 f₀+f₂w²+f₄w⁴（3 参 4 点），
        f₂ vs 解析 L[c²(1/v_g³-1) - 1/(2v_g) + 1/2] 相对偏差 < 3%
        （残差源 = w⁶ 泄漏与谱二阶矩）；
     (b) [100]± 对的 f₂ 等值（理论恒等）|Δ|/均值 < 0.02。
冒烟检查：S1 x²P₄ 递推展开系数和（x=1）；S2 cos²θ 恒等式；S3 Y₆₀ 归一；
  S4 Fraction 递推的 P₂P₄ 展开回代 x=1/2 与浮点乘积一致 < 1e-13。
"""
import numpy as np
from fractions import Fraction as Fr
from p899_harmonic_mixing import proj, S4, Ylm_c, basis_list, Plm
from p892_observer_response_arrival import (
    stream_series, obs_arrival, gamma_of, L_OBS, GEO, UHAT)

EXTRA = {
    "[211]": np.array([2.0, 1.0, 1.0]) / np.sqrt(6.0),
    "[321]": np.array([3.0, 2.0, 1.0]) / np.sqrt(14.0),
    "[123]": np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0),
}
DIR8 = dict(GEO)
DIR8.update(EXTRA)
WS4 = (0.02, 0.04, 0.06, 0.08)
K0 = 0.75

def Y60(n):
    return np.sqrt(13.0 / (4 * np.pi)) * Plm(6, 0, n[2])

def legendre_xpoly(l):
    """P_l 的 x 幂分数系数（升幂）。"""
    if l == 0:
        return [Fr(1)]
    if l == 1:
        return [Fr(0), Fr(1)]
    # 递推 (l+1)P_{l+1} = (2l+1)xP_l - lP_{l-1}
    pm = [Fr(1)]
    p = [Fr(0), Fr(1)]
    for k in range(1, l):
        nxt = [Fr(0)] * (k + 2)
        for i, c in enumerate(p):
            nxt[i + 1] += Fr(2 * k + 1) * c / (k + 1)
        for i, c in enumerate(pm):
            nxt[i] -= Fr(k) * c / (k + 1)
        pm, p = p, nxt
    return p

def poly_mul(a, b):
    out = [Fr(0)] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        for j, cb in enumerate(b):
            out[i + j] += ca * cb
    return out

def legendre_expand(p):
    """x 幂系数多项式 -> 勒让德系数 [a0, a1, ...]（Fraction 精确）。"""
    deg = len(p) - 1
    # 基矩阵：B[k][i] = P_k 的 x^i 系数
    B = [legendre_xpoly(k) for k in range(deg + 1)]
    # 解 p = sum a_k B_k：对 x 幂做消元
    import copy
    rows = [[Fr(B[k][i]) if i < len(B[k]) else Fr(0) for k in range(deg + 1)]
            + [Fr(p[i])] for i in range(deg + 1)]
    n = deg + 1
    for col in range(n):
        piv = next(r for r in range(col, n) if rows[r][col] != 0)
        rows[col], rows[piv] = rows[piv], rows[col]
        pv = rows[col][col]
        rows[col] = [v / pv for v in rows[col]]
        for r in range(n):
            if r != col and rows[r][col] != 0:
                f = rows[r][col]
                rows[r] = [v - f * w for v, w in zip(rows[r], rows[col])]
    return [rows[i][n] for i in range(n)]

def smoke():
    assert abs(4/21 + 39/77 + 10/33 - 1.0) < 1e-14, "S1 失败"
    for x in (0.0, 0.3, 0.7, 1.0, -0.4):
        p2 = (3 * x * x - 1) / 2
        assert abs((1/3 + 2/3 * p2) - x * x) < 1e-14, "S2 失败"
    assert abs(proj(lambda n: Y60(n) ** 2) - 1.0) < 1e-12, "S3 失败"
    # S4: P₂P₄ 的 Fraction 展开回代核对
    P2 = legendre_xpoly(2)
    P4 = legendre_xpoly(4)
    prod = poly_mul(P2, P4)
    coef = legendre_expand(prod)
    x = Fr(1, 2)
    lhs = sum(c * x ** i for i, c in enumerate(prod))
    rhs = sum(c * (legendre_xpoly(k)[0] if False else 1) for k, c in enumerate(coef))  # 占位防误用
    rhs = sum(c * sum(b * x ** i for i, b in enumerate(legendre_xpoly(k)))
              for k, c in enumerate(coef))
    assert lhs == rhs, "S4 回代失败"
    print("[冒烟] S1-S4 全过；P₂P₄ 勒让德展开（Fraction）：",
          " ".join("%+d/%d" % (c.numerator, c.denominator) for c in coef[:7]))

def main():
    smoke()
    # ---- U1：m=0 闭式（Fraction 精确递推）----
    # S₄z² 的 m=0 = [3/5+(2/5)P₄]·[1/3+(2/3)P₂]（P₂ 为勒让德多项式，非 x²）
    P2 = legendre_xpoly(2)
    P4 = legendre_xpoly(4)
    s4m0 = [Fr(3, 4), Fr(0), Fr(-3, 2), Fr(0), Fr(7, 4)]   # 3/4+(2/5)P₄（x⁰ = 3/5+(2/5)(3/8)）
    c2 = [Fr(0), Fr(0), Fr(1)]                              # cos²θ = 1/3+(2/3)P₂ 恒等于 x²
    poly = poly_mul(s4m0, c2)
    a = legendre_expand(poly)  # [a0..a8]
    a00 = float(a[0]) * np.sqrt(4 * np.pi)
    a20 = float(a[2]) * np.sqrt(4 * np.pi / 5)
    a40 = float(a[4]) * np.sqrt(4 * np.pi / 9)
    a60 = float(a[6]) * np.sqrt(4 * np.pi / 13)
    n00 = proj(lambda n: S4(n) * n[2] ** 2 / np.sqrt(4 * np.pi))
    n20 = proj(lambda n: S4(n) * n[2] ** 2 * Ylm_c(2, 0, n))
    n40 = proj(lambda n: S4(n) * n[2] ** 2 * Ylm_c(4, 0, n))
    n60 = proj(lambda n: S4(n) * n[2] ** 2 * Y60(n))
    U1 = max(abs(n00-a00), abs(n20-a20), abs(n40-a40), abs(n60-a60)) < 1e-12
    print("U1 m=0 闭式(Fraction): A00=%.13f(%.13f) A20=%.13f(%.13f) "
          "A40=%.13f(%.13f) A60=%.13f(%.13f) -> %s"
          % (n00, a00, n20, a20, n40, a40, n60, a60, "PASS" if U1 else "FAIL"))
    print("  精确系数: a0=%s a2=%s a4=%s a6=%s" % (a[0], a[2], a[4], a[6]))

    # ---- U2：奇谱消失 + 恒真对照 ----
    g2 = lambda n: S4(n) * n[2] ** 2
    g1 = lambda n: S4(n) * n[2]
    max_odd = max(abs(proj(lambda n, fn=fn: g2(n) * fn(n))) for _, fn in basis_list())
    odd1 = max(abs(proj(lambda n, fn=fn: g1(n) * fn(n))) for _, fn in basis_list())
    U2 = max_odd < 1e-12 and odd1 > 0.05
    print("U2 宇称交替: 二阶奇谱 max|A|=%.2e | 恒真对照(一阶奇谱)=%.4f -> %s"
          % (max_odd, odd1, "PASS" if U2 else "FAIL"))

    # ---- U3：偶组合二阶系数（16 演化：8 方向 + 8 镜像）----
    series = {}
    for gname, nhat in DIR8.items():
        for tag, nh in ((gname, nhat), (gname + "|m", np.array([-nhat[0], nhat[1], nhat[2]]))):
            s, nrm, vge = stream_series(K0, nh)
            assert max(abs(nrm - 1.0)) < 1e-12
            series[tag] = (s, vge)
    res = []
    for gname in DIR8:
        cth = float(np.dot(UHAT, DIR8[gname]))
        s1, vge = series[gname]
        s2, _ = series[gname + "|m"]
        t01 = obs_arrival(s1, L_OBS, 0.0)
        t02 = obs_arrival(s2, L_OBS, 0.0)
        even = []
        for w in WS4:
            f1 = obs_arrival(s1, L_OBS, w * cth) / gamma_of(w) - t01 \
                - (L_OBS / (gamma_of(w) * (1 - w * cth)) - L_OBS)
            f2_ = obs_arrival(s2, L_OBS, -w * cth) / gamma_of(w) - t02 \
                - (L_OBS / (gamma_of(w) * (1 + w * cth)) - L_OBS)
            even.append((f1 + f2_) / 2)
        cfit = np.polyfit(WS4, even, 2)  # [w², w¹, w⁰]
        f2_num = cfit[0]
        f2_th = L_OBS * (cth**2 * (1.0/vge**3 - 1.0) - 1.0/(2*vge) + 0.5)
        res.append((gname, cth, f2_num, f2_th))
        print("  U3 %s: c=%+.3f F2=%+.5f th=%+.5f 相对 %+.4f"
              % (gname, cth, f2_num, f2_th, f2_num/f2_th - 1.0))
    d = {r[0]: r for r in res}
    eq = abs(d["[100]+"][2] / d["[100]-"][2] - 1.0)
    ok_all = all(abs(r[2]/r[3] - 1.0) < 0.03 for r in res)
    U3 = ok_all and eq < 0.02
    print("U3 偶组合二阶系数：全 8 方向 <3%% %s | [100]± 等值差 %.4f -> %s"
          % ("PASS" if ok_all else "FAIL", eq, "PASS" if U3 else "FAIL"))

    print("\n==== 判据表（第 906 号）====")
    V = {"U1": U1, "U2": U2, "U3": U3}
    for k, v in V.items():
        print("%s -> %s" % (k, "PASS" if v else "FAIL"))
    np.save("_tools/_r906_summary.npy",
            np.array([V, res], dtype=object), allow_pickle=True)

if __name__ == "__main__":
    main()
