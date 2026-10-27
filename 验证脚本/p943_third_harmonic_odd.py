# -*- coding: utf-8 -*-
"""
第 943 号：表观指纹的三阶奇谱回归（判据 U4 至 U6；第 906 号下一步②）
理论期望（先于实现立）：
  扣除纯 SR 多普勒后，892 主式 τ_arr = L/[γ(v_g-w_∥)] 的 w 幂展开在三阶为
    F₃(n̂) = L·[c³(v_g⁻⁴-1) + (c/2)(1-v_g⁻²)]（v_g 谱平均口径；c = cosθ = n̂·û）。
  小 δ 极限 ∝ S₄(n̂)·(4c³-c)（4c³ 支住 v_g⁻⁴ 交叉，c 支住钟慢交叉；2026-10-28
  符号更正：钟慢支 (c/2)(1-v_g⁻²) 的 δ 展开 = -δc，原写 +c 系笔误，由精确式
  代 943 实测 vge=0.9174 复核：12×(0.411-0.094)=3.80 合实测 3.795，第 952 号
  通式复查时发现并更正），奇函数
  ——谱宇称交替第三层：一阶奇谱（899）、二阶偶谱（906）、三阶奇谱，每乘一层
  cosθ 翻一次宇称。
  谱结构：4c³-c = (8/5)P₃+(7/5)P₁，读出操作是 j=1⊕3 两支箭头，S₄(j=0⊕4)⊗
  (j=1⊕3) 的奇宇称允许集 {1,3,5,7} 全实现——比一阶（j=1,3,5）多出七瓣。
  m=0 通道：s4m0 = [3/4,0,-3/2,0,7/4]（x 幂）乘 4x³-x = [0,-1,0,4]，s4m0 全偶次
  幂乘全奇次幂得全奇次幂，Fraction 展开的偶次系数恒等零。
  奇组合（与 906 偶组合对偶）：n̂ 与 x-镜像的 [f(n̂,wc)-f(n̂_m,-wc)]/2 保留
  全部奇次项（w¹,w³）、偶次精确相消；小 w 档压 w⁵ 泄漏（906 教训：大档高阶
  压垮低阶拟合）。
判据表（判定标准前置）：
  U4（三阶 m=0 闭式，机器级）：g₃ = S₄·z(4z²+1) 的 Y₁₀/Y₃₀/Y₅₀/Y₇₀ 投影与
     Fraction 展开换算一致 < 1e-12；Fraction 偶次系数 a₀,a₂,a₄,a₆ 恒等零。
  U5（宇称交替 + 恒真面）：g₃ 的偶次谐 j=0,2,4,6,8 全 m 投影 |A| < 1e-12；
     恒真对照 = 二阶 g₂ 的偶谱投影非零（投影器非恒零，改对象即 FAIL）。
  U6（三阶系数回归，8 方向奇组合）：
     (a) 8 方向 + 8 镜像 16 次演化，w ∈ {0.02,0.035,0.05,0.065,0.08}（5 点
        deg=3 拟合留 1 残差），奇组合拟合 F₁w+F₃w³ 取三次系数 vs 解析 F₃
        相对偏差 < 5%（残差源 = w⁵ 泄漏、横向带宽交叉与谱二阶矩，见 (c)）；
     (b) 构型恒等：[100]± 互为 x-镜像，奇组合三次系数反号等值，相对差 < 0.02；
     (c) 恒真对照 = 横向带宽伪影的反向标度身份证（两轮教训：一轮线性对照
        扣除解析 SR 后非零 FAIL；二轮按 Lε(4c³-c) 方向结构/σ⁻² 标度设阈
        再 FAIL——探针扫描落定归因：伪影主项 = 波包横向带宽 ε（中心有效
        速度亏损），f₃lin ∝ ε ∝ 1/(σ²k₀²)（σ=6/k0=0.5 与 σ=4/k0=0.75 的
        ε 相同、f₃lin 逐位相同，普适函数实锤），而指纹 ∝ δ ∝ k₀²——反向
        标度不可互仿；σ≥8 混入读数层附加 σ² 型伪影（s(t) 二次项 -6.5e-5、
        f₃lin 反弹），弃用大 σ）：
        (c1) k₀ 标度 f₃lin(k₀=0.5,σ=6)/f₃lin(k₀=0.75,σ=6) = 2.25±8%
           （ε ∝ k₀⁻²；指纹反向为 0.444）；
        (c2) σ 标度 f₃lin(σ=5)/f₃lin(σ=6) = 1.44±8%（ε ∝ σ⁻²）；
        (c3) 量级分离：晶格版残差 max|f₃num-f₃th| < |f₃lin(σ=6)|
           （vge 谱平均口径吸收 ε 主项，残差为高阶交叉与谱二阶矩）。
冒烟检查：
  S1 x³ = (3/5)P₁+(2/5)P₃（Fraction 回代 x=1/2）；S2 4c³+c 恒等式抽查；
  S3 Y₇₀ 归一（proj Y₇₀² = 1）；S4 s4m0×(4x³+x) 展开回代与浮点乘积一致。
"""
import numpy as np
from fractions import Fraction as Fr
from p899_harmonic_mixing import proj, S4, Ylm_c, Ylm_s, Plm
from p892_observer_response_arrival import (
    stream_series, obs_arrival, gamma_of, L_OBS, GEO, UHAT)
from p906_second_harmonic import legendre_xpoly, poly_mul, legendre_expand, DIR8

WS5 = (0.02, 0.035, 0.05, 0.065, 0.08)
K0 = 0.75

def Y70(n):
    return np.sqrt(15.0 / (4 * np.pi)) * Plm(7, 0, n[2])

def g3(n):
    z = n[2]
    return S4(n) * z * (4.0 * z * z - 1.0)  # 2026-10-28 符号更正：钟慢支减号

def g2(n):
    z = n[2]
    return S4(n) * z * z

def smoke():
    # S1: x³ 的勒让德展开
    a = legendre_expand([Fr(0), Fr(0), Fr(0), Fr(1)])
    assert a[1] == Fr(3, 5) and a[3] == Fr(2, 5), "S1 失败: %s" % a
    assert a[0] == 0 and a[2] == 0, "S1 偶次失败"
    # S2: 4c³-c = (8/5)P₃+(7/5)P₁
    for x in (0.0, 0.3, 0.7, 1.0, -0.4):
        lhs = 4 * x**3 - x
        rhs = (8/5) * (5*x**3 - 3*x) / 2 + (7/5) * x
        assert abs(lhs - rhs) < 1e-14, "S2 失败 @ %g" % x
    # S3: Y₇₀ 归一
    assert abs(proj(lambda n: Y70(n) ** 2) - 1.0) < 1e-12, "S3 失败"
    # S4: 三阶多项式 Fraction 回代
    s4m0 = [Fr(3, 4), Fr(0), Fr(-3, 2), Fr(0), Fr(7, 4)]
    poly = poly_mul(s4m0, [Fr(0), Fr(-1), Fr(0), Fr(4)])
    coef = legendre_expand(poly)
    x = Fr(1, 2)
    lhs = sum(c * x ** i for i, c in enumerate(poly))
    rhs = sum(c * sum(b * x ** i for i, b in enumerate(legendre_xpoly(k)))
              for k, c in enumerate(coef))
    assert lhs == rhs, "S4 回代失败"
    print("[冒烟] S1-S4 全过；三阶 m=0 奇次系数（Fraction）：",
          " ".join("a%d=%s" % (k, coef[k]) for k in (1, 3, 5, 7)))
    return coef

def even_basis():
    """j=0,2,4,6,8 全 m 实谐基。"""
    out = []
    for l in (0, 2, 4, 6, 8):
        out.append(("Y%dc0" % l, lambda n, l=l: Ylm_c(l, 0, n)))
        for m in range(1, l + 1):
            out.append(("Y%dc%d" % (l, m), (lambda n, l=l, m=m: Ylm_c(l, m, n))))
            out.append(("Y%ds%d" % (l, m), (lambda n, l=l, m=m: Ylm_s(l, m, n))))
    return out

def main():
    coef = smoke()

    # ---- U4：三阶 m=0 闭式（Fraction 精确）----
    even_frac_zero = all(coef[k] == 0 for k in (0, 2, 4, 6))
    a10 = float(coef[1]) * np.sqrt(4 * np.pi / 3)
    a30 = float(coef[3]) * np.sqrt(4 * np.pi / 7)
    a50 = float(coef[5]) * np.sqrt(4 * np.pi / 11)
    a70 = float(coef[7]) * np.sqrt(4 * np.pi / 15)
    n10 = proj(lambda n: g3(n) * Ylm_c(1, 0, n))
    n30 = proj(lambda n: g3(n) * Ylm_c(3, 0, n))
    n50 = proj(lambda n: g3(n) * Ylm_c(5, 0, n))
    n70 = proj(lambda n: g3(n) * Y70(n))
    dmax = max(abs(n10-a10), abs(n30-a30), abs(n50-a50), abs(n70-a70))
    U4 = dmax < 1e-12 and even_frac_zero
    print("U4 三阶 m=0 闭式(Fraction): A10=%.13f(%.13f) A30=%.13f(%.13f) "
          "A50=%.13f(%.13f) A70=%.13f(%.13f) 最大差 %.2e 偶次恒零 %s -> %s"
          % (n10, a10, n30, a30, n50, a50, n70, a70, dmax,
             even_frac_zero, "PASS" if U4 else "FAIL"))

    # ---- U5：偶谱消失 + 恒真对照 ----
    max_even = max(abs(proj(lambda n, fn=fn: g3(n) * fn(n))) for _, fn in even_basis())
    even2 = max(abs(proj(lambda n, l=l: g2(n) * Ylm_c(l, 0, n)))
                for l in (0, 2, 4, 6))
    U5 = max_even < 1e-12 and even2 > 0.05
    print("U5 宇称交替: 三阶偶谱 max|A|=%.2e | 恒真对照(二阶偶谱)=%.4f -> %s"
          % (max_even, even2, "PASS" if U5 else "FAIL"))

    # ---- U6：奇组合三阶系数（16 演化：8 方向 + 8 镜像）----
    series = {}
    for gname, nhat in DIR8.items():
        for tag, nh in ((gname, nhat),
                        (gname + "|m", np.array([-nhat[0], nhat[1], nhat[2]]))):
            s, nrm, vge = stream_series(K0, nh)
            assert max(abs(nrm - 1.0)) < 1e-12
            series[tag] = (s, vge)
    res = []
    odd_store = {}
    for gname in DIR8:
        cth = float(np.dot(UHAT, DIR8[gname]))
        s1, vge = series[gname]
        s2, _ = series[gname + "|m"]
        t01 = obs_arrival(s1, L_OBS, 0.0)
        t02 = obs_arrival(s2, L_OBS, 0.0)
        odd = []
        for w in WS5:
            f1 = obs_arrival(s1, L_OBS, w * cth) / gamma_of(w) - t01 \
                - (L_OBS / (gamma_of(w) * (1 - w * cth)) - L_OBS)
            f2_ = obs_arrival(s2, L_OBS, -w * cth) / gamma_of(w) - t02 \
                - (L_OBS / (gamma_of(w) * (1 + w * cth)) - L_OBS)
            odd.append((f1 - f2_) / 2)
        cfit = np.polyfit(WS5, odd, 3)  # [w³, w², w¹, w⁰]
        f3_num = cfit[0]
        f3_th = L_OBS * (cth**3 * (1.0/vge**4 - 1.0)
                         + (cth / 2.0) * (1.0 - 1.0/vge**2))
        res.append((gname, cth, f3_num, f3_th))
        odd_store[gname] = (np.array(odd), cfit)
        print("  U6 %s: c=%+.4f F3=%+.6f th=%+.6f 相对 %+.4f"
              % (gname, cth, f3_num, f3_th, f3_num/f3_th - 1.0))
    d = {r[0]: r for r in res}
    eq = abs(d["[100]+"][2] + d["[100]-"][2]) / (abs(d["[100]+"][2]) + abs(d["[100]-"][2]))
    ok_all = all(abs(r[2]/r[3] - 1.0) < 0.05 for r in res)

    # 恒真对照：横向带宽伪影的反向标度身份证（指纹 ∝ k₀²，伪影 ∝ k₀⁻²）
    def f3_lin_read(k0, sigma):
        s, _, _ = stream_series(k0, DIR8["[100]+"], sigma=sigma, disp="lin")
        t0 = obs_arrival(s, L_OBS, 0.0)
        odd = [obs_arrival(s, L_OBS, w) / gamma_of(w) - t0
               - (L_OBS / (gamma_of(w) * (1 - w)) - L_OBS) for w in WS5]
        cfit = np.polyfit(WS5, odd, 3)
        return float(cfit[0]), np.array(odd), cfit
    f3_lp, odd_lp, cfit_lp = f3_lin_read(0.75, 6.0)
    f3_lk05, _, _ = f3_lin_read(0.5, 6.0)
    f3_ls5, _, _ = f3_lin_read(0.75, 5.0)
    c1_ok = abs(f3_lk05 / f3_lp / 2.25 - 1.0) < 0.08
    c2_ok = abs(f3_ls5 / f3_lp / 1.44 - 1.0) < 0.08
    # (c3) 量级分离：晶格残差被 vge 口径压到全额伪影以下
    max_resid = max(abs(r[2] - r[3]) for r in res)
    c3_ok = max_resid < abs(f3_lp)

    U6 = ok_all and eq < 0.02 and c1_ok and c2_ok and c3_ok
    print("U6 奇组合三阶系数：全 8 方向 <5%% %s | [100]± 反号等值差 %.4f %s"
          % ("PASS" if ok_all else "FAIL", eq, "PASS" if eq < 0.02 else "FAIL"))
    print("U6 恒真对照(反向标度身份证): (c1) k0 标度 %.4f（期望 2.25）%s | "
          "(c2) sigma 标度 %.4f（期望 1.44）%s | (c3) max残差 %.3f < 全额伪影 %.3f %s"
          % (f3_lk05 / f3_lp, "PASS" if c1_ok else "FAIL",
             f3_ls5 / f3_lp, "PASS" if c2_ok else "FAIL",
             max_resid, abs(f3_lp), "PASS" if c3_ok else "FAIL"))

    print("\n==== 判据表（第 943 号）====")
    V = {"U4": U4, "U5": U5, "U6": U6}
    for k, v in V.items():
        print("%s -> %s" % (k, "PASS" if v else "FAIL"))

    # ---- 出图（三面板）----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    ls = (1, 3, 5, 7)
    vals_num = [n10, n30, n50, n70]
    vals_th = [a10, a30, a50, a70]
    wdt = 0.35
    ax.bar([i - wdt/2 for i in ls], vals_num, wdt, label="数值投影")
    ax.bar([i + wdt/2 for i in ls], vals_th, wdt, label="Fraction 闭式")
    ax.set_xlabel("球谐次数 $j$")
    ax.set_ylabel("$A_{j0}$")
    ax.set_title("(a) 三阶指纹只含奇次谐，$j=7$ 出现（CG 允许集全实现）")
    ax.legend()
    ax = axes[1]
    names = [r[0] for r in res]
    rel = [r[2]/r[3] - 1.0 for r in res]
    ax.bar(range(len(names)), [100 * v for v in rel])
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, fontsize=8)
    ax.set_ylabel("相对偏差（%）")
    ax.set_title("(b) 8 方向奇组合三次系数 vs 解析 $F_3$")
    ax = axes[2]
    wgrid = np.linspace(0.015, 0.085, 100)
    odd_a, cfit_a = odd_store["[100]+"]
    ax.plot(WS5, odd_a, "o", label="奇组合读数 [100]+")
    ax.plot(wgrid, np.polyval(cfit_a, wgrid), "--", label="三次拟合（$F_1w+F_3w^3$）")
    ax.plot(wgrid, f3_lp * wgrid**3, "-", lw=1.2, color="green",
            label="线性对照三次项（伪影，$|F_3^{lin}|w^3$ 近零）")
    ax.set_xlabel("$w$")
    ax.set_ylabel("扣除 SR 后的奇组合（拍）")
    ax.set_title("(c) 奇组合的 $w$ 依赖：一阶主导、三次项弯尾")
    ax.legend()
    plt.tight_layout()
    plt.savefig("images/third_harmonic_943.png", dpi=150)
    print("[图] images/third_harmonic_943.png 已生成")
    np.save("_tools/_r943_summary.npy",
            np.array([V, res], dtype=object), allow_pickle=True)

if __name__ == "__main__":
    main()
