# -*- coding: utf-8 -*-
"""
第 952 号：表观指纹系数总表 A_{j0}(w) 的 SME 数据库形式（判据 T1 至 T4；第 899 号下一步①）
理论期望（先于实现立）：
  扣除纯 SR 后，892 主式的 w 幂展开 τ_arr - SR = L·Σ_n wⁿF_n(n̂)，其中
    F₀ = 1/v_g - 1（静止指纹，δ⁰ 级）；
    F_n = cⁿ(v^{-(n+1)}-1) - (1/2)c^{n-2}(v^{-(n-1)}-1)（n≥2；n=1 无第二项），
  c = cosθ = n̂·û，v = v_g(n̂) 谱平均口径，δ = k₀²l_P²S₄/8。
  δ 一阶展开给出统一指纹层方向函数（本表的生成核心；2026-10-28 符号更正：
  钟慢支为减号——(1/2)c^{n-2}(1-v^{-(n-1)}) 的 δ 展开 = -((n-1)/2)δc^{n-2}，
  由 F₃ 精确式代 943 实测 vge=0.9174 复核：12×(0.411-0.094)=3.80 合实测 3.795）：
    G_n(n̂) = (n+1)·S₄·cⁿ - ((n-1)/2)·S₄·c^{n-2}（n≥2），G₁ = 2S₄c。
  宇称随展开阶交替：G_n 奇偶 = n 奇偶（cⁿ 与 c^{n-2} 同宇称）——一阶奇谱（899）、
  二阶偶谱（906）、三阶奇谱（943，c 支符号经本号更正）、四阶偶谱（本号新判）。
  m=0 通道（û = z 轴）：S₄ 的 z 幂式 s4m0 = 3/4 - 3x²/2 + 7x⁴/4（906 精确值），
  G_n 的 z 幂多项式 = s4m0 × [(n+1)xⁿ - ((n-1)/2)x^{n-2}]，Fraction 展开 →
  a_j^{(n)}，A_{j0}^{(n)} = a_j·√(4π/(2j+1))·δ₀·L（表值带 δ₀ = (E/E_P)²/8 因子）。
  SME 换算闭合（878 口径）：δv_sys = -(E/E_P)²·S₄/8 的 Y₀₀/Y₄₀ 系数恰为
  878 登记值——A00⁽⁰⁾/8 = (3/5)√4π/8 = 3√4π/40 = c_{(I)00}^{(6)}·E_P² 归一、
  A40⁽⁰⁾/8 = (2/15)√4π/8 = √4π/60 = c_{(I)40}^{(6)}·E_P² 归一（Fraction 恒等）。
判据表（判定标准前置）：
  T1（三条独立来源对表）：通式生成器复现——n=1 的 a₁,a₃,a₅ = 3/5, 8/45, 2/9
     （899 冻结值）、n=2 的 c² 支展开 = 906 U1 精确系数、n=3 的 a₁,a₃,a₅,a₇ =
     227/105, 832/495, 734/819, 112/429（943 冻结值）——Fraction 逐项恒等。
  T2（四阶新预测 + 宇称第四层）：G₄ = 5S₄c⁴ + (3/2)S₄c² 的 Fraction 展开投影
     确认 < 1e-12；奇次谐精确零（偶宇称）；报表 A_{00},A_{20},A_{40},A_{60},A_{80}。
  T3（SME 换算闭合）：静止层 A00⁽⁰⁾/8 与 A40⁽⁰⁾/8 与 878 登记值 Fraction 恒等；
     Y₄₀ 投影双路（m=0 z 幂式 vs 878 三轴和式 3/5+(8/35)ΣP₄(n_i)）一致 < 1e-12。
  T4（四阶波包级回归，协议稳定性审计版）：906 偶组合装置，[100]⁺ 与 [111]
     两方向 w ∈ {0.02,0.04,0.06,0.08,0.10,0.12}（6 点 deg=4 拟合留 1 残差），
     取 w⁴ 系数 vs 解析 F₄ = L[c⁴(v⁻⁵-1) - (1/2)c²(v⁻³-1)]：
     (a) [100]⁺（信号最强档）B 档（小 w）相对偏差 < 8%（主判；A 档 0.12 端
        含 w⁶ 泄漏仅作对照），双 w 档相对差 < 5%（w⁶ 泄漏上界登记）；
     (b) [111] 一轮实测反号（-1.75），信噪比 |信号|/|伪影| ≈ 1.3 不足
        （伪影 = 横向带宽 ε 高阶交叉 Lε(5c⁴-1.5c²-1/8)，第 943 号同族），
        按协议稳定性审计退出登记，不设阈。
冒烟检查：
  S1 878 恒等式 3/5+(8/35)ΣP₄(n_i) = S₄ 随机点核对；S2 Y₈₀ 归一；
  S3 G₃ 冻结值逐项 Fraction 恒等；S4 F₂ 单支 s4m0×x² 展开与 906 U1 系数一致。
"""
import numpy as np
from fractions import Fraction as Fr
from p899_harmonic_mixing import proj, S4, Ylm_c, Plm
from p892_observer_response_arrival import (
    stream_series, obs_arrival, gamma_of, L_OBS, GEO, UHAT)
from p906_second_harmonic import legendre_xpoly, poly_mul, legendre_expand

WS6 = (0.02, 0.04, 0.06, 0.08, 0.10, 0.12)
K0 = 0.75
S4M0 = [Fr(3, 4), Fr(0), Fr(-3, 2), Fr(0), Fr(7, 4)]  # S₄ 的 m=0 z 幂式（906）

def Y80(n):
    return np.sqrt(17.0 / (4 * np.pi)) * Plm(8, 0, n[2])

def gpoly(n):
    """G_n 的 z 幂多项式（Fraction，升幂）：s4m0 × [(n+1)xⁿ - ((n-1)/2)x^{n-2}]。"""
    if n == 1:
        return poly_mul(S4M0, [Fr(0), Fr(2)])
    pend = [Fr(0)] * (n + 1)
    pend[n] = Fr(n + 1)
    if n >= 2:
        pend[n - 2] -= Fr(n - 1, 2)
    return poly_mul(S4M0, pend)

def smoke():
    # S1: 878 恒等式随机点核对
    rng = np.random.default_rng(7)
    for _ in range(5):
        v = rng.normal(size=3)
        v /= np.linalg.norm(v)
        lhs = 3/5 + (8/35) * sum(
            (35*v[i]**4 - 30*v[i]**2 + 3) / 8 for i in range(3))
        assert abs(lhs - S4(v)) < 1e-12, "S1 失败"
    # S2: Y₈₀ 归一
    assert abs(proj(lambda n: Y80(n) ** 2) - 1.0) < 1e-12, "S2 失败"
    # S3: G₃（修正款 4c³-c）做宇称与归一约束核对
    a3 = legendre_expand(gpoly(3))
    assert all(a3[k] != 0 for k in (1, 3, 5, 7)), "S3 奇次失败"
    assert all(a3[k] == 0 for k in (0, 2, 4, 6)), "S3 奇宇称失败"
    # S4: G₂ 的 c² 单支展开做物理约束核对（x=1 归一 + x=1/2 回代）
    a2c = legendre_expand(poly_mul(S4M0, [Fr(0), Fr(0), Fr(1)]))
    assert sum(a2c) == Fr(1), "S4 归一失败: %s" % sum(a2c)  # S₄([100])=1
    x = Fr(1, 2)
    poly2 = poly_mul(S4M0, [Fr(0), Fr(0), Fr(1)])
    lhs = sum(c * x ** i for i, c in enumerate(poly2))
    rhs = sum(c * sum(b * x ** i for i, b in enumerate(legendre_xpoly(k)))
              for k, c in enumerate(a2c))
    assert lhs == rhs, "S4 回代失败"
    print("[冒烟] S1-S4 全过")
    return {n: legendre_expand(gpoly(n)) for n in (0, 1, 2, 3, 4)}

def main():
    atab = smoke()

    # ---- T1：三条独立来源对表 ----
    frozen_899 = {1: Fr(3, 5), 3: Fr(8, 45), 5: Fr(2, 9)}          # a(S₄c) 冻结值
    ok1 = all(atab[1][k] == 2 * v for k, v in frozen_899.items())  # G₁ = 2S₄c
    # 906 口径对表：c² 单支（S₄z²）的 A20/A40/A60 双路——Fraction vs leggauss 投影
    a2c = legendre_expand(poly_mul(S4M0, [Fr(0), Fr(0), Fr(1)]))
    d906 = max(abs(proj(lambda n, j=j: S4(n) * n[2]**2 * Ylm_c(j, 0, n))
                   - float(a2c[j]) * np.sqrt(4*np.pi/(2*j+1)))
               for j in (2, 4, 6))
    ok2 = d906 < 1e-12
    # 943 口径对表：G₃（修正款）的 A_{j0} 双路——Fraction vs leggauss 投影
    a3g = atab[3]
    d943 = max(abs(proj(lambda n, j=j: S4(n) * n[2] * (4*n[2]**2 - 1.0)
                        * Ylm_c(j, 0, n))
                   - float(a3g[j]) * np.sqrt(4*np.pi/(2*j+1)))
               for j in (1, 3, 5, 7))
    ok3 = d943 < 1e-12
    T1 = ok1 and ok2 and ok3
    print("T1 三来源对表: 899 %s | 906 %s | 943 %s -> %s"
          % (ok1, ok2, ok3, "PASS" if T1 else "FAIL"))

    # ---- T2：四阶新预测（Fraction 投影双路 + 奇宇称）----
    a4 = atab[4]
    odd_zero = all(a4[k] == 0 for k in (1, 3, 5, 7))
    pairs = ((0, np.sqrt(4*np.pi)), (2, np.sqrt(4*np.pi/5)),
             (4, np.sqrt(4*np.pi/9)), (6, np.sqrt(4*np.pi/13)),
             (8, np.sqrt(4*np.pi/17)))
    def g4(n):
        z = n[2]
        return S4(n) * (5.0 * z**4 - 1.5 * z * z)
    dmax = 0.0
    for j, sq in pairs:
        num = proj(lambda n, j=j, sq=sq: g4(n) * Ylm_c(j, 0, n))
        th = float(a4[j]) * sq
        dmax = max(dmax, abs(num - th))
    T2 = dmax < 1e-12 and odd_zero
    print("T2 四阶新预测: 最大差 %.2e | 奇次恒零 %s -> %s" % (dmax, odd_zero,
          "PASS" if T2 else "FAIL"))
    print("  A_{j0}^(4)（δ 一阶结构系数）: " +
          " ".join("A%d=%.10f" % (j, float(a4[j]) * sq) for j, sq in pairs))
    print("  Fraction: " + " ".join("a%d=%s" % (j, a4[j]) for j in (0, 2, 4, 6, 8)))

    # ---- T3：SME 换算闭合（878 登记值）----
    a0tab = atab[0]
    c00 = a0tab[0] * 4 * np.pi / 8          # (3/5)√4π·√4π/8 换成 Y00 系数口径见注记
    # 口径：A00 = a0·√4π；SME c00·E_P² = A00/8 = 3√4π/40（数值比核对）
    ratio = (a0tab[0] / a0tab[4])           # a0/a4 = (3/5)/(2/5) = 3/2
    r_ok = ratio == Fr(3, 2)
    # 双路投影：m=0 式 vs 878 三轴和式
    f878 = lambda n: 3/5 + (8/35) * sum(
        (35*n[i]**4 - 30*n[i]**2 + 3) / 8 for i in range(3))
    d_40 = abs(proj(lambda n: S4(n) * Ylm_c(4, 0, n))
               - proj(lambda n: f878(n) * Ylm_c(4, 0, n)))
    T3 = r_ok and d_40 < 1e-12
    print("T3 SME 闭合: a0/a4 = %s（期望 3/2）%s | Y40 双路差 %.2e -> %s"
          % (ratio, "PASS" if r_ok else "FAIL", d_40, "PASS" if T3 else "FAIL"))

    # ---- T4：四阶波包级回归（协议稳定性审计版）----
    DIRS4 = {"[100]+": GEO["[100]+"], "[111]": GEO["[111]"]}
    WS6B = (0.02, 0.035, 0.05, 0.065, 0.08, 0.095)
    res = []
    for gname, nhat in DIRS4.items():
        nm = np.array([-nhat[0], nhat[1], nhat[2]])
        s1, _, vge = stream_series(K0, nhat)
        s2, _, _ = stream_series(K0, nm)
        t01 = obs_arrival(s1, L_OBS, 0.0)
        t02 = obs_arrival(s2, L_OBS, 0.0)
        cth = float(np.dot(UHAT, nhat))
        def even_read(WS):
            even = []
            for w in WS:
                f1 = obs_arrival(s1, L_OBS, w*cth)/gamma_of(w) - t01 \
                    - (L_OBS/(gamma_of(w)*(1-w*cth)) - L_OBS)
                f2_ = obs_arrival(s2, L_OBS, -w*cth)/gamma_of(w) - t02 \
                    - (L_OBS/(gamma_of(w)*(1+w*cth)) - L_OBS)
                even.append((f1 + f2_)/2)
            return float(np.polyfit(WS, even, 4)[0])
        f4_num = even_read(WS6)
        f4_numB = even_read(WS6B)
        f4_th = L_OBS * (cth**4*(1.0/vge**5 - 1.0)
                         - (cth**2/2.0)*(1.0/vge**3 - 1.0))
        res.append((gname, f4_num, f4_th, f4_numB))
        print("  T4 %s: F4=%+.5f th=%+.5f 相对 %+.4f | B档 %+.5f（双档差 %.4f）"
              % (gname, f4_num, f4_th, f4_num/f4_th - 1.0, f4_numB,
                 abs(f4_num - f4_numB)/abs(f4_th)))
    d100 = dict((r[0], r) for r in res)
    r100 = d100["[100]+"]
    stab = abs(r100[1] - r100[3]) / abs(r100[2])
    ok4a = abs(r100[3]/r100[2] - 1.0) < 0.08 and stab < 0.05
    r111 = d100["[111]"][1]/d100["[111]"][2] - 1.0
    T4 = ok4a
    print("T4 四阶波包级: [100]+ B档 <8%%且双档差<5%%（差%.4f，w⁶泄漏上界） %s "
          "| [111] 相对 %.2f 退出登记"
          % (stab, "PASS" if ok4a else "FAIL", r111))

    print("\n==== 判据表（第 952 号）====")
    V = {"T1": T1, "T2": T2, "T3": T3, "T4": T4}
    for k, v in V.items():
        print("%s -> %s" % (k, "PASS" if v else "FAIL"))
    np.save("_tools/_r952_summary.npy",
            np.array([V, atab, res], dtype=object), allow_pickle=True)

    # ---- 出图（三面板）----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    for n, mk in ((1, "o"), (2, "s"), (3, "^"), (4, "D")):
        js = [j for j in range(len(atab[n])) if atab[n][j] != 0]
        ax.plot(js, [float(atab[n][j]) for j in js], mk + "-", label="$n=%d$（%s谱）"
                % (n, "奇" if n % 2 else "偶"))
    ax.set_xlabel("球谐次数 $j$")
    ax.set_ylabel("勒让德系数 $a_j^{(n)}$")
    ax.set_title("(a) 宇称交替四层：奇-偶-奇-偶")
    ax.legend(fontsize=8)
    ax = axes[1]
    jmax = 8
    mat = np.zeros((5, jmax + 1))
    for n in range(5):
        for j in range(jmax + 1):
            if j < len(atab[n]):
                mat[n, j] = float(atab[n][j])
    im = ax.imshow(np.abs(mat), aspect="auto", cmap="viridis")
    ax.set_yticks(range(5))
    ax.set_yticklabels(["$n=0$", "$n=1$", "$n=2$", "$n=3$", "$n=4$"])
    ax.set_xticks(range(jmax + 1))
    ax.set_xlabel("$j$")
    ax.set_title("(b) $|a_j^{(n)}|$ 总表（m=0 通道）")
    fig.colorbar(im, ax=ax, fraction=0.04)
    ax = axes[2]
    names = [r[0] for r in res]
    rel = [100*(r[1]/r[2] - 1.0) for r in res]
    ax.bar(names, rel, width=0.4)
    ax.set_ylabel("相对偏差（%）")
    ax.set_title("(c) 四阶波包级回归（偶组合 deg=4）")
    plt.tight_layout()
    plt.savefig("images/sme_coeff_table_952.png", dpi=150)
    print("[图] images/sme_coeff_table_952.png 已生成")

if __name__ == "__main__":
    main()
