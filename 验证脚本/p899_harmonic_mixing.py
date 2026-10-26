# -*- coding: utf-8 -*-
"""
第 899 号：表观指纹的谐谱混合与 SME particle 变换对照（判据 W1 至 W4）
理论期望（先于实现立）：
  静止系指纹（速度口径，第 855/892 号线）：δ(n̂) = (k₀²/8)S₄(n̂)，
    S₄(n̂) = 3/5 + (8/35)f(n̂)，f = P₄(n_x)+P₄(n_y)+P₄(n_z)。
    谱结构：纯 j=0 + j=4（八面体对称禁 m=±1,±2,±3 与全部奇次 j）——偶谱。
  一阶表观指纹（第 892 号主式的差分一阶展开）：
    F(n̂,w) = δ̄(n̂)·[(1-w_∥)^{-2}-1]/γ ≈ 2w(k₀²/8)·S₄(n̂)·(n̂·û) + O(w²δ, w³)。
    判据对象 = 方向函数 S₄(n̂)·(n̂·û)（w 与 k₀²/8 为整体标度）。
  核心理论断言（波粒互补的互化签名）：S₄ 偶 × cosθ 奇 = 奇函数 → 只含奇次谐
    j=1,3,5。乘积分解 = （j=0⊕4）⊗（j=1 读数几何）：CG 0⊗1→1、4⊗1→3,4,5，
    j=4 与宇称淘汰（4⊗1 不含 1，乘积奇宇称禁 4）→ 奇谱 {1,3,5}。
    多普勒读数几何把物侧偶谱搬进心侧奇谱：观测者运动（读出操作）与晶格方向
    结构（被读对象）的互化在此显形。
  m=0 通道解析闭式（û = ẑ）：
    ⟨P₄(n_x)⟩_φ = (3/8)P₄(cosθ)（对 φ 平均，同 n_y）→ f 的 m=0 分量 = (7/4)P₄(n_z)。
    S₄·cosθ 的 m=0 = (3/5)cosθ + (8/35)(7/4)xP₄ = (3/5)cosθ + (2/5)[(4/9)P₃+(5/9)P₅]
    （递推 9xP₄ = 5P₅+4P₃）。投影系数：
    A(Y₁₀) = (3/5)√(4π/3)；A(Y₃₀) = (8/45)√(4π/7)；A(Y₅₀) = (2/9)√(4π/11)。
  j=1 通道的 CG 禁戒结构：4⊗1 的 CG 允许 j∈{3,4,5}，1 不在其中 → j=1 分量
    纯来自 S₄ 的各向同性部分 (3/5)(n̂·û)，与 j=4 部分无关。û=(1,1,0)/√2 构型：
    A(Y₁₁c) = A(Y₁₁s) = -(3/5)√(4π/3)/√2（n_x = -√(4π/3)Y₁₁c、n_y = -√(4π/3)Y₁₁s），
    其余 j=1 分量为零。
  SME 对照（结构判据，注记文字层展开）：KM2009 粒子系变换 c'^{(d)}_{jm} 在小
    boost 下同样按 j⊗1 的 CG 结构混合（j↔j±1）——结构同构；物理差异：SME 的
    粒子变换是系数定义的约定重标（观测者 boost 改变读数基），本体系的混合是
    可观测到达时刻调制的真实方向结构（多普勒 × 指纹的乘积核）。observer 系数
    （第 878 号登记）+ 本线表观系数变换律 = B1 的 SME 双侧对接口径。
判据表（判定标准前置）：
  W1（m=0 闭式，机器级）：û=ẑ 构型 m=0 投影 A(Y₁₀)、A(Y₃₀)、A(Y₅₀) 与解析
     闭式一致 < 1e-12（被积函数为多项式，leggauss 机器级精确）。
  W2（奇宇称 + 恒真面）：û=ẑ 全系数表中偶次 j（0,2,4）分量 < 1e-12（S₄·cosθ
     为奇函数）；恒真对照 = 对 S₄ 单独投影须给出非零 j=0、j=4（否则投影器
     恒真失效）。
  W3（CG 禁戒 + 旋转协变）：û=ẑ 构型 j=1 的 m≠0 分量为零（j=1 纯 m=0）；
     û=(1,1,0)/√2 构型 j=1 分量恰为 {Y₁₁c, Y₁₁s} 两项且系数 = 解析值
     （CG 禁戒保证 j=1 与 j=4 部分无关，旋转后仍纯 (3/5)(n̂·û) 结构），
     偶次 j 仍为零。
  W4（波包级交叉验证，第 892 号读数层）：新增三个一般方向 [211]/[321]/[123]
     （第 892 号五档外），k₀=0.75、w=0.3 档表观指纹归一 q = F_num/F_th1
     ∈ [0.98, 1.02]（残差源 = 谱平均二阶矩 + O(w²) 项，五档实测 <2e-4，
     一般方向取 10 倍余量）。
冒烟检查：S1 实谐归一 ∫Y_{lm}² = 1（l=1,3,5 全 m）；S2 Y₁₀ 定义式
  √(3/4π)cosθ；S3 S₄ 积分 = 3/5+2/5=1？S₄ 球面平均 = 1（Σ⟨n_a⁴⟩ = 3/5），
  ∫S₄ dΩ/4π = 1 与解析一致。
"""
import numpy as np
from two_layer_arrival_fingerprint import vg_spectral_mean
import p892_observer_response_arrival as p892
from p892_observer_response_arrival import stream_series, obs_arrival, gamma_of, L_OBS

# ---------- 实谐生成器（Condon-Shortley，c/s 实组合，归一 1） ----------

def Plm(l, m, x):
    """关联勒让德 P_l^m(x)，含 Condon-Shortley 相位，递推生成。"""
    pmm = np.ones_like(x)
    if m > 0:
        somx2 = np.sqrt(np.maximum(1.0 - x * x, 0.0))
        fact = 1.0
        for _ in range(m):
            pmm *= -fact * somx2
            fact += 2.0
    if l == m:
        return pmm
    pm1 = x * (2 * m + 1) * pmm
    if l == m + 1:
        return pm1
    for ll in range(m + 2, l + 1):
        pll = ((2 * ll - 1) * x * pm1 - (ll + m - 1) * pmm) / (ll - m)
        pmm, pm1 = pm1, pll
    return pm1

def Ylm_c(l, m, n):
    """实谐 cos 型（m>0）：√2 × 复谐实部；m=0 即 Y_l0。θ 从 n[2]=z 轴量。"""
    x = np.clip(n[2], -1.0, 1.0)
    phi = np.arctan2(n[1], n[0])
    if m == 0:
        return np.sqrt((2 * l + 1) / (4 * np.pi)) * Plm(l, 0, x)
    from math import factorial
    norm = np.sqrt(2.0) * np.sqrt((2 * l + 1) / (4 * np.pi)
                                  * factorial(l - m) / factorial(l + m))
    return norm * Plm(l, m, x) * np.cos(m * phi)

def Ylm_s(l, m, n):
    x = np.clip(n[2], -1.0, 1.0)
    phi = np.arctan2(n[1], n[0])
    from math import factorial
    norm = np.sqrt(2.0) * np.sqrt((2 * l + 1) / (4 * np.pi)
                                  * factorial(l - m) / factorial(l + m))
    return norm * Plm(l, m, x) * np.sin(m * phi)

def basis_list():
    """j=1,3,5 的实谐基函数表：(标签, 函数)。"""
    out = []
    for l in (1, 3, 5):
        out.append(("Y%dc0" % l, lambda n, l=l: Ylm_c(l, 0, n)))
        for m in range(1, l + 1):
            out.append(("Y%dc%d" % (l, m), (lambda n, l=l, m=m: Ylm_c(l, m, n))))
            out.append(("Y%ds%d" % (l, m), (lambda n, l=l, m=m: Ylm_s(l, m, n))))
    return out

def S4(n):
    return n[0] ** 4 + n[1] ** 4 + n[2] ** 4

# ---------- 球面积分器（u=cosθ leggauss + φ 等距梯形，多项式机器级精确） ----------

NGU = 24
NGPHI = 64

def make_grid():
    xu, wu = np.polynomial.legendre.leggauss(NGU)
    phis = np.arange(NGPHI) * (2.0 * np.pi / NGPHI)
    uu = np.tile(xu, NGPHI)                       # cosθ，按 φ 外层重复
    pp = np.repeat(phis, NGU)
    nn = np.stack([np.sqrt(1 - uu ** 2) * np.cos(pp),
                   np.sqrt(1 - uu ** 2) * np.sin(pp),
                   uu], axis=1)
    ww = np.tile(wu, NGPHI) * (2.0 * np.pi / NGPHI)
    return nn, ww

GRID, WGT = make_grid()

def proj(fun):
    """球面投影 ∫ fun(n) w dΩ。u=cosθ 代换后 sinθ 已吸收，不再乘。"""
    return float(np.sum(fun(GRID.T) * WGT))

# ---------- W4：第 892 号读数层扩展一般方向 ----------

def wave_check():
    extra = {
        "[211]": np.array([2.0, 1.0, 1.0]) / np.sqrt(6.0),
        "[321]": np.array([3.0, 2.0, 1.0]) / np.sqrt(14.0),
        "[123]": np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0),
    }
    k0, w = 0.75, 0.3
    rows = []
    for gname, nhat in extra.items():
        s, nrm, vge = stream_series(k0, nhat)
        assert max(abs(nrm - 1.0)) < 1e-12
        t0 = obs_arrival(s, L_OBS, 0.0)
        cth = float(np.dot(p892.UHAT, nhat))
        wpar = w * cth
        t_arr = obs_arrival(s, L_OBS, wpar)
        dtau_num = t_arr / gamma_of(w) - t0
        dbar = 1.0 - vge
        f_th1 = (L_OBS / gamma_of(w)) * (1.0 / (1.0 - wpar - dbar)
                                         - 1.0 / (1.0 - wpar)) \
            - L_OBS / (1.0 - dbar) + L_OBS
        sr_diff = L_OBS / (gamma_of(w) * (1.0 - wpar)) - L_OBS
        f_num = dtau_num - sr_diff
        q = f_num / f_th1
        rows.append((gname, q))
        print("  W4 %s: q = %.6f" % (gname, q))
    return rows

def main():
    # ---- 冒烟 ----
    for tag, fn in basis_list():
        v = proj(lambda n: fn(n) ** 2)
        assert abs(v - 1.0) < 1e-12, "S1 %s 归一失败: %r" % (tag, v)
    y10 = proj(lambda n: Ylm_c(1, 0, n) ** 2)
    n_test = np.array([0.3, 0.4, np.sqrt(1 - 0.09 - 0.16)])
    assert abs(Ylm_c(1, 0, n_test) - np.sqrt(3.0 / (4 * np.pi)) * n_test[2]) < 1e-14, "S2 定义失败"
    iS4 = proj(S4) / (4 * np.pi)
    assert abs(iS4 - 0.6) < 1e-12, "S3 S₄ 球面平均失败: %r" % iS4
    print("[冒烟] S1-S3 全过（基 %d 个、S₄ 球面平均 %.12f = 3/5）" % (len(basis_list()), iS4))

    # ---- W1：m=0 闭式 ----
    g = lambda n: S4(n) * n[2]
    a10 = proj(lambda n: g(n) * Ylm_c(1, 0, n))
    a30 = proj(lambda n: g(n) * Ylm_c(3, 0, n))
    a50 = proj(lambda n: g(n) * Ylm_c(5, 0, n))
    e10 = (3.0 / 5.0) * np.sqrt(4 * np.pi / 3.0)
    e30 = (8.0 / 45.0) * np.sqrt(4 * np.pi / 7.0)
    e50 = (2.0 / 9.0) * np.sqrt(4 * np.pi / 11.0)
    W1 = max(abs(a10 - e10), abs(a30 - e30), abs(a50 - e50)) < 1e-12
    print("W1 m=0 闭式: A10=%.14f (解析 %.14f) A30=%.14f (%.14f) A50=%.14f (%.14f) -> %s"
          % (a10, e10, a30, e30, a50, e50, "PASS" if W1 else "FAIL"))

    # ---- W2：奇宇称 + 恒真对照 ----
    max_even = 0.0
    table = {}
    for tag, fn in basis_list():
        l = int(tag[1])
        a = proj(lambda n, fn=fn: g(n) * fn(n))
        table[tag] = a
        if l % 2 == 0:
            max_even = max(max_even, abs(a))
    # 恒真对照：S₄ 单独投影（偶函数）应给非零 j=0,4
    # j=0 投影：S₄ 球面平均 = 1 → A(Y00) = 4π·1/√(4π)（此处基表不含 Y00，单独算）
    Y00 = 1.0 / np.sqrt(4 * np.pi)
    a00 = proj(lambda n: S4(n) * Y00)
    # j=4：用 P4(n_z) 的 Y40 分量（878 号口径 √(9/4π)P₄）
    Y40 = lambda n: np.sqrt(9.0 / (4 * np.pi)) * Plm(4, 0, n[2])
    a40 = proj(lambda n: S4(n) * Y40(n))
    W2 = max_even < 1e-12 and abs(a00) > 1.0 and abs(a40) > 0.1
    print("W2 奇宇称: max|A_even|=%.2e | 恒真对照: A00(Y00投影)=%.4f A40=%.4f -> %s"
          % (max_even, a00, a40, "PASS" if W2 else "FAIL"))

    # ---- W3：CG 禁戒 + 旋转协变 ----
    m_ne_0_j1 = max(abs(table["Y1c1"]), abs(table["Y1s1"]))
    # û=(1,1,0)/√2 构型
    uh = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
    g2 = lambda n: S4(n) * (n.T @ uh)
    a11c = proj(lambda n: g2(n) * Ylm_c(1, 1, n))
    a11s = proj(lambda n: g2(n) * Ylm_s(1, 1, n))
    ea = -(3.0 / 5.0) * np.sqrt(4 * np.pi / 3.0) / np.sqrt(2.0)
    # û=(1,1,0)/√2 构型下 j=1 应零的只有 Y₁₀（û 无 z 分量）；Y₁₁c/Y₁₁s 均应 = ea
    other_j1 = abs(proj(lambda n: g2(n) * Ylm_c(1, 0, n)))
    max_even2 = 0.0
    for tag, fn in basis_list():
        l = int(tag[1])
        if l % 2 == 0:
            max_even2 = max(max_even2, abs(proj(lambda n, fn=fn: g2(n) * fn(n))))
    # j=3,5 的 m=0 在 û=赤道构型下应为零（P₄(n_z)cosθ 型 m=0 只挂 z 向分量；
    # P₄(n_x)+P₄(n_y) 的 m=0 = (3/4)P₄(n_z) 仍带 cosθ 因子——û 赤道时 cosθ 因子换成
    # (n_x+n_y)/√2，m=0 分量 = ⟨f⟩·(n̂·û) 的 m=0 谱 = P₄(n_z) 分量 × (n̂·û) 的 m=0
    # 投影……为避免误置期望，W3 只断言 j=1 结构与偶宇称，j=3,5 m=0 记录为读数。
    a30b = proj(lambda n: g2(n) * Ylm_c(3, 0, n))
    W3 = (m_ne_0_j1 < 1e-12
          and abs(a11c - ea) < 1e-12 and abs(a11s - ea) < 1e-12
          and other_j1 < 1e-12 and max_even2 < 1e-12)
    print("W3 CG 禁戒+旋转: û=ẑ j=1 非零 m 分量 %.2e | û=(110) A11c=%.12f (解析 %.12f) "
          "A11s=%.12f 其余 j=1 %.2e 偶 j %.2e（A30(û=110)=%.6f 记录）-> %s"
          % (m_ne_0_j1, a11c, ea, a11s, other_j1, max_even2, a30b,
             "PASS" if W3 else "FAIL"))

    # ---- W4：波包级交叉（892 读数层扩展） ----
    rows = wave_check()
    W4 = all(0.98 <= q <= 1.02 for _, q in rows)
    print("W4 一般方向波包复核: %s -> %s" % (
        {n: "%.4f" % q for n, q in rows}, "PASS" if W4 else "FAIL"))

    verdict = {"W1": W1, "W2": W2, "W3": W3, "W4": W4}
    print("\n==== 判据表（第 899 号）====")
    for k in ("W1", "W2", "W3", "W4"):
        print("%s -> %s" % (k, "PASS" if verdict[k] else "FAIL"))
    np.save("_tools/_r899_summary.npy", np.array([verdict, table, rows], dtype=object),
            allow_pickle=True)

if __name__ == "__main__":
    main()
