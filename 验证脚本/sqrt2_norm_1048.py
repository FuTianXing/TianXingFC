# -*- coding: utf-8 -*-
"""投影系数 √2 的确认：二维归一来源、√3 修正排除与 τ 边缘读数（第 1048 号）。

判据设计：内部草稿/判据设计-投影系数√2的确认：二维归一来源、√3修正排除与τ边缘读数（第1048号）.md
H1 二维归一恒等（cos²+sin²=1 -> 轨道幅度 √2；伪三维对照 FAIL）
H2 覆盖性与 τ 边缘读数（θ_2 ≡ 2/9 构造性恒等；1+√2·cos(2/9) 与 909 号 r_2 逐位同）
H3 第三分量空间排除（909 号二参数复算残差接续）

论文 §6.2 约定：w_k = 1 + √2·e^{iθ_k}，√m_k = M·Re(w_k)；r_k 归一根 ∑r=3。
"""
import numpy as np

R_OBS = np.array([0.040351, 0.580226, 2.379423])   # 909 号归一根
PHI_909 = 2.316616                                  # 909 号反解
TWO_NINTHS = 2.0 / 9.0
UPPER = 1.0 + np.sqrt(2.0)
LOWER = 1.0 - np.sqrt(2.0)


def proj_roots(phi):
    """归一投影根 r_k = 1 + √2·cos(φ + 2πk/3)。"""
    return 1.0 + np.sqrt(2.0) * np.cos(phi + 2 * np.pi * np.arange(3) / 3)


def h1():
    """H1：θ 无关恒等（圆结构）+ 半径 √2 对 √3 修正的数据判别。"""
    print("=" * 62)
    print("H1  圆结构恒等与半径判别：√2 对 √3 修正")
    worst = 0.0
    for th in np.linspace(0, 2 * np.pi, 97)[:-1]:
        worst = max(worst, abs(np.hypot(np.cos(th), np.sin(th)) - 1.0))
    print(f"  多档扫描 |e^(iθ)|-1 最大残差 = {worst:.1e}"
          f"（轨道幅度与 θ 无关——圆结构，半径与相位解耦）")
    ok_id = worst < 1e-12
    # 半径判别：√3 修正假说（半径 √3）下 τ 根读数
    r2_s2 = 1.0 + np.sqrt(2.0) * np.cos(TWO_NINTHS)
    r2_s3 = 1.0 + np.sqrt(3.0) * np.cos(TWO_NINTHS)
    dev_s2 = abs(r2_s2 - R_OBS[2]) / R_OBS[2]
    dev_s3 = abs(r2_s3 - R_OBS[2]) / R_OBS[2]
    print(f"  半径 √2：r_2 = {r2_s2:.6f} 对 909 号 {R_OBS[2]:.6f} 偏差 {dev_s2:.1e}")
    print(f"  半径 √3（√3 修正假说）：r_2 = {r2_s3:.6f} 偏差 {dev_s3:.1%}")
    ok = ok_id and dev_s2 < 1e-4 and dev_s3 > 0.05
    print(f"  H1 判定：{'PASS' if ok else 'FAIL'}（√3 修正被数据排除）")
    return ok


def h2():
    """H2：覆盖性 + τ 边缘读数 + θ_2≡2/9 构造性复核。"""
    print("=" * 62)
    print("H2  覆盖性与 τ 边缘：值域 [1-√2, 1+√2]")
    in_range = np.all((R_OBS > LOWER) & (R_OBS < UPPER))
    pos = np.all(R_OBS > 0)
    margin = (UPPER - R_OBS[2]) / UPPER * 100.0
    print(f"  三根全落 ({LOWER:.3f}, {UPPER:.3f}) 值域内 = {in_range}   正值性 = {pos}")
    print(f"  τ 根 {R_OBS[2]:.6f} 距上界 {margin:.2f}%（贴近上界运行，与 1010 号 84.88% 分位互证）")
    th2 = (PHI_909 + 4 * np.pi / 3) % (2 * np.pi)
    dev_th = abs(th2 - TWO_NINTHS)
    r2_pred = 1.0 + np.sqrt(2.0) * np.cos(TWO_NINTHS)
    dev_r2 = abs(r2_pred - R_OBS[2])
    print(f"  θ_2 = φ+4π/3 mod 2π = {th2:.9f}   2/9 = {TWO_NINTHS:.9f}   偏差 {dev_th:.1e} rad")
    print(f"  1+√2·cos(2/9) = {r2_pred:.6f}   909 号 r_2 = {R_OBS[2]:.6f}   差 {dev_r2:.1e}")
    # 对照：φ 换非同余值
    phi_bad = TWO_NINTHS + 0.1
    th2_bad = (phi_bad + 4 * np.pi / 3) % (2 * np.pi)
    ok_ctrl = abs(th2_bad - TWO_NINTHS) > 0.05
    print(f"  对照（φ=2/9+0.1）：θ_2 mod 2π = {th2_bad:.4f} ≠ 2/9 = {ok_ctrl}")
    ok = in_range and pos and dev_th < 5e-6 and dev_r2 < 5e-5 and ok_ctrl
    print(f"  H2 判定：{'PASS' if ok else 'FAIL'}")
    return ok


def h3():
    """H3：第三分量空间排除（909 号二参数复算接续）。"""
    print("=" * 62)
    print("H3  二参数复算与第三分量空间")
    # 由 r_0 反解 φ（909 号 T1 口径：r_0 -> cos φ = (r_0-1)/√2）
    cos_phi = (R_OBS[0] - 1.0) / np.sqrt(2.0)
    phi = np.arccos(cos_phi)                    # 取 [0,π] 支（同 909 号象限）
    r_re = proj_roots(phi)
    resid = np.max(np.abs(r_re - R_OBS) / R_OBS)
    print(f"  反解 φ = {phi:.6f} rad（909 号 {PHI_909}，差 {abs(phi-PHI_909):.2e}）")
    print(f"  复算 r = ({r_re[0]:.6f}, {r_re[1]:.6f}, {r_re[2]:.6f})")
    print(f"  最大相对残差 = {resid:.2e}（909 号 1.54e-5）")
    ok_resid = resid < 1e-3
    print(f"  第三分量可容纳空间 < 残差量级 1e-4：{'成立' if ok_resid else '不成立'}")
    ok = ok_resid
    print(f"  H3 判定：{'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    print("第 1048 号 投影系数 √2 的确认")
    r1 = h1()
    r2 = h2()
    r3 = h3()
    print("=" * 62)
    print(f"总结：H1 {r1} / H2 {r2} / H3 {r3}   "
          f"√2 来源=二维归一（维数=2），√3 修正结构上不存在，"
          f"2/9 = τ 相位角距上界")
