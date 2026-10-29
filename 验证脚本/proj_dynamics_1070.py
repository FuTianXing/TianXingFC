# -*- coding: utf-8 -*-
"""投影准则的动力学入口：凝聚耦合的实部结构与轨道-凝聚取向（第 1070 号）。

判据设计：内部草稿/判据设计-投影准则的动力学入口：凝聚耦合的实部结构与轨道-凝聚取向（第1070号）.md
J1 基线-耦合分解：r_k = 1 + 耦合项，耦合项和为零（Z3 等分 -> 总量守恒），基线唯一
J2 相位差等分复核：r_k 反解 dθ_k 落 Z3 等分格点（耦合图像与 Z3 结构相容）
J3 耦合-合并单调性：耦合幅度 g 扫描，质量比跨度 R(g) 单调降至 g=0 归一（高温合并 A8 微观实现）

物理图像：模态 ψ_k 与定居密度凝聚 Ψ 的耦合能取厄米实部结构
ε_k ∝ Re(Ψ*ψ_k) = |Ψ|cos(Δθ_k) —— 投影准则的"实部"来自厄米性；
r_k = 1 + √2cos(...) 的 "1+" 是自能基线（E_P 归一），√2cos 是凝聚耦合。
"""
import numpy as np

R_OBS = np.array([0.040351, 0.580226, 2.379423])   # 909 号归一根
PHI = 2.316616                                      # 909 号反解 ≡ 2/9 mod 2π/3
SQRT2 = np.sqrt(2.0)
THETA = PHI + 2 * np.pi * np.arange(3) / 3          # 三模态相位（等分格点）


def j1():
    """J1：基线-耦合分解自洽与基线唯一性。"""
    print("=" * 62)
    print("J1  基线-耦合分解：r_k = 1 + c_k，耦合项再分配")
    s_r = R_OBS.sum()
    c = R_OBS - 1.0
    s_c = c.sum()
    c_th = SQRT2 * np.cos(THETA)
    resid = np.max(np.abs(c - c_th) / np.abs(c_th))
    print(f"  ∑r_k = {s_r:.9f}（归一）   偏离 3 = {abs(s_r-3.0):.1e}")
    print(f"  耦合项 c_k = ({c[0]:+.6f}, {c[1]:+.6f}, {c[2]:+.6f})   ∑c_k = {s_c:+.2e}")
    print(f"  c_k 与 √2·cos(θ_k) 最大相对残差 = {resid:.2e}")
    ok = abs(s_r - 3.0) < 1e-5 and abs(s_c) < 1e-9 and resid < 1e-4
    print(f"  J1 判定：{'PASS' if ok else 'FAIL'}（基线=均值=1 唯一，总量守恒）")
    return ok


def j2():
    """J2：反解相位差落 Z3 等分格点。"""
    print("=" * 62)
    print("J2  反解相位差与 Z3 等分格点")
    cos_d = (R_OBS - 1.0) / SQRT2
    dtheta = np.arccos(np.clip(cos_d, -1.0, 1.0))   # [0,π] 支
    # 等分格点：θ_k mod 2π/3 同余 φ（cos 偶对称，须并检 2π-θ 支）
    period = 2 * np.pi / 3
    dev_a = np.abs((dtheta - PHI) % period)
    dev_a = np.minimum(dev_a, period - dev_a)
    dev_b = np.abs(((2 * np.pi - dtheta) - PHI) % period)
    dev_b = np.minimum(dev_b, period - dev_b)
    dev = np.minimum(dev_a, dev_b)
    # 阈值 = 909 残差 1.54e-5 经 arccos 导数 1/(√2·sinθ) 放大（θ_2 处 ~5 倍）-> 1e-4
    # 和角分解核验：φ = 2/9 + 2π/3 的 r_0 预言
    phi_2n9 = 2.0 / 9.0 + 2 * np.pi / 3
    r0_pred = 1.0 + SQRT2 * np.cos(phi_2n9)
    d0 = abs(r0_pred - R_OBS[0])
    print(f"  反解 dθ_k = ({dtheta[0]:.6f}, {dtheta[1]:.6f}, {dtheta[2]:.6f})")
    print(f"  与 φ mod 2π/3 的环距（含 2π-θ 支）= "
          f"({dev[0]:.1e}, {dev[1]:.1e}, {dev[2]:.1e})")
    print(f"  和角核验 φ=2/9+2π/3：r_0 预言 {r0_pred:.6f} 对实测 {R_OBS[0]:.6f} 差 {d0:.1e}")
    ok = np.all(dev < 1e-4) and d0 < 5e-5
    print(f"  J2 判定：{'PASS' if ok else 'FAIL'}（三解均落等分格点）")
    return ok


def j3():
    """J3：耦合幅度扫描的质量比跨度单调性与归一。"""
    print("=" * 62)
    print("J3  耦合-合并：R(g) 单调降至 g=0 归一")
    gs = np.linspace(0.0, SQRT2, 9)
    Rs, monoton = [], True
    for g in gs:
        r = 1.0 + g * np.cos(THETA)
        Rs.append(r.max() / r.min())
    Rs = np.array(Rs)
    monoton = np.all(np.diff(Rs) > 0)
    r_end = 1.0 + 0.0 * np.cos(THETA)
    R0 = r_end.max() / r_end.min()
    print(f"  g 档：{' '.join(f'{g:.3f}' for g in gs)}")
    print(f"  R(g)：{' '.join(f'{r:.2f}' for r in Rs)}")
    print(f"  单调升（g 增 R 增）= {monoton}   g=0 时 R = {R0:.12f}")
    ok = monoton and abs(R0 - 1.0) < 1e-12 and Rs[-1] > 50
    print(f"  J3 判定：{'PASS' if ok else 'FAIL'}（耦合消失 -> 三代合并）")
    return ok


if __name__ == "__main__":
    print("第 1070 号 投影准则的动力学入口")
    r1 = j1()
    r2 = j2()
    r3 = j3()
    print("=" * 62)
    print(f"总结：J1 {r1} / J2 {r2} / J3 {r3}   "
          f"图像：质量谱 = 凝聚耦合在 Z3 等分模态间的再分配（总量守恒），"
          f"实部投影来自厄米性，φ 为轨道-凝聚取向")
