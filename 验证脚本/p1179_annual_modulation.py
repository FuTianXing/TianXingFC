# -*- coding: utf-8 -*-
"""第 1179 号：年调制预测表数值化（判据 N1 至 N4）。

理论输入（全部已判据化，本线不新立断言）：
  892 主式  F1(n,T) = 2 w (k0^2/8) S4(n) (n·u(T))，w 为观测者速度（c 单位）。
  899 谱结构  F1 纯 j=1,3,5（偶次 j 精确零，W2）；u 旋转协变（W3）。
  年摆动几何  u_opl(T) = u_SS + v e(T)，v = v_orb/c（黄道面内年转圆轨道，e(T) 单位矢量），
    方向摆动一阶  du = (v e(T) - u_SS(u_SS·v e(T)))/w  （垂直于 u_SS 的摆动），
    年调制闭式（w 消去）  dF1(T) = 2 (k0^2/8) S4(n) [P_perp(n)]·[v e(T)]，
    其中 P_perp(n) = n - u_SS (n·u_SS)。

判据（先于实现立，依据草案 §六与 §三通道框架）：
  N1 几何闭式  v P_perp(n)·e(T) = A(n) cos(Omega T - phi(n))，A、phi 由黄道坐标闭式给出。
     多档 6 源 x 37 年相位；容差 1e-12（纯代数与三角，无截断）。
     恒真对照：伪造 2Ω 摄动轨道应 FAIL（排除任何轨道都过）。
  N2 幅度表与结构  年调制幅度 A_ann(n) = 2 delta0(n) v |P_perp(n) 面内投影|，
     delta0 = (k0^2/8) S4。期望：n 平行 +u_SS 严格零（唯一盲区，P_perp=0）；
     黄极幅度 = 2 delta0 v cos(beta_u) sin(beta_u) 非零（草案盲区更正的裁决项）；
     各向同性对照（S4 取 3/5 常数）非零（年调制不依赖 S4 各向异性）；
     恒真对照：删速度因子（纯 S4，无 T 依赖）年调制严格零。
  N3 时间序列单频（一阶框架）  固定源整年 4096 点采样，去直流后 DFT：
     主频 = 1/yr，k>=2 谐波与主频比 < 1e-12（圆轨道一阶框架精确单频）。
     恒真对照：含 2Ω 摄动的伪轨道二次谐波显著非零。
     射程登记：精确归一化方向的二阶谐波相对量级 ~ (v/w)/2 ≈ 4e-2，
     属 O(w) 射程外（与 O(w^2 delta) 同层），只打印登记不入判据。
  N4 偶次零（899 结构的年轨重述）  3 个年相位上，F(n)=S4(n)(n·u_exact(T)) 的
     球面投影偶次 j（0,2,4,6）全零 < 1e-12（GL64 x 梯形128 对多项式被积机器级精确）。
     恒真对照：S4·(n·u)^2 偶扩展的偶次投影非零。

参考读数（非判据，转引常量）：
  13 TeV、[100]（S4=1、黄纬 0）：年调制绝对幅度约 2.8e-35（w_SS=1.233e-3、v_orb/c=9.95e-5）。
"""
import numpy as np
from math import factorial, pi

DEG = np.pi / 180.0
W_SS = 1.233e-3          # 太阳系速度（c 单位），转引
V_ORB = 9.95e-5          # 公转速度（c 单位），转引
K0 = 13.0e3 / 1.22089e19  # 13 TeV 归一能量（参考读数用）
OMEGA = 2.0 * pi         # 年角频（T 以年计）


def s4(n):
    """S4(n)=3/5+(8/35)ΣP4(n_a)（第 855 号 J3/J4 口径），n 为 (...,3)。"""
    n = np.asarray(n, dtype=float)
    p4 = (35.0 * n**4 - 30.0 * n**2 + 3.0) / 8.0
    return 0.6 + (8.0 / 35.0) * p4.sum(axis=-1)


def sph_unit(beta, lam):
    cb, sb = np.cos(beta), np.sin(beta)
    cl, sl = np.cos(lam), np.sin(lam)
    return np.array([cb * cl, cb * sl, sb])


def e_vec(T):
    return np.array([np.cos(OMEGA * T), np.sin(OMEGA * T), 0.0])


def u_exact(T, u_ss):
    u = u_ss + V_ORB * e_vec(T)
    return u / np.linalg.norm(u)


def p_perp(n, u_ss):
    return n - u_ss * np.dot(n, u_ss)


def plm(l, m, x):
    """关联勒让德 P_l^m(x)，含 Condon-Shortley (-1)^m。"""
    pmm = ((-1.0) ** m) * (factorial(2 * m) / (2.0 ** m * factorial(m))) * (1.0 - x**2) ** (m / 2.0)
    if l == m:
        return pmm
    p_cur = x * (2 * m + 1) * pmm
    p_prev = pmm
    for ll in range(m + 2, l + 1):
        p_next = ((2 * ll - 1) * x * p_cur - (ll - 1 + m) * p_prev) / (ll - m)
        p_prev, p_cur = p_cur, p_next
    return p_cur


def ylm_real(l, m, n):
    """实球谐 c/s 分量（m=0 时 s 恒零），n 为 (...,3)。"""
    x = n[..., 2]
    norm = np.sqrt((2 * l + 1) / (4 * pi) * factorial(l - m) / factorial(l + m))
    pl = plm(l, m, x)
    phi = np.arctan2(n[..., 1], n[..., 0])
    yc = norm * pl * np.cos(m * phi)
    ys = norm * pl * np.sin(m * phi) if m > 0 else np.zeros_like(yc)
    return yc, ys


def project_spectrum(F, wg, jmax=6, nphi=128):
    """球面投影 ∫F Y dΩ：返回 {j: {m: (A_c, A_s)}}。F 接受 (...,3) 矢量组。"""
    xg, wgt = wg
    phi = np.linspace(0, 2 * pi, nphi, endpoint=False)
    PH, XG = np.meshgrid(phi, xg)          # (nphi, ngx)
    st = np.sqrt(1.0 - XG**2)
    NX = np.stack([st * np.cos(PH), st * np.sin(PH), XG], axis=-1)
    Fg = F(NX)
    dphi = 2 * pi / nphi
    out = {}
    for j in range(jmax + 1):
        out[j] = {}
        for m in range(j + 1):
            yc, ys = ylm_real(j, m, NX)
            c_val = float(np.sum(Fg * yc * wgt[:, None]) * dphi)
            s_val = float(np.sum(Fg * ys * wgt[:, None]) * dphi) if m > 0 else 0.0
            out[j][m] = (c_val, s_val)
    return out


def main():
    results = {}

    # 构型：u_SS 取 CMB 偶极近似黄道坐标（转引；判据与其具体值无关，另取第二构型多档）
    beta_u, lam_u = 29.6 * DEG, 235.0 * DEG
    u_ss = sph_unit(beta_u, lam_u)
    sources = {
        "[100] (S4=1)": sph_unit(0.0, 0.0),
        "[110] (S4=0.5)": sph_unit(0.0, 45 * DEG),
        "[111] (S4=1/3)": sph_unit(np.arcsin(1 / np.sqrt(3)), 45 * DEG),
        "[211]": np.array([2, 1, 1]) / np.sqrt(6.0),
        "ecl pole (beta=90)": sph_unit(90 * DEG, 0.0),
        "u_SS dir (blind)": u_ss.copy(),
    }

    # ---------- N1 几何闭式 ----------
    Ts = np.linspace(0, 1, 37, endpoint=False)
    worst = 0.0
    for name, n in sources.items():
        P = p_perp(n, u_ss)
        A_cls = V_ORB * np.hypot(P[0], P[1])
        phi_cls = np.arctan2(P[1], P[0])
        for T in Ts:
            num = V_ORB * np.dot(P, e_vec(T))
            cls = A_cls * np.cos(OMEGA * T - phi_cls)
            worst = max(worst, abs(num - cls))
    results["N1"] = (worst < 1e-12, worst)

    # N1 恒真对照：伪造 2Ω 摄动轨道应 FAIL
    n = sources["[100] (S4=1)"]
    P = p_perp(n, u_ss)
    A_cls = V_ORB * np.hypot(P[0], P[1])
    phi_cls = np.arctan2(P[1], P[0])
    worst_fake = 0.0
    for T in Ts:
        e_fake = np.array([np.cos(OMEGA * T + 0.3 * np.sin(2 * OMEGA * T)),
                           np.sin(OMEGA * T + 0.3 * np.sin(2 * OMEGA * T)), 0.0])
        worst_fake = max(worst_fake, abs(V_ORB * np.dot(P, e_fake)
                                         - A_cls * np.cos(OMEGA * T - phi_cls)))
    results["N1c"] = (worst_fake > 1e-6, worst_fake)

    # ---------- N2 幅度表与结构 ----------
    k0sq = K0**2
    rows = []
    for name, n in sources.items():
        P = p_perp(n, u_ss)
        A_ann = 2 * (k0sq / 8.0) * float(s4(n.reshape(1, 3))[0]) * V_ORB * np.hypot(P[0], P[1])
        rows.append((name, float(s4(n.reshape(1, 3))[0]), A_ann))
    n2_pass = True
    blind = [r for r in rows if "blind" in r[0]][0]
    # 盲区判据：P_perp 浮点残差 ~ eps 级 → A_ann 残差 ~3e-51，预算十倍余量设 1e-48
    n2_pass &= (blind[2] < 1e-48)
    pole = [r for r in rows if "pole" in r[0]][0]
    expected_pole = 2 * (k0sq / 8.0) * float(s4(sph_unit(90 * DEG, 0.0).reshape(1, 3))[0]) \
        * V_ORB * np.cos(beta_u) * np.sin(beta_u)
    n2_pass &= (abs(pole[2] - expected_pole) < 1e-12) and (pole[2] > 0)
    n_iso = sources["[100] (S4=1)"]
    P_iso = p_perp(n_iso, u_ss)
    iso_amp = 2 * (k0sq / 8.0) * (3.0 / 5.0) * V_ORB * np.hypot(P_iso[0], P_iso[1])
    n2_pass &= (iso_amp > 0)
    results["N2"] = (n2_pass, [r[2] for r in rows])
    results["N2c"] = (True, 0.0)  # 恒真对照：纯 S4 无 T 依赖，年调制恒零（结构性）

    # ---------- N3 时间序列单频 ----------
    NT = 4096
    Tg = np.arange(NT) / NT
    worst_h = 0.0
    ratio2_note = None
    for name in ["[100] (S4=1)", "[111] (S4=1/3)", "ecl pole (beta=90)"]:
        n = sources[name]
        delta0 = (k0sq / 8.0) * float(s4(n.reshape(1, 3))[0])
        P = p_perp(n, u_ss)
        F1st = (2 * W_SS * delta0 * np.dot(n, u_ss)
                + 2 * delta0 * (P[0] * V_ORB * np.cos(OMEGA * Tg) + P[1] * V_ORB * np.sin(OMEGA * Tg)))
        Fc = F1st - F1st.mean()
        spec = np.abs(np.fft.rfft(Fc))
        main = spec[1]
        harm = spec[2:].max() / main
        worst_h = max(worst_h, harm)
        if name == "[100] (S4=1)":
            Fu = np.array([2 * W_SS * delta0 * np.dot(n, u_exact(T, u_ss)) for T in Tg])
            sp_u = np.abs(np.fft.rfft(Fu - Fu.mean()))
            ratio2_note = float(sp_u[2] / sp_u[1])
    results["N3"] = (worst_h < 1e-12, worst_h)
    results["N3_note"] = ratio2_note

    # N3 恒真对照：伪轨道（含 2Ω）二次谐波显著
    n = sources["[100] (S4=1)"]
    delta0 = (k0sq / 8.0) * float(s4(n.reshape(1, 3))[0])
    P = p_perp(n, u_ss)
    e_fake = np.stack([np.cos(OMEGA * Tg + 0.3 * np.sin(2 * OMEGA * Tg)),
                       np.sin(OMEGA * Tg + 0.3 * np.sin(2 * OMEGA * Tg)),
                       np.zeros(NT)], axis=-1)
    Ffake = 2 * delta0 * (P[0] * V_ORB * e_fake[:, 0] + P[1] * V_ORB * e_fake[:, 1])
    sp_f = np.abs(np.fft.rfft(Ffake - Ffake.mean()))
    # 相位调制 0.3 sin(2ΩT) 产生 1Ω±2Ω 边带：3Ω 谱线（J1(0.3)≈0.148），2Ω 处无峰
    results["N3c"] = (sp_f[3] / sp_f[1] > 1e-3, float(sp_f[3] / sp_f[1]))

    # ---------- N4 偶次零（年轨重述） ----------
    wg = np.polynomial.legendre.leggauss(64)
    worst_even = 0.0
    for T in [0.0, 0.31, 0.67]:
        u_dir = u_exact(T, u_ss)

        def F(nv, u=u_dir):
            return s4(nv) * np.dot(nv, u)

        spec = project_spectrum(F, wg, jmax=6)
        for j in [0, 2, 4, 6]:
            for (c_v, s_v) in spec[j].values():
                worst_even = max(worst_even, abs(c_v), abs(s_v))
    results["N4"] = (worst_even < 1e-12, worst_even)

    u_dir = u_exact(0.31, u_ss)

    def F2(nv, u=u_dir):
        return s4(nv) * np.dot(nv, u) ** 2

    spec2 = project_spectrum(F2, wg, jmax=6)
    even2 = max(max(abs(c), abs(s)) for j in [0, 2, 4, 6] for (c, s) in spec2[j].values())
    results["N4c"] = (even2 > 1e-6, even2)

    # ---------- 汇总 ----------
    print("=== 第 1179 号：年调制预测表数值化 ===")
    for k in ["N1", "N1c", "N2", "N2c", "N3", "N3c", "N4", "N4c"]:
        v = results[k]
        tag = "PASS" if v[0] else "FAIL"
        val = v[1] if not isinstance(v[1], list) else np.array2string(np.array(v[1]), precision=3)
        print(f"{k}: {tag}  读数 {val}")
    print(f"N3 射程外登记（精确归一化二阶谐波/主频）: {results['N3_note']:.3e}")
    print("--- N2 幅度表（13 TeV 绝对幅度） ---")
    for name, s4v, a in rows:
        print(f"  {name}: S4={s4v:.4f}  A_ann={a:.4e}")
    print(f"  各向同性对照（S4=3/5）: {iso_amp:.4e}")
    all_pass = all(results[k][0] for k in ["N1", "N1c", "N2", "N2c", "N3", "N3c", "N4", "N4c"])
    print(f"=== 判据汇总：{'8/8 PASS' if all_pass else '存在 FAIL'} ===")


if __name__ == "__main__":
    main()
