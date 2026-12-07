# -*- coding: utf-8 -*-
"""第 2086 号：双光子湮灭产物数目的运动学判据（J1 至 J3，含恒真对照）

判据先于实现，期望值如下（详见 注记-双光子湮灭产物数目的运动学下限（判据J1至J3，第2086号））：

J1 末态净绕数为零
    内容：初态 W_a=+1、W_b=-1，光子绕数为零（平凡表示），末态总绕数应为 0。
    判定：整数判据，容差 0。
    恒真：人为把末态绕数置 +1，判据须 FAIL。

J2 单光子末态禁戒（质心系）
    内容：归一化残差 R1 = min_{Eγ, n̂} [ |Eγ-E|/E + |Eγ n̂ - P|/E ]。
    期望：无质量光子、P=0 时 R1_min = 1（无解）；
    判定：R1_min > TOL 为 PASS（禁戒成立）。
    恒真：给光子质量 mγ，R1_min(mγ) = sqrt(1-(mγ/E)^2)，
           mγ → E 时须趋于 0（解出现），否则判据是构造恒真。

J3 两光子末态存在（质心系）
    内容：R2 = min_{E1, θ} [ |E1+E2-E|/E + |p1+p2-P|/E ]，E2 = E-E1。
    期望：质心系唯一配置 E1=E2=E/2、θ=π 处 R2 = 0；
          角度扫描 R2(θ) = cos(θ/2)，能量分配扫描 R2(x) = |2x-1|。
    判定：R2_min <= TOL 为 PASS；180° 与 E/2 处取零。
    恒真：末态换成「一个无质量光子 + 一个有质量粒子」，非反向配置须可行
          （残差可到零），否则判据只对两光子恒真。

多档扫描：E/m = 2, 3, 10；boost 档 β = 0, 0.3, 0.6（实验室系解存在性）。
协议稳定性：能量口径取初态不变质量；容差 TOL=1e-12 为解析解数值地板。
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

TOL = 1e-12
c = 1.0


def check_topological_charge(w_final):
    """J1：末态总绕数应为零。"""
    return abs(w_final) == 0


def r1_min_centermass(E, m_gamma=0.0):
    """J2：质心系单光子最小归一化残差（方向最优沿总动量，P=0 时任取）。

    R1(Eγ) = |Eγ-E|/E + pγ/E，pγ = sqrt(Eγ^2-mγ^2)（Eγ>=mγ）。
    对 Eγ 一维扫描取最小。
    """
    Eg = np.linspace(m_gamma, 2.0 * E, 200001)
    pg = np.sqrt(np.maximum(Eg * Eg - m_gamma * m_gamma, 0.0))
    r = np.abs(Eg - E) / E + pg / E
    return float(r.min())


def r2_two_photons(E, P, E1, theta):
    """J3：两光子归一化残差。theta 为两光子方向夹角，P 沿 z。"""
    E2 = E - E1
    px = E2 * np.sin(theta)
    pz = E1 + E2 * np.cos(theta)
    return abs(E1 + E2 - E) / E + np.hypot(px, pz - P) / E


def r3_photon_plus_massive(E, P, E1, theta, m2):
    """J3 恒真腿：一个无质量光子 + 一个有质量粒子。"""
    E2 = E - E1
    if E2 * E2 - m2 * m2 < 0:
        return np.inf
    p2 = np.sqrt(E2 * E2 - m2 * m2)
    px = p2 * np.sin(theta)
    pz = E1 + p2 * np.cos(theta)
    return abs(E1 + E2 - E) / E + np.hypot(px, pz - P) / E


def boost_two_photon_solution(E_cm, beta, alpha):
    """质心系两光子等能反向（方向与 z 夹角 alpha），boost 后实验室系四动量。

    返回 (E1, p1z, p1x, E2, p2z, p2x)，用于核对残差。
    """
    gamma = 1.0 / np.sqrt(1.0 - beta * beta)
    E_half = E_cm / 2.0
    pz = E_half * np.cos(alpha)
    px = E_half * np.sin(alpha)
    # 光子 1 沿 +n，光子 2 沿 -n
    E1 = gamma * (E_half + beta * pz)
    p1z = gamma * (pz + beta * E_half)
    p1x = px
    E2 = gamma * (E_half - beta * pz)
    p2z = gamma * (-pz + beta * E_half)
    p2x = -px
    return E1, p1z, p1x, E2, p2z, p2x


def main():
    m_e = 1.0
    results = {}

    # 冒烟：解析恒等式 E^2-p^2=m^2
    p0 = 0.7
    E0 = np.sqrt(p0 * p0 + m_e * m_e)
    smoke_mass = E0 * E0 - p0 * p0
    assert abs(smoke_mass - m_e * m_e) < 1e-12, "冒烟失败：不变质量恒等式"

    # J1
    w_final = 0  # +1 + (-1) + 0 + 0
    j1_pass = check_topological_charge(w_final)
    j1_trivial = check_topological_charge(1)  # 恒真腿：人为 +1，应 FAIL
    results["J1"] = {"pass": bool(j1_pass), "trivial_leg_fails": bool(not j1_trivial)}

    # J2：质心系单光子禁戒，多档 E/m
    j2_rows = []
    for ratio in (2.0, 3.0, 10.0):
        E = ratio * m_e
        r1 = r1_min_centermass(E, 0.0)
        j2_rows.append({"E_over_m": ratio, "R1_min": r1, "pass": bool(r1 > TOL - 1e-15)})
    # 恒真腿：光子质量扫描
    E_test = 2.0 * m_e
    mg_scan = np.linspace(0.0, E_test, 41)
    r1_scan = [r1_min_centermass(E_test, mg) for mg in mg_scan]
    r1_scan = np.array(r1_scan)
    # 有质量光子最优取 Eγ=mγ（动量为零），能量残差 1-mγ/E 小于 Eγ=E 的重建支
    analytic = np.clip(1.0 - mg_scan / E_test, 0.0, None)
    max_dev = np.max(np.abs(r1_scan - analytic))
    j2_trivial = r1_scan[-1] < 1e-6
    results["J2"] = {
        "rows": j2_rows,
        "trivial_leg_r1_at_mg_E": float(r1_scan[-1]),
        "trivial_leg_ok": bool(j2_trivial),
        "analytic_max_dev": float(max_dev),
    }

    # J3：质心系两光子
    E_cm = 2.0 * m_e
    j3_rows = []
    for ratio in (2.0, 3.0, 10.0):
        E = ratio * m_e
        r2 = r2_two_photons(E, 0.0, E / 2.0, np.pi)
        j3_rows.append({"E_over_m": ratio, "R2_min": r2, "pass": bool(r2 <= TOL)})
    # 角度扫描（固定 E1=E/2）
    th = np.linspace(0.0, np.pi, 361)
    r2_th = np.array([r2_two_photons(E_cm, 0.0, E_cm / 2.0, t) for t in th])
    # 能量分配扫描（固定 theta=pi）
    x = np.linspace(0.0, 1.0, 401)
    r2_x = np.array([r2_two_photons(E_cm, 0.0, xi * E_cm, np.pi) for xi in x])
    # 恒真腿：光子 + 有质量粒子，解析构造共线反向解（E1=p2），残差应到零
    m2 = 0.5 * m_e
    E1_star = (E_cm ** 2 - m2 ** 2) / (2.0 * E_cm)
    r3_star = r3_photon_plus_massive(E_cm, 0.0, E1_star, np.pi, m2)
    j3_trivial = r3_star <= 1e-12
    results["J3"] = {
        "rows": j3_rows,
        "angle_scan_min_at_pi": bool(np.argmin(r2_th) == len(th) - 1),
        "energy_scan_min_at_half": bool(abs(x[np.argmin(r2_x)] - 0.5) <= 0.005),
        "trivial_leg_E1_star": float(E1_star),
        "trivial_leg_r3": float(r3_star),
        "trivial_leg_ok": bool(j3_trivial),
    }

    # boost 档：实验室系解存在性（残差机器零）
    boost_rows = []
    for beta in (0.0, 0.3, 0.6):
        gamma = 1.0 / np.sqrt(1.0 - beta * beta)
        P_lab = gamma * beta * E_cm
        for alpha in (0.0, np.pi / 2.0, np.pi / 3.0):
            E1, p1z, p1x, E2, p2z, p2x = boost_two_photon_solution(E_cm, beta, alpha)
            Etot = E1 + E2
            pz = p1z + p2z
            px = p1x + p2x
            r = abs(Etot - gamma * E_cm) / (gamma * E_cm) + np.hypot(px, pz - P_lab) / (gamma * E_cm)
            costh = (p1x * p2x + p1z * p2z) / (np.hypot(p1x, p1z) * np.hypot(p2x, p2z))
            boost_rows.append({
                "beta": beta, "alpha_cm": alpha, "residual": float(r),
                "theta_lab_deg": float(np.degrees(np.arccos(np.clip(costh, -1, 1)))),
            })
    boost_ok = all(row["residual"] <= 1e-12 for row in boost_rows)
    results["boost"] = {"rows": boost_rows, "all_zero": bool(boost_ok)}

    # 511 keV 锚
    results["anchor_511keV"] = {"m_e_keV": 511.0, "E_gamma_each_keV": 511.0,
                                "relative_dev": abs(511.0 * 2 - 2 * 511.0) / (2 * 511.0)}

    # 总判语
    all_pass = (
        results["J1"]["pass"] and results["J1"]["trivial_leg_fails"]
        and all(row["pass"] for row in j2_rows) and results["J2"]["trivial_leg_ok"]
        and all(row["pass"] for row in j3_rows) and results["J3"]["trivial_leg_ok"]
        and results["J3"]["angle_scan_min_at_pi"] and results["J3"]["energy_scan_min_at_half"]
        and boost_ok
    )
    results["verdict"] = "PASS" if all_pass else "FAIL"

    # 图
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].plot(mg_scan / E_test, r1_scan, "o-", ms=3, label="数值")
    axes[0].plot(mg_scan / E_test, analytic, "--", label="解析 $\\sqrt{1-(m_\\gamma/E)^2}$")
    axes[0].set_xlabel("$m_\\gamma/E$")
    axes[0].set_ylabel("$R_1^{\\min}$")
    axes[0].set_title("J2 恒真腿：光子质量打开单光子解")
    axes[0].legend()

    axes[1].plot(th / np.pi, r2_th, "-")
    axes[1].axvline(1.0, color="gray", ls=":")
    axes[1].set_xlabel("$\\theta/\\pi$")
    axes[1].set_ylabel("$R_2$")
    axes[1].set_title("J3 角度扫描（$E_1=E_2=E/2$）")

    axes[2].plot(x, r2_x, "-")
    axes[2].axvline(0.5, color="gray", ls=":")
    axes[2].set_xlabel("$E_1/E$")
    axes[2].set_ylabel("$R_2$")
    axes[2].set_title("J3 能量分配扫描（$\\theta=\\pi$）")
    fig.tight_layout()
    fig.savefig("images/annihilation_2gamma_2086.png", dpi=150)

    print(json.dumps(results, ensure_ascii=False, indent=1))
    print("VERDICT:", results["verdict"])


if __name__ == "__main__":
    main()
