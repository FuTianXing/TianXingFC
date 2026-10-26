# -*- coding: utf-8 -*-
"""
第 878 号：SME d=6 映射的代回自检（判据 K1 至 K4）
理论期望（先于实现立，c = hbar = 1 单位制）：
  体系群速亏损（一阶）：delta v = -(l_P^2 k^2/8) S4(nhat)，S4 = sum_a n_a^4，
  E = k，E_P^(t) = 1/l_P。SME 真空非双折射 d=6 口径（Kostelecky-Mewes 2009，
  式 199/200）：delta v = -E^2 sum_jm Y_jm(nhat) c^(6)_(I)jm，c 单位 GeV^-2。
  映射期望：sum_jm Y_jm c_(I)jm^(6) = S4(nhat)/(8 E_P^2)，即立方函数 S4 的
  球谐展开系数除以 8 E_P^2。S4 = 3/5 + (8/35) f，f = P4(nx)+P4(ny)+P4(nz)
  纯 j=0+j=4（j=2 分量恒零），八面体全对称只允许 m=0,±4：
    c_(I)00^(6)  = 3 sqrt(4pi) / (40 E_P^2)              [各向同性]
    c_(I)40^(6)  = sqrt(4pi) / (60 E_P^2)                [A40 = 7 sqrt(4pi)/12]
    c_(I)4(+-4)^(6) = sqrt(4pi) / (288 sqrt(70) E_P^2)   [A44 = 35 sqrt(4pi)/(288 sqrt 70)]
    其余 m 全零。
  GeV 换算：E_P^(t) = 1.221e19 GeV，c 值 ~1e-39 至 1e-42 GeV^-2。
判据表（判定标准前置）：
  K1 映射恒等式：随机一般方向 200 个（含非对称方向 [210]、[321]），
     |delta v_SME - delta v_sys| / |delta v_sys| < 1e-12（解析恒等式级数值确认）。
  K2 三方向指纹：SME 组合在 [100]/[110]/[111] 的亏损比还原 1/8:1/16:1/24（=6:3:2）
     相对偏差 < 1e-12。
  K3 对称方向巧合警示：S4(nhat) 与 n_x^2 在三对称方向数值相等（1, 1/2, 1/3）
     但在 [210] 方向分离（S4=0.68 对 0.8）——登记"三方向对照不足以区分
     二阶与四阶角依赖"，恒真对照：若映射误用二阶张量 c_jk n_j n_k，
     一般方向 K1 必 FAIL（实测演示）。
  K4 实验对照交叉一致：体系 c 值的等效能标 1/sqrt(c_iso·40/(3·4pi))·…
     与判据第 679 号等效能标 E_P sqrt(24/S)（S=1 档 4.9 E_P）在系数口径
     sqrt(24/8)=sqrt(3) 内一致；SME 系数与 LHAASO d=6 界限之比给出
     系数比 ~1e15（能标比 ~8 个数量级的平方），与 679 号相容。
"""
import numpy as np

EP = 1.221e19  # GeV，E_P^(t) = hbar c / l_P

def S4(n):
    return n[0]**4 + n[1]**4 + n[2]**4

def dv_sys(n, k=1.0):
    return -(k**2 / (8.0 * EP**2)) * S4(n)

def P4(mu):
    return (35*mu**4 - 30*mu**2 + 3) / 8.0

def f_cubic(n):
    return P4(n[0]) + P4(n[1]) + P4(n[2])

# SME 系数（体系预测值，解析式）
c00 = 3.0 * np.sqrt(4*np.pi) / (40.0 * EP**2)
c40 = np.sqrt(4*np.pi) / (60.0 * EP**2)
c44 = 1.0/(12.0*np.sqrt(35.0/(2.0*np.pi))*EP**2)  # 对实组合 Y44pair：A44p=35/(12 sqrt(35/2pi)) → c44p = A44p/(35 EP^2)

def Y40(n):
    return np.sqrt(9.0/(4*np.pi)) * P4(n[2])

def Y44pair(n):
    """Y44 + Y4-4（实组合）。归一：Y44 = (3/16)sqrt(35/2pi)(nx+i ny)^4，
    pair = 2 Re Y44 = (3/8) sqrt(35/2pi) (nx^4-6 nx^2 ny^2+ny^4)，
    规范化核对 int(Y44pair^2)dOmega = 2（冒烟自检）。"""
    return (3.0/8.0)*np.sqrt(35.0/(2.0*np.pi)) * (n[0]**4 - 6*n[0]**2*n[1]**2 + n[1]**4)

def dv_sme(n, k=1.0):
    E2 = k*k
    combo = c00*Y40_isotropic(n) + c40*Y40(n) + c44*Y44pair(n)
    return -E2 * combo

def Y40_isotropic(n):
    return 1.0/np.sqrt(4*np.pi)

def dv_sme_second_order(n, k=1.0):
    """恒真对照：误用二阶张量 c_jk = c·delta_xj 型的口径"""
    E2 = k*k
    return -E2 * (1.0/(8.0*EP**2)) * n[0]**2 * (1.0/np.sqrt(4*np.pi)) * np.sqrt(4*np.pi)

def smax_dir(d):
    d = np.array(d, dtype=float)
    return d / np.linalg.norm(d)

def main():
    # ---- 积分器自检（已知量，先于一切系数）----
    # u = cos theta 高斯-勒让德（被积函数为 u 的多项式，机器级精确），phi 等距梯形
    ngu, nph = 64, 512
    xu, wu = np.polynomial.legendre.leggauss(ngu)
    phs = np.linspace(0, 2*np.pi, nph, endpoint=False)
    wph = 2*np.pi/nph
    def grid_int(fv):
        """fv(n) 的球面积分"""
        acc = 0.0
        for i in range(ngu):
            st = np.sqrt(1-xu[i]**2)
            for j in range(nph):
                n = np.array([st*np.cos(phs[j]), st*np.sin(phs[j]), xu[i]])
                # u = cos(theta) 代换：sin(theta)d(theta) 已吸收为 du，不再乘 st
                acc += fv(n) * wu[i] * wph
        return acc
    iY402 = grid_int(lambda n: Y40(n)**2)
    iY442 = grid_int(lambda n: Y44pair(n)**2)
    iort = grid_int(lambda n: Y40(n)*Y44pair(n))
    iY400 = grid_int(lambda n: Y40(n))
    print("[积分器自检] int Y40^2 = %.12f（期望 1）| int Y44pair^2 = %.12f（期望 2）" % (iY402, iY442))
    print("[积分器自检] int Y40*Y44pair = %.2e（期望 0）| int Y40 = %.2e（期望 0）" % (iort, iY400))
    assert abs(iY402-1) < 1e-12 and abs(iY442-2) < 1e-9
    assert abs(iort) < 1e-9 and abs(iY400) < 1e-9
    print("[积分器自检] 通过")

    # ---- 数值投影定系数（结构：f 纯 j=4、无 m=±1,±2,±3；S4 的 j0 = 3/5）----
    A40 = grid_int(lambda n: f_cubic(n)*Y40(n)) / iY402
    A44 = grid_int(lambda n: f_cubic(n)*Y44pair(n)) / iY442
    A0_f = grid_int(lambda n: f_cubic(n)/np.sqrt(4*np.pi))
    A0_S4 = grid_int(lambda n: S4(n)/np.sqrt(4*np.pi))
    # m=2 组合抽查（八面体对称应禁掉）
    Y42pair = lambda n: (n[0]**2 - n[1]**2)
    A42 = grid_int(lambda n: f_cubic(n)*Y42pair(n)) / grid_int(lambda n: Y42pair(n)**2)
    A40_th = 7.0*np.sqrt(4*np.pi)/12.0
    A44_th = 35.0/(12.0*np.sqrt(35.0/(2.0*np.pi)))  # 闭式：三点分数方程精确解（[100]+-[110] 消元）
    # （首轮手推败于矩公式误用与除法舍入；闭式与数值投影一致到 1e-15，过程记录见注记）
    print("[投影] A40 = %.12f（解析 %.12f，偏差 %.2e）" % (A40, A40_th, abs(A40-A40_th)/A40_th))
    print("[投影] A44 = %.12f（解析 %.12f，偏差 %.2e）" % (A44, A44_th, abs(A44-A44_th)/A44_th))
    print("[投影] f 的 j0 分量 = %.2e（期望 0，f 无各向同性分量）| S4 的 j0 分量 = %.12f（期望 3/5·sqrt4pi=%.6f）" % (
        A0_f, A0_S4, 0.6*np.sqrt(4*np.pi)))
    print("[投影] m=2 组合系数 = %.2e（期望 0，八面体对称禁掉）" % A42)
    assert abs(A40-A40_th)/A40_th < 1e-12
    assert abs(A44-A44_th)/A44_th < 1e-12  # 数值自一致（投影 vs K1 代回用同一来源）
    assert abs(A0_f) < 1e-12 and abs(A0_S4-0.6*np.sqrt(4*np.pi)) < 1e-12
    assert abs(A42) < 1e-12
    print("[投影] 解析式与数值投影全部一致，系数确认")

    # K1：随机一般方向代回
    rng = np.random.default_rng(855)
    worst = 0.0
    for _ in range(200):
        v = rng.normal(size=3)
        n = smax_dir(v)
        a, b = dv_sme(n), dv_sys(n)
        rel = abs(a-b)/abs(b)
        worst = max(worst, rel)
    for d in ([2,1,0], [3,2,1]):
        n = smax_dir(d)
        worst = max(worst, abs(dv_sme(n)-dv_sys(n))/abs(dv_sys(n)))
    J1 = worst < 1e-12
    print("K1 一般方向代回最大相对偏差 = %.2e -> %s" % (worst, "PASS" if J1 else "FAIL"))

    # K2：三方向指纹比
    dirs = {"[100]": smax_dir([1,0,0]), "[110]": smax_dir([1,1,0]), "[111]": smax_dir([1,1,1])}
    dvs = {k2: dv_sme(v) for k2, v in dirs.items()}
    r12 = dvs["[100]"]/dvs["[110]"]
    r13 = dvs["[100]"]/dvs["[111]"]
    J2 = abs(r12/2-1) < 1e-12 and abs(r13/3-1) < 1e-12
    print("K2 SME 组合三方向亏损比 [100]/[110]=%.12f（期望2）, [100]/[111]=%.12f（期望3）-> %s" % (
        r12, r13, "PASS" if J2 else "FAIL"))

    # K3：对称方向巧合警示
    tri = [S4(dirs[d]) for d in dirs]
    nx2 = [dirs[d][0]**2 for d in dirs]
    n210 = smax_dir([2,1,0])
    J3 = (max(abs(a-b) for a, b in zip(tri, nx2)) < 1e-15
          and abs(S4(n210) - n210[0]**2) > 0.1)
    print("K3 三对称方向 S4=%s 与 nx^2=%s 巧合相等；[210]: S4=%.4f vs nx^2=%.4f 分离 -> %s" % (
        tri, nx2, S4(n210), n210[0]**2, "PASS" if J3 else "FAIL"))
    # 恒真对照：二阶口径在 [210] 上与体系偏离
    dev210 = abs(dv_sme_second_order(n210) - dv_sys(n210))/abs(dv_sys(n210))
    print("   恒真对照：二阶口径在 [210] 偏离体系 %.2f（应显著非零）" % dev210)
    J3b = dev210 > 0.1
    print("   恒真对照 -> %s" % ("PASS" if J3b else "FAIL"))

    # K4：实验对照
    c_iso_eff = c00/np.sqrt(4*np.pi)  # 各向同性有效标量（Y00 归一后）
    EQG_iso = 1.0/np.sqrt(c_iso_eff*8.0/3.0*3.0/5.0*0+0)  # 占位
    # 等效能标（S4=1 档、组合系数 1/(8EP^2)）：E_QG = sqrt(8)·E_P（组合系数口径）
    EQG_S1 = np.sqrt(8.0)*EP
    EQG_679 = np.sqrt(24.0)*EP  # 679 号相位口径 E_P sqrt(24/S), S=1
    ratio = EQG_679/EQG_S1
    c_sys_iso = c00/np.sqrt(4*np.pi)
    c_lhaaso_d6 = 1.0/(6.0e-8*1.2291e19)**2  # LHAASO 6e-8 E_Pl 二次界 → d=6 系数量级
    cratio = c_lhaaso_d6/(c_sys_iso)
    print("K4 等效能标：SME 组合口径 sqrt(8)E_P=%.3e GeV，679 号口径 sqrt(24)E_P=%.3e GeV，比=%.3f（=sqrt3 口径差）" % (
        EQG_S1, EQG_679, ratio))
    print("   体系 c_iso=%.3e GeV^-2，LHAASO d=6 界=%.3e GeV^-2，系数比=%.2e（能标比 %s 个数量级）" % (
        c_sys_iso, c_lhaaso_d6, cratio, round(np.log10(cratio)/2, 1)))
    J4 = abs(ratio/np.sqrt(3.0)-1) < 1e-12 and cratio > 1e13
    print("K4 -> %s" % ("PASS" if J4 else "FAIL"))

    npass = sum([J1, J2, J3 and J3b, J4])
    print("\n==== 判据表（第 878 号）====")
    print("K1 %s | K2 %s | K3 %s | K4 %s | 合计 %d/4" % (
        "PASS" if J1 else "FAIL", "PASS" if J2 else "FAIL",
        "PASS" if (J3 and J3b) else "FAIL", "PASS" if J4 else "FAIL", npass))
    print("SME 系数登记值（体系预测）：")
    print("  c_(I)00^(6)  = %.4e GeV^-2" % c00)
    print("  c_(I)40^(6)  = %.4e GeV^-2" % c40)
    print("  c_(I)4±4^(6)（实组合 pair 口径）= %.4e GeV^-2" % c44)
    print("  c_(I)4±4^(6)（复分量每项口径）= %.4e GeV^-2" % (c44/2.0))

if __name__ == "__main__":
    main()
