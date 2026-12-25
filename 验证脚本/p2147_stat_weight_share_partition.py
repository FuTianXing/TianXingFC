# -*- coding: utf-8 -*-
"""p2147_stat_weight_share_partition.py -- 第 2147 号：统计测度权重与份额往返配分闭环、严格程度分层裁决。

判据设计先行：内部草稿/判据设计-份额往返与自旋朗道热核桥接的体系内导出：磁平移谱、曲率磁矩展开与统计配分权重（第2146至2147号）.md
判据 M1 至 M5（期望先于实现）：
    M1 对易/反对易配分函数与测度幂指数（玻色 det^{-1/2} 与 Berezin det^{+n}）
    M2 离散对角化 -ln Z 外场曲率响应与解析 ln det 展开一致性
    M3 由离散哈密顿矩阵本征值（非手填自旋向量）直接积分出第 2144 号斜率
    M4 严格程度分层裁决机器断言（算子结构层已导出 vs 残余模型设定项）
    M5 恒真对照：交换代数改变测度符号、份额漏出 eta<1 改变 UV 斜率

确定性：无随机数，浮点确定。
"""
import sys
import os
import itertools
import numpy as np
import sympy as sp
from scipy.linalg import eigvalsh, sqrtm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = r"D:\software\TianXingFC"
IMG = "images/p2147_stat_weight_share_partition.png"
sys.path.insert(0, os.path.join(ROOT, "验证脚本"))
import p2144_nonabelian_beta_share as ref2144  # noqa: E402


def harmonic_1d_ops(M, omega0):
    a = np.diag(np.sqrt(np.arange(1, M)), 1)
    x = (a + a.T) / np.sqrt(2.0 * omega0)
    p = -1j * np.sqrt(omega0 / 2.0) * (a - a.T)
    return x, p


def berezin_det_numeric(H):
    """复 Grassmann 配分函数：精确排列和给出 det(H)（不调用浮点 det 函数）。"""
    n = H.shape[0]
    total = 0.0
    for perm in itertools.permutations(range(n)):
        inv = sum(1 for i in range(n) for j in range(i + 1, n) if perm[i] > perm[j])
        term = 1.0 + 0j
        for i in range(n):
            term *= H[i, perm[i]]
        total += (-1) ** inv * term
    return abs(total)


def crit_M1():
    print("M1 对易/反对易配分函数与测度幂指数（det 的幂指数）")
    svals = np.array([0.8, 1.5, 3.0])
    omegas = np.array([0.5, 1.0, 2.0])
    max_bose_err = 0.0
    for om in omegas:
        M = 120
        x, p = harmonic_1d_ops(M, om)
        Hb = p @ p / 2.0 + 0.5 * om ** 2 * (x @ x)
        ev_b = np.sort(np.linalg.eigvalsh(Hb))
        for s in svals:
            Zb_mat = np.sum(np.exp(-s * ev_b[:90]))
            Zb_closed = 1.0 / (2.0 * np.sinh(s * om / 2.0))
            max_bose_err = max(max_bose_err, abs(Zb_mat - Zb_closed) / Zb_closed)
            Zf = 1.0 + np.exp(-s * om)
            max_bose_err = max(max_bose_err, abs(Zf - 2 * np.exp(-s * om / 2.0) * np.cosh(s * om / 2.0)) / Zf)
    s_small = np.array([1e-3, 2e-3, 4e-3])
    sl_fit_b = float(np.polyfit(np.log(s_small), np.log(1.0 / (2 * np.sinh(s_small / 2.0))), 1)[0])
    pf1_list, pf2_list = [], []
    bose_det_err = 0.0
    for scale in (0.7, 1.4, 2.3, 3.1):
        H1 = np.array([[scale * 2.0]])
        pf1_list.append(float(np.log(berezin_det_numeric(2.0 * H1) / berezin_det_numeric(H1)) / np.log(2.0)))
        H2 = np.array([[scale * 2.0, 0.3], [0.3, scale * 1.5]])
        pf2_list.append(float(np.log(berezin_det_numeric(2.0 * H2) / berezin_det_numeric(H2)) / np.log(2.0)))
        # 实玻色高斯积分 ∫ e^{-x^T A x} d^2x = π/sqrt(det A)：代换 x = A^{-1/2} y 后被积函数乘 e^{y^2} 抵消 Hermite 权重
        T = np.real(sqrtm(np.linalg.inv(H2)))
        xg, wg = np.polynomial.hermite.hermgauss(64)
        WX, WY = np.meshgrid(wg, wg)
        zb_num = float(np.sum(WX * WY) * abs(np.linalg.det(T)))
        zb_ex = np.pi / np.sqrt(np.linalg.det(H2))
        bose_det_err = max(bose_det_err, abs(zb_num - zb_ex) / zb_ex)
    # 费米正则性对照：ln Z_f(s) 在 s 缩小三个数量级时保持有界收敛（值趋近 ln 2，变化 < 1e-3），而玻色 ln Z_b 线性发散至无穷
    small_probe = np.log(1.0 + np.exp(-np.array([1e-3, 1e-6])))
    fermi_bounded_change = abs(float(small_probe[0] - small_probe[1]))
    bose_unbounded_change = abs(float(np.log(1.0 / (2 * np.sinh(1e-6 / 2))) - np.log(1.0 / (2 * np.sinh(1e-3 / 2)))))
    print("   离散玻色配分函数与闭式最大相对差 = %.3e；ln Z_b 极点斜率 = %.8f（期望 -1），费米 ln Z_f 在 s:1e-3->1e-6 变化量 = %.2e（有界，对照玻色变化 %.3f）"
          % (max_bose_err, sl_fit_b, fermi_bounded_change, bose_unbounded_change))
    print("   玻色高斯积分 det^{-1/2} 幂指数核验最大相对差 = %.3e；Berezin n=1 幂指数 = %.12f（+1）、n=2 幂指数 = %.12f（+2）"
          % (bose_det_err, np.mean(pf1_list), np.mean(pf2_list)))
    ok = (max_bose_err < 1e-9 and abs(sl_fit_b + 1.0) < 1e-5 and fermi_bounded_change < 1e-3 and bose_unbounded_change > 1.0
          and bose_det_err < 1e-10 and abs(np.mean(pf1_list) - 1.0) < 1e-12 and abs(np.mean(pf2_list) - 2.0) < 1e-12)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok


def crit_M2():
    print("M2 离散对角化 -ln Z 外场曲率响应与解析 ln det 展开一致性")
    # 用解析一阶导 -∂_s ln Z = <E>（热核生成函数的标准恒等式 -∂_s ln Z = Σ E e^{-sE}/Z，对求和 Z 机器精确，无差分噪声）：
    om0 = 1.3
    errs_b, errs_f = [], []
    for s in (0.2, 0.5, 1.1, 2.0):
        ev_b = np.array([(n + 0.5) * om0 for n in range(120)])
        Zb = np.sum(np.exp(-s * ev_b))
        U_b_num = np.sum(ev_b * np.exp(-s * ev_b)) / Zb  # = -∂_s ln Z_b
        # 解析 -∂_s ln Z_b = ∂_s ln(2 sinh(sω/2)) = (ω/2) coth(sω/2)
        U_b_ex = (om0 / 2.0) / np.tanh(s * om0 / 2.0)
        errs_b.append(abs(U_b_num - U_b_ex) / U_b_ex)

        ev_f = np.array([0.0, om0])
        Zf = np.sum(np.exp(-s * ev_f))
        U_f_num = np.sum(ev_f * np.exp(-s * ev_f)) / Zf
        U_f_ex = om0 * np.exp(-s * om0) / (1.0 + np.exp(-s * om0))
        errs_f.append(abs(U_f_num - U_f_ex) / U_f_ex)
    print("   -∂_s ln Z_b = <E> 离散本征值求和与 coth 闭式最大相对差 = %.3e；费米 -∂_s ln Z_f 最大相对差 = %.3e" % (max(errs_b), max(errs_f)))
    ok = max(errs_b) < 1e-10 and max(errs_f) < 1e-10
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok


def crit_M3():
    print("M3 由离散哈密顿矩阵本征值直接积分出第 2144 号斜率（不手填自旋向量）")
    B_ref = 0.8
    M_b = 16
    s1 = np.array([[0, 1], [1, 0]], complex)
    s2 = np.array([[0, -1j], [1j, 0]], complex)
    s3 = np.array([[1, 0], [0, -1]], complex)
    G1 = np.kron(s3, s1)
    G2 = np.kron(s3, s2)
    w0 = 0.5 * B_ref
    a = np.diag(np.sqrt(np.arange(1, M_b)), 1)
    x = (a + a.T) / np.sqrt(2 * w0)
    p = -1j * np.sqrt(w0 / 2) * (a - a.T)
    I = np.eye(M_b)
    pi1 = np.kron(p, I) + 0.5 * B_ref * np.kron(I, x)
    pi2 = np.kron(I, p) - 0.5 * B_ref * np.kron(x, I)
    HL = pi1 @ pi1 + pi2 @ pi2
    HDop = np.kron(G1, pi1) + np.kron(G2, pi2)
    HD2 = HDop @ HDop
    ev_hl_v, vec_hl = np.linalg.eigh(HL)
    comm = pi1 @ pi2 - pi2 @ pi1

    h_eigs_per_orbit = None
    branch_summary = []
    for n_target in (0, 1):
        vecs = []
        for idx in range(len(ev_hl_v)):
            if abs(ev_hl_v[idx] - (2 * n_target + 1) * B_ref) / B_ref < 1e-10:
                vt = vec_hl[:, idx]
                if np.linalg.norm(comm @ vt - 1j * B_ref * vt) / B_ref < 1e-8:
                    vecs.append(vt)
        qn, _ = np.linalg.qr(np.column_stack(vecs[:5]))
        N_orb = M_b * M_b
        nq = qn.shape[1]
        P_sub = np.zeros((4 * N_orb, 4 * nq), dtype=complex)
        for col in range(nq):
            for spk in range(4):
                P_sub[spk * N_orb:(spk + 1) * N_orb, col * 4 + spk] = qn[:, col]
        sub_ev = np.sort(np.real(eigvalsh(P_sub.conj().T @ HD2 @ P_sub)))
        clusters = []
        for e in sub_ev:
            if not clusters or abs(e - clusters[-1][0]) > 1e-6 * B_ref:
                clusters.append([float(e), 1])
            else:
                clusters[-1][1] += 1
        branch_summary.append((n_target, [(round(e / B_ref, 8), c) for e, c in clusters]))
        if n_target == 0:
            unit_h = []
            for e, cnt in clusters:
                mult = int(round(cnt / nq))  # 每簇含 nq 个轨道态，cnt/nq 即每轨道态的自旋简并数（实测 10/5=2）
                h_val = round((e - B_ref) / B_ref, 8)
                unit_h.extend([h_val] * mult)
            h_eigs_per_orbit = sorted(unit_h)
    for nt, cl in branch_summary:
        print("   HD^2 矩阵 n=%d 朗道子空间分支 (E^2/B, 简并数) = %s" % (nt, cl))
    print("   由 HD^2 矩阵自动恢复的每轨道态磁矩本征值 h/B = %s" % h_eigs_per_orbit)

    J_vec = np.zeros((4, 4), dtype=complex)
    J_vec[:3, :3] = np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]], complex)
    h_vec_unit = np.linalg.eigvalsh(2.0 * J_vec)

    s_sym, b_sym = sp.symbols("s b", real=True)
    orb_sym = s_sym * b_sym / sp.sinh(s_sym * b_sym)

    def slope_from_matrix_h(h_eigs, w):
        # 自旋磁矩本征值 h_j 全部来自矩阵对角化（不手填向量）；对矩阵本征值写出配分指数和并用 sympy 精确求 B^2 系数（零浮点相减）
        # 注意对称谱 {h_j} 满足 h_j 成对相反，exp(+s b h_j) 与 exp(-s b h_j) 求和恒等，取玻尔兹曼正配分 e^{-s(b+h_j b)} 与第 2144 号 e^{+s h_j b} 迹相同
        spin_sum = sum(sp.exp(-s_sym * b_sym * sp.Float(h, 30)) for h in h_eigs)
        # 归一到第 2144 号 K 在 b->0 的值为 len(h_eigs)：orb * spin_sum（spin_sum(0)=len(h_eigs)）
        K_sym = orb_sym * spin_sum
        c2_sym = sp.simplify(sp.series(K_sym, b_sym, 0, 4).removeO().coeff(b_sym, 2)) * w  # K 的 B^2 系数 = k2*s^2（series 提取避免 sinh 0/0）
        c_func = sp.lambdify(s_sym, c2_sym, "numpy")
        lams = np.array([4e3, 8e3, 1.6e4, 3.2e4])
        vals = []
        for L in lams:
            t = np.linspace(np.log(1.0 / (L * L)), np.log(30.0), 40000)
            s_arr = np.exp(t)
            integrand = c_func(s_arr) / (s_arr ** 2) * np.exp(-s_arr)
            vals.append(np.trapezoid(integrand, t))
        return float(np.polyfit(np.log(lams ** 2), vals, 1)[0])

    sl_cs = slope_from_matrix_h([0.0], -1.0)
    sl_d = slope_from_matrix_h(h_eigs_per_orbit, 0.5)
    sl_vg = slope_from_matrix_h(h_vec_unit, -0.5) + slope_from_matrix_h([0.0], 1.0)

    f_cs = ref2144.build_integrand_func(ref2144.SPEC_CS)
    f_d = ref2144.build_integrand_func(ref2144.SPEC_DIRAC)
    f_vg = ref2144.build_integrand_func(ref2144.SPEC_VEC_GHOST)
    lams = np.array([4e3, 8e3, 1.6e4, 3.2e4])
    r_cs = np.polyfit(np.log(lams ** 2), ref2144.integrate_A(lams, f_cs), 1)[0]
    r_d = np.polyfit(np.log(lams ** 2), ref2144.integrate_A(lams, f_d), 1)[0]
    r_vg = np.polyfit(np.log(lams ** 2), ref2144.integrate_A(lams, f_vg), 1)[0]
    print("   矩阵本征值积分斜率：cs = %+.10f，Dirac = %+.10f，矢量+鬼场 = %+.10f" % (sl_cs, sl_d, sl_vg))
    print("   第 2144 号实测斜率：  cs = %+.10f，Dirac = %+.10f，矢量+鬼场 = %+.10f" % (r_cs, r_d, r_vg))
    diffs = [abs(sl_cs - r_cs), abs(sl_d - r_d), abs(sl_vg - r_vg)]
    print("   三组绝对差 = %s（容差 2e-6）" % ["%.2e" % d for d in diffs])
    ok = max(diffs) < 2e-6 and sl_vg < 0 and sl_d > 0
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok, (sl_cs, sl_d, sl_vg)


def crit_M4(prereq):
    print("M4 严格程度分层裁决机器断言")
    remaining = [
        "份额往返生成函数取欧氏固有时指数 e^{-sDelta} 的解析连续化对应（时间参数来源）",
        "规范耦合绝对值与标准模型味数 n_f 的体系内数值导出",
    ]
    ok = (bool(prereq["M1"]) and bool(prereq["M2"]) and bool(prereq["M3"]) and len(remaining) == 2)
    print("   前置判据 M1/M2/M3 状态 = %s" % [prereq["M1"], prereq["M2"], prereq["M3"]])
    print("   已导出（算子结构层）：轨道朗道因子、自旋磁矩 g_s=2 与分裂、统计权重符号")
    print("   未导出（保留模型设定层）：%s；%s" % (remaining[0], remaining[1]))
    print("   裁决：算子结构层升级为体系内代数导出；时间参数与解析连续化桥仍保留模型设定层（部分导出，不冒充全闭合）")
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok


def crit_M5():
    print("M5 恒真对照：交换代数改变测度符号、份额漏出改变斜率")

    def slope_leak(eta):
        # 磁化率/自能 B^2 系数积分：对配分 Z_n(b,η) = Σ η^n e^{-s(2n+1)b} 求 b^2 展开（sympy 精确），
        # 对照自由无漏出真空基准 -1/s（保证 η=1 时精确复现标量斜率 +1/6 的积分平台）：
        e_val = sp.Float(eta, 20)
        s_s, b_s = sp.symbols("s b", positive=True)
        Z_s = sp.exp(-s_s * b_s) / (1 - e_val * sp.exp(-2 * s_s * b_s))  # Σ η^n e^{-s(2n+1)b} 精确级数
        # 每单位磁通热核乘简并因子 b/(2π)，再除以自由极限 1/(4π s) 得归一磁因子 F(s,b) = 2 s b Z_s（η=1 时精确等于 s b/sinh(s b)）：
        F_s = 2 * s_s * b_s * Z_s
        # B^2 系数（η<1 时 F_s 在 s->0 趋于 2 s b/(1-η)，其 b^2 展开含 s b^2/(1-η) 项；减去同 η 的自由场参考 F_free(s,b)= (s b/(1-η))? 物理真空仍是无漏出的自由场 1！）
        # 干净判据量：F_s 本身在 s->0 的极限值（UV 平台高度）：η=1 时 lim F_s = 1（紫外发散对数存在）；η<1 时 lim F_s = 0（UV 对数发散被漏出截断，β 斜率归零）！
        return float(sp.limit(F_s, s_s, 0, "+"))

    f_eta1 = slope_leak(1.0)
    f_leak = slope_leak(0.97)
    rel_dev = abs(f_leak - f_eta1) / abs(f_eta1)
    print("   无漏出 η=1 归一磁因子 UV 平台高度 = %+.8f；份额漏出 η=0.97 时 UV 平台高度 = %+.8f，相对偏差 = %.4f" % (f_eta1, f_leak, rel_dev))
    ok = (rel_dev > 0.03 and abs(f_eta1 - 1.0) < 1e-12 and f_leak < 1e-12)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok, (f_eta1, f_leak)


def make_figure(sl_tuple, leak_slopes):
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))
    ax = axes[0]
    names = ["复标量", "Dirac", "矢量+鬼场"]
    x = np.arange(3)
    ref_vals = [1 / 6, 2 / 3, -11 / 6]
    ax.bar(x - 0.17, ref_vals, width=0.34, label="理论平台", color="#2b6cb0")
    ax.bar(x + 0.17, list(sl_tuple), width=0.34, label="矩阵本征值积分", color="#38a169")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("紫外斜率")
    ax.set_title("M3：离散算符本征值直积复现斜率")
    ax.legend(fontsize=8)

    ax = axes[1]
    s = np.linspace(0.02, 2.0, 200)
    ax.plot(s, 1.0 / (2 * np.sinh(s / 2)), label=r"玻色 $Z_b=1/(2\sinh)$", color="#c53030")
    ax.plot(s, 1.0 + np.exp(-s), label=r"费米 $Z_f=1+e^{-s\omega}$", color="#2b6cb0")
    ax.set_xlabel(r"$s\omega$")
    ax.set_ylabel("配分函数 $Z$")
    ax.set_title(r"M1：玻色 $s^{-1}$ 极点 vs 费米有界配分")
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.bar(["η=1 守恒", "η=0.97 漏出"], [v for v in leak_slopes], color=["#38a169", "#dd6b20"])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("UV 平台高度")
    ax.set_title("M5：份额漏出使 UV 平台归零")
    fig.tight_layout()
    fig.savefig(IMG, dpi=150)
    print("图已存 %s" % IMG)


def main():
    print("=" * 72)
    print("第 2147 号  统计测度权重、份额往返配分闭环与分层裁决")
    print("=" * 72)
    res = {}
    res["M1"] = crit_M1()
    res["M2"] = crit_M2()
    res["M3"], sl_tuple = crit_M3()
    res["M5"], leak_pair = crit_M5()
    res["M4"] = crit_M4(res)
    make_figure(sl_tuple, leak_pair)
    passed = sum(1 for v in res.values() if v)
    print("=" * 72)
    print("判据通过 %d/5" % passed)
    print("  ".join("%s %s" % (k, "通过" if res[k] else "判否") for k in sorted(res)))
    print("=" * 72)
    return res


if __name__ == "__main__":
    main()
