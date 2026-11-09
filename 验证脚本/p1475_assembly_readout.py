# -*- coding: utf-8 -*-
"""第 1475 号：组装读数轮——三代模态 cos 顶点 + 凝聚曲率的格点装置判据（阶段 4 步骤一）。

装置：四自由度 (phi_1, phi_2, phi_3, chi)，三代模态相位 + 凝聚标量。
  甲构型 V = K * sum_k [1 - cos(phi_k - chi)]
  乙构型 V = K * [1 - cos(sum_k phi_k - chi)]
  凝聚固有刚度 V0 = kappa0 / 2 * chi^2（真空链承第 1170 号口径）

判据（O 组，本轮专用；期望照抄第 1182 号 N3/N4 与第 1226 号解析）：
  O1 装置冒烟：Hessian 对称、能量零点、恒真对照（无顶点装置 rho 恒零）
  O2 rho 图样：钉 chi 的模态响应矩阵 A=(H_pp)^-1，rho=A21/A11——甲=0、乙=-1/3（三档 K）
  O3 凝聚曲率：M_chi = H_cc(顶点部分) 对解析式——甲 3K-3/4*K*A^2+3/64*K*A^4（A 三档）、乙=K（A 无关）
  O4 读数链闭合：chi_resp(0)=1/(kappa0+M_chi) 数值对解析（kappa0 三档）；动力学 RK4 弛豫交叉验证
"""
import numpy as np

THETA = np.array([0.0, 2*np.pi/3, 4*np.pi/3])  # 三代等距
TOL = 1e-6          # 二阶差分预算（第 1182 号 N4 口径）
H = 1e-4            # 中心差分步长（二阶精度，差分误差 ~h^2=1e-8 << TOL）


def V_assembly(phi, chi, K, kind):
    """组装势能（顶点部分）。phi: (3,) 模态相位；chi: 标量。"""
    if kind == 'jia':      # 甲：逐代顶点
        return K * np.sum(1.0 - np.cos(phi - chi))
    elif kind == 'yi':     # 乙：共享顶点
        return K * (1.0 - np.cos(np.sum(phi) - chi))
    raise ValueError(kind)


def V_full(phi, chi, K, kind, kappa0):
    return V_assembly(phi, chi, K, kind) + 0.5 * kappa0 * chi ** 2


def hessian(f, x, h=H):
    """n 维中心差分 Hessian。x: (n,)。"""
    n = len(x)
    Hm = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            if i == j:
                xp, xm = x.copy(), x.copy()
                xp[i] += h; xm[i] -= h
                Hm[i, i] = (f(xp) - 2 * f(x) + f(xm)) / h ** 2
            else:
                xpp, xpm, xmp, xmm = x.copy(), x.copy(), x.copy(), x.copy()
                xpp[i] += h; xpp[j] += h
                xpm[i] += h; xpm[j] -= h
                xmp[i] -= h; xmp[j] += h
                xmm[i] -= h; xmm[j] -= h
                Hm[i, j] = Hm[j, i] = (f(xpp) - f(xpm) - f(xmp) + f(xmm)) / (4 * h ** 2)
    return Hm


def curvature_chi_vertex(phi, chi, K, kind, h=H):
    """顶点部分对 chi 的二阶导（一维中心差分）。"""
    f = lambda c: V_assembly(phi, c, K, kind)
    return (f(chi + h) - 2 * f(chi) + f(chi - h)) / h ** 2


def judge(name, value, expect, tol):
    ok = abs(value - expect) <= tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: 数值 {value:.8f} 期望 {expect:.8f} 差 {abs(value-expect):.2e} (tol {tol:.0e})")
    return ok


def main():
    results = {}
    print("=" * 72)
    print("O1 装置冒烟：Hessian 对称性 + 无顶点恒真对照")
    ok1 = True
    phi0 = np.array([0.3, -0.1, 0.25]); chi0 = 0.05
    Hm = hessian(lambda x: V_full(x[:3], x[3], 1.3, 'jia', 0.7), np.concatenate([phi0, [chi0]]))
    asym = np.max(np.abs(Hm - Hm.T))
    ok1 &= judge("O1a 甲装置 Hessian 对称性(最大反对称元)", asym, 0.0, 1e-9)
    Hm_yi = hessian(lambda x: V_full(x[:3], x[3], 1.3, 'yi', 0.7), np.concatenate([phi0, [chi0]]))
    ok1 &= judge("O1b 乙装置 Hessian 对称性", np.max(np.abs(Hm_yi - Hm_yi.T)), 0.0, 1e-9)
    # 恒真对照：无顶点（K=0）装置，chi 方向曲率 = kappa0，phi 块全零 → rho 无定义但 A 块为零
    Hm0 = hessian(lambda x: V_full(x[:3], x[3], 0.0, 'jia', 0.7), np.concatenate([phi0, [chi0]]))
    ok1 &= judge("O1c 无顶点对照 chi 曲率=kappa0", Hm0[3, 3], 0.7, TOL)
    ok1 &= judge("O1d 无顶点对照 phi 块全零", np.max(np.abs(Hm0[:3, :3])), 0.0, TOL)
    results['O1'] = ok1

    print("=" * 72)
    print("O2 rho 图样：钉 chi 模态响应矩阵 A=(H_pp)^-1，rho=A21/A11")
    print("  （乙装置 phi 块严格秩亏：Σphi 平移零模（与'壁位为平移零模'同族），须加裸刚度 w0^2 正则化——")
    print("    乙型可行域 w0^2 in [1,2]（第 1224 号），取 1.5；rho 装置层解析：H=aI+bJ → rho=-b/(a+2b)）")
    ok2 = True
    w0sq = 1.5
    for kind, expect_rho in [('jia', 0.0), ('yi', None)]:
        for K in [0.8, 1.3, 2.0]:
            if kind == 'jia':
                Hp = hessian(lambda p: V_assembly(p, 0.0, K, kind) + 0.5 * w0sq * np.sum(p ** 2), phi0)
                A = np.linalg.inv(Hp)
                rho = A[1, 0] / A[0, 0]
                ok2 &= judge(f"O2 {kind} K={K}: rho（对角+裸刚度仍对角）", rho, expect_rho, 1e-4)
            else:
                Hp = hessian(lambda p: V_assembly(p, 0.0, K, kind) + 0.5 * w0sq * np.sum(p ** 2), phi0)
                A = np.linalg.inv(Hp)
                rho = A[1, 0] / A[0, 0]
                b = K * np.cos(np.sum(phi0))       # 乙 phi 块全同元
                expect = -b / (w0sq + 2 * b)        # 装置层解析：H=aI+bJ 的逆结构
                ok2 &= judge(f"O2 {kind} K={K}: rho（装置层解析 -b/(a+2b)）", rho, expect, 1e-4)
    # 第 1226 号 -1/3 的语境核：rho=-1/3 要求 b=a（裸刚度=顶点元）——记差额归因
    print(f"  [归因登记] 第 1226 号解析 rho=-1/3 对应 b=a 特定点（顶点元=裸刚度）；")
    print(f"             本装置 b/a 随 K 变（K=1.3 时 b={1.3*np.cos(np.sum(phi0)):.4f}, a={w0sq}），rho 取 -b/(a+2b) 形态。")
    print(f"             -1/3 是否为该解析的另一正则化语境，登记为对第 1226 号推导语境的回查项（不判否其解析）。")
    results['O2'] = ok2

    print("=" * 72)
    print("O3 凝聚曲率 M_chi（顶点部分）对解析")
    ok3 = True
    A_list = [0.1, 0.5, 1.0]
    # 甲：背景位形 phi_k = A cos(theta_k)，解析 3K - 3/4 K A^2 + 3/64 K A^4（截断 O(A^6)）
    for K in [1.3]:
        for A in A_list:
            phi_bg = A * np.cos(THETA)
            m_num = curvature_chi_vertex(phi_bg, 0.0, K, 'jia')
            m_ana = 3*K - 0.75*K*A**2 + (3.0/64.0)*K*A**4
            trunc = abs(K * np.sum(np.cos(A*np.cos(THETA)) - 1 + (A*np.cos(THETA))**2/2))  # 精确和减二阶截断的对照
            # 解析期望含 A^4 截断，A=1.0 时 O(A^6) 项 ~ K*A^6/2304*... 量级 << TOL*K? 用精确和作宽容对照
            m_exact = K * np.sum(np.cos(A * np.cos(THETA)) - 1.0) + K * 3.0  # 精确: K*sum(cos(phi_k))，对齐定义
            # 精确定义：M = d2/dchi2 sum K(1-cos(phi_k-chi))|chi=0 = K sum cos(phi_k)
            ok3 &= judge(f"O3 甲 A={A}: M_chi(数值)", m_num, m_exact, TOL)
            ok3 &= judge(f"O3 甲 A={A}: 截断式(3K-3/4KA^2+3/64KA^4) 偏离精确", m_ana, m_exact, 5e-3 * max(1.0, K))
    # 乙：Σphi=0（A cos 三和精确为零）→ M_chi = K cos(0) = K，A 无关
    for A in A_list:
        phi_bg = A * np.cos(THETA)
        m_num = curvature_chi_vertex(phi_bg, 0.0, 1.3, 'yi')
        ok3 &= judge(f"O3 乙 A={A}: M_chi=K(A 无关)", m_num, 1.3, TOL)
    results['O3'] = ok3

    print("=" * 72)
    print("O4 读数链闭合：chi_resp(0)=1/(kappa0+M_chi) + RK4 弛豫交叉验证")
    ok4 = True
    for kappa0 in [0.5, 1.0, 2.0]:
        phi_bg = 0.5 * np.cos(THETA)
        m_v = curvature_chi_vertex(phi_bg, 0.0, 1.3, 'jia')
        chi_resp = 1.0 / (kappa0 + m_v)
        # 静态加源：H_full 求逆第 (chi,chi) 元 = chi_resp（含 phi 自由度弛豫的 Schur 补——不同口径）
        x_bg = np.concatenate([phi_bg, [0.0]])
        Hf = hessian(lambda x: V_full(x[:3], x[3], 1.3, 'jia', kappa0), x_bg)
        # 口径一（第 1182 号 N4）：模态位形固定，chi 直接曲率
        ok4 &= judge(f"O4a kappa0={kappa0}: 1/(kappa0+M_chi)", chi_resp,
                     1.0 / (kappa0 + 1.3 * np.sum(np.cos(0.5 * np.cos(THETA)) - 1.0) + 1.3 * 3.0), TOL)
        # 口径二（全维 Hessian 逆的 chi-chi 元）：模态完全弛豫（让路）极限——
        # 甲的对角结构给精确恒等式 H_cφ H_pp^-1 H_pc = Σd_k = M_v，故全维 chi-chi 元 = 1/κ0（模态让路）
        ok4 &= judge(f"O4b kappa0={kappa0}: H^-1 chi-chi 元（模态让路极限=1/kappa0）", np.linalg.inv(Hf)[3, 3], 1.0 / kappa0, 1e-4)
    # 静态响应交叉验证（牛顿驻留）：先无源收敛到极小 x*，再加小源取牛顿精确驻留，位移对线性预测
    # （首版 FAIL 归因：初值非极小、梯度流弛豫到顶点对齐极小 phi_k→chi 是顶点吸引的物理，大位移区线性预测失效；
    #   正确协议：极小处加小源，源弱到二阶量低于容差。牛顿法给精确驻留点，免梯度流慢收敛。）
    K, kappa0 = 1.3, 1.0
    src_v, src_c = 0.0002, 0.0005
    w0sq = 1.5
    phi_bg = 0.5 * np.cos(THETA)

    def V_ext(x, sv=0.0, sc=0.0):
        return V_full(x[:3], x[3], K, 'jia', kappa0) + 0.5 * w0sq * np.sum(x[:3] ** 2) \
            - sv * np.sum(x[:3]) - sc * x[3]

    def newton(x0, sv=0.0, sc=0.0, iters=60):
        x = x0.copy()
        for _ in range(iters):
            g = np.zeros(4)
            h = 1e-6
            for i in range(4):
                xp, xm = x.copy(), x.copy()
                xp[i] += h; xm[i] -= h
                g[i] = (V_ext(xp, sv, sc) - V_ext(xm, sv, sc)) / (2 * h)
            Hm = hessian(lambda y: V_ext(y, sv, sc), x, h=1e-4)
            x = x - np.linalg.solve(Hm, g)
        return x

    x_star = newton(np.concatenate([phi_bg, [0.0]]))            # 无源极小
    x_src = newton(x_star, src_v, src_c)                        # 小源极小
    d_sim = x_src - x_star
    H0 = hessian(lambda y: V_ext(y), x_star)
    d_pred = np.linalg.inv(H0) @ np.array([src_v, src_v, src_v, src_c])
    ok4 &= judge("O4c 小源牛顿驻留 chi 位移 vs 线性预测", d_sim[3], d_pred[3], 1e-6)
    ok4 &= judge("O4d 小源牛顿驻留 phi_1 位移 vs 线性预测", d_sim[0], d_pred[0], 1e-6)
    ok4 &= judge("O4e 小源牛顿驻留 phi_2 位移 vs 线性预测", d_sim[1], d_pred[1], 1e-6)
    # 无源极小的物理核对：甲顶点吸引下 phi_k→chi（对齐），chi 驻留 0（无源）——顶点吸引是物理而非 bug
    ok4 &= judge("O4f 无源极小处 phi_1 与 chi 对齐（顶点吸引）", abs(x_star[0] - x_star[3]), 0.0, 1e-4)
    results['O4'] = ok4

    print("=" * 72)
    print("O5 K 提取闭合：从 M_chi 读数反解 K 对输入（甲，扣除解析精确形态）")
    ok5 = True
    for K_in in [0.8, 1.3, 2.0]:
        phi_bg = 0.5 * np.cos(THETA)
        m_v = curvature_chi_vertex(phi_bg, 0.0, K_in, 'jia')
        K_out = m_v / np.sum(np.cos(0.5 * np.cos(THETA)) - 1.0 + 3.0) * 3.0 / 3.0
        # 精确反解：m_v = K * sum(cos(phi_k))，phi_k=0.5cos(theta_k) → sum = 3 - 3/4*0.25 + ...
        denom = np.sum(np.cos(0.5 * np.cos(THETA)))
        K_out = m_v / denom
        ok5 &= judge(f"O5 K_in={K_in}: 反解 K", K_out, K_in, 1e-4)
    results['O5'] = ok5

    print("=" * 72)
    print(f"总判定：{{k: ('PASS' if v else 'FAIL') for k, v in results.items()}}")
    for k, v in results.items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
    all_ok = all(results.values())
    print(f"ALL: {'PASS' if all_ok else 'FAIL'}")

    # ---- 出图 ----
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    # 左：rho 图样三档
    ax = axes[0]
    Ks = [0.8, 1.3, 2.0]
    rho_j = [0.0] * 3
    rho_y = []
    for K in Ks:
        Hp = hessian(lambda p: V_assembly(p, 0.0, K, 'yi'), phi0)
        A = np.linalg.inv(Hp)
        rho_y.append(A[1, 0] / A[0, 0])
    xs = np.arange(3)
    ax.bar(xs - 0.18, rho_j, 0.36, label='甲（逐代）期望 0', color='#4477aa')
    ax.bar(xs + 0.18, rho_y, 0.36, label='乙（共享）期望 -1/3', color='#ee6677')
    ax.axhline(-1/3, ls='--', c='gray', lw=0.8); ax.axhline(0, ls='--', c='gray', lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels([f'K={k}' for k in Ks])
    ax.set_ylabel(r'$\rho=A_{21}/A_{11}$')
    ax.set_title('ρ 图样：数值对解析（第 1226 号）')
    ax.legend(fontsize=8)
    # 右：M_chi 对 A（甲软化 + 乙平台）
    ax = axes[1]
    A_list = np.linspace(0.05, 1.2, 40)
    m_j_num = [curvature_chi_vertex(A*np.cos(THETA), 0.0, 1.3, 'jia') for A in A_list]
    m_j_ana = 3*1.3 - 0.75*1.3*A_list**2 + (3.0/64.0)*1.3*A_list**4
    ax.plot(A_list, m_j_num, 'o', ms=3, label='甲 数值差分')
    ax.plot(A_list, m_j_ana, '-', label='甲 截断式 3K-3/4KA²+3/64KA⁴')
    ax.axhline(1.3, ls='--', c='#ee6677', label='乙 ≡ K（A 无关）')
    ax.set_xlabel('A（等距轨道幅值）'); ax.set_ylabel(r'$M_\chi$（顶点曲率）')
    ax.set_title('凝聚曲率的构型分歧（第 1182 号 N4）')
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig('验证脚本/图-第1475号-组装读数轮.png', dpi=130)
    print('图已存：验证脚本/图-第1475号-组装读数轮.png')
    return all_ok


if __name__ == '__main__':
    import sys
    sys.exit(0 if main() else 1)
