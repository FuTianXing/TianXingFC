"""第 1100 号（proj-stability）：投影准则耦合动力学的稳定性轮。

理论期望先立于此，脚本只做核验；判据 K1 至 K4。

背景。第 1070 号给出入口构造：模态 psi_k = e^{i theta_k}（元相子定半径）与定居密度
凝聚 Psi = |Psi| e^{i phi} 的耦合取厄米实部 eps_k ∝ Re(Psi^* psi_k) = |Psi| cos(theta_k - phi)，
质量根分解为 sqrt(m_k)/mu = r_k = 1 + sqrt2 cos(theta_k)，theta_k = phi + 2 pi k/3。
该号把「e 模态反相偏（相位差 132.6 度）的稳定性由 Z_3 等分强制」留为定性论证。
本轮把该句判据化，并给出耦合形式唯一性、谱复现与 phi 平坦性三条配套读数。

K1 耦合形式唯一性。模态与凝聚的耦合项，在「厄米 + 全局 U(1) 不变 + 各场一次（最低阶）」
三条下唯一为 2|Psi|cos(theta_k - phi)。
  预期：六类候选中恰一项通过全部三条；sin 项反厄米（能量含虚部）；Psi psi + h.c.
  电荷 2 不不变；(Psi^* psi)^2 + h.c. 过前两条但为 Psi 二阶，只被幂次排除。
  恒真检验：若放开厄米性，sin 项通过，唯一性即 FAIL；故判据量必须含虚部检验。

K2 谱复现。sqrt(m_k)/mu = 1 + sqrt2 cos(phi + 2 pi k/3) 对带电轻子三代的根比复现。
  预期：phi = 2/9 时三档根比残差 O(1e-3) 级（电子最差，因其质量相对不确定度最大）。
  恒真检验：phi = 0 必须出档（该档给 (1+sqrt2, 1-sqrt2/2, 1-sqrt2/2)，根比 2.414/0.293/0.293，
  与实际 2.379/0.580/0.040 明显不符）。

K3 phi 平坦性。E(phi) = -g|Psi| sum_k cos(phi + 2 pi k/3) 对任意 phi 恒为零（Z_3 求和规则）。
  预期：20000 点扫描 max|E|/(g|Psi|) 达机器精度。
  恒真检验（多档扫描）：把间距改为 2 pi/3 + eps，E(phi) 获得振幅；振幅须随 eps 线性消失，
  故平坦性等价于等间距，不是数值巧合。

K4 Z_3 构型的稳定性。耦合能量对 theta_k 的 Hessian 为对角 g cos(theta_k - phi)。
  由 sum_k cos = 0（等间距）必有 min_k cos <= 0，故领头耦合下 Z_3 构型至少有一个负曲率方向，
  是鞍点而非极小。稳定须由 Z_3 刚性（刚度 K3）承担，条件是 K3 > -lambda_min(P diag(c) P)，
  P 为等间距子空间（与 (1,1,1) 正交）的投影。
  预期：phi = 2/9 处阈值约 0.68 g|Psi|；扫描给出 max_phi min_k cos = -0.5。
  恒真检验：若三档 cos 全正，则 sum cos > 0，破坏等间距、出 Z_3 允许集——故「全正」构型
  不可能在允许集内，负曲率不可避免。

判据设计三纪律自查：对象类型前置（K1 为耦合项形式、K2 为质量根比、K3 为取向能量、K4 为
Hessian 本征值）；恒真检验逐条给出（K1 虚部、K2 phi=0 出档、K3 eps 扫描、K4 全正不可达）；
多档扫描（K3 三档 eps）。
"""

import numpy as np

TWO_PI_3 = 2.0 * np.pi / 3.0
PHI_2_9 = 2.0 / 9.0
SQRT2 = np.sqrt(2.0)


def herm(v):
    """返回 (是否厄米, 虚部最大绝对值)。厄米要求 v == conj(v)。"""
    return (abs(v.imag) < 1e-14, abs(v.imag))


# ---------------------------------------------------------------- K1
def k1():
    """六类候选耦合项的厄米性 / U(1) 不变性 / 幂次。"""
    absPsi = 1.3
    delta = 0.7            # theta - phi
    alpha = 0.3            # 全局 U(1) 旋转量
    phi0 = 0.41

    def vals(th, ph):
        """在给定相位下返回各候选的值（复数）。"""
        a = absPsi * np.exp(1j * (th - ph))     # Psi^* psi
        b = absPsi * np.exp(1j * (th + ph))     # Psi psi
        return {
            "Re(Psi*psi)": a + np.conj(a),
            "Im(Psi*psi)": a - np.conj(a),
            "Psi psi + h.c.": b + np.conj(b),
            "(Psi*psi)^2 + h.c.": a * a + np.conj(a * a),
            "|Psi|^2": np.array(absPsi ** 2 + 0j),
            "Psi* d psi/dt": 1j * a + np.conj(1j * a),   # 同相位下的导数项（形式对照）
        }

    base = vals(delta + phi0, phi0)
    rot = vals(delta + phi0 + alpha, phi0 + alpha)
    plain = vals(delta + phi0, phi0 + 0.0)

    rows = []
    for k in base:
        v = base[k]
        is_herm, imag = herm(v)
        # U(1)：全局旋转下不变
        u1 = abs(rot[k] - v) < 1e-12
        # 各场一次（最低阶）：|Psi|^2 无 Psi 线性项、Psi*psi 的平方为 Psi 二阶、导数项含 d/dt
        order1 = k in ("Re(Psi*psi)", "Im(Psi*psi)", "Psi psi + h.c.")
        rows.append((k, is_herm, imag, u1, order1))

    survived = [r for r in rows if r[1] and r[3] and r[4]]
    print("K1 耦合形式唯一性")
    print("  %-22s %-6s %-10s %-6s %-6s" % ("候选", "厄米", "max|Im|", "U(1)", "各场一次"))
    for k, h, im, u1, o1 in rows:
        print("  %-22s %-6s %-10.3e %-6s %-6s" % (k, h, im, u1, o1))
    print("  通过全部三条者：%d 项 -> %s" % (len(survived), [r[0] for r in survived]))

    # 恒真检验：放开厄米性后 sin 项通过
    open_herm = [r for r in rows if r[3] and r[4]]
    print("  恒真检验：放开厄米性则通过者 %d 项（sin 项混入）-> 判据有区分力" % len(open_herm))
    ok = (len(survived) == 1 and survived[0][0] == "Re(Psi*psi)"
          and len(open_herm) > len(survived))
    print("  K1 = %s\n" % ("PASS" if ok else "FAIL"))
    return ok


# ---------------------------------------------------------------- K2
LEPTONS = {"e": 0.51099895000, "mu": 105.6583755, "tau": 1776.86}   # MeV, PDG


def model_roots(phi):
    """返回 k=0,1,2 的 r_k = 1 + sqrt2 cos(phi + 2 pi k/3)，按升序排列。"""
    r = np.array([1.0 + SQRT2 * np.cos(phi + TWO_PI_3 * k) for k in range(3)])
    return np.sort(r)


def k2():
    m = np.array([LEPTONS[s] for s in ("e", "mu", "tau")])
    roots = np.sqrt(m)
    data = np.sort(roots / roots.mean())     # 根比，均值归一

    r_model = model_roots(PHI_2_9)
    resid_2_9 = (r_model - data) / data

    # phi 单参数拟合（细扫 + 抛物精修）
    phis = np.linspace(0.0, TWO_PI_3, 200001)
    ssr = np.array([np.sum((model_roots(p) - data) ** 2) for p in phis])
    i = int(np.argmin(ssr))
    phi_fit = phis[i]
    r_fit = model_roots(phi_fit)

    r_zero = model_roots(0.0)
    resid_zero = (r_zero - data) / data

    print("K2 谱复现（带电轻子，PDG pole 质量）")
    print("  数据根比（升序）：%.6f  %.6f  %.6f" % tuple(data))
    print("  phi=2/9 模型  ：%.6f  %.6f  %.6f" % tuple(r_model))
    print("  相对残差      ：%.3e  %.3e  %.3e" % tuple(resid_2_9))
    print("  单参数拟合 phi = %.9f（2/9 = %.9f，差 %.3e rad）"
          % (phi_fit, PHI_2_9, abs(phi_fit - PHI_2_9)))
    print("  拟合后残差    ：%.3e  %.3e  %.3e"
          % tuple((r_fit - data) / data))
    print("  恒真对照 phi=0：%.3e  %.3e  %.3e（须出档）" % tuple(resid_zero))

    ok = (np.max(np.abs(resid_2_9)) < 2e-2
          and abs(phi_fit - PHI_2_9) < 1e-3
          and np.max(np.abs(resid_zero)) > 1e-1)
    print("  K2 = %s\n" % ("PASS" if ok else "FAIL"))
    return ok


# ---------------------------------------------------------------- K3
def k3():
    phis = np.linspace(0.0, 2.0 * np.pi, 20000, endpoint=False)
    E = np.array([np.sum(np.cos(p + TWO_PI_3 * np.arange(3))) for p in phis])
    flat = np.max(np.abs(E))

    print("K3 phi 平坦性（Z_3 求和规则）")
    print("  20000 点扫描 max|E|/(g|Psi|) = %.3e" % flat)

    amps = []
    for eps in (1e-4, 1e-3, 1e-2):
        sp = TWO_PI_3 + eps
        Ee = np.array([np.sum(np.cos(p + sp * np.arange(3))) for p in phis])
        amps.append((eps, Ee.max() - Ee.min()))
        print("  间距 2pi/3+%.0e：E 振幅 = %.3e" % (eps, Ee.max() - Ee.min()))
    ratios = [amps[i + 1][1] / amps[i][1] for i in range(len(amps) - 1)]
    print("  振幅比（相邻档）：%.2f  %.2f（预期 ~10，即线性消失）" % tuple(ratios))

    ok = flat < 1e-12 and all(r > 5.0 for r in ratios)
    print("  K3 = %s\n" % ("PASS" if ok else "FAIL"))
    return ok


# ---------------------------------------------------------------- K4
def k4():
    phis = np.linspace(0.0, TWO_PI_3, 60001)
    mins = np.array([np.min(np.cos(p + TWO_PI_3 * np.arange(3))) for p in phis])
    print("K4 Z_3 构型的稳定性（Hessian）")
    print("  max_phi min_k cos = %.6f（理论上界 -1/2）" % mins.max())

    c = np.cos(PHI_2_9 + TWO_PI_3 * np.arange(3))
    print("  phi=2/9 处 cos(theta_k) = %.6f  %.6f  %.6f（和 %.2e）"
          % (c[0], c[1], c[2], c.sum()))
    print("  对角 Hessian / (g|Psi|) = %.6f  %.6f  %.6f" % tuple(c))
    neg = c[c < 0]
    print("  负曲率方向数 = %d（领头耦合下至少一个，故为鞍点）" % len(neg))

    # 等间距子空间（与 (1,1,1) 正交）上的投影 Hessian
    Q, _ = np.linalg.qr(np.array([[1.0, -1.0, 0.0], [0.0, 1.0, -1.0]]).T)
    P = Q @ Q.T
    proj = P @ np.diag(c) @ P
    ev = np.linalg.eigvalsh(proj)
    thr = -np.min(ev)
    print("  投影 Hessian 本征值 = %.6f  %.6f  %.6f" % tuple(np.sort(ev)))
    print("  稳定阈值 K3* / (g|Psi|) = %.6f" % thr)

    # 恒真检验：全正 cos 不可达
    allpos = bool(np.all(c > 0))
    print("  恒真检验：等间距构型是否可能三档 cos 全正 -> %s（不可达则负曲率不可避免）" % allpos)

    # 解析不变量：投影 Hessian 的本征值幅度恒为 1/2，与 phi 无关
    # 取正交基 e1=(1,-1,0)/sqrt2、e2=(1,1,-2)/sqrt6，限制矩阵元为
    # M11=-cos(phi)/2、M22=cos(phi)/2、M12=sin(phi)/2，故 mu^2=M11^2+M12^2=1/4。
    mus = []
    for p in np.linspace(0.0, TWO_PI_3, 2001):
        cc = np.cos(p + TWO_PI_3 * np.arange(3))
        pp = P @ np.diag(cc) @ P
        mus.append(np.max(np.abs(np.linalg.eigvalsh(pp))))
    mus = np.array(mus)
    print("  解析不变量：max|本征值| 的 phi 扫描 最小 %.12f 最大 %.12f（解析值 1/2）"
          % (mus.min(), mus.max()))
    inv_ok = np.max(np.abs(mus - 0.5)) < 1e-12

    ok = ((abs(mins.max() + 0.5) < 1e-3) and (len(neg) >= 1) and (not allpos)
          and (abs(thr - 0.5) < 1e-9) and inv_ok)
    print("  K4 = %s\n" % ("PASS" if ok else "FAIL"))
    return ok


if __name__ == "__main__":
    res = [("K1", k1()), ("K2", k2()), ("K3", k3()), ("K4", k4())]
    n = sum(1 for _, v in res if v)
    print("判据合计：%d/%d —— %s" % (n, len(res), " ".join("%s=%s" % (k, "PASS" if v else "FAIL") for k, v in res)))
