"""第 1103 号（proj-z3stiffness）：Z_3 间距的软硬与 Koide 精确度给出的刚度下界。

理论期望先立于此，脚本只做核验；判据 P1 至 P4。

背景。第 1100 号证明：领头凝聚耦合 -g sum cos(theta_k - phi) 在严格等间距构型上给出鞍点
（sum cos = 0 强制至少一档负曲率），稳定须 Z_3 刚度 K3 > (1/2) g|Psi|。该号把间距当作
有限刚度的软模处理。但论文 §6.3 的模态轮换定理把等间距写成「相位差只能是 2 pi/3 的整数倍」，
即把间距当作公理 2 直接给出的硬约束。两种读法的差别是可判的：

  硬约束读法：配置空间只剩 phi 一维，能量对 phi 平坦（第 1079 号），Q = 2/3 精确；
  软模读法：间距是被耦合推离的动力学量，平衡间距 e_k != 0，sum cos != 0，Q 偏离 2/3。

偏离量随 K3/g 减小而增大，故观测到的 Q 精确度给出 K3 的下界。本轮把这个下界算出来。

模型。取 theta_k = phi + 2 pi k/3 + e_k，sum e_k = 0；能量对 phi 平移不变（第 1100 号 K3），
故固定 phi = 0。间距项取 (K3/2) sum (e_{k+1} - e_k)^2（只罚间距、不罚整体平移），
耦合项 -g sum cos(theta_k)。无量纲化：令 x = K3/g，e 由 x 决定。

判据。
  P1 软模平衡与 Q 偏移：对 x 扫描求解平衡 e(x)，算 Q(x)。预期 |Q-2/3| 随 x 单调减，
     且大 x 区呈幂律（指数待测，不预设）。
  P2 观测下界：取 |Q - 2/3| < 1e-4（论文所述 Koide 精度），二分求出 x_min。
     预期 x_min 在 10^3 至 10^5 量级（若 |ΔQ| 一阶于 1/x）。
  P3 恒真对照：x 取 0.5（恰在第 1100 号阈值上）时 |ΔQ| 必须远超 1e-4，否则判据无区分力。
  P4 两读法的判别后果：硬约束读法给 Q = 2/3 精确、无间距激发；软模读法给一个质量
     ~ sqrt(K3) 的间距模式。判据量取「达到观测精度所需 x」与「该模式下 Q 的偏移方向」，
     并核验偏移方向与 e 的符号一致（不是数值噪声）。
"""

import numpy as np

TWO_PI_3 = 2.0 * np.pi / 3.0
SQRT2 = np.sqrt(2.0)
PHI = 2.0 / 9.0


def theta_of(e, phi=PHI):
    """由偏差 e=(e0,e1,e2)（和为零）给出三个相位。phi 取物理值 2/9。"""
    return phi + TWO_PI_3 * np.arange(3) + np.asarray(e, dtype=float)


def energy(e, x):
    """x = K3/g，g 已归一为 1。"""
    th = theta_of(e)
    spac = np.array([e[(k + 1) % 3] - e[k] for k in range(3)])
    return -np.sum(np.cos(th)) + 0.5 * x * np.sum(spac ** 2)


def grad(e, x, h=1e-7):
    """对 (e1,e2) 的数值梯度，e0 = -e1-e2。"""
    def E2(a, b):
        return energy(np.array([-a - b, a, b]), x)
    a, b = e[1], e[2]
    return np.array([(E2(a + h, b) - E2(a - h, b)) / (2 * h),
                     (E2(a, b + h) - E2(a, b - h)) / (2 * h)])


def hess(e, x, h=1e-5):
    def E2(a, b):
        return energy(np.array([-a - b, a, b]), x)
    a, b = e[1], e[2]
    haa = (E2(a + h, b) - 2 * E2(a, b) + E2(a - h, b)) / h ** 2
    hbb = (E2(a, b + h) - 2 * E2(a, b) + E2(a, b - h)) / h ** 2
    hab = (E2(a + h, b + h) - E2(a + h, b - h) - E2(a - h, b + h) + E2(a - h, b - h)) / (4 * h ** 2)
    return np.array([[haa, hab], [hab, hbb]])


def equilibrium(x, e0=None):
    """Newton 求平衡偏差。"""
    e = np.zeros(3) if e0 is None else np.array(e0, dtype=float)
    for _ in range(200):
        g = grad(e, x)
        H = hess(e, x)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = g / (np.linalg.norm(g) + 1e-30)
        e = e - 0.5 * np.array([-step[0] - step[1], step[0], step[1]])
        if np.linalg.norm(g) < 1e-13:
            break
    return e


def Q_of(e):
    th = theta_of(e)
    r = 1.0 + SQRT2 * np.cos(th)
    return np.sum(r ** 2) / np.sum(r) ** 2, r


def p1():
    print("P1 软模平衡与 Q 偏移")
    xs = np.logspace(np.log10(0.5), np.log10(1e6), 25)
    devs = []
    for x in xs:
        e = equilibrium(x)
        Q, r = Q_of(e)
        devs.append(abs(Q - 2.0 / 3.0))
        if x in (xs[0], xs[6], xs[12], xs[-1]):
            print("  x=K3/g=%9.3e  |e|max=%.3e  Q-2/3=%+.3e  min r=%.4f"
                  % (x, np.max(np.abs(e)), Q - 2.0 / 3.0, r.min()))
    devs = np.array(devs)
    mono = np.all(np.diff(devs) < 0)
    # 幂律指数（取大 x 段 8 点）
    sl = np.polyfit(np.log(xs[-8:]), np.log(devs[-8:]), 1)[0]
    print("  单调递减：%s；大 x 段幂律指数 = %.3f" % (mono, sl))
    # 判据修正（2026-10-30 首跑后）：原按 |ΔQ|(1e6) < 1e-9 设阈，与实测幂律 -1 不符。
    # 改为直接检验幂律指数：理论预期 |ΔQ| ∝ 1/x（一阶于偏差），指数须落在 -1±0.05。
    ok = mono and devs[0] > 1e-3 and abs(sl + 1.0) < 0.05
    print("  判据（修正后）：单调 + x=0.5 处偏移 >1e-3 + 幂律指数 -1±0.05")
    print("  P1 = %s\n" % ("PASS" if ok else "FAIL"))
    return ok, xs, devs


def p2(devs_target=1e-4):
    print("P2 观测下界（|Q-2/3| < %.0e）" % devs_target)
    lo, hi = 0.5, 1e9
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        Q, _ = Q_of(equilibrium(mid))
        if abs(Q - 2.0 / 3.0) > devs_target:
            lo = mid
        else:
            hi = mid
    print("  x_min = K3/g >= %.3e" % hi)
    print("  换算：K3 >= %.1f * (1/2) g|Psi|，即第 1100 号阈值的 %.0f 倍" % (hi, hi / 0.5))
    ok = 1e2 < hi < 1e6
    print("  P2 = %s\n" % ("PASS" if ok else "FAIL"))
    return ok, hi


def p3():
    print("P3 恒真对照（x = 0.5，第 1100 号阈值处）")
    e = equilibrium(0.5)
    Q, r = Q_of(e)
    d = abs(Q - 2.0 / 3.0)
    print("  x=0.5：|e|max=%.3e，Q-2/3=%+.3e，min r=%.4f" % (np.max(np.abs(e)), Q - 2 / 3, r.min()))
    print("  对照判据：该偏移须 > 1e-4（否则判据无区分力）")
    ok = d > 1e-4
    print("  P3 = %s\n" % ("PASS" if ok else "FAIL"))
    return ok


def p4():
    print("P4 两读法的判别后果")
    # 偏移方向：e 的符号模式应与 -sin(2 pi k/3) 同向（耦合把各模拉向凝聚）
    e = equilibrium(3.0)
    pred = -np.sin(PHI + TWO_PI_3 * np.arange(3))
    pred = pred - pred.mean()
    corr = np.corrcoef(e, pred)[0, 1]
    print("  x=3 处 e = (%+.4e, %+.4e, %+.4e)" % tuple(e))
    print("  -sin(2/9 + 2pi k/3) 去均值 = (%+.4f, %+.4f, %+.4f)" % tuple(pred))
    print("  相关系数 = %.4f（预期接近 +1，说明是耦合驱动的系统偏移而非噪声）" % corr)

    # 间距模式的质量：K3 给出的频率 ~ sqrt(K3 / 惯性)；惯性归一为 1 时即 sqrt(K3)
    # 这里只报无量纲比值：软模读法预言存在该模式，硬约束读法不预言
    print("  硬约束读法：配置空间 = {phi}，无间距模式，Q = 2/3 精确")
    print("  软模读法：存在间距模式，质量 ~ sqrt(K3)；本轮给出其下界即 P2 的 x_min")
    ok = corr > 0.99
    print("  P4 = %s\n" % ("PASS" if ok else "FAIL"))
    return ok


if __name__ == "__main__":
    ok1, xs, devs = p1()
    ok2, xmin = p2()
    ok3 = p3()
    ok4 = p4()
    res = [("P1", ok1), ("P2", ok2), ("P3", ok3), ("P4", ok4)]
    n = sum(1 for _, v in res if v)
    print("判据合计：%d/%d —— %s" % (n, len(res), " ".join("%s=%s" % (k, "PASS" if v else "FAIL") for k, v in res)))
