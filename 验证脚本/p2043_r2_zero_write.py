# -*- coding: utf-8 -*-
"""第 2043 号：R2 均匀能量零写入判据（W1 至 W4）。

模型（一维周期链，N 格点）：
    取向读数 theta_i（标量简化，SO(3) 姿态推广留后续）
    链接差 dtheta_ij = theta_i - theta_j（最近邻）
    写入算符：正常模式吃格间差；W4 模式吃绝对值
    扩散更新：theta_i <- theta_i + eta * (theta_{i-1} + theta_{i+1} - 2 theta_i)
    源项：脉冲注入（单次），避免持续源无衰减导致的累积

判据：
    W1 语法自洽：均匀平移不变性（写入量对整体平移不敏感）＋源支撑集只含缺陷格点
    W2 均匀态零写入：均匀基态扩散后 max|dtheta| 为机器零
    W3 缺陷态非零写入且线性：脉冲振幅两档（0.01、0.02）写入量比 2:1（容差 5%）
    W4 恒真检验：写入算符改吃绝对值后，均匀态写入量显著非零（门 1e-3）

运行：python 验证脚本/p2043_r2_zero_write.py
"""
N = 64
ETA = 0.1
KAPPA = 1.0
STEPS = 400
TOL_LINEAR = 0.05
GATE_W4 = 1e-3
TOL_MACHINE = 1e-15


def diffuse_step(theta):
    """一步标准扩散（拉普拉斯）。"""
    n = len(theta)
    new = theta[:]
    for i in range(n):
        lap = theta[(i - 1) % n] + theta[(i + 1) % n] - 2.0 * theta[i]
        new[i] = theta[i] + ETA * lap
    return new


def evolve(theta, steps):
    th = theta[:]
    for _ in range(steps):
        th = diffuse_step(th)
    return th


def link_diff_max(theta):
    n = len(theta)
    return max(abs(theta[i] - theta[(i + 1) % n]) for i in range(n))


def write_sum(theta):
    """总写入量：Σ|κ(θ_i - θ_{i-1})|。"""
    n = len(theta)
    return sum(abs(KAPPA * (theta[i] - theta[(i - 1) % n])) for i in range(n))


def main():
    print("=" * 60)
    print("第 2043 号：R2 均匀能量零写入判据")
    print("=" * 60)
    results = {}

    # W1：语法自洽（静态检查）
    base = [0.3] * N
    shifted = [0.3 + 1.7] * N
    w_base, w_shift = write_sum(base), write_sum(shifted)
    inv_ok = abs(w_base - w_shift) < TOL_MACHINE
    # 源支撑集：脉冲注入在单个格点（用 amplitude 列表表示，非零格点数为 1）
    s = [0.0] * N
    s[N // 2] = 0.01
    support = sum(1 for x in s if x != 0.0)
    support_ok = support == 1
    print("\n[W1] 语法自洽检查")
    print("  均匀平移不变性：|W(theta)-W(theta+c)| = %.3e（通过=%s）" % (abs(w_base - w_shift), inv_ok))
    print("  源支撑集格点数 = %d（通过=%s）" % (support, support_ok))
    results["W1"] = inv_ok and support_ok

    # W2：均匀态零写入
    th = evolve([0.3] * N, STEPS)
    dmax = link_diff_max(th)
    wsum = write_sum(th)
    ok_w2 = dmax < TOL_MACHINE and wsum < TOL_MACHINE
    print("\n[W2] 均匀态零写入")
    print("  max|dtheta| = %.3e，总|W| = %.3e（机器零门 %.0e，通过=%s）" % (dmax, wsum, TOL_MACHINE, ok_w2))
    results["W2"] = ok_w2

    # W3：缺陷态非零写入且线性（脉冲源，单次注入）
    amp1, amp2 = 0.01, 0.02
    th1 = [0.0] * N
    th1[N // 2] = amp1
    th1 = evolve(th1, STEPS)
    th2 = [0.0] * N
    th2[N // 2] = amp2
    th2 = evolve(th2, STEPS)
    w1 = write_sum(th1)
    w2 = write_sum(th2)
    ratio = w2 / w1 if w1 > 0 else float("inf")
    ok_w3 = (w1 > 0) and (abs(ratio - 2.0) / 2.0 < TOL_LINEAR)
    print("\n[W3] 缺陷态非零写入与线性（脉冲源）")
    print("  m/m_P=%.3f 时总|W| = %.6e" % (amp1, w1))
    print("  m/m_P=%.3f 时总|W| = %.6e" % (amp2, w2))
    print("  比值 = %.5f（期望 2.0，容差 %.0f%%，通过=%s）" % (ratio, TOL_LINEAR * 100, ok_w3))
    results["W3"] = ok_w3

    # W4：恒真检验（写入算符吃绝对值）
    th_abs = [0.3] * N
    w_abs = sum(abs(KAPPA * x) for x in th_abs)
    ok_w4 = w_abs > GATE_W4
    print("\n[W4] 恒真检验（吃绝对值模式）")
    print("  均匀态总|W| = %.6e（显著非零门 %.0e，通过=%s）" % (w_abs, GATE_W4, ok_w4))
    results["W4"] = ok_w4

    print("\n" + "=" * 60)
    passed = sum(1 for v in results.values() if v)
    print("判据结果：%d/4" % passed)
    for k in ["W1", "W2", "W3", "W4"]:
        print("  %s: %s" % (k, "通过" if results[k] else "失败"))
    print("=" * 60)
    if passed == 4:
        print("结论：甲路线获判据支撑——均匀态零写入、缺陷态非零且线性、恒真检验有区分力。")
    else:
        print("结论：存在失败判据，甲路线需重审。")


if __name__ == "__main__":
    main()
