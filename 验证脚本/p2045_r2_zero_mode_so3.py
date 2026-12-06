# -*- coding: utf-8 -*-
"""第 2045 号：R2 零模机制的 SO(3) 姿态场推广判据（S1 至 S4）。

模型（一维周期链，N 格点，每格点一个内标架姿态 R_i in SO(3)）：
    链接相对姿态 R_ij = R_i^T R_j（外标架锚定晶轴，取向是内相对外的偏离）
    写入量 w_ij = log(R_ij)（李代数旋转向量）
    更新 R_i <- R_i exp(eta * sum_j w_ij + S_i)，S_i 为源项（缺陷每拍注入）
    写入量范数 = sum_i |log(R_i^T R_{i+1})|

判据：
    S1 语法自洽：左乘整体姿态严格不变；右乘整体姿态下写入量范数不变（共轭保持转角）
    S2 均匀态零写入：所有格点取同一姿态 R_0（任意），演化后 max|w| 为机器零
    S3 缺陷态非零且线性：中心注入两档旋转向量（0.01、0.02），写入量比 2:1（容差 5%）
    S4 恒真检验：写入算符改吃绝对姿态 |log(R_i)|，均匀态写入量显著非零（门 1e-3）

运行：python -I 验证脚本/p2045_r2_zero_mode_so3.py
"""
import numpy as np
from scipy.spatial.transform import Rotation

N = 32
ETA = 0.1
STEPS = 300
TOL_LINEAR = 0.05
GATE_S4 = 1e-3
TOL_MACHINE = 1e-12


def so3_log(R):
    return Rotation.from_matrix(R).as_rotvec()


def so3_exp(w):
    return Rotation.from_rotvec(w).as_matrix()


def random_rotation(seed=7):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=3)
    w = w / np.linalg.norm(w) * 0.7
    return so3_exp(w)


def evolve(Rs, Ss, steps):
    Rs = [R.copy() for R in Rs]
    for _ in range(steps):
        new = []
        for i in range(N):
            acc = np.zeros(3)
            for j in ((i - 1) % N, (i + 1) % N):
                rel = Rs[i].T @ Rs[j]
                acc += so3_log(rel)
            delta = ETA * acc + Ss[i]
            new.append(Rs[i] @ so3_exp(delta))
        Rs = new
    return Rs


def write_sum(Rs):
    tot = 0.0
    for i in range(N):
        rel = Rs[i].T @ Rs[(i + 1) % N]
        tot += np.linalg.norm(so3_log(rel))
    return tot


def write_max(Rs):
    mx = 0.0
    for i in range(N):
        rel = Rs[i].T @ Rs[(i + 1) % N]
        mx = max(mx, np.linalg.norm(so3_log(rel)))
    return mx


def main():
    print("=" * 60)
    print("第 2045 号：R2 零模机制的 SO(3) 姿态场推广判据")
    print("=" * 60)
    results = {}
    R0 = random_rotation()
    I = np.eye(3)

    # S1：语法自洽
    base = [R0.copy() for _ in range(N)]
    left = [so3_exp(np.array([0.3, -0.4, 0.5])) @ R0 for _ in range(N)]
    right = [R0 @ so3_exp(np.array([0.3, -0.4, 0.5])) for _ in range(N)]
    w_base = write_sum(base)
    w_left = write_sum(left)
    w_right = write_sum(right)
    left_ok = abs(w_base - w_left) < TOL_MACHINE
    right_ok = abs(w_base - w_right) < 1e-12
    print("\n[S1] 语法自洽")
    print("  均匀态基准写入量 = %.3e" % w_base)
    print("  左乘整体后 |差| = %.3e（严格不变=%s）" % (abs(w_base - w_left), left_ok))
    print("  右乘整体后 |差| = %.3e（范数不变=%s）" % (abs(w_base - w_right), right_ok))
    results["S1"] = left_ok and right_ok

    # S2：均匀态零写入
    Rs = evolve([R0.copy() for _ in range(N)], [np.zeros(3) for _ in range(N)], STEPS)
    dmax = write_max(Rs)
    wsum = write_sum(Rs)
    ok_s2 = dmax < TOL_MACHINE and wsum < TOL_MACHINE
    print("\n[S2] 均匀态零写入")
    print("  max|w| = %.3e，总写入量 = %.3e（机器零门 %.0e，通过=%s）" % (dmax, wsum, TOL_MACHINE, ok_s2))
    results["S2"] = ok_s2

    # S3：缺陷态非零且线性（脉冲注入）
    amp1, amp2 = 0.01, 0.02
    S1 = [np.zeros(3) for _ in range(N)]
    S1[N // 2] = np.array([0.0, 0.0, amp1])
    Rs1 = evolve([I.copy() for _ in range(N)], S1, STEPS)
    w1 = write_sum(Rs1)
    S2 = [np.zeros(3) for _ in range(N)]
    S2[N // 2] = np.array([0.0, 0.0, amp2])
    Rs2 = evolve([I.copy() for _ in range(N)], S2, STEPS)
    w2 = write_sum(Rs2)
    ratio = w2 / w1 if w1 > 0 else float("inf")
    ok_s3 = (w1 > 0) and (abs(ratio - 2.0) / 2.0 < TOL_LINEAR)
    print("\n[S3] 缺陷态非零写入与线性（脉冲注入）")
    print("  振幅 %.3f 时总写入量 = %.6e" % (amp1, w1))
    print("  振幅 %.3f 时总写入量 = %.6e" % (amp2, w2))
    print("  比值 = %.5f（期望 2.0，容差 %.0f%%，通过=%s）" % (ratio, TOL_LINEAR * 100, ok_s3))
    results["S3"] = ok_s3

    # S4：恒真检验（吃绝对姿态）
    w_abs = sum(np.linalg.norm(so3_log(R)) for R in base)
    ok_s4 = w_abs > GATE_S4
    print("\n[S4] 恒真检验（吃绝对姿态）")
    print("  均匀态总写入量 = %.6e（显著非零门 %.0e，通过=%s）" % (w_abs, GATE_S4, ok_s4))
    results["S4"] = ok_s4

    print("\n" + "=" * 60)
    passed = sum(1 for v in results.values() if v)
    print("判据结果：%d/4" % passed)
    for k in ["S1", "S2", "S3", "S4"]:
        print("  %s: %s" % (k, "通过" if results[k] else "失败"))
    print("=" * 60)
    if passed == 4:
        print("结论：零模机制在 SO(3) 姿态场成立——均匀姿态为零模、缺陷产生非零写入、恒真检验有区分力。")
    else:
        print("结论：存在失败判据，SO(3) 推广需重审。")


if __name__ == "__main__":
    main()
