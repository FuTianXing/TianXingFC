# -*- coding: utf-8 -*-
"""第 2049 号：R2 零模机制的空间三维格点推广判据（T1 至 T4）。

模型（三维立方格点 L^3，周期边界，每格点一个内标架姿态 R in SO(3)）：
    链接相对姿态 R_ij = R_i^T R_j（每个格点 6 个最近邻：±x, ±y, ±z）
    写入量 w_ij = log(R_ij)（李代数旋转向量）
    更新 R_i <- R_i exp(eta * sum_j w_ij + S_i)
    写入量范数 = sum_links |log(R_i^T R_j)|

判据：
    T1 语法自洽：整体姿态左乘严格不变、右乘共轭范数不变（三维逐链接）
    T2 均匀态零写入：所有格点取同一姿态 R_0（任意），演化后 max|w| 为机器零
    T3 缺陷态非零且线性：中心注入两档旋转向量（0.01、0.02），写入量比 2:1（容差 5%）
    T4 恒真检验：写入算符改吃绝对姿态 |log(R_i)|，均匀态写入量显著非零（门 1e-3）

运行：python -I 验证脚本/p2049_r2_zero_mode_3d.py
"""
import numpy as np
from scipy.spatial.transform import Rotation

L = 5
ETA = 0.1
STEPS = 300
TOL_LINEAR = 0.05
GATE_T4 = 1e-3
TOL_MACHINE = 1e-12

# 6 个最近邻方向（周期边界）
DIRS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]


def so3_log_batch(R):
    """批量 log：(...,3,3) -> (...,3)。"""
    shape = R.shape[:-2]
    w = Rotation.from_matrix(R.reshape(-1, 3, 3)).as_rotvec()
    return w.reshape(shape + (3,))


def so3_exp_batch(w):
    """批量 exp：(...,3) -> (...,3,3)。"""
    shape = w.shape[:-1]
    R = Rotation.from_rotvec(w.reshape(-1, 3)).as_matrix()
    return R.reshape(shape + (3, 3))


def random_rotation(seed=7):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=3)
    w = w / np.linalg.norm(w) * 0.7
    return so3_exp_batch(w)


def link_diffs(R):
    """返回 6 个方向的相对姿态数组列表，每个形状 (L,L,L,3,3)。"""
    out = []
    for d in DIRS:
        Rs = np.roll(R, shift=-1, axis=DIRS.index(d) // 2)
        rel = np.einsum('...ji,...jk->...ik', R, Rs)  # R^T @ Rs
        out.append(rel)
    return out


def evolve(R, S, steps):
    R = R.copy()
    N = L ** 3
    S = S.reshape(L, L, L, 3)
    for _ in range(steps):
        acc = np.zeros((L, L, L, 3))
        for d in DIRS:
            axis = DIRS.index(d) // 2
            Rs = np.roll(R, shift=-1, axis=axis)
            rel = np.einsum('...ji,...jk->...ik', R, Rs)
            acc += so3_log_batch(rel)
        delta = ETA * acc + S
        R = R @ so3_exp_batch(delta)
    return R


def write_sum(R):
    tot = 0.0
    for d in DIRS:
        axis = DIRS.index(d) // 2
        Rs = np.roll(R, shift=-1, axis=axis)
        rel = np.einsum('...ji,...jk->...ik', R, Rs)
        tot += np.linalg.norm(so3_log_batch(rel), axis=-1).sum()
    return tot / 2.0  # 每个链接被两个方向各计一次


def write_max(R):
    mx = 0.0
    for d in DIRS:
        axis = DIRS.index(d) // 2
        Rs = np.roll(R, shift=-1, axis=axis)
        rel = np.einsum('...ji,...jk->...ik', R, Rs)
        mx = max(mx, np.linalg.norm(so3_log_batch(rel), axis=-1).max())
    return mx


def main():
    print("=" * 60)
    print("第 2049 号：R2 零模机制的空间三维格点推广判据")
    print("=" * 60)
    results = {}
    N = L ** 3
    R0 = random_rotation()
    I = np.eye(3)

    # T1：语法自洽
    base = np.broadcast_to(R0, (L, L, L, 3, 3)).copy()
    Rg = so3_exp_batch(np.array([0.3, -0.4, 0.5]))
    left = np.einsum('ij,...jk->...ik', Rg, base)
    right = np.einsum('...ij,jk->...ik', base, Rg)
    w_base, w_left, w_right = write_sum(base), write_sum(left), write_sum(right)
    left_ok = abs(w_base - w_left) < TOL_MACHINE
    right_ok = abs(w_base - w_right) < 1e-12
    print("\n[T1] 语法自洽（三维逐链接）")
    print("  均匀态基准写入量 = %.3e" % w_base)
    print("  左乘整体后 |差| = %.3e（严格不变=%s）" % (abs(w_base - w_left), left_ok))
    print("  右乘整体后 |差| = %.3e（范数不变=%s）" % (abs(w_base - w_right), right_ok))
    results["T1"] = left_ok and right_ok

    # T2：均匀态零写入
    S0 = np.zeros(N * 3)
    R2 = evolve(base, S0, STEPS)
    dmax = write_max(R2)
    wsum = write_sum(R2)
    ok_t2 = dmax < TOL_MACHINE and wsum < TOL_MACHINE
    print("\n[T2] 均匀态零写入（三维）")
    print("  max|w| = %.3e，总写入量 = %.3e（机器零门 %.0e，通过=%s）" % (dmax, wsum, TOL_MACHINE, ok_t2))
    results["T2"] = ok_t2

    # T3：缺陷态非零且线性（中心脉冲注入）
    c = L // 2
    amp1, amp2 = 0.01, 0.02
    S = np.zeros(N * 3)
    S[(c * L * L + c * L + c) * 3 + 2] = amp1
    R3a = evolve(np.broadcast_to(I, (L, L, L, 3, 3)).copy(), S, STEPS)
    w1 = write_sum(R3a)
    S = np.zeros(N * 3)
    S[(c * L * L + c * L + c) * 3 + 2] = amp2
    R3b = evolve(np.broadcast_to(I, (L, L, L, 3, 3)).copy(), S, STEPS)
    w2 = write_sum(R3b)
    ratio = w2 / w1 if w1 > 0 else float("inf")
    ok_t3 = (w1 > 0) and (abs(ratio - 2.0) / 2.0 < TOL_LINEAR)
    print("\n[T3] 缺陷态非零写入与线性（三维中心脉冲）")
    print("  振幅 %.3f 时总写入量 = %.6e" % (amp1, w1))
    print("  振幅 %.3f 时总写入量 = %.6e" % (amp2, w2))
    print("  比值 = %.5f（期望 2.0，容差 %.0f%%，通过=%s）" % (ratio, TOL_LINEAR * 100, ok_t3))
    results["T3"] = ok_t3

    # T4：恒真检验（吃绝对姿态）
    w_abs = np.linalg.norm(so3_log_batch(base), axis=-1).sum()
    ok_t4 = w_abs > GATE_T4
    print("\n[T4] 恒真检验（吃绝对姿态）")
    print("  均匀态总写入量 = %.6e（显著非零门 %.0e，通过=%s）" % (w_abs, GATE_T4, ok_t4))
    results["T4"] = ok_t4

    print("\n" + "=" * 60)
    passed = sum(1 for v in results.values() if v)
    print("判据结果：%d/4" % passed)
    for k in ["T1", "T2", "T3", "T4"]:
        print("  %s: %s" % (k, "通过" if results[k] else "失败"))
    print("=" * 60)
    if passed == 4:
        print("结论：零模机制在空间三维格点成立——均匀姿态为零模、缺陷产生非零写入、恒真检验有区分力。")
    else:
        print("结论：存在失败判据，三维格点推广需重审。")


if __name__ == "__main__":
    main()
