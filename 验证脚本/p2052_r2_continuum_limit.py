# -*- coding: utf-8 -*-
"""第 2052 号：R2 零模机制的连续极限判据（C1 至 C4）。

模型（三维立方格点 L^3，周期边界，物理边长 2*pi，格距 a = 2*pi/L）：
    构型 theta(x,y,z) = A*(sin x + sin y + sin z)，A=0.1（小角）
    SO(3) 版 omega(x,y,z) = theta(x,y,z) * e_z，R = exp(omega)（同轴）
    格点写入密度 = (1/V) * sum_links |log(R_i^T R_j)|（每链接计一次）
    连续写入密度 = (1/V) * ∫ (|d_x theta| + |d_y theta| + |d_z theta|) dV = 3 * 2A/pi

判据：
    C1 均匀态零写入：三维各档 L 下均匀构型写入量严格为零
    C2 标量连续极限：非均匀构型写入密度收敛到连续值，log-log 斜率 >= 0.9
    C3 SO(3) 连续极限：姿态场写入密度收敛到连续值，log-log 斜率 >= 0.9
    C4 恒真检验：连续极限下吃绝对姿态（|theta|）的写入密度显著非零

运行：python -I 验证脚本/p2052_r2_continuum_limit.py
"""
import numpy as np
from scipy.spatial.transform import Rotation

A = 0.1
LS = [4, 8, 16]
TOL_MACHINE = 1e-12
GATE_SLOPE = 0.9
GATE_C4 = 1e-3


def coords(L):
    x = np.arange(L) * (2 * np.pi / L)
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
    return X, Y, Z


def theta_field(X, Y, Z):
    """双谐波构型：单谐波在均匀网格上离散和恰等于连续积分，无法测收敛；加二次谐波。"""
    def f(t):
        return np.sin(t) + 0.5 * np.sin(2 * t)
    return A * (f(X) + f(Y) + f(Z))


def grid_write_scalar(th):
    """格点写入密度：sum |Δtheta| * a^2 / V（Δtheta ≈ a ∂theta，乘 a^2 得梯度积分）。"""
    L = th.shape[0]
    a = 2 * np.pi / L
    V = (2 * np.pi) ** 3
    tot = 0.0
    for axis in range(3):
        d = np.diff(th, axis=axis)
        tot += np.abs(d).sum()
        # 周期边界最后一段
        edge = np.abs(np.take(th, 0, axis=axis) - np.take(th, -1, axis=axis)).sum()
        tot += edge
    return tot * a * a / V


def cont_write_scalar():
    """连续写入密度：3 * (1/2pi) * ∫|A(cos x + cos 2x)|dx，数值积分。"""
    x = np.linspace(0, 2 * np.pi, 1000000, endpoint=False)
    f = np.abs(np.cos(x) + np.cos(2 * x))
    return 3.0 * A * f.mean()


def grid_write_so3(R):
    """姿态场写入密度：sum |log(R_i^T R_j)| * a^2 / V（log ≈ a ∂omega）。"""
    L = R.shape[0]
    a = 2 * np.pi / L
    V = (2 * np.pi) ** 3
    tot = 0.0
    for axis in range(3):
        Rs = np.roll(R, shift=-1, axis=axis)
        rel = np.einsum('...ji,...jk->...ik', R, Rs)
        w = Rotation.from_matrix(rel.reshape(-1, 3, 3)).as_rotvec()
        tot += np.linalg.norm(w, axis=1).sum()
    return tot * a * a / V


def so3_field(X, Y, Z):
    th = theta_field(X, Y, Z)
    w = np.stack([np.zeros_like(th), np.zeros_like(th), th], axis=-1)
    R = Rotation.from_rotvec(w.reshape(-1, 3)).as_matrix()
    return R.reshape(th.shape + (3, 3))


def fit_slope(errs):
    """log-log 斜率：log(err) vs log(a)，a = 2pi/L。"""
    a = np.array([2 * np.pi / L for L in LS])
    e = np.array(errs)
    mask = e > 0
    if mask.sum() < 2:
        return float('nan')
    slope, _ = np.polyfit(np.log(a[mask]), np.log(e[mask]), 1)
    return slope


def main():
    print("=" * 60)
    print("第 2052 号：R2 零模机制的连续极限判据")
    print("=" * 60)
    results = {}
    w_cont = cont_write_scalar()
    print("连续写入密度基准 = %.9f" % w_cont)

    errs_scalar, errs_so3 = [], []

    for L in LS:
        X, Y, Z = coords(L)
        th = theta_field(X, Y, Z)
        V = (2 * np.pi) ** 3

        # C1：均匀态零写入
        th0 = np.full_like(th, 0.37)
        R0 = so3_field(np.zeros_like(X), np.zeros_like(Y), np.zeros_like(Z))
        R0 = np.broadcast_to(Rotation.from_rotvec([0.2, 0.3, 0.4]).as_matrix(),
                             R0.shape).copy()
        w0_scalar = grid_write_scalar(th0)
        w0_so3 = grid_write_so3(R0)
        print("\n[L=%d] 均匀态：标量写入 %.3e，SO(3) 写入 %.3e" % (L, w0_scalar, w0_so3))
        results.setdefault('C1', True)
        results['C1'] = results['C1'] and w0_scalar < TOL_MACHINE and w0_so3 < TOL_MACHINE

        # C2/C3：非均匀构型收敛
        w_s = grid_write_scalar(th)
        R = so3_field(X, Y, Z)
        w_3 = grid_write_so3(R)
        err_s = abs(w_s - w_cont) / w_cont
        err_3 = abs(w_3 - w_cont) / w_cont
        errs_scalar.append(err_s)
        errs_so3.append(err_3)
        print("[L=%d] 标量写入 %.9f（相对误差 %.3e）；SO(3) 写入 %.9f（相对误差 %.3e）"
              % (L, w_s, err_s, w_3, err_3))

    slope_s = fit_slope(errs_scalar)
    slope_3 = fit_slope(errs_so3)
    results['C2'] = slope_s >= GATE_SLOPE
    results['C3'] = slope_3 >= GATE_SLOPE
    print("\n[C2] 标量连续极限：log-log 斜率 = %.4f（门 %.1f，通过=%s）" % (slope_s, GATE_SLOPE, results['C2']))
    print("[C3] SO(3) 连续极限：log-log 斜率 = %.4f（门 %.1f，通过=%s）" % (slope_3, GATE_SLOPE, results['C3']))

    # C4：恒真检验（吃绝对姿态）
    X, Y, Z = coords(LS[-1])
    th = theta_field(X, Y, Z)
    V = (2 * np.pi) ** 3
    w_abs = np.abs(th).sum() / V
    results['C4'] = w_abs > GATE_C4
    print("\n[C4] 恒真检验（吃绝对姿态）：写入密度 = %.6f（门 %.0e，通过=%s）" % (w_abs, GATE_C4, results['C4']))

    print("\n" + "=" * 60)
    passed = sum(1 for v in results.values() if v)
    print("判据结果：%d/4" % passed)
    for k in ["C1", "C2", "C3", "C4"]:
        print("  %s: %s" % (k, "通过" if results[k] else "失败"))
    print("=" * 60)
    if passed == 4:
        print("结论：零模机制在连续极限下保持——均匀态零写入严格、非均匀写入一阶收敛到连续值。")
    else:
        print("结论：存在失败判据，连续极限推广需重审。")


if __name__ == "__main__":
    main()
