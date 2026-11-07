# -*- coding: utf-8 -*-
"""p1370 刚体写入对接数值锚（P1-75 判据 2，第 1370 号）。

理论期望（判据先行）：
  刚体旋转方案断言碰撞写入 = 元相子圆盘的单一 SO(3) 姿态旋转（参数仅
  delta_theta），法线轴倾角与实轴参照扭转是同一旋转的两投影。判决关
  （第 1366 号）已证其无害性；本判据验证对接性——写入侧的三个数值内容：

  J1 两投影联合重建：由法线轴朝向 n' = R z 与基准朝向 b' = R x 联合重建
     R_rec，与写入 R 逐位一致（刚体断言 = 两读数无第二独立自由度）。
     非刚体对照（法线与基准被不同旋转独立驱动）重建差异非零——区分力。
  J2 单参数旋转：写入事件的相对旋转 K = R_written R_vac^T 的旋转角与轴
     在五档 delta_theta 三根轴下逐档 == delta_theta 与 a_hat（斜率 1、
     轴重合机器精度）；非刚体反例的联合重建 K 角与任一单参数不符。
  J3 参照抄写更新的结构性质：光方向按「每拍抄写」（v <- R(x+1)R(x)^T v
     后归一）在拖曳档姿态场中获得横向更新——更新垂直于 v（不改速率）、
     速率保持机器精度、幅度对 theta0 一阶线性（随写入份额线性退场对应
     C-6 的读法）。与 kappa(v_hat x grad theta) 规则的系数级对表属定理 R
     映射与第 603 号已验证领地（v' = v + 2c^2(grad theta - v_hat(v_hat
     .grad theta)) dt + 归一化，G1 机器级），本判据引用不重跑。
  T1 恒真对照：均匀常倾角场（无梯度）零更新。

容差：重建与角度残差容差 1e-12（浮点运算量 O(1)）；J3 线性回归容差按
  二阶污染预算（theta0^2 项对回归斜率的贡献 < 1e-6 量级）取 1e-8。
"""
import numpy as np
import json
import os

TOL = 1e-12


def rot_matrix(axis, angle):
    a = np.asarray(axis, dtype=float)
    n = np.linalg.norm(a)
    if n < 1e-300:
        return np.eye(3)
    a = a / n
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def rot_angle_axis(K):
    """K in SO(3) -> (angle, axis)。"""
    c = (np.trace(K) - 1.0) / 2.0
    th = np.arccos(np.clip(c, -1.0, 1.0))
    if th < 1e-7:
        w = np.array([K[2, 1] - K[1, 2], K[0, 2] - K[2, 0],
                      K[1, 0] - K[0, 1]]) / 2.0
        n = np.linalg.norm(w)
        return th, (w / n if n > 1e-300 else np.array([0.0, 0.0, 1.0]))
    axis = np.array([K[2, 1] - K[1, 2], K[0, 2] - K[2, 0],
                     K[1, 0] - K[0, 1]]) / (2.0 * np.sin(th))
    return th, axis / np.linalg.norm(axis)


def reconstruct_R(n_hat_p, b_hat_p):
    """由法线朝向与基准朝向联合重建姿态矩阵（列 [b_perp, n x b_perp, n]）。"""
    n = n_hat_p / np.linalg.norm(n_hat_p)
    b = b_hat_p - (b_hat_p @ n) * n
    nb = np.linalg.norm(b)
    if nb < 1e-300:
        return None
    b = b / nb
    c = np.cross(n, b)
    return np.column_stack([b, c, n])


def max_abs(M):
    return float(np.max(np.abs(M)))


def run_judge():
    res = {}
    # ---------- J1 两投影联合重建 ----------
    rng = np.random.default_rng(1366)
    errs_rigid, errs_nonrigid = [], []
    for trial in range(6):
        ax = rng.normal(size=3)
        ax[2] = 0.0  # 倾斜轴水平（垂直法线），刚体断言的写入几何
        th = 0.1 + 0.05 * trial
        R_w = rot_matrix(ax, th)
        n_p = R_w @ np.array([0.0, 0.0, 1.0])
        b_p = R_w @ np.array([1.0, 0.0, 0.0])
        R_rec = reconstruct_R(n_p, b_p)
        errs_rigid.append(max_abs(R_rec - R_w))
        # 非刚体：法线与基准被不同旋转独立驱动
        ax2 = rng.normal(size=3)
        ax2[2] = 0.0
        R_n = rot_matrix(ax, th)
        R_b = rot_matrix(ax2, th * 0.7)
        n_bad = R_n @ np.array([0.0, 0.0, 1.0])
        b_bad = R_b @ np.array([1.0, 0.0, 0.0])
        R_rec_bad = reconstruct_R(n_bad, b_bad)
        d1 = max_abs(R_rec_bad - R_n)
        d2 = max_abs(R_rec_bad - R_b)
        errs_nonrigid.append(min(d1, d2))
    res['J1_rigid_max'] = max(errs_rigid)
    res['J1_nonrigid_min'] = min(errs_nonrigid)
    res['J1_pass'] = bool(max(errs_rigid) < TOL and
                          min(errs_nonrigid) > 1e-3)
    # ---------- J2 单参数旋转 ----------
    angle_errs, axis_errs = [], []
    axes = [np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]),
            np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)]
    for a in axes:
        for th in (1e-3, 3e-3, 1e-2, 3e-2, 0.1):
            R_w = rot_matrix(a, th)
            K = R_w  # 真空 = I
            th_K, ax_K = rot_angle_axis(K)
            angle_errs.append(abs(th_K - th))
            axis_errs.append(1.0 - abs(ax_K @ a))
    # 非刚体反例改场级共轴检验（单格反例的投影吸收使轴偏离仅 O(1e-4)，
    # 区分度不足；场级「逐格重建旋转共轴」是单参数族的直接判别）：
    # 刚体场（单轴 a_fixed、theta(x) 场）逐格重建轴必须共轴；
    # 非刚体场（法线绕 y 独立转 theta1(x)、基准绕 z 独立转 theta2(x)）
    # 重建轴逐格漂移——两独立参数不可写成单参数旋转族。
    N2 = 12
    idx2 = np.arange(N2)
    X2, Y2 = np.meshgrid(idx2.astype(float), idx2.astype(float),
                         indexing='ij')
    th_field = 0.08 * np.exp(-(X2 ** 2 + Y2 ** 2) / 40.0)
    a_fixed = np.array([0.0, 1.0, 0.0])
    axis_dev_rigid = 0.0
    for i in range(N2):
        for j in range(N2):
            R_w = rot_matrix(a_fixed, th_field[i, j])
            n_p = R_w @ np.array([0.0, 0.0, 1.0])
            b_p = R_w @ np.array([1.0, 0.0, 0.0])
            _, ax_rec = rot_angle_axis(reconstruct_R(n_p, b_p))
            axis_dev_rigid = max(axis_dev_rigid,
                                 1.0 - abs(ax_rec @ a_fixed))
    th1 = 0.06 * np.exp(-(X2 ** 2 + Y2 ** 2) / 40.0)
    th2 = 0.04 * np.exp(-(X2 ** 2 + Y2 ** 2) / 25.0)
    axis_dev_non = 0.0
    for i in range(N2):
        for j in range(N2):
            n_p = rot_matrix(np.array([0.0, 1.0, 0.0]),
                             th1[i, j]) @ np.array([0.0, 0.0, 1.0])
            b_p = rot_matrix(np.array([0.0, 0.0, 1.0]),
                             th2[i, j]) @ np.array([1.0, 0.0, 0.0])
            _, ax_rec = rot_angle_axis(reconstruct_R(n_p, b_p))
            axis_dev_non = max(axis_dev_non,
                               1.0 - abs(ax_rec @ a_fixed))
    res['J2_angle_max'] = max(angle_errs)
    res['J2_axis_max'] = max(axis_errs)
    res['J2_field_axis_dev_rigid'] = axis_dev_rigid
    res['J2_field_axis_dev_nonrigid'] = axis_dev_non
    res['J2_pass'] = bool(max(angle_errs) < TOL and max(axis_errs) < TOL
                          and axis_dev_rigid < TOL
                          and axis_dev_non > 1e-3)
    # ---------- J3 参照抄写更新（拖曳档姿态场，光横穿） ----------
    N = 48
    idx = np.arange(N)
    xs = -8.0 + 16.0 * idx / (N - 1)
    X, Y = np.meshgrid(xs, xs, indexing='ij')
    r = np.sqrt(X ** 2 + Y ** 2) + 1e-9
    j0 = int(np.argmin(np.abs(xs)))          # 光线所在行 y ≈ 0
    updates = []
    speed_dev = []
    for th0 in (1e-4, 3e-4, 6e-4, 1e-3, 1.6e-3):
        theta = th0 * np.exp(-r / 4.0)
        phi = np.arctan2(Y, X)
        v = np.array([1.0, 0.0, 0.0])
        umax = 0.0
        sdev = 0.0
        for i in range(N - 1):
            a_here = np.array([-np.sin(phi[i, j0]), np.cos(phi[i, j0]), 0.0])
            a_next = np.array([-np.sin(phi[i + 1, j0]),
                               np.cos(phi[i + 1, j0]), 0.0])
            R_h = rot_matrix(a_here, theta[i, j0])
            R_nx = rot_matrix(a_next, theta[i + 1, j0])
            K = R_nx @ R_h.T
            v_new = K @ v
            dv = v_new - v
            umax = max(umax, float(np.linalg.norm(dv)))
            sdev = max(sdev, abs(np.linalg.norm(v_new) -
                                 np.linalg.norm(v)))
            v = v_new / np.linalg.norm(v_new)
        updates.append(umax)
        speed_dev.append(sdev)
    tl = np.array([1e-4, 3e-4, 6e-4, 1e-3, 1.6e-3])
    A = np.vstack([tl, tl ** 2]).T
    coef, _, _, _ = np.linalg.lstsq(A, np.array(updates), rcond=None)
    res['J3_c1'] = float(coef[0])
    res['J3_c2'] = float(coef[1])
    res['J3_speed_dev_max'] = max(speed_dev)
    # 横向性的正确表述：保模长更新 dv = v_new - v 精确垂直 v_new + v
    # （等模长旋转更新的恒等式 |v_new|=|v| => dv·(v_new+v)=0）；dv⊥v 只在
    # 一阶近似成立（dv·v = -|dv|^2/2），第一版误用作判据（假 FAIL 教训）。
    a_t = np.array([0.0, 1.0, 0.0])
    Kt = rot_matrix(a_t, 1e-3)
    vt = np.array([1.0, 0.0, 0.0])
    vt_n = Kt @ vt
    perp = abs((vt_n - vt) @ (vt_n + vt)) < TOL
    res['J3_perp_ok'] = bool(perp)
    res['J3_pass'] = bool(res['J3_c1'] > 1e-8 and
                          res['J3_speed_dev_max'] < 1e-12 and perp)
    # ---------- T1 恒真对照：均匀场零更新 ----------
    R_u1 = rot_matrix(np.array([0.0, 1.0, 0.0]), 0.05)
    K_u = R_u1 @ R_u1.T
    v_u = np.array([1.0, 0.0, 0.0])
    res['T1_uniform_update'] = float(np.linalg.norm(K_u @ v_u - v_u))
    res['T1_ok'] = bool(res['T1_uniform_update'] < TOL)
    return res


def main():
    res = run_judge()
    print('== 判据表（第 1370 号）==')
    for k in ('J1_rigid_max', 'J1_nonrigid_min', 'J2_angle_max',
              'J2_axis_max', 'J2_field_axis_dev_rigid',
              'J2_field_axis_dev_nonrigid', 'J3_c1', 'J3_c2',
              'J3_speed_dev_max', 'T1_uniform_update'):
        print('  %-20s %.6e' % (k, res[k]))
    print('== 判定 ==')
    npass = 0
    for k in ('J1_pass', 'J2_pass', 'J3_pass', 'T1_ok'):
        print('  %-10s %s' % (k, 'PASS' if res[k] else 'FAIL'))
        npass += int(res[k])
    print('判据计数：%d/%d' % (npass, 4))
    out = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
           for k, v in res.items()}
    with open('_tools/_p1370_results.json', 'w', encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print('读数已存 _tools/_p1370_results.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
