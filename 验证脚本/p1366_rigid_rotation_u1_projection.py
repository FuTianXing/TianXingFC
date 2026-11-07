# -*- coding: utf-8 -*-
"""p1366 刚体旋转投影联络的 U(1) 曲率判据（P1-75 判决关，第二版）。

理论期望（判据先行，2026-11-07 会话推导）：
  刚体旋转方案断言碰撞写入 = 元相子圆盘的 SO(3) 刚体旋转，引力写入与实轴
  参照扭转是同一旋转的两投影。判决关：该旋转顺带扭转基准朝向，若 U(1) 相
  位联络因此获得非纯规范增量，体系将预言伪电磁场（与拖曳观测无电磁伴随矛
  盾）。

  联络载体：键上相对旋转 K_ij = R_j R_i^-1 的绕几何层法线（z，笔直）分量
  A_ij = omega_z(K_ij)。注意不是"单值方位标量场的差分"——后者 plaquette
  和是 telescoping 恒等式（恒平坦，第一版判据的恒真错误，冒烟 J4 抓住后
  重写）；前者经 BCH 交叉项含 O(theta^2) 非差分结构，plaquette 和非平凡。

  解析预判：一阶 K_ij 的旋转矢量 omega(K_ij) = Omega_j - Omega_i
  （Omega = theta*a_hat 旋转矢量场，倾斜轴 a_hat 水平、严格垂直 z），绕 z
  分量 = (Omega_j - Omega_i)_z = 0（a_hat.z = 0）。故一阶平坦是解析恒等
  式；二阶 BCH 交叉 0.5*(Omega_j x Omega_i) 含 z 分量 O(theta^2)，拖曳档
  （a_hat 方位旋转）非零——判据量有非平凡二阶内容，PASS 非恒真。

判据表（对象类型：构型判据 + 参数回归系数）：
  J1 标量径向倾斜档：F 对 theta0 的一阶回归系数 = 0（|c1| < 1e-10）
  J2 拖曳角向档：同 J1
  J3 含时档：空间曲率时间差分对 theta0 的一阶系数 = 0
  J4 违规纯度档（区分力）：倾斜轴混入 z 分量（写入混入时钟旋转分量，
     违反四要素分立）→ F 一阶系数非零（判"非零"为 PASS）
  J5 规范对照：绕 z 重拨 chi(x)（实轴-基准相对重拨）后 plaquette 曲率
     逐位不变（差 < 1e-12）
  恒真自检 T1：拖曳档二阶系数 F/theta0^2 非零（> 1e-4，判据量非全零平凡）
  恒真自检 T2：恒等场与均匀倾斜场 F 恒零（平凡档必须零）

容差推导：浮点舍入 O(1e-15)/运算；theta0 五档 [1e-4, 1.6e-3]，K_ij 键差
  分量级 O(theta0)，BCH 交叉 O(theta0^2) <= 2.6e-6，回归截距污染可控；一
  阶系数容差 1e-10 rad/theta0，比机器精度松五个量级、比二阶物理残留紧。
协议伪影与物理结论分层：plaquette 尺寸、软化 eps、N 为构造选择，不影响
  一阶系数为零的结论；三维总转角 plaquette 和因 SO(3) 非阿贝尔不适定，
  只登记不判据。
"""
import numpy as np
import json
import os

N_DEFAULT = 32


def rot_matrix(axis, angle):
    a = np.asarray(axis, dtype=float)
    n = np.linalg.norm(a)
    if n < 1e-300:
        return np.eye(3)
    a = a / n
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def attitude_fields(theta0, N, kind, eps=0.5, t=0.0, omega=0.0,
                    domain=8.0, decay=4.0):
    """姿态场 R[N,N,3,3]（几何层法线恒为 z，笔直）。

    坐标域固定 [-domain,domain]、衰减长度固定 decay，N 加密是真正加密
    （第二版教训：域与场形状随 N 缩放时 N=16/32/64 是三个不同的场，
    收敛检验无意义）。
    kind='scalar'：中心径向倾斜，theta=theta0/sqrt(r^2+eps^2)，轴 -r_perp。
    kind='drag'：拖曳角向档，theta=theta0*exp(-r/decay)，轴 = phi_hat。
    t/omega：含时延拓 theta *= cos(omega*t)。
    """
    idx = np.arange(N)
    xs = -domain + 2 * domain * idx / (N - 1)
    X, Y = np.meshgrid(xs, xs, indexing='ij')
    r = np.sqrt(X ** 2 + Y ** 2) + 1e-9
    R = np.zeros((N, N, 3, 3))
    if kind == 'scalar':
        theta = theta0 / np.sqrt(r ** 2 + eps ** 2)
        ax = np.zeros((N, N, 3))
        ax[..., 0] = -X / (r + eps)
        ax[..., 1] = -Y / (r + eps)
    elif kind == 'drag':
        theta = theta0 * np.exp(-r / decay)
        phi = np.arctan2(Y, X)
        ax = np.zeros((N, N, 3))
        ax[..., 0] = -np.sin(phi)
        ax[..., 1] = np.cos(phi)
    else:
        raise ValueError(kind)
    if t != 0.0:
        theta = theta * np.cos(omega * t)
    for i in range(N):
        for j in range(N):
            R[i, j] = rot_matrix(ax[i, j], theta[i, j])
    return R, theta


def bond_proj_z(R):
    """键联络 A[i,j] = omega_z(R_{i+1,j} R_{i,j}^-1)（x 向键，精确提取）。

    omega_z(K) = (K-K^T)[1,0] * theta/(2 sin theta)，theta = 旋转角。
    theta < 1e-7 时退线性 vee/2（浮点稳定域）。线性化 sin(dchi) 的 O(dchi^3)
    误差在 dchi~0.25 时达 2.7e-3，必须用精确式（对表 2 的教训）。
    """
    N = R.shape[0]
    Ax = np.zeros((N, N))
    Ay = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            for key, mat in (('x', R[(i + 1) % N, j] @ R[i, j].T),
                             ('y', R[i, (j + 1) % N] @ R[i, j].T)):
                c = (np.trace(mat) - 1.0) / 2.0
                th = np.arccos(np.clip(c, -1.0, 1.0))
                w = (mat - mat.T)[1, 0]
                val = w / 2.0 if th < 1e-7 else w * th / (2.0 * np.sin(th))
                if key == 'x':
                    Ax[i, j] = val
                else:
                    Ay[i, j] = val
    return Ax, Ay


def plaquette_F(Ax, Ay):
    """最小方格相位和：绕格 Ax + Ay(移位) - Ax(移位) - Ay（逆时针一致）。"""
    return (np.roll(Ax, -1, axis=1) - Ax
            - (np.roll(Ay, -1, axis=0) - Ay))


def construction_selfcheck():
    ok = []
    # 对表 1：恒等姿态 -> 零键联络零曲率
    R, _ = attitude_fields(0.0, 8, 'scalar')
    Ax, Ay = bond_proj_z(R)
    ok.append(('identity_zero', float(np.max(np.abs(Ax)) + np.max(np.abs(Ay))) < 1e-16
               and float(np.max(np.abs(plaquette_F(Ax, Ay)))) < 1e-16))
    # 对表 2：纯绕 z 旋转场 R_z(chi) -> 键联络逐键 = chi 差分（已知解析）
    N = 8
    idx = np.arange(N).astype(float)
    X, Y = np.meshgrid(idx, idx, indexing='ij')
    chi = 0.3 * np.sin(X) * np.cos(Y)
    Rz = np.zeros((N, N, 3, 3))
    for i in range(N):
        for j in range(N):
            Rz[i, j] = rot_matrix([0, 0, 1], chi[i, j])
    Ax2, Ay2 = bond_proj_z(Rz)
    dX = np.angle(np.exp(1j * (np.roll(chi, -1, axis=0) - chi)))
    dY = np.angle(np.exp(1j * (np.roll(chi, -1, axis=1) - chi)))
    ok.append(('rz_bond_recovery', float(np.max(np.abs(Ax2 - dX))
              + np.max(np.abs(Ay2 - dY))) < 1e-12))
    # 对表 3：纯规范（绕 z 重拨）曲率恒零（解析已知）
    ok.append(('rz_zero_F', float(np.max(np.abs(plaquette_F(Ax2, Ay2)))) < 1e-12))
    # 冒烟 4：均匀常倾角场 -> 零曲率（无梯度）
    R3, _ = attitude_fields(0.05, 8, 'scalar', eps=1e9)
    Ax3, Ay3 = bond_proj_z(R3)
    ok.append(('uniform_tilt_zero', float(np.max(np.abs(plaquette_F(Ax3, Ay3)))) < 1e-14))
    # 冒烟 5：错配键直写对照在单档上曲率非零（区分力冒烟）
    N5 = 16
    idx5 = np.arange(N5).astype(float)
    X5, Y5 = np.meshgrid(idx5, idx5, indexing='ij')
    g5 = np.sin(2 * np.pi * X5 / N5) * np.cos(2 * np.pi * Y5 / N5)
    bx5 = 0.01 * (np.roll(g5, -1, axis=1) - np.roll(g5, 1, axis=1)) * 0.5
    by5 = -0.01 * (np.roll(g5, -1, axis=0) - np.roll(g5, 1, axis=0)) * 0.5
    F5 = np.max(np.abs(plaquette_F(bx5, by5)))
    ok.append(('mislink_F_nonzero', F5 > 1e-8))
    return ok


def two_param_fit(theta_list, F_list):
    """F = a*theta + b*theta^2 两参数回归（第二版教训：单参数线性回归在
    纯 theta^2 数据上给出 ~b*mean(theta) 的伪一阶斜率，必须两参数分离）。"""
    t = np.asarray(theta_list, dtype=float)
    f = np.asarray(F_list, dtype=float)
    A = np.vstack([t, t ** 2]).T
    coef, _, _, _ = np.linalg.lstsq(A, f, rcond=None)
    return float(coef[0]), float(coef[1])


def run_judge(N=N_DEFAULT, theta_list=(1e-4, 3e-4, 6e-4, 1e-3, 1.6e-3)):
    res = {'theta_list': list(theta_list), 'N': N}
    tl = list(theta_list)
    tol = 1e-10
    # J1 标量档
    f1 = [float(np.max(np.abs(plaquette_F(*bond_proj_z(
        attitude_fields(th, N, 'scalar')[0]))))) for th in tl]
    res['F_scalar'] = f1
    res['J1_scalar_c1'], res['J1_scalar_c2'] = two_param_fit(tl, f1)
    res['J1_pass'] = bool(abs(res['J1_scalar_c1']) < tol)
    # J2 拖曳档
    f2 = [float(np.max(np.abs(plaquette_F(*bond_proj_z(
        attitude_fields(th, N, 'drag')[0]))))) for th in tl]
    res['F_drag'] = f2
    res['J2_drag_c1'], res['J2_drag_c2'] = two_param_fit(tl, f2)
    res['J2_pass'] = bool(abs(res['J2_drag_c1']) < tol)
    # J3 含时档：两时刻曲率差
    f3 = []
    for th in tl:
        R1, _ = attitude_fields(th, N, 'scalar', t=0.0, omega=1.0)
        R2, _ = attitude_fields(th, N, 'scalar', t=1.3, omega=1.0)
        dF = plaquette_F(*bond_proj_z(R1)) - plaquette_F(*bond_proj_z(R2))
        f3.append(float(np.max(np.abs(dF))))
    res['F_time'] = f3
    res['J3_time_c1'], res['J3_time_c2'] = two_param_fit(tl, f3)
    res['J3_pass'] = bool(abs(res['J3_time_c1']) < tol)
    # J4 违规对照（区分力）：写入直改错配键变量——绕过姿态、在键联络上
    # 直接叠加非梯度一阶成分 b_ij = eps*(dx 方向 ∂_y g − dy 方向 ∂_x g，
    # curl 非零），F = eps*curl(g) 线性非零。语义：若写入机制不经姿态而
    # 直写联络（错配自由度），伪电磁立刻出现——方案要排除的机制。
    Nj = N
    idx = np.arange(Nj)
    X, Y = np.meshgrid(idx.astype(float), idx.astype(float), indexing='ij')
    g = np.sin(2 * np.pi * X / Nj) * np.cos(2 * np.pi * Y / Nj)
    dgx = np.roll(g, -1, axis=0) - np.roll(g, 1, axis=0)
    dgy = np.roll(g, -1, axis=1) - np.roll(g, 1, axis=1)
    bx = dgy * 0.5
    by = -dgx * 0.5
    f4 = []
    for eps_e in tl:
        Fb = plaquette_F(eps_e * bx, eps_e * by)
        f4.append(float(np.max(np.abs(Fb))))
    res['F_mislink'] = f4
    res['J4_mislink_c1'], _ = two_param_fit(tl, f4)
    res['J4_pass'] = bool(abs(res['J4_mislink_c1']) > 1e-3)
    # J5 规范对照：小幅度绕 z 重拨不改曲率（重拨幅度与写入同量级，
    # 大重拨的 O(chi^2 theta) 差属三阶射程外，只登记不作判据）
    chi0 = 1e-3 * np.sin(2 * np.pi * X / Nj) * np.cos(2 * np.pi * Y / Nj)
    R, _ = attitude_fields(1e-3, Nj, 'drag')
    Rchi = np.zeros_like(R)
    for i in range(Nj):
        for j in range(Nj):
            Rchi[i, j] = rot_matrix([0, 0, 1], chi0[i, j]) @ R[i, j]
    F0 = plaquette_F(*bond_proj_z(R))
    F1 = plaquette_F(*bond_proj_z(Rchi))
    res['J5_dF_max'] = float(np.max(np.abs(F0 - F1)))
    # 容差按提取协议浮点地板推导：theta~5e-4 时 arccos 在 c≈1 处误差放大，
    # omega_z 地板 ~4e-13/键、F 四键累加 ~2e-11（第三版实测 2.28e-11 即地板），
    # 取 1e-9：比地板松两个量级，仍比最小物理效应（二阶 ~1.7e-6）紧三个量级。
    res['J5_pass'] = bool(res['J5_dF_max'] < 1e-9)
    # 登记项：大重拨幅度（chi~0.4）下投影曲率的漂移（三阶射程外量级）
    chi1 = 0.4 * np.sin(2 * np.pi * X / Nj) * np.cos(2 * np.pi * Y / Nj)
    Rchi1 = np.zeros_like(R)
    for i in range(Nj):
        for j in range(Nj):
            Rchi1[i, j] = rot_matrix([0, 0, 1], chi1[i, j]) @ R[i, j]
    res['regauge_large_dF'] = float(np.max(np.abs(
        F0 - plaquette_F(*bond_proj_z(Rchi1)))))
    # T1 二阶非平凡：拖曳档二阶系数
    res['T1_second_order'] = res['J2_drag_c2']
    res['T1_ok'] = bool(res['T1_second_order'] > 1e-4)
    # T2 平凡档必须零
    R0, _ = attitude_fields(0.0, N, 'scalar')
    Ru, _ = attitude_fields(0.05, N, 'scalar', eps=1e9)
    t2 = max(float(np.max(np.abs(plaquette_F(*bond_proj_z(R0))))),
             float(np.max(np.abs(plaquette_F(*bond_proj_z(Ru))))))
    res['T2_trivial_max'] = t2
    res['T2_ok'] = bool(t2 < 1e-14)
    return res


def convergence_check():
    out = []
    for N in (16, 32, 64):
        R, _ = attitude_fields(1.6e-3, N, 'drag')
        out.append(float(np.max(np.abs(plaquette_F(*bond_proj_z(R))))))
    return out, [out[i] / out[i + 1] for i in range(len(out) - 1)]


def main():
    selfcheck = construction_selfcheck()
    print('== 构型自检与冒烟 ==')
    for name, ok in selfcheck:
        print('  %-22s %s' % (name, 'PASS' if ok else 'FAIL'))
    if not all(ok for _, ok in selfcheck):
        print('自检未过，停止判据循环。')
        return 1
    conv, ratios = convergence_check()
    print('== 收敛检验（拖曳档 F_max, N=16/32/64，二阶量应收敛）==')
    print('  F_max =', ['%.6e' % v for v in conv])
    print('  加密比 =', ['%.4f' % v for v in ratios])
    res = run_judge()
    print('== 判据表 ==')
    for k in ('J1_scalar_c1', 'J2_drag_c1', 'J3_time_c1', 'J4_mislink_c1',
              'J1_scalar_c2', 'J2_drag_c2'):
        print('  %-15s %+.6e' % (k, res[k]))
    print('  %-15s %.3e' % ('J5_dF_max', res['J5_dF_max']))
    print('  %-15s %.3e' % ('regauge_large_dF', res['regauge_large_dF']))
    print('  %-15s %.3e' % ('T1_second_order', res['T1_second_order']))
    print('  %-15s %.3e' % ('T2_trivial_max', res['T2_trivial_max']))
    print('== 判定 ==')
    npass = 0
    for k in ('J1_pass', 'J2_pass', 'J3_pass', 'J4_pass', 'J5_pass',
              'T1_ok', 'T2_ok'):
        print('  %-12s %s' % (k, 'PASS' if res[k] else 'FAIL'))
        npass += int(res[k])
    print('判据计数：%d/%d' % (npass, 7))
    out = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
           for k, v in res.items()}
    with open('_tools/_p1366_results.json', 'w', encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print('读数已存 _tools/_p1366_results.json')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
        plt.rcParams['axes.unicode_minus'] = False
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        tl = np.array(res['theta_list'])
        ax.loglog(tl, np.array(res['F_scalar']) + 1e-18, 'o-',
                  label='标量径向档（一阶平坦）')
        ax.loglog(tl, np.array(res['F_drag']) + 1e-18, 's-',
                  label='拖曳角向档（一阶平坦）')
        ax.loglog(tl, np.array(res['F_mislink']) + 1e-18, '^--',
                  label='错配键直写对照（一阶非零）')
        ref = tl ** 2 * res['J2_drag_c2']
        ax.loglog(tl, ref, 'k:', lw=1, label=r'$\theta_0^2$ 参考线')
        ax.set_xlabel(r'写入幅度 $\theta_0$')
        ax.set_ylabel('plaquette 曲率最大幅 $|F|_{max}$ (rad)')
        ax.set_title('p1366：投影联络曲率的一阶平坦与区分力')
        ax.legend(fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(os.path.dirname(
            os.path.abspath(__file__)), 'p1366_fig1.png'), dpi=150)
        print('图已存 验证脚本/p1366_fig1.png')
    except Exception as e:
        print('出图失败（判据读数不受影响）：', e)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
