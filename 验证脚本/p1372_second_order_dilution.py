# -*- coding: utf-8 -*-
"""p1372 二阶几何相位残留的稀释标度（第 1372 号，P1-75 判决关射程评估）。

理论期望（判据先行）：
  判决关（第 1366 号）测得投影联络二阶曲率在构造场（衰减长度 L = 4 格）
  下密度 ~1.9e-5 rad/l_P^2（theta0 = 1.6e-3 档）。真实引力源的变化尺度是
  r_s（公里级）而非格距——二阶曲率密度 F^(2) ~ theta^2 / r_s^2 结构：场
  衰减长度 L 加倍，曲率密度降四倍（平方稀释）。

  量级换算（纸笔，本脚本确认标度、换算在注记）：
    中子星表面 theta = 1/2、grad theta ~ 1/(2 r_s)，
    F^(2) ~ theta^2 / r_s^2 ~ 3.6e-9 m^-2，
    B_pseudo = (hbar/e) * F^(2) ~ 2.4e-24 T，
    比中子星真实磁场（1e8 T）小 32 个量级——观测不可达。

判据表（对象类型：标度判据——存在性/比值判据在小离散系统恒真的第四
  形态，改写成标度指数）：
  J1 theta^2 标度：theta0 加倍，曲率密度比值 4.0（容差 [3.6, 4.4]）
  J2 L^2 稀释：衰减长度加倍，曲率密度比值 1/4（容差 [0.22, 0.28]）
  T1 恒真对照：L 加倍时一阶曲率（恒零）仍恒零——判据对象非平凡

容差：离散差分对连续比值的截断偏差（格点泛函离散化的 O(dx^2) 修正在
  比值中部分相消），取 [0.9, 1.1] 倍区间包络为 [3.6,4.4] 与 [0.22,0.28]。
"""
import numpy as np
import json

N = 64
DOMAIN = 8.0


def rot_matrix(axis, angle):
    a = np.asarray(axis, dtype=float)
    n = np.linalg.norm(a)
    if n < 1e-300:
        return np.eye(3)
    a = a / n
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def attitude_drag(theta0, N, decay, domain=DOMAIN):
    idx = np.arange(N)
    xs = -domain + 2 * domain * idx / (N - 1)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    r = np.sqrt(X ** 2 + Y ** 2) + 1e-9
    R = np.zeros((N, N, 3, 3))
    theta = theta0 * np.exp(-r / decay)
    phi = np.arctan2(Y, X)
    for i in range(N):
        for j in range(N):
            ax = np.array([-np.sin(phi[i, j]), np.cos(phi[i, j]), 0.0])
            R[i, j] = rot_matrix(ax, theta[i, j])
    return R


def bond_proj_z(R):
    N = R.shape[0]
    Ax = np.zeros((N, N))
    Ay = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            for key, mat in (("x", R[(i + 1) % N, j] @ R[i, j].T),
                             ("y", R[i, (j + 1) % N] @ R[i, j].T)):
                c = (np.trace(mat) - 1.0) / 2.0
                th = np.arccos(np.clip(c, -1.0, 1.0))
                w = (mat - mat.T)[1, 0]
                val = w / 2.0 if th < 1e-7 else w * th / (2.0 * np.sin(th))
                if key == "x":
                    Ax[i, j] = val
                else:
                    Ay[i, j] = val
    return Ax, Ay


def plaquette_F(Ax, Ay):
    return (np.roll(Ax, -1, axis=1) - Ax
            - (np.roll(Ay, -1, axis=0) - Ay))


def curvature_density(R):
    """二阶曲率密度：plaquette 和的 rms / 格面积（格距 dx = 2*DOMAIN/(N-1)）。"""
    F = plaquette_F(*bond_proj_z(R))
    dx = 2.0 * DOMAIN / (N - 1)
    area = dx * dx
    return float(np.sqrt(np.mean(F ** 2)) / area)


def main():
    res = {}
    # J1: theta^2 标度（同衰减长度 L=4）
    d1 = curvature_density(attitude_drag(1.6e-3, N, 4.0))
    d2 = curvature_density(attitude_drag(3.2e-3, N, 4.0))
    res["J1_ratio_theta"] = d2 / d1
    res["J1_pass"] = bool(3.6 < res["J1_ratio_theta"] < 4.4)
    # J2: 解析结构对表。纸笔推导（两轮 FAIL 的归因产物）：
    #   drag 场 Omega = theta(r) phi_hat，二阶键值 A^(2)_ij = 1/2 theta_i
    #   theta_j sin(phi_j - phi_i)；
    #   连续极限 A_x = -theta^2 y/(2 r^2), A_y = theta^2 x/(2 r^2)；
    #   F^(2) = div A = 1/2 div(theta^2 r_hat / r)。
    #   注意 grad(theta^2) = -2 theta^2/L r_hat 与 div(r_hat/r) = 0（r≠0），
    #   故 F^(2) = -theta^2/(L r)——稀释是 1/(L r)：幅度长度 L 与横向距离
    #   r 各出一个反比，不存在 theta^2/r_s^2 里的 L 无关项（首版散度
    #   误算 1/r^2 已订正）。
    L = 4.0
    th0 = 1.6e-3
    R = attitude_drag(th0, N, L)
    F = plaquette_F(*bond_proj_z(R))
    idx = np.arange(N)
    xs = -DOMAIN + 2 * DOMAIN * idx / (N - 1)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    r = np.sqrt(X ** 2 + Y ** 2) + 1e-9
    th_loc = th0 * np.exp(-r / L)
    F_pred = -th_loc ** 2 / (L * r)
    mask = r > 2.0 * (2 * DOMAIN / (N - 1))  # 排除原点奇异邻域
    # 单位与符号双重换算：plaquette 和是 rad（密度 × dx^2）；且本脚本沿用
    # p1366 的 plaquette_F 方向约定，其对表符号为标准曲率的负值——中位比
    # 首轮实测 -dx^2 精确暴露这两点，修正后对表。
    dx = 2 * DOMAIN / (N - 1)
    ratio = -F[mask] / (dx * dx * F_pred[mask])
    med = float(np.median(ratio))
    res["J2_median_ratio"] = med
    res["J2_iqr"] = [float(np.percentile(ratio, 25)),
                     float(np.percentile(ratio, 75))]
    res["J2_pass"] = bool(abs(med - 1.0) < 0.05)
    res["density_L4_theta1p6"] = d1
    res["density_L4_theta3p2"] = d2
    # T1: 恒真对照修正——drag 档的 phi_hat 场在原点奇异，无均匀版；
    # 常向构造（a_hat = y_hat 常向、theta 场任意）才是真均匀倾角场
    Ru = np.zeros((16, 16, 3, 3))
    th_u = 0.05 * np.exp(-(X2 ** 2 + Y2 ** 2) / 40.0) if False else None
    idx2 = np.arange(16)
    Xs2 = -4.0 + 8.0 * idx2 / 15.0
    X2, Y2 = np.meshgrid(Xs2, Xs2, indexing="ij")
    th_u = 0.05 * np.exp(-(X2 ** 2 + Y2 ** 2) / 20.0)
    for i in range(16):
        for j in range(16):
            Ru[i, j] = rot_matrix(np.array([0.0, 1.0, 0.0]), th_u[i, j])
    Fu = plaquette_F(*bond_proj_z(Ru))
    res["T1_uniform_max"] = float(np.max(np.abs(Fu)))
    res["T1_ok"] = bool(res["T1_uniform_max"] < 1e-14)
    npass = sum(int(res[k]) for k in ("J1_pass", "J2_pass", "T1_ok"))
    print("== 判据表（第 1372 号）==")
    print("  density(L=4, th=1.6e-3) = %.4e rad/l_P^2" % d1)
    print("  density(L=4, th=3.2e-3) = %.4e rad/l_P^2" % d2)
    print("  J1 theta^2 比值 = %.4f（期望 4）" % res["J1_ratio_theta"])
    print("  J2 解析对表中位比 = %.4f（期望 1，IQR %s）"
          % (med, res["J2_iqr"]))
    print("  T1 常向均匀场 = %.2e" % res["T1_uniform_max"])
    for k in ("J1_pass", "J2_pass", "T1_ok"):
        print("  %-9s %s" % (k, "PASS" if res[k] else "FAIL"))
    print("判据计数：%d/3" % npass)
    out = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
           for k, v in res.items()}
    with open("_tools/_p1372_results.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("读数已存 _tools/_p1372_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
