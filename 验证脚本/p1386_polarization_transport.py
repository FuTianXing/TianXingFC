# -*- coding: utf-8 -*-
"""p1386 偏振标架平行输运的最小验证（第 1386 号）。

理论期望（判据先行）：
  论文 §7.2 其二登记：刚体旋转写入自动给出「光偏振沿 SO(3) 标架平行
  输运」的候选机制，最小验证未覆盖矢量结构。本判据在几何输运层补验
  （偏振的数目与载体已由偏振正稿定案：U(1) 规范场横向两分量；本判据
  不涉规范动力学，只判写入旋转对横向几何矢量的输运结构）。

  输运规则两个读法：
  甲（对齐形式）：每步旋转轴 = 波矢横向的场梯度方向（轴⊥波矢），
     波矢与偏振同转——绕视线（波矢）Faraday 分量恒零（解析恒等式，
     轴由叉积构造严格垂直波矢）。
  乙（完整标架联络）：每步旋转 = 相邻格点姿态差 A = R[j]R[i]^T
     （第 1370 号参照抄写同构），其轴由写入决定，不必⊥波矢。
     标量径向倾斜档沿掠射路径的绕视线累积非零——主项为
     θ·(姿态轴沿路径转动) 的累积（θ0 量级；初版 θ^2 预算错，
     实测 4.6e-4，教训写入过程记录），与甲恒零可观测分辨。

  结构判据：
  J1 平坦 holonomy：无写入平坦档，偏振矢量沿闭合回路输运回归初始
     （姿态派生全阶平坦，第 1366 号 T2 的偏振版）
  J2 同一刚体正交守恒：甲乙两读法 |e·k| 漂移 = 0（同一正交变换保
     点积）；不输运对照漂移显著非零（区分力）
  J3 规范固定分辨：甲 Faraday 累积 ≡ 0（恒等式）；乙对称掠射路径
     Faraday 累积非零（θ^2 量级）——两读法给不同观测预言，偏振输运
     的规范固定立为裁决点
  J4 拖曳带动（乙读法）：绕法线轴直流扭转场中，偏振每步被带动
     （逐步更新量非零）；净旋转严格等于 ψ 端点差分（单值标量
     telescoping，解析可预言）且与波矢（参照）净旋转同步（比值 1）。
     对称路径净差恒零是结构而非缺陷——第一版判据量（对称路径净
     累积非零）撞此结构判 FAIL，与第 1366 号第一版恒真陷阱同族。

容差推导：J1/J2 为纯正交矩阵运算（无 arccos），机器精度 1e-12；
  J3 甲含旋转矢量提取（arccos 地板 2.3e-11/步 × 32 步累积），容差
  1e-8；J3 乙阈值按 θ^2 量级预算（theta0=1.6e-3 档 θ^2~2.6e-6 乘
  几何因子），取 1e-8；J4 非零阈值 1e-6、同步比值容差 1e-10。
"""
import numpy as np
import json

N = 48
DOMAIN = 8.0
THETA0 = 1.6e-3


def rot_matrix(axis, angle):
    a = np.asarray(axis, dtype=float)
    n = np.linalg.norm(a)
    if n < 1e-300:
        return np.eye(3)
    a = a / n
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def rot_vector(R):
    """精确旋转矢量（轴*角），与第 1366 号提取协议同源。"""
    c = (np.trace(R) - 1.0) / 2.0
    th = np.arccos(np.clip(c, -1.0, 1.0))
    if th < 1e-7:
        w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        return w / 2.0
    K = (R - R.T) / (2.0 * np.sin(th))
    axis = np.array([K[2, 1], K[0, 2], K[1, 0]])
    return axis * th


def attitude_fields(theta0, Nn, domain=8.0, eps=0.5):
    """标量径向倾斜姿态场（同第 1366 号 scalar 档协议）。"""
    idx = np.arange(Nn)
    xs = -domain + 2 * domain * idx / (Nn - 1)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    r = np.sqrt(X ** 2 + Y ** 2) + 1e-9
    theta = theta0 / np.sqrt(r ** 2 + eps ** 2)
    ax = np.zeros((Nn, Nn, 3))
    ax[..., 0] = -X / (r + eps)
    ax[..., 1] = -Y / (r + eps)
    R = np.zeros((Nn, Nn, 3, 3))
    for i in range(Nn):
        for j in range(Nn):
            R[i, j] = rot_matrix(ax[i, j], theta[i, j])
    return R, X, Y


def grad_theta(X, Y, theta0, eps=0.5, dx=None):
    r = np.sqrt(X ** 2 + Y ** 2) + 1e-9
    th = theta0 / np.sqrt(r ** 2 + eps ** 2)
    gx = np.gradient(th, dx, axis=0)
    gy = np.gradient(th, dx, axis=1)
    return gx, gy


def transport_align(Rf, gx, gy, path, k0, e0, dx):
    """读法甲（对齐形式）：轴 = 波矢横向梯度方向，角 = 2|g_perp|dt。"""
    k = k0 / np.linalg.norm(k0)
    e = e0 - np.dot(e0, k) * k
    e = e / np.linalg.norm(e)
    far = 0.0
    for (i, j) in path:
        g = np.array([gx[i, j], gy[i, j], 0.0])
        gp = g - np.dot(g, k) * k
        nrm = np.linalg.norm(gp)
        if nrm > 1e-300:
            A = rot_matrix(gp, 2.0 * nrm * dx)
            k = A @ k
            e = A @ e
            e = e - np.dot(e, k) * k
            e = e / np.linalg.norm(e)
            k = k / np.linalg.norm(k)
            far += np.dot(rot_vector(A), k)
    return k, e, far


def transport_frame(Rf, path, k0, e0):
    """读法乙（完整标架联络）：A = R[j]R[i]^T 作用于 k 与 e。"""
    k = k0 / np.linalg.norm(k0)
    e = e0 - np.dot(e0, k) * k
    e = e / np.linalg.norm(e)
    far = 0.0
    for idx in range(len(path) - 1):
        i0, j0 = path[idx]
        i1, j1 = path[idx + 1]
        A = Rf[i1, j1] @ Rf[i0, j0].T
        k = A @ k
        e = A @ e
        e = e - np.dot(e, k) * k
        e = e / np.linalg.norm(e)
        k = k / np.linalg.norm(k)
        far += np.dot(rot_vector(A), k)
    return k, e, far


def attitude_psi(psi_field):
    Nn = psi_field.shape[0]
    R = np.zeros((Nn, Nn, 3, 3))
    for i in range(Nn):
        for j in range(Nn):
            R[i, j] = rot_matrix([0.0, 0.0, 1.0], psi_field[i, j])
    return R


def main():
    res = {}
    idx = np.arange(N)
    xs = -DOMAIN + 2 * DOMAIN * idx / (N - 1)
    dx = xs[1] - xs[0]
    j0 = N // 2 + 8  # 掠射路径 y = b，b>0 避开源心
    path = [(i, j0) for i in range(8, N - 8)]
    k0 = np.array([1.0, 0.0, 0.0])
    e0 = np.array([0.0, 0.0, 1.0])

    # J1 平坦 holonomy：theta0=0 的姿态场，方形闭合回路
    R0, _, _ = attitude_fields(0.0, N)
    loop = [(8, 8), (N - 9, 8), (N - 9, N - 9), (8, N - 9), (8, 8)]
    kL = k0.copy()
    eL = e0.copy()
    for idx2 in range(len(loop) - 1):
        for step in range(8):
            i0, j0b = loop[idx2]
            i1, j1b = loop[idx2 + 1]
            i = i0 + (i1 - i0) * step // 8
            j = j0b + (j1b - j0b) * step // 8
            A = R0[i1 if step == 7 else i + (i1 - i0) // 8,
                   j1b if step == 7 else j + (j1b - j0b) // 8] @ R0[i, j].T
            eL = A @ eL
    res["J1_holonomy"] = float(np.linalg.norm(eL - e0))
    res["J1_pass"] = bool(res["J1_holonomy"] < 1e-12)

    # J2 同一刚体正交守恒（甲、乙）+ 不输运对照
    Rf, X, Y = attitude_fields(THETA0, N)
    gx, gy = grad_theta(X, Y, THETA0, dx=dx)
    ka, ea, _ = transport_align(Rf, gx, gy, path, k0, e0, dx)
    ke, ee, _ = transport_frame(Rf, path, k0, e0)
    knc = k0 / np.linalg.norm(k0)
    enc = e0.copy()
    for (i, j) in path:
        A = Rf[i, j] @ np.eye(3)
        knc = A @ knc
        knc = knc / np.linalg.norm(knc)
    res["J2_align_orth"] = float(abs(np.dot(ea, ka)))
    res["J2_frame_orth"] = float(abs(np.dot(ee, ke)))
    res["J2_noout_orth"] = float(abs(np.dot(enc, knc)))
    res["J2_pass"] = bool(res["J2_align_orth"] < 1e-12
                          and res["J2_frame_orth"] < 1e-12
                          and res["J2_noout_orth"] > 1e-4)

    # J3 规范固定分辨：甲恒零 vs 乙 θ^2 量级非零
    _, _, far_a = transport_align(Rf, gx, gy, path, k0, e0, dx)
    _, _, far_e = transport_frame(Rf, path, k0, e0)
    res["J3_align_far"] = float(abs(far_a))
    res["J3_frame_far"] = float(abs(far_e))
    res["J3_pass"] = bool(res["J3_align_far"] < 1e-8
                          and res["J3_frame_far"] > 1e-8)

    # J4 拖曳带动（乙读法）：单值标量 ψ 场的净旋转 = ψ(终)-ψ(起)
    # （telescoping，对称路径恒零——第一版判据量选错即撞此结构），故
    # 判逐步带动存在性（umax）与非对称路径净旋转对参照的同步比值。
    xs2 = -DOMAIN + 2 * DOMAIN * idx / (N - 1)
    X2, Y2 = np.meshgrid(xs2, xs2, indexing="ij")
    r2 = np.sqrt(X2 ** 2 + Y2 ** 2) + 1e-9
    tp = np.arccos(np.clip(Y2 / r2, -1.0, 1.0))
    psi = 2e-3 * np.cos(tp) / r2
    Rp = attitude_psi(psi)
    pathp = [(i, N // 2 + 8) for i in range(4, 40)]  # 非对称段
    e0p = np.array([0.0, 1.0, 0.0])  # 面内横向：绕 z 旋转的轴向矢量不变，须取面内方向
    umax = 0.0
    k = k0 / np.linalg.norm(k0)
    e = e0p.copy()
    for idx2 in range(len(pathp) - 1):
        i0, j0c = pathp[idx2]
        i1, j1c = pathp[idx2 + 1]
        A = Rp[i1, j1c] @ Rp[i0, j0c].T
        e_new = A @ e
        umax = max(umax, float(np.linalg.norm(e_new - e)))
        k = A @ k
        k = k / np.linalg.norm(k)
        e = e_new - np.dot(e_new, k) * k
        e = e / np.linalg.norm(e)
    ang_e = abs(np.arctan2(np.linalg.norm(np.cross(e0p, e)), np.dot(e0p, e)))
    ang_k = abs(np.arctan2(np.linalg.norm(np.cross(k0, k)), np.dot(k0, k)))
    psi_diff = abs(float(psi[pathp[-1][0], pathp[-1][1]]
                         - psi[pathp[0][0], pathp[0][1]]))
    res["J4_e_umax"] = float(umax)
    res["J4_e_rot"] = float(ang_e)
    res["J4_k_rot"] = float(ang_k)
    res["J4_psi_diff"] = float(psi_diff)
    ok_e = abs(ang_e / psi_diff - 1.0) < 1e-10
    ok_k = abs(ang_k / psi_diff - 1.0) < 1e-10
    res["J4_ratio"] = float(ang_e / ang_k if ang_k > 1e-300 else 0.0)
    res["J4_pass"] = bool(umax > 1e-8 and psi_diff > 1e-9
                          and ok_e and ok_k)

    npass = sum(int(res[k]) for k in
                ("J1_pass", "J2_pass", "J3_pass", "J4_pass"))
    print("== 判据表（第 1386 号）==")
    print("  J1 平坦 holonomy |Δe|      = %.3e（期望 0）" % res["J1_holonomy"])
    print("  J2 甲正交漂移 |e·k|        = %.3e（期望 0）" % res["J2_align_orth"])
    print("  J2 乙正交漂移 |e·k|        = %.3e（期望 0）" % res["J2_frame_orth"])
    print("  J2 不输运对照 |e·k|        = %.3e（期望非零）" % res["J2_noout_orth"])
    print("  J3 甲 Faraday 累积         = %.3e（期望 0）" % res["J3_align_far"])
    print("  J3 乙 Faraday 累积         = %.3e（期望 θ² 量级非零）" % res["J3_frame_far"])
    print("  J4 拖曳档偏振逐步更新      = %.3e rad/步（期望非零）" % res["J4_e_umax"])
    print("  J4 偏振净旋转 / ψ端点差分  = %.3e / %.3e（期望对表）"
          % (res["J4_e_rot"], res["J4_psi_diff"]))
    print("  J4 偏振/参照旋转比         = %.12f（期望 1）" % res["J4_ratio"])
    for k in ("J1_pass", "J2_pass", "J3_pass", "J4_pass"):
        print("  %-9s %s" % (k, "PASS" if res[k] else "FAIL"))
    print("判据计数：%d/4" % npass)
    out = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
           for k, v in res.items()}
    with open("_tools/_p1386_results.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("读数已存 _tools/_p1386_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
