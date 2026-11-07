# -*- coding: utf-8 -*-
"""p1373 正式拖曳场（绕法线直流扭转）的 U(1) 投影判据（第 1373 号）。

理论期望（判据先行）：
  矢量写入定理与术语表「法线轴静扭转」条：拖曳 = 法线场标架绕法线轴的
  静态直流扭转 psi_dc(x)（时间反演奇，与时钟的振荡交流相区分；2026-09-12
  裁决旋归法线轴一侧）。正式场形式下判决关的有旋档从构造倾斜场升级为
  绕轴直流扭转场，其 U(1) 投影身份发生质变：

  绕法线扭转直接是 U(1) 类内旋转。若 psi_dc(x) 为单值标量场，则键联络
  A_ij = psi_dc(x_j) - psi_dc(x_i) 为纯差分，plaquette 和 telescoping 恒零
  ——伪电磁严格为零（与第 1366 号构造倾斜场「绕法向分量投影为零」是
  两条不同的平坦机制：前者靠标量差分，后者靠横向投影）。

  GPB 岁差的复现路径不受影响：陀螺进动由 psi_dc 梯度直接驱动陀螺每拍
  对齐（响应侧），无需 psi_dc 非单值或错配键自由度——引力磁场在 GR 中
  的 curl 结构在体系内由静扭转场的梯度承担，不进入电磁账本。

判据表（对象类型：构型判据）：
  J1 正式拖曳场两档（LT 型 psi_dc = psi0 cos(theta_p)/r^2 与均匀档）：
     投影联络 plaquette 和恒零（|F| < 1e-12 rad）
  J2 恒真对照（区分力）：错配键直写（curl 非零成分）非零——若拖曳改由
     键自由度承载（绕过姿态），伪电磁立刻出现，判据可分辨两种机制
  J3 参照进动存在性：psi_dc 梯度驱动陀螺方向每拍对齐产生横向更新
     （进动机制在参照层存在），结构性质同第 1370 号 J3

容差：J1 为 telescoping 恒等式，机器精度；J2 阈值 1e-8。
"""
import numpy as np
import json

N = 48
DOMAIN = 8.0


def rot_matrix(axis, angle):
    a = np.asarray(axis, dtype=float)
    n = np.linalg.norm(a)
    if n < 1e-300:
        return np.eye(3)
    a = a / n
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def attitude_psi(psi_field):
    """绕法线轴（z）的直流扭转姿态场：R = R_z(psi(x))，法线朝向不变。"""
    Nn = psi_field.shape[0]
    R = np.zeros((Nn, Nn, 3, 3))
    for i in range(Nn):
        for j in range(Nn):
            R[i, j] = rot_matrix([0.0, 0.0, 1.0], psi_field[i, j])
    return R


def bond_proj_z(R):
    """键上相对旋转的绕 z 分量（与第 1366、1372 号同协议）。"""
    Nn = R.shape[0]
    Ax = np.zeros((Nn, Nn))
    Ay = np.zeros((Nn, Nn))
    for i in range(Nn):
        for j in range(Nn):
            for key, mat in (("x", R[(i + 1) % Nn, j] @ R[i, j].T),
                             ("y", R[i, (j + 1) % Nn] @ R[i, j].T)):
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


def main():
    res = {}
    idx = np.arange(N)
    xs = -DOMAIN + 2 * DOMAIN * idx / (N - 1)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    r = np.sqrt(X ** 2 + Y ** 2) + 1e-9
    theta_p = np.arccos(np.clip(Y / r, -1.0, 1.0))  # 极角（J 沿 y）
    # J1: 正式拖曳场两档
    psi1 = 2e-3 * np.cos(theta_p) / r          # LT 型
    psi2 = 2e-3 * np.exp(-r / 4.0)             # 均匀化档
    f1 = float(np.max(np.abs(plaquette_F(*bond_proj_z(attitude_psi(psi1))))))
    f2 = float(np.max(np.abs(plaquette_F(*bond_proj_z(attitude_psi(psi2))))))
    res["J1_LT_max"] = f1
    res["J1_uni_max"] = f2
    res["J1_pass"] = bool(f1 < 1e-12 and f2 < 1e-12)
    # J2: 错配键直写对照（curl 非零）——区分力
    g = np.sin(2 * np.pi * X / N) * np.cos(2 * np.pi * Y / N)
    bx = 1e-3 * (np.roll(g, -1, axis=1) - np.roll(g, 1, axis=1)) * 0.5
    by = -1e-3 * (np.roll(g, -1, axis=0) - np.roll(g, 1, axis=0)) * 0.5
    f3 = float(np.max(np.abs(plaquette_F(bx, by))))
    res["J2_mislink_max"] = f3
    res["J2_pass"] = bool(f3 > 1e-8)
    # J3: 参照进动存在性（psi_dc 梯度驱动方向横向更新，同 1370 号结构）
    v = np.array([1.0, 0.0, 0.0])
    j0 = N // 2
    umax = 0.0
    for i in range(N - 1):
        K = rot_matrix([0, 0, 1], psi1[i + 1, j0] - psi1[i, j0])
        v_new = K @ v
        umax = max(umax, float(np.linalg.norm(v_new - v)))
        v = v_new / np.linalg.norm(v_new)
    res["J3_update_max"] = umax
    res["J3_pass"] = bool(umax > 1e-8)
    npass = sum(int(res[k]) for k in ("J1_pass", "J2_pass", "J3_pass"))
    print("== 判据表（第 1373 号）==")
    print("  J1 LT 档 |F|max    = %.3e rad（期望 0）" % f1)
    print("  J1 均匀档 |F|max   = %.3e rad（期望 0）" % f2)
    print("  J2 键直写对照 |F|max = %.3e rad（期望非零）" % f3)
    print("  J3 参照进动更新     = %.3e rad/步（期望非零）" % umax)
    for k in ("J1_pass", "J2_pass", "J3_pass"):
        print("  %-9s %s" % (k, "PASS" if res[k] else "FAIL"))
    print("判据计数：%d/3" % npass)
    out = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
           for k, v in res.items()}
    with open("_tools/_p1373_results.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("读数已存 _tools/_p1373_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
