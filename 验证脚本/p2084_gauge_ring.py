"""第 2084 号 轴对称 GL 规范场的涡环守卫判定：A_phi 与绕环相位正交，规范场
解耦、绕数不受磁通保护（对象前提判否）。

对象（模型对应假设层）：第 2074 号的轴对称涡环，加 U(1) 规范场 A=A_phi phi_hat。
能量 E=|D psi|^2 + lambda/4(|psi|^2-1)^2 + (curl A)^2/2，轴对称下
  psi_t = lap_ax psi - A^2 psi - lambda(|psi|^2-1) psi
  A_t   = lap_ax A - A/rho^2 - 2 A |psi|^2
边界 psi=1、A=0；轴上 psi_rho=0、A=0。初值 psi=tanh(D/sqrt2) e^{i Omega/2}，
A 取三档：0、0.01 小扰动、伦敦型 (1-|psi|^2)/(2 rho)。
解析要点：轴对称 psi 的 grad alpha 在子午面 (rho,z) 内，与 A_phi 正交，
j_phi = Im(psi* D_phi psi) = -|psi|^2 A_phi 无相位梯度源项，故 A=0 稳定，
绕数没有磁通保护。

判据（先于实现）：
J0 规范场耦合（预期 FAIL）：涡环电流驱动 A，5000 步内 max|A| 增长 >0.1。
J1 绕数保持（预期 FAIL）：5000 步内绕环 winding 对 1 偏差 <0.1。
J2 磁通（预期 FAIL）：环孔内磁通读数 Phi=2 pi rho A_phi（rho=1, z=0）
   >0.5（量子化单位的一半以上）。
J3 恒真对照：psi=1 均匀时 A 保持 0（|A|<1e-6）。
J4 线性稳定性：A 的 0.01 小扰动衰减到 max|A|<1e-3（A=0 是稳定解，
   不是初值选择造成的）。
J5 环湮灭：无钉扎时 5000 步后 min|psi|>0.99（涡环完全均匀化）。

网格 rho: 81 点 0..20（d_rho=0.25），z: 80 点 -9.875..9.875（d_z=0.25），
a=6、eta=0.005。本脚本为模型内判据级；规范场在模型层对应基准方向场的
联络与曲率，不涉及实轴方向场。
"""

import importlib.util
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

_spec = importlib.util.spec_from_file_location(
    "ringbase", r"D:\software\TianXingFC\验证脚本\p2074_vortex_ring.py")
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

RHO, Z, D = base.RHO, base.Z, base.D
DRHO, DZ, ETA = base.DRHO, base.DZ, base.ETA
rho2 = np.maximum(RHO ** 2, 0.0625)
OM = base.solid_angle()


def run(mode, iters=5000):
    psi = np.tanh(D / np.sqrt(2.0)) * np.exp(0.5j * OM)
    if mode == "zero":
        A = np.zeros_like(RHO)
    elif mode == "seed":
        A = 0.01 * np.exp(-D ** 2 / 2)
    else:
        A = (1 - np.abs(psi) ** 2) / (2 * np.maximum(RHO, 0.25))
    A[RHO < 0.25] = 0.0
    for it in range(iters):
        pt = base.lap_ax(psi) - A ** 2 * psi - (np.abs(psi) ** 2 - 1) * psi
        psi += ETA * pt
        At = base.lap_ax(A) - A / rho2 - 2 * A * np.abs(psi) ** 2
        A += ETA * At
        psi[-1, :], psi[:, 0], psi[:, -1] = 1.0, 1.0, 1.0
        psi[0, :] = psi[1, :]
        A[-1, :], A[:, 0], A[:, -1] = 0.0, 0.0, 0.0
        A[0, :] = 0.0
    return psi, A


def main():
    print("=== 三档 A 初值 ===")
    out = {}
    for mode in ("zero", "seed", "london"):
        psi, A = run(mode)
        w = base.ring_winding(psi)
        out[mode] = (psi, A)
        print(f"A0={mode:6s} winding={w:+.3f} max|A|={np.max(np.abs(A)):.4f} "
              f"min|psi|={np.min(np.abs(psi)):.4f} ring_r={base.core_radius(psi):.2f}")
    psi_s, A_s = out["seed"]
    A_l = out["london"][1]
    maxA = max(float(np.max(np.abs(A))) for _, A in out.values())
    phi_rho1 = float(2 * np.pi * 1.0 * A_l[4, 40])
    j0_fail = maxA <= 0.1
    j1_fail = abs(abs(base.ring_winding(psi_s)) - 1.0) > 0.1
    j2_fail = phi_rho1 <= 0.5
    print(f"三档 max|A|={maxA:.4f} -> J0 {'FAIL（解耦）' if j0_fail else 'PASS（耦合）'}")
    print(f"seed 档 winding={base.ring_winding(psi_s):+.3f} -> J1 {'FAIL（滑移）' if j1_fail else 'PASS（保持）'}")
    print(f"伦敦档环孔 Phi(2pi rho A)= {phi_rho1:.4f} -> J2 {'FAIL（无磁通）' if j2_fail else 'PASS（量子化）'}")

    print("\n=== J3 恒真对照 ===")
    psi1 = np.ones_like(RHO)
    A1 = np.zeros_like(RHO)
    for it in range(2000):
        At = base.lap_ax(A1) - A1 / rho2 - 2 * A1 * np.abs(psi1) ** 2
        A1 += ETA * At
        A1[-1, :], A1[:, 0], A1[:, -1] = 0.0, 0.0, 0.0
        A1[0, :] = 0.0
    j3 = float(np.max(np.abs(A1))) < 1e-6
    print(f"均匀 psi=1：max|A|={np.max(np.abs(A1)):.2e} -> J3 {'PASS' if j3 else 'FAIL'}")

    print("\n=== J4/J5 ===")
    j4 = float(np.max(np.abs(A_s))) < 1e-3
    j5 = float(np.min(np.abs(psi_s))) > 0.99
    print(f"seed 扰动终值 max|A|={np.max(np.abs(A_s)):.2e} -> J4 {'PASS' if j4 else 'FAIL'}")
    print(f"环湮灭 min|psi|={np.min(np.abs(psi_s)):.4f} -> J5 {'PASS' if j5 else 'FAIL'}")

    print("\n=== 汇总 ===")
    resd = {"J0（预期FAIL）": j0_fail, "J1（预期FAIL）": j1_fail,
            "J2（预期FAIL）": j2_fail, "J3": j3, "J4": j4, "J5": j5}
    for k, v in resd.items():
        print(f"{k}: {'PASS' if v else 'FAIL'}")

    import os
    os.makedirs("验证脚本/images", exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, field, title, cmap in (
            (axes[0], np.abs(psi_s).T, "|psi|（seed 档末态）", "viridis"),
            (axes[1], A_s.T, "A_phi（seed 档末态）", "coolwarm"),
            (axes[2], A_l.T, "A_phi（伦敦档末态）", "coolwarm")):
        im = ax.imshow(field, cmap=cmap, origin="lower",
                       extent=[0, 20, Z[0, 0], Z[0, -1]], aspect="auto")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig("验证脚本/images/p2084_gauge_ring.png", dpi=150)
    print("\n图已存：验证脚本/images/p2084_gauge_ring.png")


if __name__ == "__main__":
    main()
