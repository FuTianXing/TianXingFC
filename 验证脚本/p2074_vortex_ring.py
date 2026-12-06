"""第 2074 号 轴对称涡环：纯 GL 涡环的绕数滑移（对象前提判否），守卫相位变体
上 delta=1-|w| 与 C=|z|^2 的反号与包层干净度。

对象（模型对应假设层）：轴对称 (rho,z) 半平面上的复标量 psi，零点集是
rho=a、z=0 的圆环——三维涡环的轴对称表示。初值相位取圆盘立体角的一半
alpha=Omega/2（绕环 winding 1、远场 phase->0），振幅取 GL 核剖面
tanh(D/sqrt2)。锚核 = 环管钉扎势 V(D)=k0 exp(-D^2/(2 sigma^2))，包层 = 远处
梯度弹性。

判据（先于实现）：
J0 对象前提（预期 FAIL）：纯 GL 弛豫下绕数保持——3000 步内绕环 winding
   对 1 偏差 <0.1。预期 FAIL 即纯标量 GL 涡环不能作三层复合位错代理。
J1 守卫变体核存在：相位固定为 Omega/2、只弛豫振幅，环管最小 |psi|<0.2。
J2 反号：delta 环管(d<1.5) - 包层(5<d<9, rho>2, |z|>2) > 0.1；
   C 包层 - 环管 > 0.1。
J3 包层干净度对照：包层平均 |grad alpha| < 0.1285（第 2065 号 2D 点涡
   同区域的值）——涡环几何是否比点涡更干净。
J4 锚核驻留：守卫变体的振幅坑半径与 a=6 偏差 <0.6。
J5 恒真对照：psi=1 均匀时 J2 差值 <0.1。
J6 解自检：守卫变体振幅残差 <1e-2、边界 |psi-1|<0.05。

网格 rho: 81 点 0..20（d_rho=0.25），z: 80 点 -9.875..9.875（d_z=0.25），
a=6、sigma=1.0、k0=8、eta=0.005。窗口 9x9（物理 2.25）。本脚本为模型内
判据级；守卫相位对应体系的绕数超选择，是输入不是解。
"""

import numpy as np
from scipy.ndimage import uniform_filter, map_coordinates
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

A_RING = 6.0
SIGMA = 1.0
K0 = 8.0
DRHO = 0.25
DZ = 0.25
ETA = 0.005

rho = np.arange(81) * DRHO
z = (np.arange(80) + 0.5) * DZ - 10.0
RHO, Z = np.meshgrid(rho, z, indexing="ij")
D = np.hypot(RHO - A_RING, Z)
V = K0 * np.exp(-D ** 2 / (2 * SIGMA ** 2))


def solid_angle(a=A_RING, nr=40, nphi=64):
    rp = (np.arange(nr) + 0.5) * a / nr
    ph = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
    RP, PH = np.meshgrid(rp, ph, indexing="ij")
    dA = (a / nr) * (2 * np.pi / nphi) * RP
    om = np.zeros((len(rho), len(z)))
    for j in range(len(z)):
        rr = rho[:, None, None]
        den = (rr ** 2 + RP[None] ** 2 - 2 * rr * RP[None] * np.cos(PH[None])
               + z[j] ** 2) ** 1.5
        om[:, j] = np.sum(z[j] * dA[None] / den, axis=(1, 2))
    return om


def lap_ax(p):
    lap = np.zeros_like(p)
    lap[1:-1, 1:-1] = ((p[2:, 1:-1] - 2 * p[1:-1, 1:-1] + p[:-2, 1:-1]) / DRHO ** 2
                       + (p[2:, 1:-1] - p[:-2, 1:-1]) / (2 * DRHO * rho[1:-1, None])
                       + (p[1:-1, 2:] - 2 * p[1:-1, 1:-1] + p[1:-1, :-2]) / DZ ** 2)
    lap[0, 1:-1] = (2 * (p[1, 1:-1] - p[0, 1:-1]) / DRHO ** 2
                    + (p[0, 2:] - 2 * p[0, 1:-1] + p[0, :-2]) / DZ ** 2)
    return lap


def ring_winding(psi):
    t = np.linspace(0, 2 * np.pi, 256, endpoint=False)
    pr = A_RING + 2.5 * np.cos(t)
    pz = 2.5 * np.sin(t)
    coords = np.array([pr / DRHO, (pz - z[0]) / DZ])
    s = (map_coordinates(psi.real, coords, order=1)
         + 1j * map_coordinates(psi.imag, coords, order=1))
    return float(np.sum(np.angle(s * np.conj(np.roll(s, 1)))) / (2 * np.pi))


def core_radius(psi):
    idx = np.unravel_index(np.argmin(np.abs(psi)), psi.shape)
    return float(rho[idx[0]])


def run_gl(iters=3000, check=250):
    om = solid_angle()
    psi = np.tanh(D / np.sqrt(2.0)) * np.exp(0.5j * om)
    traj = []
    for it in range(iters + 1):
        if it % check == 0:
            traj.append((it, ring_winding(psi), float(np.min(np.abs(psi))),
                         core_radius(psi)))
        if it == iters:
            break
        g = lap_ax(psi) - (np.abs(psi) ** 2 - 1) * psi - V * psi
        psi += ETA * g
        psi[-1, :], psi[:, 0], psi[:, -1] = 1.0, 1.0, 1.0
        psi[0, :] = psi[1, :]
    return psi, traj


def run_guard(iters=20000):
    om = solid_angle()
    ph = np.exp(0.5j * om)
    A = np.tanh(D / np.sqrt(2.0))
    res = np.inf
    for it in range(iters):
        psi = A * ph
        g = lap_ax(psi) - (np.abs(psi) ** 2 - 1) * psi - V * psi
        gA = np.real(g * np.conj(ph))
        A += ETA * gA
        A = np.clip(A, 0.0, 2.0)
        A[-1, :], A[:, 0], A[:, -1] = 1.0, 1.0, 1.0
        A[0, :] = A[1, :]
        if it % 1000 == 0:
            res = float(np.max(np.abs(gA)[1:-1, 1:-1]))
    return A * ph, A, res


def readings(psi):
    a = np.angle(psi)
    zc = uniform_filter(np.exp(1j * a), size=9, mode="nearest")
    wc = uniform_filter(np.abs(psi) * np.exp(1j * a), size=9, mode="nearest")
    return 1 - np.abs(wc), np.abs(zc) ** 2, a


def main():
    print("=== J0 纯 GL 涡环绕数保持 ===")
    _, traj = run_gl()
    first_slip = next((t for t, w, _, _ in traj if abs(abs(w) - 1.0) > 0.1), None)
    for t, w, mn, rr in traj:
        print(f"it={t:5d} winding={w:+.3f} min|psi|={mn:.3f} ring_r={rr:.2f}")
    j0_fail = first_slip is not None and first_slip < 3000
    print(f"首次滑移步={first_slip} -> J0 {'FAIL（对象前提判否）' if j0_fail else 'PASS（异常）'}")

    print("\n=== J1/J2/J3/J4/J6 守卫相位变体 ===")
    psi, A, res = run_guard()
    d, C, al = readings(psi)
    tube = D < 1.5
    clad = (D > 5) & (D < 9) & (RHO > 2) & (np.abs(Z) > 2)
    dt, ct = float(d[tube].mean()), float(C[tube].mean())
    dc, cc = float(d[clad].mean()), float(C[clad].mean())
    gx = np.angle(np.exp(1j * (np.roll(al, -1, 0) - np.roll(al, 1, 0)))) / (2 * DRHO)
    gy = np.angle(np.exp(1j * (np.roll(al, -1, 1) - np.roll(al, 1, 1)))) / (2 * DZ)
    gm = np.hypot(gx, gy)
    gm_clad = float(gm[clad].mean())
    core_min = float(np.min(np.abs(psi)))
    r_ring = core_radius(psi)
    edge_err = float(np.max(np.abs(A[-1, :] - 1)))
    j1 = core_min < 0.2
    j2 = (dt - dc > 0.1) and (cc - ct > 0.1)
    j3 = gm_clad < 0.1285
    j4 = abs(r_ring - A_RING) < 0.6
    j6 = (res < 1e-2) and (edge_err < 0.05)
    print(f"残差={res:.2e}；delta 环管={dt:.3f} 包层={dc:.3f}；C 环管={ct:.3f} 包层={cc:.3f}")
    print(f"核 min|psi|={core_min:.4f}；环半径={r_ring:.2f}；边界偏差={edge_err:.1e}")
    print(f"包层 |grad alpha|={gm_clad:.4f}（2D 点涡为 0.1285）")
    print(f"J1 {'PASS' if j1 else 'FAIL'}；J2 {'PASS' if j2 else 'FAIL'}；"
          f"J3 {'PASS' if j3 else 'FAIL'}；J4 {'PASS' if j4 else 'FAIL'}；"
          f"J6 {'PASS' if j6 else 'FAIL'}")

    print("\n=== J5 恒真对照 ===")
    d0, C0, _ = readings(np.ones_like(psi))
    j5 = (abs(d0[tube].mean() - d0[clad].mean()) < 0.1
          and abs(C0[clad].mean() - C0[tube].mean()) < 0.1)
    print(f"delta 差={d0[tube].mean()-d0[clad].mean():+.3f}，"
          f"C 差={C0[clad].mean()-C0[tube].mean():+.3f} -> J5 {'PASS' if j5 else 'FAIL'}")

    print("\n=== 汇总 ===")
    resd = {"J0（预期FAIL）": j0_fail, "J1": j1, "J2": j2, "J3": j3, "J4": j4,
            "J5": j5, "J6": j6}
    for k, v in resd.items():
        print(f"{k}: {'PASS' if v else 'FAIL'}")

    import os
    os.makedirs("验证脚本/images", exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, field, title, cmap in ((axes[0], np.abs(psi).T, "|psi|（守卫变体）", "viridis"),
                                   (axes[1], C.T, "C=|z|^2", "magma"),
                                   (axes[2], d.T, "delta=1-|w|", "magma")):
        im = ax.imshow(field, cmap=cmap, origin="lower",
                       extent=[0, 20, z[0], z[-1]], aspect="auto")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig("验证脚本/images/p2074_vortex_ring.png", dpi=150)
    print("\n图已存：验证脚本/images/p2074_vortex_ring.png")


if __name__ == "__main__":
    main()
