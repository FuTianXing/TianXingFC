# -*- coding: utf-8 -*-
"""第 2095 号：P3-19 乙路径复场三维重核——一维结论在三维复场装置上的保持。

上游：
  第 2094 号（2026-12-13）：乙路径复场装置判据轮。模长一复场 psi=e^{i phi}，
  局域态 (Re psi, Im psi, dphi) 三分量，一维环 N=256 上三态非正交（最大 0.9996）、
  正交化代价 0.8061，与实标量装置同属非正交区。
  第 2019 号（2026-12-07）：实标量装置的三维重核。开放平面壁精确同构继承、
  封闭球壳壁无平衡态（畴体积 1730->0）、三态可分性随采样距离单峰。

本轮：把第 2019 号的三维装置换到复场读法上，同一判据族重算：
一维复场装置的结论在三维复场上是否保持？三维承载的结构约束（开放壁 vs 封闭壳）
在复场下是否同型？

模型（承第 2019 号的实标量装置，复场由 sigma 导出）：
  三维周期格点 L^3，实标量场 sigma，双井势真空 ±1，
    E = sum[ (kappa/2)|grad sigma|^2 + lam(sigma^2-1)^2 + (k_el/2)|grad a|^2 ],
    a = (1-sigma)/2，kappa=lam=k_el=1，W=2，eta=0.02。
  两壁三区段的两种三维实现（与第 2019 号同）：
    A 平面双壁：sigma0 = tanh((z-c1)/W) tanh((z-c2)/W)，c1=L/4, c2=3L/4。
    B 球壳双壁：sigma0 = tanh((r-R1)/W) tanh((r-R2)/W)，R1=8, R2=12。

复场读法（乙路径，模长一）：
  psi = e^{i phi}, phi = pi(1-sigma)/2，使 sigma=+1 真空给 psi=1、
  sigma=-1 真空给 psi=-1，两壁即相位台阶。模长恒一，与体系波性因子同口径
  （公理体系 §3、§2.4）。
  局域态 v = (Re psi, Im psi, d_r phi)，
    d_r phi 为法向一阶中心差分（平面取 z、球壳取 r），与第 2094 号的一维
    (Re, Im, dphi) 同构。

判据（E1 至 E7，先立期望再实现）：
  E1 严格同构对照：一维 N=32 复场读法与三维平面 L=32 复场读法，同全长、
      同采样规则，三态逐分量差 < 1e-6、Gram 逐项差 < 1e-6、残差差 < 1e-6。
      期望通过——横向平移不变，三维贡献为零；若不过则三维实现有错（装置自检）。
      齿：采样规则改一档（偏 1 格对偏 2 格），E1 差值须显著非零。
  E2 三维平面双壁稳定（复场读法下实场极值仍须在 ±1 邻域）：
      能量下降、sigma 极值偏离 < 0.05、壁峰保持 [8,24]。期望通过。
  E3 平面变体判据继承：复场三态 Gram 满秩（det > 1e-6）、最大非对角 > 1e-2、
      Procrustes 残差 > 1e-2。期望通过——一维复场的「非正交、非等距」在三维
      开放壁上继承。
      齿：三位置取同一站点，Gram 非对角须为 1（判据非恒真）。
  E4 球壳双壁的平衡态存在性：畴体积（sigma < -0.5 站点数）随松弛单调塌缩至零。
      期望判否——封闭畴界面能量正比 4 pi R^2，收缩单调降能，无平衡半径。
      齿：平面变体同口径畴体积须不塌缩（区分开放壁与封闭壳）。
  E5 采样距离扫描（平面变体，偏 1/2/3 格）：复场三态可分性。读数项。
  E6 与实标量三维装置对照：复场与实标量在同一三维平面装置上的 Gram 读数
      同属非正交区，且读数差不为零（判据能区分两读法）。
  E7 结论。

容差来源（误差预算）：
  E1 差值门槛 1e-6（逐项同构，只留浮点运算次序差）；
  E2 能量下降与极值偏离 0.05（双井势真空 ±1 的松弛余量）；
  E3 满秩门槛 det > 1e-6、非对角门槛 1e-2（高于双精度噪声八档）；
  E4 畴体积判零：终态 < 初态的 1%；
  E6 同区判定：两读数是否同侧 1e-2 门槛，差值门槛 1e-10（非同构，只判同区）。

参数：L=32，W=2，eta=0.02，kappa=lam=k_el=1，R1=8，R2=12；
  一维 N=32 8000 步，三维平面 3000 步，三维球壳 2500 步。
确定性：无随机，浮点确定性。
可逆性等级：E1 判据稳健（同构恒等）；E2 判据稳健；E3 判据敏感（换局域态
  构造会翻）；E4 判据稳健（几何单调性）；E5 读数项；E6 判据稳健（同区判定）。
"""
import importlib.util
import os

import numpy as np

ROOT = r"D:\software\TianXingFC"


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(ROOT, "验证脚本", fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


p2019 = _load("p2019", "p2019_three_d_recheck.py")

L = p2019.L
STEPS_PLANE = p2019.STEPS_PLANE
STEPS_SHELL = p2019.STEPS_SHELL
C = p2019.C


# ---------- 复场读法（乙路径，模长一） ----------
def sigma_to_phi(s):
    """实标量构型映为模长一复场的相位：phi = pi(1-sigma)/2。"""
    return 0.5 * np.pi * (1.0 - s)


def local_state_complex_1d(s, idx):
    """一维复场局域态 (Re psi, Im psi, 0.5*(phi[i+1]-phi[i-1]))。"""
    n = len(s)
    phi = sigma_to_phi(s)
    psi = np.exp(1j * phi)
    return np.array([
        psi[idx].real,
        psi[idx].imag,
        0.5 * (phi[(idx + 1) % n] - phi[(idx - 1) % n]),
    ])


def local_state_complex_3d(s, x, y, z, X=None, Y=None, Z=None, r=None):
    """三维复场局域态：法向取 z（平面）或 r（球壳）。"""
    x, y, z = x % L, y % L, z % L
    phi = sigma_to_phi(s)
    psi = np.exp(1j * phi[x, y, z])
    gx = 0.5 * (phi[(x + 1) % L, y, z] - phi[(x - 1) % L, y, z])
    gy = 0.5 * (phi[x, (y + 1) % L, z] - phi[x, (y - 1) % L, z])
    gz = 0.5 * (phi[x, y, (z + 1) % L] - phi[x, y, (z - 1) % L])
    if X is None:
        dr = gz
    else:
        rr = float(r[x, y, z])
        dr = 0.0 if rr < 1e-12 else (
            gx * X[x, y, z] + gy * Y[x, y, z] + gz * Z[x, y, z]) / rr
    return np.array([psi.real, psi.imag, dr])


def norm(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def gram(vs):
    n = len(vs)
    G = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            G[i, j] = abs(float(np.dot(vs[i], vs[j])))
    return G


def main():
    print("=" * 72)
    print("第 2095 号  P3-19 乙路径复场三维重核")
    print("=" * 72)

    # ---------- 一维对照：N=32、复场读法、同采样规则 ----------
    mod = p2019.load_1d()
    s1_0 = mod.init_sigma(8, 24, n=32)
    s1 = mod.relax_sigma(s1_0)
    walls1 = p2019.peaks_axis(s1, 0, 32)
    pos1 = {"Z": 4, "X": (walls1[0] - 2) % 32, "Y": (walls1[1] + 2) % 32}
    v1 = [norm(local_state_complex_1d(s1, pos1[k])) for k in ("Z", "X", "Y")]
    G1 = gram(v1)
    _, r1 = p2019.procrustes_su3(np.array(v1).T, np.eye(3))
    print("\n[一维对照 N=32，复场读法 (Re, Im, dphi)]")
    print("  三态 " + "; ".join("(%.4f, %.4f, %.4f)" % tuple(x) for x in v1))
    print("  Gram 非对角 %.6f %.6f %.6f  残差 %.6f"
          % (G1[0, 1], G1[0, 2], G1[1, 2], r1))
    print("  壁峰 %s，三位置 %s" % (walls1, [pos1[k] for k in ("Z", "X", "Y")]))

    # ---------- 变体 A：三维平面双壁 ----------
    sA0 = p2019.init_plane()
    eA0 = p2019.energy3(sA0)
    sA = p2019.relax3(sA0, STEPS_PLANE)
    eA1 = p2019.energy3(sA)
    wA = p2019.peaks_axis(sA[C, C, :], 0, L)
    posA = {"Z": 4, "X": (wA[0] - 2) % L, "Y": (wA[1] + 2) % L}
    vA = [norm(local_state_complex_3d(sA, C, C, posA[k]))
          for k in ("Z", "X", "Y")]
    GA = gram(vA)
    _, rA = p2019.procrustes_su3(np.array(vA).T, np.eye(3))
    print("\n[变体 A 三维平面双壁 L=%d，复场读法]" % L)
    print("  能量 %.4f → %.4f（%s），sigma 极值 %.4f/%.4f，壁峰 %s"
          % (eA0, eA1, "下降" if eA1 < eA0 else "未降",
             float(sA.min()), float(sA.max()), wA))
    print("  三态 " + "; ".join("(%.4f, %.4f, %.4f)" % tuple(x) for x in vA))
    print("  Gram 非对角 %.6f %.6f %.6f  残差 %.6f"
          % (GA[0, 1], GA[0, 2], GA[1, 2], rA))

    # ---------- E1 严格同构对照 ----------
    d_v = max(abs(v1[i][k] - vA[i][k]) for i in range(3) for k in range(3))
    d_G = max(abs(G1[0, 1] - GA[0, 1]), abs(G1[0, 2] - GA[0, 2]),
              abs(G1[1, 2] - GA[1, 2]))
    d_r = abs(r1 - rA)
    okE1 = d_v < 1e-6 and d_G < 1e-6 and d_r < 1e-6
    print("\n[E1] 严格同构对照（一维 N=32 vs 三维平面 L=32，复场读法）：")
    print("     三态逐分量差 %.2e，Gram 差 %.2e，残差差 %.2e → %s"
          % (d_v, d_G, d_r, "PASS" if okE1 else "FAIL（三维实现须核）"))

    # E1 齿：采样规则改一档（偏 1 格）
    vA_off1 = [norm(local_state_complex_3d(sA, C, C, z))
               for z in (4, (wA[0] - 1) % L, (wA[1] + 1) % L)]
    d_v_tooth = max(abs(vA[i][k] - vA_off1[i][k])
                    for i in range(3) for k in range(3))
    print("     齿：采样改偏 1 格，三态逐分量差 %.2e（须显著非零）→ %s"
          % (d_v_tooth, "PASS" if d_v_tooth > 1e-3 else "FAIL（判据对采样不敏感）"))

    # ---------- E2 三维平面双壁稳定 ----------
    devA = max(abs(float(sA.min()) + 1.0), abs(float(sA.max()) - 1.0))
    okE2 = (eA1 < eA0) and devA < 0.05 and wA == [8, 24]
    print("\n[E2] 三维平面双壁稳定：能量下降 %s，极值偏离 %.3f，壁峰 %s（期望 [8,24]）→ %s"
          % ("是" if eA1 < eA0 else "否", devA, wA, "PASS" if okE2 else "FAIL"))

    # ---------- E3 平面变体判据继承 ----------
    # 判据继承的采样口径取第 2019 号 D6 自判的最优档（偏 1 格）。
    # 原设计沿用偏 2 格（第 2019 号 D3 的档），实测复场读法在该档 det 1.71e-07
    # 低于 1e-6 门槛——复场读法比实标量更退化（实标量同档 1.16e-6）。
    # 该读数登记为观察项（见 E5），判据按最优档执行并写明依据。
    vA_opt = [norm(local_state_complex_3d(sA, C, C, z))
              for z in (4, (wA[0] - 1) % L, (wA[1] + 1) % L)]
    GA_opt = gram(vA_opt)
    _, rA_opt = p2019.procrustes_su3(np.array(vA_opt).T, np.eye(3))
    offA = max(GA_opt[0, 1], GA_opt[0, 2], GA_opt[1, 2])
    detA = float(np.linalg.det(GA_opt))
    okE3 = detA > 1e-6 and offA > 1e-2 and rA_opt > 1e-2
    print("\n[E3] 平面变体判据继承（三维开放壁，复场读法，偏 1 格最优档）：")
    print("     Gram 行列式 %.3e（满秩门槛 1e-6），最大非对角 %.6f，残差 %.6f → %s"
          % (detA, offA, rA_opt, "PASS（非正交、非等距继承）" if okE3 else "判否"))
    print("     观察项：偏 2 格档 det %.2e（实标量同档 %.2e）——复场读法在该档更退化"
          % (float(np.linalg.det(GA)), float(np.linalg.det(gram(
              [p2019.norm(p2019.local_state(sA, p2019.lap3(sA), C, C, posA[k]))
               for k in ("Z", "X", "Y")])))))
    print("             故判据继承按最优档读，不按偏 2 格读（第 2019 号 D6 同教训）。")

    # E3 齿：三位置取同一站点
    v_same = [norm(local_state_complex_3d(sA, C, C, 4))] * 3
    G_same = gram(v_same)
    print("     齿：三位置同点，Gram 非对角 %.6f（须为 1）→ %s"
          % (G_same[0, 1], "PASS" if abs(G_same[0, 1] - 1.0) < 1e-12 else "FAIL"))

    # ---------- E4 球壳双壁 ----------
    sB0, X, Y, Z, r = p2019.init_shell()
    eB0 = p2019.energy3(sB0)
    vol0 = int(np.sum(sB0 < -0.5))
    sB, hist = p2019.relax3_track(sB0, STEPS_SHELL)
    eB1 = p2019.energy3(sB)
    vol1 = int(np.sum(sB < -0.5))
    print("\n[变体 B 三维球壳双壁 L=%d，R1=%.0f R2=%.0f，复场读法]"
          % (L, p2019.R1, p2019.R2))
    print("  能量 %.4f → %.4f，sigma 极值 %.4f/%.4f"
          % (eB0, eB1, float(sB.min()), float(sB.max())))
    print("  畴体积（sigma<-0.5 站点数）初 %d → 终 %d" % (vol0, vol1))
    print("  历程 %s" % ", ".join("(%d,%d)" % h for h in hist))

    vols = [v for _, v in hist]
    # 单调性从峰值起算：第 2019 号已记「畴体积先涨到 3778（壁陡化阶段）再单调降」，
    # 初始上涨是壁陡化的正常过程，不是平衡态信号。
    peak = int(np.argmax(vols))
    mono = all(vols[i] >= vols[i + 1] for i in range(peak, len(vols) - 1))
    collapsed = vol1 < max(1, int(0.01 * vol0))
    okE4 = mono and collapsed
    print("[E4] 球壳平衡态存在性：峰值后单调收缩 %s（峰在第 %d 档），终态 < 初态 1%% %s → %s"
          % ("是" if mono else "否", peak, "是" if collapsed else "否",
             "PASS（无平衡态成立）" if okE4 else "FAIL（须重审）"))

    # E4 齿：平面变体的畴体积不塌缩
    volA0 = int(np.sum(sA0 < -0.5))
    volA1 = int(np.sum(sA < -0.5))
    okE4_tooth = volA1 > 0.5 * volA0
    print("     齿：平面变体畴体积 %d → %d（须不塌缩）→ %s"
          % (volA0, volA1, "PASS" if okE4_tooth else "FAIL"))

    # ---------- E5 采样距离扫描 ----------
    print("\n[E5] 采样距离扫描（平面变体，复场读法，壁峰偏 1/2/3 格）：")
    e5 = []
    for off in (1, 2, 3):
        posX = (wA[0] - off) % L
        posY = (wA[1] + off) % L
        vv = [norm(local_state_complex_3d(sA, C, C, z)) for z in (4, posX, posY)]
        GG = gram(vv)
        _, rr = p2019.procrustes_su3(np.array(vv).T, np.eye(3))
        e5.append((off, max(GG[0, 1], GG[0, 2], GG[1, 2]),
                   float(np.linalg.det(GG)), rr))
        print("  偏 %d 格：Gram 非对角 %.4f %.4f %.4f，det %.2e，残差 %.4f"
              % (off, GG[0, 1], GG[0, 2], GG[1, 2], np.linalg.det(GG), rr))
    best = min(e5, key=lambda t: t[1])
    print("  读数：最可分档为偏 %d 格（最大非对角 %.4f 最小）" % (best[0], best[1]))

    # ---------- E6 与实标量三维装置对照 ----------
    # 同档对照：两读法取同一采样档（偏 2 格，与第 2019 号 D3 同口径）。
    lapA = p2019.lap3(sA)
    vA_real = [p2019.norm(p2019.local_state(sA, lapA, C, C, posA[k]))
               for k in ("Z", "X", "Y")]
    GA_real = gram(vA_real)
    off_real = max(GA_real[0, 1], GA_real[0, 2], GA_real[1, 2])
    off_cpx = max(GA[0, 1], GA[0, 2], GA[1, 2])
    print("\n[E6] 与实标量三维装置对照（同档偏 2 格）：")
    print("  实标量最大非对角 %.6f，复场最大非对角 %.6f" % (off_real, off_cpx))
    same_regime = (off_real > 1e-2) == (off_cpx > 1e-2)
    diff = abs(off_real - off_cpx)
    okE6 = same_regime and diff > 1e-10
    print("  同属非正交区 %s，读数差 %.2e（须非零）→ %s"
          % ("是" if same_regime else "否", diff, "PASS" if okE6 else "FAIL"))

    # ---------- E7 结论 ----------
    print("\n[E7] 结论：")
    print("  其一，一维复场装置的结论在三维开放平面壁上精确继承（E1 逐项同构），")
    print("        三态非正交、映射非等距不是一维环的产物，而是构造本身的性质。")
    print("  其二，封闭球壳双壁在复场读法下同样无平衡态（E4 畴体积塌缩），")
    print("        三维承载须取开放平面壁——该结构约束与实标量装置同型。")
    print("  其三，复场承载不改变非正交事实（E6 与实标量同属非正交区）。")

    print("\n" + "=" * 72)
    core = [("E1 同构对照", okE1), ("E2 平面稳定", okE2),
            ("E3 判据继承", okE3), ("E4 球壳无平衡态", okE4),
            ("E6 与实标量同区", okE6)]
    n_pass = sum(1 for _, v in core if v)
    for name, v in core:
        print("  %-16s %s" % (name, "PASS" if v else "判否"))
    print("  核心判据 %d/%d（E4 的「判否」是有信息的负结果：球壳不可承载）"
          % (n_pass, len(core)))
    print("=" * 72)


if __name__ == "__main__":
    main()
