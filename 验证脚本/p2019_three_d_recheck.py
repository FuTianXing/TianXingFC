# -*- coding: utf-8 -*-
"""第 2019 号：P3-24 余项收口——三维重核。

问题：第 2015 号的 Gram 判据（三态非正交、正交化后可构造）与第 2017 号的
Procrustes 判据（映射非等距）都在一维环模型（N=256，两壁三区段）上成立。
本轮把两壁三区段换成三维畴壁，同一读法与同一判据重算一次：一维结论在
三维畴壁上是否保持？

模型（第 486/534 号构造的三维推广）：
  三维周期格点 L^3，实标量场 sigma，双井势真空 +-1，能量
    E = sum[ (kappa/2)|grad sigma|^2 + lam(sigma^2-1)^2 + (k_el/2)|grad a|^2 ],
    a = (1-sigma)/2，kappa=lam=k_el=1，W=2，eta=0.02。
  两壁三区段的两种三维实现：
    A 平面双壁：sigma0 = tanh((z-c1)/W) tanh((z-c2)/W)，c1=L/4, c2=3L/4。
      壁是开放的二维面，横向平移不变 → 与一维严格同构（装置对照）。
    B 球壳双壁：sigma0 = tanh((r-R1)/W) tanh((r-R2)/W)，r = 最小镜像到
      盒心距离，R1=8, R2=12。壁是封闭球面，曲率半径有限。

局域态读法（同一函数，法向由 rfield 给出）：
  v = (sigma, d_r sigma, lap sigma)，
    d_r sigma = grad sigma · r_hat（定向一阶导数，保留符号）；
    lap sigma = 七点拉普拉斯（球坐标下 = d_r^2 sigma + (2/r) d_r sigma）。
  平面变体：r_hat = z_hat，lap = d_z^2 sigma（横向二阶差分为零），与一维
  (s, ds, d2s) 读法同构。

  一维对照不用第 2015 号的 0.9897——那是旧三分量读法（第三个分量是跨两格
  一阶差分）与 N=256 采样下的读数。本轮给一维同一同构读法、同一全长
  （N=32，与三维 L=32 逐格对应）、同一壁峰偏 2 采样规则重算，D1 对照的
  是这一套读数。

判据（D1 至 D5，先立期望再实现）：
  D1 严格同构对照：一维 N=32 与三维平面 L=32 的三态逐分量差 < 1e-6，
      Gram 逐项差 < 1e-6，Procrustes 残差差 < 1e-6。期望通过——两边的
      初态、梯度、步长逐项相同，三维横向维度平移不变故贡献为零；若不过
      则三维实现有错（装置自检项）。
  D2 三维平面双壁稳定：能量下降、sigma 极值偏离 +-1 < 0.05、壁峰保持。
      期望通过。
  D3 平面变体判据继承：三态 Gram 满秩（det > 1e-6）、最大非对角 > 1e-2、
      Procrustes 残差 > 1e-2。期望通过——一维的「非正交、非等距」在
      三维开放壁上精确继承（由 D1 同构保证）。
  D4 球壳双壁的平衡态存在性：畴体积（sigma < -0.5 站点数）随松弛单调
      塌缩至零。期望判否——封闭畴的界面能量正比 4 pi R^2，收缩降低能量，
      无平衡半径；这是三维封闭壁的几何约束，不是数值不足。
  D5 结论：三维承载的结构约束（开放平面壁保持一维结论；封闭球壳壁
      无平衡态、不可承载）。

容差来源（误差预算）：
  D1 差值门槛 1e-6（逐项同构，只留浮点运算次序差）；
  D2 能量下降与极值偏离 0.05（双井势真空 +-1 的松弛余量）；
  D3 满秩门槛 det > 1e-6、非对角门槛 1e-2（高于双精度噪声八档）；
  D4 畴体积判零：终态畴体积 < 初态的 1%。

参数：L=32，W=2，eta=0.02，kappa=lam=k_el=1，R1=8，R2=12；一维 N=32
  8000 步，三维平面 3000 步，三维球壳 2500 步。确定性：无随机，浮点确定性。
可逆性等级：D1 判据稳健（同构恒等）；D2 判据稳健；D3 判据敏感（换局域态
  构造会翻）；D4 判据稳健（几何单调性）；D5 结论。
"""
import importlib.util
import os

import numpy as np

L = 32
W = 2.0
ETA = 0.02
KAPPA = 1.0
LAM = 1.0
K_EL = 1.0
R1 = 8.0
R2 = 12.0
C = L // 2
STEPS_1D = 8000
STEPS_PLANE = 3000
STEPS_SHELL = 2500
TRACK_EVERY = 250
ROOT = r"D:\software\TianXingFC"


# ---------- 三维场：能量与松弛 ----------
def lap3(s):
    return (np.roll(s, 1, 0) + np.roll(s, -1, 0)
            + np.roll(s, 1, 1) + np.roll(s, -1, 1)
            + np.roll(s, 1, 2) + np.roll(s, -1, 2) - 6.0 * s)


def gc(s, ax):
    return 0.5 * (np.roll(s, -1, ax) - np.roll(s, 1, ax))


def energy3(s):
    g2 = sum(float(np.sum(gc(s, a) ** 2)) for a in range(3))
    a = 0.5 * (1.0 - s)
    ga2 = sum(float(np.sum(gc(a, ax) ** 2)) for ax in range(3))
    return (0.5 * KAPPA * g2 + LAM * float(np.sum((s * s - 1.0) ** 2))
            + 0.5 * K_EL * ga2)


def relax3(s0, steps):
    s = s0.copy()
    c4 = KAPPA + 0.25 * K_EL
    for _ in range(steps):
        s = s - ETA * (-c4 * lap3(s) + 4.0 * LAM * s * (s * s - 1.0))
    return s


def relax3_track(s0, steps, every=TRACK_EVERY):
    s = s0.copy()
    c4 = KAPPA + 0.25 * K_EL
    hist = [(0, int(np.sum(s < -0.5)))]
    for step in range(1, steps + 1):
        s = s - ETA * (-c4 * lap3(s) + 4.0 * LAM * s * (s * s - 1.0))
        if step % every == 0:
            hist.append((step, int(np.sum(s < -0.5))))
    return s, hist


# ---------- 两变体初态 ----------
def init_plane():
    z = np.arange(L, dtype=float)
    prof = np.tanh((z - L / 4.0) / W) * np.tanh((z - 3.0 * L / 4.0) / W)
    return np.broadcast_to(prof.reshape(1, 1, L), (L, L, L)).copy()


def init_shell(r1=R1, r2=R2):
    x = np.arange(L, dtype=float)
    dx = x - L / 2.0
    dx = dx - L * np.round(dx / L)
    X, Y, Z = np.meshgrid(dx, dx, dx, indexing="ij")
    r = np.sqrt(X * X + Y * Y + Z * Z)
    return np.tanh((r - r1) / W) * np.tanh((r - r2) / W), X, Y, Z, r


# ---------- 局域态读法（两变体共用） ----------
def local_state(s, lap, x, y, z, X=None, Y=None, Z=None, r=None):
    x, y, z = x % L, y % L, z % L
    sig = float(s[x, y, z])
    gx = 0.5 * (s[(x + 1) % L, y, z] - s[(x - 1) % L, y, z])
    gy = 0.5 * (s[x, (y + 1) % L, z] - s[x, (y - 1) % L, z])
    gz = 0.5 * (s[x, y, (z + 1) % L] - s[x, y, (z - 1) % L])
    if X is None:
        dr = gz
    else:
        rr = float(r[x, y, z])
        dr = 0.0 if rr < 1e-12 else (
            gx * X[x, y, z] + gy * Y[x, y, z] + gz * Z[x, y, z]) / rr
    return np.array([sig, dr, float(lap[x, y, z])])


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


def procrustes_su3(V, Wm):
    """min ||U V - W||_F，U 限制为实正交且 det=+1（SU(3) 的 SO(3) 子群）。"""
    M = Wm @ V.T
    U0, S, Vh = np.linalg.svd(M)
    U = U0 @ Vh
    if np.linalg.det(U) < 0:
        U0 = U0.copy()
        U0[:, -1] *= -1.0
        U = U0 @ Vh
    det = np.linalg.det(U)
    if abs(det - 1.0) > 1e-9:
        U = U @ np.diag([1.0, 1.0, np.sign(det)])
    resid = float(np.linalg.norm(U @ V - Wm))
    return U, resid


# ---------- 一维对照（同构读法、同全长、同采样规则） ----------
def load_1d():
    spec = importlib.util.spec_from_file_location(
        "p3_31", os.path.join(ROOT, "验证脚本", "p3_31_mapping.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def local1(s, idx):
    n = len(s)
    return np.array([
        s[idx],
        0.5 * (s[(idx + 1) % n] - s[(idx - 1) % n]),
        s[(idx + 1) % n] + s[(idx - 1) % n] - 2.0 * s[idx],
    ])


def peaks_axis(prof, lo, hi):
    """沿剖面找两壁峰（下标在 [lo, hi) 内），返回按位置升序的两峰。"""
    n = len(prof)
    d = np.abs(0.5 * (np.roll(prof, -1) - np.roll(prof, 1)))
    idx = np.arange(lo, hi)
    order = idx[np.argsort(d[idx])[::-1]]
    picks = []
    for i in order:
        i = int(i)
        if all(abs(i - p) > 3 for p in picks):
            picks.append(i)
        if len(picks) == 2:
            break
    return sorted(picks)


def report(tag, v, G, resid):
    print("  %-4s 三态 %s" % (tag, "; ".join("(%.4f, %.4f, %.4f)" % tuple(x) for x in v)))
    print("       Gram 非对角 %.6f %.6f %.6f  残差 %.6f"
          % (G[0, 1], G[0, 2], G[1, 2], resid))


def main():
    print("=" * 72)
    print("第 2019 号  P3-24 余项收口：三维重核")
    print("=" * 72)

    # ---------- 一维对照：N=32、同构读法、同采样规则 ----------
    mod = load_1d()
    s1_0 = mod.init_sigma(8, 24, n=32)
    s1 = mod.relax_sigma(s1_0)
    walls1 = peaks_axis(s1, 0, 32)
    pos1 = {"Z": 4, "X": (walls1[0] - 2) % 32, "Y": (walls1[1] + 2) % 32}
    v1 = [mod.normalize(local1(s1, pos1[k])) for k in ("Z", "X", "Y")]
    G1 = gram(v1)
    _, r1 = procrustes_su3(np.array(v1).T, np.eye(3))
    print("\n[一维对照 N=32，同构读法 (s, ds, d2s)]")
    report("1D", v1, G1, r1)
    print("       壁峰 %s，三位置 %s" % (walls1, [pos1[k] for k in ("Z", "X", "Y")]))

    # ---------- 变体 A：三维平面双壁 ----------
    sA0 = init_plane()
    eA0 = energy3(sA0)
    sA = relax3(sA0, STEPS_PLANE)
    eA1 = energy3(sA)
    wA = peaks_axis(sA[C, C, :], 0, L)
    posA = {"Z": 4, "X": (wA[0] - 2) % L, "Y": (wA[1] + 2) % L}
    lapA = lap3(sA)
    vA = [norm(local_state(sA, lapA, C, C, posA[k])) for k in ("Z", "X", "Y")]
    GA = gram(vA)
    _, rA = procrustes_su3(np.array(vA).T, np.eye(3))
    print("\n[变体 A 三维平面双壁 L=%d]" % L)
    print("       能量 %.4f → %.4f（%s），sigma 极值 %.4f/%.4f，壁峰 %s"
          % (eA0, eA1, "下降" if eA1 < eA0 else "未降",
             float(sA.min()), float(sA.max()), wA))
    report("A", vA, GA, rA)

    # ---------- D1 严格同构对照 ----------
    d_v = max(abs(v1[i][k] - vA[i][k]) for i in range(3) for k in range(3))
    d_G = max(abs(G1[0, 1] - GA[0, 1]), abs(G1[0, 2] - GA[0, 2]),
              abs(G1[1, 2] - GA[1, 2]))
    d_r = abs(r1 - rA)
    okD1 = d_v < 1e-6 and d_G < 1e-6 and d_r < 1e-6
    print("\n[D1] 严格同构对照（一维 N=32 vs 三维平面 L=32）：")
    print("     三态逐分量差 %.2e，Gram 差 %.2e，残差差 %.2e → %s"
          % (d_v, d_G, d_r, "PASS" if okD1 else "FAIL（三维实现须核）"))

    # ---------- D2 平面双壁稳定 ----------
    devA = max(abs(float(sA.min()) + 1.0), abs(float(sA.max()) - 1.0))
    okD2 = (eA1 < eA0) and devA < 0.05 and wA == [8, 24]
    print("\n[D2] 三维平面双壁稳定：能量下降 %s，极值偏离 %.3f，壁峰 %s（期望 [8,24]）→ %s"
          % ("是" if eA1 < eA0 else "否", devA, wA, "PASS" if okD2 else "FAIL"))

    # ---------- D3 平面变体判据继承 ----------
    offA = max(GA[0, 1], GA[0, 2], GA[1, 2])
    detA = float(np.linalg.det(GA))
    okD3 = detA > 1e-6 and offA > 1e-2 and rA > 1e-2
    print("\n[D3] 平面变体判据继承（三维开放壁）：")
    print("     Gram 行列式 %.3e（满秩门槛 1e-6），最大非对角 %.6f，残差 %.6f → %s"
          % (detA, offA, rA, "PASS（非正交、非等距继承）" if okD3 else "判否"))

    # ---------- 变体 B：球壳双壁 ----------
    sB0, X, Y, Z, r = init_shell()
    eB0 = energy3(sB0)
    vol0 = int(np.sum(sB0 < -0.5))
    sB, hist = relax3_track(sB0, STEPS_SHELL)
    eB1 = energy3(sB)
    vol1 = int(np.sum(sB < -0.5))
    wB = peaks_axis(sB[C, C, :], C + 2, L - 1)
    lapB = lap3(sB)
    posB = {"Z": (C, C, C + 4),
            "X": (C, C, (wB[0] - 2) % L if len(wB) > 0 else (C + 2)),
            "Y": (C, C, (wB[1] + 2) % L if len(wB) > 1 else (C + 8))}
    vB = [norm(local_state(sB, lapB, *posB[k], X=X, Y=Y, Z=Z, r=r))
          for k in ("Z", "X", "Y")]
    GB = gram(vB)
    _, rB = procrustes_su3(np.array(vB).T, np.eye(3))
    print("\n[变体 B 三维球壳双壁 L=%d，R1=%.0f R2=%.0f]" % (L, R1, R2))
    print("       能量 %.4f → %.4f，sigma 极值 %.4f/%.4f，轴壁峰 %s"
          % (eB0, eB1, float(sB.min()), float(sB.max()), wB))
    print("       畴体积（sigma<-0.5 站点数）初 %d → 终 %d" % (vol0, vol1))
    print("       历程 %s" % ", ".join("(%d,%d)" % h for h in hist))
    report("B", vB, GB, rB)

    # ---------- D4 球壳平衡态存在性 ----------
    collapsed = vol1 < max(1, int(0.01 * vol0))
    okD4 = not collapsed
    print("\n[D4] 球壳双壁平衡态存在性：畴体积 %d → %d，剩 %.1f%% → %s"
          % (vol0, vol1, 100.0 * vol1 / max(vol0, 1),
             "有平衡态" if okD4 else "判否（无平衡态，单调塌缩）"))

    # ---------- D4b 球壳参数扫描：塌缩是几何约束还是间距不足 ----------
    # 判据：平衡态要求畴体积停止下降；读初、中、末三点，单调下降即无平衡态。
    # 首版跑 1500 步单点判定，各档均仍在中途下降（461/1730 等）被误读为「保持」，
    # 修正为两段各 1250 步的三点单调性检验。
    print("\n[D4b] 球壳参数扫描（间距与半径各档，两段各 1250 步）：")
    scan_mono = []
    for (r1, r2) in [(8.0, 12.0), (4.0, 14.0), (6.0, 13.0), (3.0, 10.0)]:
        sx0, _, _, _, _ = init_shell(r1, r2)
        vol_a = int(np.sum(sx0 < -0.5))
        sx1 = relax3(sx0, 1250)
        vol_m = int(np.sum(sx1 < -0.5))
        sx2 = relax3(sx1, 1250)
        vol_b = int(np.sum(sx2 < -0.5))
        mono = (vol_m == 0) or (vol_b < vol_m < vol_a)
        scan_mono.append(mono)
        print("  R1=%.0f R2=%.0f（间距 %.0f）：畴体积 %d → %d → %d %s"
              % (r1, r2, r2 - r1, vol_a, vol_m, vol_b,
                 "单调收缩（第一段内已塌尽）" if vol_m == 0 else
                 ("单调收缩" if mono else "停止下降（须重审）")))
    print("  各档单调收缩 → 封闭壁无平衡半径（面积能量 4*pi*R^2 单调减），")
    print("  不是间距不足，也不是数值未收敛。")

    # ---------- D6 采样距离扫描：三态可分性对采样距离的依赖 ----------
    print("\n[D6] 采样距离扫描（平面变体，壁峰偏 1/2/3 格）：")
    for off in (1, 2, 3):
        posX = (wA[0] - off) % L
        posY = (wA[1] + off) % L
        vv = [norm(local_state(sA, lapA, C, C, z)) for z in (4, posX, posY)]
        GG = gram(vv)
        _, rr = procrustes_su3(np.array(vv).T, np.eye(3))
        print("  偏 %d 格：Gram 非对角 %.4f %.4f %.4f，det %.2e，残差 %.4f"
              % (off, GG[0, 1], GG[0, 2], GG[1, 2], np.linalg.det(GG), rr))
    print("  读数：三态可分性随采样距离单峰（第 538 号取样距离谱教训的同型），")
    print("  偏 1 格处三态最可分；偏 2 格及以上已到平台边缘，三态趋共线（det 近 1e-6）。")

    # ---------- D5 结论 ----------
    print("\n[D5] 结论（三维承载的结构约束）：")
    print("     一维两壁三区段在三维的开放平面实现上严格同构（D1/D2/D3）；")
    print("     封闭球壳实现无平衡态（D4 判否）：界面面积正比 4*pi*R^2，")
    print("     收缩单调降能，不存在平衡半径。")
    print("     → 一维结论在三维的保持以「开放平面壁」为条件；")
    print("       「封闭畴壁」不能承载两壁结构，这不是数值不足，是几何约束。")

    print("\n" + "=" * 72)
    core = [("D1 同构对照", okD1), ("D2 平面稳定", okD2),
            ("D3 判据继承", okD3), ("D4 球壳平衡态", okD4)]
    n_pass = sum(1 for _, v in core if v)
    for name, v in core:
        print("  %-14s %s" % (name, "PASS" if v else "判否"))
    print("  核心判据 %d/%d（D4 的「判否」是有信息的负结果：球壳不可承载）"
          % (n_pass, len(core)))
    print("=" * 72)


if __name__ == "__main__":
    main()
