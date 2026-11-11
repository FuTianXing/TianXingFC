# -*- coding: utf-8 -*-
"""第 1714 号：P3-13 多体推广第一轮——N=3 的维数失配与投影嵌入。

Q1a 至 Q1c（第 1684、1693、1702 号）在 N=2、Z=64 上把规范锁定映射
    T(phi)_j = exp(2 pi i j phi / Z) / sqrt(Z),  phi = theta1 - theta2
验成等距双射。本轮问：N=3 时这条桥还在不在。

判据：
  U0 冒烟：两体基复现（N=2 等距残差、双射完备性）。
  U1 维数失配：商对角 U(1) 后轨道数为 Z^(N-1)。N=3 时为 Z^2，输出仍 Z 维。
     等距要求轨道基两两正交归一，即要求 rank(T^dag T) = Z^2，而 rank <= Z。
     最小等距残差有解析下界 sqrt(1 - 1/Z)。五档 Z 数值验证，N=2 作恒真对照（残差 0）。
  U2 投影嵌入：放弃一个相对相位（只用一个相对相位建两体基）。
     检验：相对平移下相位协变成立、每列归一，但不同轨道不正交；
     投影残差 = sqrt(Z-1) 远大于 U1 下界；交换优先方向给出不同映射（差 1.32）。
  U3 对称化不救：对 S_3 全置换对称化后轨道数由 Burnside 给出
     (Z^2 + 3Z + 2 gcd(3,Z)) / 6，仍大于 Z（Z=8 时 15 > 8），
     最小残差 sqrt(1 - Z/N_sym) 仍大于 0.4。两体对称化作对照（5 <= 8，可行但不满）。
  U4 输出升级：把输出空间升到 L^2(Z_Z^2)（Z^2 维）后等距双射恢复——
     相位协变、Gram 单位阵、任意态重建，全部通过。这是失配的干净解法。

运行：python 验证脚本/p1714_three_body.py
"""

import numpy as np

RNG = np.random.default_rng(20261112)

OUT = []


def log(s):
    OUT.append(s)
    print(s)


# ---------------------------------------------------------------- 基本构造

def two_body_basis(Z):
    """N=2 的 Q1a 基：行 = 相对相位 phi，列 = 输出指标 j。"""
    phi = np.arange(Z)[:, None]
    j = np.arange(Z)[None, :]
    return np.exp(2j * np.pi * phi * j / Z) / np.sqrt(Z)


def three_orbits(Z):
    """N=3 商对角 U(1) 后的轨道：(phi1, phi2) = (t1 - t3, t2 - t3)。"""
    return np.array([(a, b) for a in range(Z) for b in range(Z)], dtype=int)


def T_upgraded(orbits, Z):
    """U4：输出 L^2(Z_Z^2)，基指标 (p, q)。T[c, (p,q)] = exp(2 pi i (p phi1 + q phi2)/Z)/Z。"""
    pq = np.array([(p, q) for p in range(Z) for q in range(Z)], dtype=int)
    ph1 = orbits[:, 0][:, None]
    ph2 = orbits[:, 1][:, None]
    return np.exp(2j * np.pi * (ph1 * pq[None, :, 0] + ph2 * pq[None, :, 1]) / Z) / Z


def T_proj(orbits, Z, keep=0):
    """U2：只保留一个相对相位（keep=0 用 phi1，keep=1 用 phi2）。"""
    j = np.arange(Z)[None, :]
    ph = orbits[:, keep][:, None]
    return np.exp(2j * np.pi * ph * j / Z) / np.sqrt(Z)


def iso_residual(T):
    """等距残差：||T T^dag - I||_F / sqrt(轨道数)。行 = 轨道，行正交归一即等距。"""
    G = T @ T.conj().T
    n = T.shape[0]
    return np.linalg.norm(G - np.eye(n)) / np.sqrt(n)


def spec_min_residual(n_orbits, n_out, trials=200):
    """随机采样验证：任意 T 的等距残差都不低于解析下界。返回 (最小采样值, 下界)。"""
    best = np.inf
    for _ in range(trials):
        T = RNG.normal(size=(n_orbits, n_out)) + 1j * RNG.normal(size=(n_orbits, n_out))
        r = iso_residual(T)
        if r < best:
            best = r
    # 解析最优：T^dag T 的特征值取 Z 个 1、其余 0
    bound = np.sqrt(max(n_orbits - n_out, 0) / n_orbits)
    return best, bound


def burnside_sym(Z, mats):
    """对 S_3 的置换作用做 Burnside：返回 (轨道数, 各群元固定点数)。"""
    X = three_orbits(Z)
    total = 0
    fixed = []
    for M, c in mats(Z):
        Y = (X @ M.T + c) % Z
        eq = np.all(Y == X, axis=1)
        k = int(eq.sum())
        fixed.append(k)
        total += k
    return total // 6, fixed


def s3_mats(Z):
    """S_3 六个群元在 (phi1, phi2) 上的仿射作用：Y = X @ M^T + c (mod Z)。"""
    return [
        (np.array([[1, 0], [0, 1]]), np.array([0, 0])),                      # e
        (np.array([[0, 1], [1, 0]]), np.array([0, 0])),                      # (12)
        (np.array([[-1, 0], [-1, 1]]), np.array([0, 0])),                    # (13)
        (np.array([[1, -1], [0, -1]]), np.array([0, 0])),                    # (23)
        (np.array([[-1, 1], [-1, 0]]), np.array([0, 0])),                    # (123)
        (np.array([[0, -1], [1, -1]]), np.array([0, 0])),                    # (132)
    ]


# ---------------------------------------------------------------- U0 冒烟

def u0():
    Z = 8
    T = two_body_basis(Z)
    G = T.conj().T @ T
    err_gram = np.abs(G - np.eye(Z)).max()
    err_iso = iso_residual(T)
    # 任意态重建
    psi = RNG.normal(size=Z) + 1j * RNG.normal(size=Z)
    psi /= np.linalg.norm(psi)
    c = T.conj().T @ psi
    err_rec = np.linalg.norm(T @ c - psi)
    log("U0 冒烟（N=2 复现）：")
    log("  Gram 偏离单位阵最大元 %.3e；等距残差 %.3e；重建 %.3e" % (err_gram, err_iso, err_rec))
    ok = err_gram < 1e-12 and err_iso < 1e-12 and err_rec < 1e-12
    log("  -> %s" % ("PASS" if ok else "FAIL"))
    return (ok,)


# ---------------------------------------------------------------- U1 维数失配

def u1():
    log("U1 维数失配（N=3）：")
    Zs = [4, 6, 8, 12, 16]
    rows = []
    ok = True
    for Z in Zs:
        orb = three_orbits(Z)
        # 最优构造：前 Z 个轨道铺 Q1a 基（相位取 phi1 与 phi2 的线性组合也可），其余置零
        T = np.zeros((Z * Z, Z), dtype=complex)
        ph = orb[::Z]  # phi2 = 0 的 Z 个轨道，phi1 遍历，构成完整 Q1a 基
        j = np.arange(Z)[None, :]
        T[:Z, :] = np.exp(2j * np.pi * ph[:, 0][:, None] * j / Z) / np.sqrt(Z)
        r_best = iso_residual(T)
        r_rand, bound = spec_min_residual(Z * Z, Z, trials=80)
        rows.append((Z, r_best, bound, r_rand))
        log("  Z=%2d：轨道数 %3d，输出维 %2d，构造残差 %.6f，解析下界 %.6f，随机采样最小 %.3f"
            % (Z, Z * Z, Z, r_best, bound, r_rand))
        ok = ok and abs(r_best - bound) < 1e-12 and r_rand >= bound - 1e-12
    # N=2 恒真对照
    Z = 8
    T2 = two_body_basis(Z)
    log("  对照 N=2：轨道数 %d，输出维 %d，残差 %.3e（同一量在 N=2 恰为 0）"
        % (Z, Z, iso_residual(T2)))
    log("  -> %s" % ("PASS" if ok else "FAIL"))
    return ok, rows


# ---------------------------------------------------------------- U2 投影嵌入

def u2():
    log("U2 投影嵌入（放弃一个相对相位）：")
    Z = 8
    orb = three_orbits(Z)
    T1 = T_proj(orb, Z, keep=0)
    T2 = T_proj(orb, Z, keep=1)
    # 每列（每个轨道）范数
    norms = np.linalg.norm(T1, axis=1)
    err_norm = np.abs(norms - 1).max()
    # 等距残差
    r1 = iso_residual(T1)
    r2 = iso_residual(T2)
    # 相对平移协变：phi1 -> phi1 + a，行索引 c = phi1*Z + phi2 循环移位 a*Z
    a = 3
    Tshift = np.roll(T1, -a * Z, axis=0)  # Tshift[c] = T1[c + aZ]
    phase = np.exp(2j * np.pi * a * np.arange(Z) / Z)[None, :]
    err_cov = np.abs(Tshift - phase * T1).max()
    # 交换优先方向
    diff = np.linalg.norm(T1 - T2) / np.sqrt(Z * Z)
    # 与 U1 下界比
    bound = np.sqrt(1 - 1.0 / Z)
    log("  每列范数偏离 1：%.3e" % err_norm)
    log("  等距残差：优先 phi1 为 %.6f，优先 phi2 为 %.6f（U1 下界 %.6f，投影远高于它）"
        % (r1, r2, bound))
    log("  相对平移 a=%d 的协变偏差：%.3e" % (a, err_cov))
    log("  两个优先方向的映射距离（归一化 Frobenius）：%.6f" % diff)
    ok = (err_norm < 1e-12 and err_cov < 1e-12
          and abs(r1 - np.sqrt(Z - 1)) < 1e-12
          and abs(diff - np.sqrt(2.0 * (Z * Z - Z) / (Z * Z))) < 1e-12)
    log("  -> %s" % ("PASS" if ok else "FAIL"))
    return ok, r1, bound, diff


# ---------------------------------------------------------------- U3 对称化

def u3():
    log("U3 对称化能否救回（S_3 全置换平均）：")
    Zs = [4, 6, 8, 12, 16]
    ok = True
    rows = []
    for Z in Zs:
        n_sym, fixed = burnside_sym(Z, s3_mats)
        import math
        pred = (Z * Z + 3 * Z + 2 * math.gcd(3, Z)) // 6
        r = np.sqrt(max(1 - float(Z) / n_sym, 0.0))
        rows.append((Z, n_sym, pred, r))
        log("  Z=%2d：Burnside %3d（公式 %3d），固定点 %s，残差 %.4f（仍 > 0）"
            % (Z, n_sym, pred, fixed, r))
        ok = ok and n_sym == pred and n_sym > Z and r > 0.4
    # 两体对照：S_2 对称化后轨道数 (Z + gcd(2,Z))/2，Z=8 时 5，小于 8 -> 可行但不满
    Z = 8
    n2 = (Z + 2) // 2
    log("  对照 N=2：S_2 对称化后 %d 个轨道 <= %d 维输出，等距可行但不满足满射" % (n2, Z))
    log("  -> %s" % ("PASS" if ok else "FAIL"))
    return ok, rows


# ---------------------------------------------------------------- U4 输出升级

def u4():
    log("U4 输出升级到 L^2(Z_Z^2)（Z^2 维）：")
    Z = 8
    orb = three_orbits(Z)
    T = T_upgraded(orb, Z)
    err_gram = np.abs(T.conj().T @ T - np.eye(Z * Z)).max()
    err_iso = iso_residual(T)
    # 相对平移协变：phi1 -> phi1 + a，行滚动 a*Z，输出乘 exp(2 pi i p a / Z)（p 为第一指标）
    a = 3
    Tshift = np.roll(T, -a * Z, axis=0)  # Tshift[c] = T[c + aZ]
    p = np.array([pq for pq in range(Z * Z)]) // Z
    phase = np.exp(2j * np.pi * p * a / Z)[None, :]
    err_cov = np.abs(Tshift - phase * T).max()
    # 任意态重建
    psi = RNG.normal(size=Z * Z) + 1j * RNG.normal(size=Z * Z)
    psi /= np.linalg.norm(psi)
    c = T.conj().T @ psi
    err_rec = np.linalg.norm(T @ c - psi)
    log("  Gram 偏离 %.3e；等距残差 %.3e；相对平移协变偏差 %.3e；重建 %.3e"
        % (err_gram, err_iso, err_cov, err_rec))
    ok = err_gram < 1e-12 and err_iso < 1e-12 and err_cov < 1e-12 and err_rec < 1e-12
    log("  -> %s" % ("PASS" if ok else "FAIL"))
    return ok, err_gram, err_cov


# ---------------------------------------------------------------- 主流程

def main():
    log("=" * 68)
    log("第 1714 号：N=3 多体推广——维数失配与投影嵌入")
    log("=" * 68)
    results = {}
    results["U0"] = u0()
    results["U1"] = u1()
    results["U2"] = u2()
    results["U3"] = u3()
    results["U4"] = u4()

    log("=" * 68)
    n_pass = sum(1 for k in ("U0", "U1", "U2", "U3", "U4") if results[k][0])
    log("判据统计：%d/5 通过" % n_pass)
    log("=" * 68)

    # 图
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(12, 9))

        ax = axes[0, 0]
        Zs = [r[0] for r in results["U1"][1]]
        rb = [r[1] for r in results["U1"][1]]
        ax.plot(Zs, rb, "o-", lw=1.8, label=r"$N=3$: $\sqrt{1-1/Z}$")
        ax.axhline(0.0, color="seagreen", ls="--", lw=1.6, label=r"$N=2$: residual $=0$")
        ax.set_xlabel("$Z$")
        ax.set_ylabel("min isometric residual")
        ax.set_title("U1: dimension mismatch")
        ax.set_ylim(-0.08, 1.0)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

        ax = axes[0, 1]
        Z = 8
        orb = three_orbits(Z)
        T = T_proj(orb, Z, keep=0)
        G = np.abs(T.conj().T @ T)
        im = ax.imshow(G, cmap="magma", vmin=0, vmax=1)
        ax.set_title(r"U2: Gram of projected map ($8\times8$ blocks)")
        fig.colorbar(im, ax=ax, fraction=0.046)

        ax = axes[1, 0]
        Zs = [r[0] for r in results["U3"][1]]
        ns = [r[1] for r in results["U3"][1]]
        ax.plot(Zs, ns, "s-", lw=1.8, label=r"$S_3$ orbits $N_{\rm sym}$")
        ax.plot(Zs, Zs, "k--", lw=1.4, label=r"output dim $Z$")
        ax.set_xlabel("$Z$")
        ax.set_ylabel("count")
        ax.set_title("U3: symmetrization does not rescue")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

        ax = axes[1, 1]
        T4 = T_upgraded(orb, Z)
        G4 = np.abs(T4.conj().T @ T4)
        im = ax.imshow(G4, cmap="viridis", vmin=0, vmax=1)
        ax.set_title(r"U4: upgraded output $L^2(Z_Z^2)$, identity Gram")
        fig.colorbar(im, ax=ax, fraction=0.046)

        fig.suptitle("P3-13 many-body extension: N=3 (Z=8)", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(r"D:\software\TianXingFC\images\p1714_three_body.png", dpi=150)
        log("图已保存：images/p1714_three_body.png")
    except Exception as e:
        log("绘图跳过：%s" % e)


if __name__ == "__main__":
    main()
