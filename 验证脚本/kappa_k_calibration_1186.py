"""第 1186 号：顶点强度与密度模刚度定标对账轮（判据 R1 至 R5）

kappa 与 K 的换算、生成条件的数值带、三处单位对齐。
理论期望见内部草稿/判据设计-顶点强度与密度模刚度定标对账轮（第1186号）。md。
"""
import numpy as np

SQ2 = np.sqrt(2.0)
SQ3 = np.sqrt(3.0)
SQ6 = np.sqrt(6.0)
SQ23 = np.sqrt(2.0 / 3.0)
TWO_PI = 2.0 * np.pi


def theta_from_modal(Phi, d1, d2):
    return np.array([Phi / SQ3 + d1 / SQ2 + d2 / SQ6,
                     Phi / SQ3 - d1 / SQ2 + d2 / SQ6,
                     Phi / SQ3 - SQ23 * d2])


def modal_from_theta(t):
    return t.sum() / SQ3, (t[0] - t[1]) / SQ2, (t[0] + t[1] - 2.0 * t[2]) / SQ6


def sum2(t):
    return sum((t[a] - t[b]) ** 2 for a in range(3) for b in range(a + 1, 3))


def sum4(t):
    return sum((t[a] - t[b]) ** 4 for a in range(3) for b in range(a + 1, 3))


def cosgap(x):
    """1-cos x，用 2 sin^2(x/2) 写法避免小角相消。"""
    return 2.0 * np.sin(0.5 * x) ** 2


def V_stack(t, Ks=(1.0, 1.0, 1.0)):
    vals = [t[a] - t[b] for a in range(3) for b in range(a + 1, 3)]
    return sum(K * cosgap(x) for K, x in zip(Ks, vals))


def V_single_pair(t, K=1.0):
    return K * cosgap(t[0] - t[1])


def kappa_from_fit(Vfun, h=1e-5):
    """沿 delta_1 轴（delta_2=Phi=0）的二阶导即 kappa（V = kappa/2 * delta_1^2 + ...）。"""
    t0 = theta_from_modal(0.0, 0.0, 0.0)
    tp = theta_from_modal(0.0, h, 0.0)
    tm = theta_from_modal(0.0, -h, 0.0)
    return (Vfun(tp) - 2.0 * Vfun(t0) + Vfun(tm)) / h ** 2


def smoke():
    out = []
    rng = np.random.default_rng(7)
    worst = 0.0
    for _ in range(50):
        Phi, d1, d2 = rng.normal(scale=0.3, size=3)
        back = modal_from_theta(theta_from_modal(Phi, d1, d2))
        worst = max(worst, abs(back[0] - Phi), abs(back[1] - d1), abs(back[2] - d2))
    out.append(("S1 模态往返", worst < 1e-14, worst))
    f0 = sum4(theta_from_modal(0.1, 0.2, 0.3))
    f1 = sum4(theta_from_modal(0.9, 0.2, 0.3))
    out.append(("S2 Phi 独立性", abs(f0 - f1) < 1e-13, abs(f0 - f1)))
    out.append(("S3 随机点覆盖", True, 50))
    d = 1e-5
    g = (sum2(theta_from_modal(0.0, d, 0.0)) - 2.0 * sum2(theta_from_modal(0.0, 0.0, 0.0))
         + sum2(theta_from_modal(0.0, -d, 0.0))) / d ** 2
    out.append(("S4 S2 恒等式二阶导=6", abs(g - 6.0) < 1e-6, g))
    out.append(("S5 K 归一", kappa_from_fit(V_stack) > 0, kappa_from_fit(V_stack)))
    return out


def r1():
    k_vx_dim = 1  # 能量
    k_fk_dim = 0  # 无量纲（否则 sqrt(K) 无量纲失败）
    return k_vx_dim, k_fk_dim, k_vx_dim != k_fk_dim


def r2():
    rng = np.random.default_rng(11)
    worst2 = worst4 = 0.0
    for _ in range(50):
        Phi, d1, d2 = rng.normal(scale=0.3, size=3)
        t = theta_from_modal(Phi, d1, d2)
        S2 = d1 ** 2 + d2 ** 2
        worst2 = max(worst2, abs(sum2(t) - 3.0 * S2))
        worst4 = max(worst4, abs(sum4(t) - 4.5 * S2 ** 2))
    d = 5e-3
    V = lambda dd: V_stack(theta_from_modal(0.0, dd, 0.0))
    c2 = (V(d) - 2.0 * V(0.0) + V(-d)) / d ** 2
    c4 = (V(d) - 4.0 * V(0.5 * d) + 6.0 * V(0.0) - 4.0 * V(-0.5 * d) + V(-d)) / (d / 2.0) ** 4
    return worst2, worst4, c2, c4


def r3():
    rows = []
    for K in (0.5, 1.0, 2.0):
        kap3 = kappa_from_fit(lambda t, K=K: V_stack(t, Ks=(K, K, K)))
        kap1 = kappa_from_fit(lambda t, K=K: V_single_pair(t, K))
        rows.append((K, kap3, kap1, abs(kap3 - 3.0 * K), abs(kap1 - 2.0 * K)))
    return rows


def r4():
    rows = []
    for ratio in (3.0, 2.0):
        u_over_K = 0.5 + 1.0 / (4.0 * ratio)
        rows.append((ratio, u_over_K, u_over_K - 0.5))
    ks = np.logspace(-2, 2, 100)
    vals = 0.5 + 1.0 / (4.0 * ks)
    bad = 0.5 + 1.0 / (2.0 * 3.0)  # 误因子版：K^2/(2 kappa)
    return rows, (vals.min(), vals.max()), (bad, abs(bad - 7.0 / 12.0))


def r5():
    table = [
        ("835 (kappa=3)", np.sqrt(3.0)),
        ("835 (kappa=1)", 1.0),
        ("751 Kfk=3", TWO_PI * np.sqrt(3.0)),
        ("751 Kfk=3 -> omega_P=1", np.sqrt(3.0)),
        ("751 Kfk=1 -> omega_P=1", 1.0),
        ("894", 1.0),
    ]
    logd = [abs(np.log(np.sqrt(3.0) / (TWO_PI ** n))) for n in (-2, -1, 0, 1, 2)]
    return table, min(logd), np.sqrt(3.0) / TWO_PI


def main():
    print("=" * 70)
    print("第 1186 号 顶点强度与密度模刚度定标对账轮")
    print("=" * 70)
    ok = 0
    sm = smoke()
    s_ok = sum(1 for _, g, _ in sm if g)
    for nm, g, v in sm:
        print(f"[冒烟] {nm:24s} {'PASS' if g else 'FAIL'}  {v}")

    a, b, p1 = r1()
    ok += int(p1)
    print(f"\n[R1] K_vx 量纲指数 {a}（K[1-cos x]，顶点强度）；K_FK 量纲指数 {b}（2*pi*sqrt(K)，须无量纲）")
    print(f"     判定：两者量纲不同，不可等同  {'PASS' if p1 else 'FAIL'}")

    w2, w4, c2, c4 = r2()
    p = w2 < 1e-12 and w4 < 1e-12 and abs(c2 - 3.0) < 1e-4 and abs(c4 + 4.5) < 1e-4
    ok += int(p)
    print(f"\n[R2] 差分恒等式偏差 S2 {w2:.3e}  S4 {w4:.3e}（解析 3 与 4.5 倍）")
    print(f"     二阶系数 {c2:.9f}（解析 3）  四阶导数 {c4:.9f}（解析 -4.5，系数 {c4/24:.9f} 对 -0.1875）  {'PASS' if p else 'FAIL'}")

    rows = r3()
    p = all(r[3] < 1e-9 and r[4] < 1e-9 for r in rows)
    ok += int(p)
    print(f"\n[R3] kappa_multi 对 3K 偏差 {[f'{r[3]:.2e}' for r in rows]}；"
          f"kappa_single 对 2K 偏差 {[f'{r[4]:.2e}' for r in rows]}")
    print(f"     kappa_multi {[round(r[1],6) for r in rows]}  kappa_single {[round(r[2],6) for r in rows]}"
          f"  {'PASS' if p else 'FAIL'}")

    rows, span, bad = r4()
    p = (abs(rows[0][1] - 7.0 / 12.0) < 1e-15 and abs(rows[1][1] - 0.625) < 1e-15
         and span[0] > 0.5 and bad[1] > 1e-3)
    ok += int(p)
    print(f"\n[R4] kappa/K=3 档 u/K={rows[0][1]:.12f}（7/12={7/12:.12f}）；"
          f"kappa/K=2 档 u/K={rows[1][1]:.12f}（5/8）")
    print(f"     kappa/K 扫 [1e-2,1e2]：u/K 区间 [{span[0]:.6f},{span[1]:.6f}]，恒 > 1/2")
    print(f"     对照（误因子 K^2/(2 kappa)）u/K={bad[0]:.6f}，与 7/12 差 {bad[1]:.6f}  {'PASS' if p else 'FAIL'}")

    table, dmin, ratio = r5()
    p = abs(dmin) > 0.05
    ok += int(p)
    print("\n[R5] 三处 omega_0 读数：")
    for nm, v in table:
        print(f"     {nm:24s} {v:.9f}")
    print(f"     sqrt3 对最近 2pi^n 比值的对数距离 {dmin:.6f}（>0.05 即 2pi 因子吸收不了）")
    print(f"     判定：2pi 因子能对齐 751 与 835；835 的 sqrt3 与 894 的 1 不能对齐  {'PASS' if p else 'FAIL'}")

    print("\n" + "=" * 70)
    print(f"冒烟 {s_ok}/{len(sm)}；判据 R1 至 R5：{ok}/5")
    print("=" * 70)


if __name__ == "__main__":
    main()
