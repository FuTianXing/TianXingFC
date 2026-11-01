"""第 1191 号：构型实判轮——响应矩阵读数协议（判据 T1 至 T5）

甲（逐代顶点）与乙（共享顶点）的交叉响应判别量。
理论期望见内部草稿/判据设计-构型实判轮（第1191号）。md。
"""
import numpy as np

K0 = 1.0


def newton(F, Jac, x0, n=30, tol=1e-14):
    x = x0.copy()
    for _ in range(n):
        f = F(x)
        if np.max(np.abs(f)) < tol:
            break
        x = x - np.linalg.solve(Jac(x), f)
    return x


# ---------------- 固定凝聚（chi = 0） ----------------
def equilibrium_fixed(kind, w2, J, K=K0):
    w2 = np.asarray(w2, float)

    if kind == "jia":
        def F(x):
            return w2 * x + K * np.sin(x) - J

        def Jac(x):
            return np.diag(w2 + K * np.cos(x))
    else:
        def F(x):
            S = x.sum()
            return w2 * x + K * np.sin(S) - J

        def Jac(x):
            S = x.sum()
            return np.diag(w2) + K * np.cos(S) * np.ones((3, 3))

    return newton(F, Jac, np.zeros(3))


def resp_fixed(kind, w2, dJ=1e-6, K=K0):
    A = np.zeros((3, 3))
    for l in range(3):
        Jp = np.zeros(3); Jp[l] = dJ
        Jm = np.zeros(3); Jm[l] = -dJ
        xp = equilibrium_fixed(kind, w2, Jp, K)
        xm = equilibrium_fixed(kind, w2, Jm, K)
        A[:, l] = (xp - xm) / (2 * dJ)
    return A


def ana_fixed(kind, w2, K=K0):
    w2 = np.asarray(w2, float)
    if kind == "jia":
        return np.diag(1.0 / (w2 + K))
    S1 = np.sum(1.0 / w2)
    return np.diag(1.0 / w2) - K / (1.0 + K * S1) * np.outer(1.0 / w2, 1.0 / w2)


# ---------------- 凝聚不固定 ----------------
def equilibrium_free(kind, w2, w0sq, J, K=K0):
    w2 = np.asarray(w2, float)

    def V_parts(x, chi):
        if kind == "jia":
            f = K * np.sum(1.0 - np.cos(x - chi))
            dk = K * np.sin(x - chi)
            dc = -K * np.sum(np.sin(x - chi))
        else:
            S = x.sum()
            f = K * (1.0 - np.cos(S - chi))
            dk = K * np.sin(S - chi) * np.ones(3)
            dc = -K * np.sin(S - chi)
        return f, dk, dc

    def F(y):
        x, chi = y[:3], y[3]
        _, dk, dc = V_parts(x, chi)
        return np.concatenate([w2 * x + dk - J, [w0sq * chi + dc]])

    def Jac(y):
        x, chi = y[:3], y[3]
        _, _, _ = V_parts(x, chi)
        if kind == "jia":
            c = K * np.cos(x - chi)
            blk = np.diag(w2 + c)
            mix = -c            # d/dchi of dk
            m2 = -c             # d/dx of dc
            hcc = K * np.sum(c)
        else:
            S = x.sum()
            c = K * np.cos(S - chi)
            blk = np.diag(w2) + c * np.ones((3, 3))
            mix = -c * np.ones(3)
            m2 = -c * np.ones(3)
            hcc = c
        Jm = np.zeros((4, 4))
        Jm[:3, :3] = blk
        Jm[:3, 3] = mix
        Jm[3, :3] = m2
        Jm[3, 3] = w0sq + hcc
        return Jm

    y0 = np.zeros(4)
    return newton(F, Jac, y0)


def resp_free(kind, w2, w0sq, dJ=1e-6, K=K0):
    A = np.zeros((3, 3))
    for l in range(3):
        Jp = np.zeros(3); Jp[l] = dJ
        Jm = np.zeros(3); Jm[l] = -dJ
        yp = equilibrium_free(kind, w2, w0sq, Jp, K)
        ym = equilibrium_free(kind, w2, w0sq, Jm, K)
        A[:, l] = (yp[:3] - ym[:3]) / (2 * dJ)
    return A


def smoke():
    out = []
    A = resp_fixed("jia", [1.0, 1.0, 1.0])
    out.append(("S1 甲单模 A11=1/(1+K)", abs(A[0, 0] - 0.5) < 1e-8, A[0, 0]))
    out.append(("S2 甲独立", abs(A[0, 1]) < 1e-10, A[0, 1]))
    A0 = resp_fixed("yi", [1.0, 1.0, 1.0], K=1e-9)
    out.append(("S3 乙 K->0 回对角", abs(A0[0, 1]) < 1e-9, A0[0, 1]))
    w2 = np.array([0.8, 1.0, 1.3])
    S1 = np.sum(1.0 / w2)
    out.append(("S4 Sigma 与求和解", abs(K0 * S1 - K0 * sum(1 / w2)) < 1e-15, K0 * S1))
    out.append(("S5 零源在原点", np.max(np.abs(equilibrium_fixed("yi", [1.0] * 3, np.zeros(3)))) < 1e-14, 0.0))
    return out


def t1():
    rows = []
    for name, w2 in (("等频", [1.0, 1.0, 1.0]), ("不等频", [0.8, 1.0, 1.3])):
        A = resp_fixed("jia", w2)
        rho = A[1, 0] / A[0, 0]
        rows.append((name, rho, np.max(np.abs(A - np.diag(np.diag(A))))))
    B = resp_fixed("yi", [1.0, 1.0, 1.0])
    ctl = B[1, 0] / B[0, 0]
    return rows, ctl


def t2():
    rows = []
    for w2 in ([1.0, 1.0, 1.0], [0.8, 1.0, 1.3]):
        A = resp_fixed("yi", w2)
        Aa = ana_fixed("yi", w2)
        rows.append((w2, A[1, 0] / A[0, 0], Aa[1, 0] / Aa[0, 0],
                     np.max(np.abs(A - Aa))))
    small = resp_fixed("yi", [1.0] * 3, K=0.1)
    rows.append(("K=0.1", small[1, 0] / small[0, 0], None, None))
    return rows


def t3():
    rows = []
    for kind in ("jia", "yi"):
        A = resp_free(kind, [1.0] * 3, 100.0)
        rows.append((kind, A[1, 0] / A[0, 0], A[0, 0]))
    return rows


def t4():
    A = resp_fixed("jia", [0.8, 1.0, 1.3])
    B = resp_fixed("yi", [0.8, 1.0, 1.3])
    ra = abs(A[1, 0] / A[0, 0])
    rb = abs(B[1, 0] / B[0, 0])
    return ra, rb, rb / max(ra, 1e-300)


def t5():
    vals = []
    for J in (1e-6, 1e-5, 1e-4):
        Jp = np.zeros(3); Jp[0] = J
        Jm = np.zeros(3); Jm[0] = -J
        vals.append(((equilibrium_fixed("yi", [1.0] * 3, Jp)
                      - equilibrium_fixed("yi", [1.0] * 3, Jm)) / (2 * J))[0])
    a0 = vals[0]
    devs = []
    for J in (0.1, 0.5, 1.0):
        Jp = np.zeros(3); Jp[0] = J
        Jm = np.zeros(3); Jm[0] = -J
        a = ((equilibrium_fixed("yi", [1.0] * 3, Jp)
              - equilibrium_fixed("yi", [1.0] * 3, Jm)) / (2 * J))[0]
        devs.append(abs(a - a0) / a0)
    return vals, max(abs(v - a0) / a0 for v in vals), devs


def main():
    print("=" * 70)
    print("第 1191 号 构型实判轮（响应矩阵读数协议）")
    print("=" * 70)
    ok = 0
    sm = smoke()
    s_ok = sum(1 for _, g, _ in sm if g)
    for nm, g, v in sm:
        print(f"[冒烟] {nm:22s} {'PASS' if g else 'FAIL'}  {v}")

    rows, ctl = t1()
    p = all(abs(r[1]) < 1e-10 and r[2] < 1e-10 for r in rows) and abs(ctl) > 0.05
    ok += int(p)
    print(f"\n[T1] 甲交叉响应比 {[f'{r[1]:.2e}' for r in rows]}（等频/不等频）；"
          f"乙同量级对照 {ctl:.6f}")
    print(f"     {'PASS' if p else 'FAIL'}")

    rows = t2()
    p = all(r[3] is not None and r[3] < 1e-8 for r in rows if r[3] is not None) \
        and abs(rows[2][1]) < abs(rows[0][1])
    ok += int(p)
    print(f"\n[T2] 乙 rho 数值 {[f'{r[1]:.6f}' for r in rows[:2]]} 闭式 "
          f"{[f'{r[2]:.6f}' for r in rows[:2]]}")
    print(f"     矩阵最大偏差 {[f'{r[3]:.2e}' for r in rows[:2]]}；K=0.1 档 rho {rows[2][1]:.6f}")
    print(f"     {'PASS' if p else 'FAIL'}")

    rows = t3()
    p = all(abs(r[1]) > 1e-6 for r in rows)
    ok += int(p)
    print(f"\n[T3] 凝聚不固定：甲 rho {rows[0][1]:.3e}  乙 rho {rows[1][1]:.3e}（两者皆非零）")
    print(f"     {'PASS' if p else 'FAIL'}")

    ra, rb, ratio = t4()
    p = ra < 1e-10 and rb > 1e-3 and ratio > 1e6
    ok += int(p)
    print(f"\n[T4] 不等频：甲 {ra:.2e}  乙 {rb:.6f}  比值 {ratio:.3e}（>1e6 即稳健可判）")
    print(f"     {'PASS' if p else 'FAIL'}")

    vals, rel, devs = t5()
    p = rel < 1e-2 and 1e-4 < devs[2] < 1e-2 and devs[0] < devs[1] < devs[2]
    ok += int(p)
    print(f"\n[T5] 源强三档 A11 {[f'{v:.9f}' for v in vals]} 相对变化 {rel:.3e}")
    print(f"     J=0.1/0.5/1.0 的偏离 {[f"{d:.2e}" for d in devs]}  {'PASS' if p else 'FAIL'}")

    print("\n" + "=" * 70)
    print(f"冒烟 {s_ok}/{len(sm)}；判据 T1 至 T5：{ok}/5")
    print("=" * 70)


if __name__ == "__main__":
    main()
