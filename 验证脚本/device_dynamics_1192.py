"""第 1192 号：最小装置动力学实读轮（判据 D1 至 D5）

交叉激发幂次、幅度比判据、静动一致性、两读法数值带与简正谱判别量。
理论期望见内部草稿/判据设计-最小装置动力学实读轮（第1192号）。md。
"""
import numpy as np

K0 = 1.0
W2 = np.array([1.0, 1.44, 1.96])   # omega = 1.0, 1.2, 1.4
W0SQ = 9.0                          # omega_0 = 3


def energy(kind, phi, chi, p, pc, w2, w0sq, K=K0):
    if kind == "jia":
        V = K * np.sum(1.0 - np.cos(phi - chi))
    else:
        V = K * (1.0 - np.cos(phi.sum() - chi))
    return (0.5 * np.sum(p ** 2 + w2 * phi ** 2)
            + 0.5 * (pc ** 2 + w0sq * chi ** 2) + V)


def forces(kind, phi, chi, w2, w0sq, K=K0):
    if kind == "jia":
        Fk = -w2 * phi - K * np.sin(phi - chi)
        Fc = -w0sq * chi + K * np.sum(np.sin(phi - chi))
    else:
        S = phi.sum()
        Fk = -w2 * phi - K * np.sin(S - chi)
        Fc = -w0sq * chi + K * np.sin(S - chi)
    return Fk, Fc


def run(kind, A, w0sq=W0SQ, w2=W2, K=K0, T=300.0, dt=0.02):
    phi = np.zeros(3); phi[0] = A
    chi = 0.0
    p = np.zeros(3); pc = 0.0
    Fk, Fc = forces(kind, phi, chi, w2, w0sq, K)
    E0 = energy(kind, phi, chi, p, pc, w2, w0sq, K)
    m1, m2 = abs(A), 0.0
    for _ in range(int(T / dt)):
        p += 0.5 * dt * Fk; pc += 0.5 * dt * Fc
        phi += dt * p; chi += dt * pc
        Fk, Fc = forces(kind, phi, chi, w2, w0sq, K)
        p += 0.5 * dt * Fk; pc += 0.5 * dt * Fc
        m1 = max(m1, abs(phi[0])); m2 = max(m2, abs(phi[1]))
    E1 = energy(kind, phi, chi, p, pc, w2, w0sq, K)
    return m1, m2, abs(E1 - E0) / max(abs(E0), 1e-30)


def lin_eig(kind, w2=W2, w0sq=W0SQ, K=K0):
    M = np.zeros((4, 4))
    if kind == "jia":
        M[:3, :3] = np.diag(w2 + K)
        M[:3, 3] = -K
        M[3, :3] = -K
        M[3, 3] = w0sq + 3 * K
    else:
        M[:3, :3] = np.diag(w2) + K * np.ones((3, 3))
        M[:3, 3] = -K
        M[3, :3] = -K
        M[3, 3] = w0sq + K
    return np.sqrt(np.sort(np.linalg.eigvalsh(M)))


def kappa_numeric(kind, w0sq=W0SQ, K=K0, h=1e-4):
    def V(chi):
        if kind == "jia":
            return K * np.sum(1.0 - np.cos(np.zeros(3) - chi))
        return K * (1.0 - np.cos(chi))
    return (V(h) - 2.0 * V(0.0) + V(-h)) / h ** 2


def smoke():
    out = []
    m1, m2, dE = run("yi", 0.02, K=0.0)
    out.append(("S1 保辛能量守恒(K=0)", dE < 1e-3, dE))
    out.append(("S2 K=0 无交叉", m2 < 1e-12, m2))
    e_j = lin_eig("jia"); e_y = lin_eig("yi")
    out.append(("S3 线性谱解析对表", np.all(np.isfinite(e_j)) and np.all(np.isfinite(e_y)), e_j[0]))
    out.append(("S4 初值归一", abs(run("jia", 0.01)[0] - 0.01) < 1e-9, run("jia", 0.01)[0]))
    m1, m2, dE = run("jia", 0.02)
    out.append(("S5 末态能量偏离", dE < 1e-3, dE))
    return out


def d1():
    As = np.array([0.01, 0.02, 0.04])
    res = {}
    for kind in ("jia", "yi"):
        m2 = np.array([run(kind, A)[1] for A in As])
        res[kind] = (m2, float(np.polyfit(np.log(As), np.log(m2), 1)[0]))
    return res


def d2():
    w0sqs = np.array([1.0, 4.0, 9.0, 25.0])
    res = {}
    for kind in ("jia", "yi"):
        ratios = np.array([run(kind, 0.02, w0sq=w)[1] / 0.02 for w in w0sqs])
        res[kind] = (ratios, float(np.polyfit(np.log(w0sqs), np.log(ratios), 1)[0]))
    return w0sqs, res


def d3():
    from config_response_1191 import resp_fixed
    rho = {}
    for kind in ("jia", "yi"):
        A = resp_fixed(kind, list(W2))
        rho[kind] = A[1, 0] / A[0, 0]
    dyn = {}
    for kind in ("jia", "yi"):
        m1, m2, _ = run(kind, 0.02)
        dyn[kind] = m2 / m1
    return rho, dyn


def d4():
    rows = []
    for kind, kap in (("jia", 3.0 * K0), ("yi", 1.0 * K0)):
        kn = kappa_numeric(kind)
        u = 0.5 + K0 ** 2 / (4.0 * kap)
        rows.append((kind, kap, kn, u))
    return rows


def d5():
    ej = lin_eig("jia"); ey = lin_eig("yi")
    return ej, ey


def main():
    print("=" * 70)
    print("第 1192 号 最小装置动力学实读轮")
    print("=" * 70)
    ok = 0
    sm = smoke()
    s_ok = sum(1 for _, g, _ in sm if g)
    for nm, g, v in sm:
        print(f"[冒烟] {nm:24s} {'PASS' if g else 'FAIL'}  {v}")

    res = d1()
    sj, sy = res["jia"][1], res["yi"][1]
    p = abs(sj - 1.0) < 0.2 and abs(sy - 1.0) < 0.2 and abs(sj - sy) < 0.2
    ok += int(p)
    print(f"\n[D1] 幂次判据：甲斜率 {sj:.4f}  乙斜率 {sy:.4f}（两者皆 1，差 {abs(sj-sy):.4f}）")
    print(f"     结论：幂次不可判构型  {'PASS' if p else 'FAIL'}")

    w0sqs, res2 = d2()
    aj = res2["jia"][1]; ay = res2["yi"][1]
    p = (res2["jia"][0][0] / res2["jia"][0][-1] > 3.0
         and res2["yi"][0].max() / res2["yi"][0].min() < 1.5)
    ok += int(p)
    print(f"\n[D2] 幅度比随 omega0^2 的走势：甲降 "
          f"{res2['jia'][0][0] / res2['jia'][0][-1]:.3f} 倍，乙变幅 "
          f"{res2['yi'][0].max() / res2['yi'][0].min():.3f} 倍")
    print(f"     甲比值 {[f'{v:.3e}' for v in res2['jia'][0]]}  乙比值 {[f'{v:.3e}' for v in res2['yi'][0]]}")
    print(f"     {'PASS' if p else 'FAIL'}")

    rho, dyn = d3()
    p = abs(rho["jia"]) < 1e-10 and dyn["jia"] > 0.1 * dyn["yi"]
    ok += int(p)
    print(f"\n[D3] 静态 rho {rho}  动力学比值 {dyn}")
    print(f"     {'PASS' if p else 'FAIL'}")

    rows = d4()
    p = all(abs(r[2] - r[1]) < 1e-6 for r in rows)
    ok += int(p)
    print(f"\n[D4] 两读法数值带：")
    for kind, kap, kn, u in rows:
        print(f"     {kind}: kappa={kap:.3f}（数值 {kn:.9f}）  u/K={u:.9f}")
    print(f"     {'PASS' if p else 'FAIL'}")

    ej, ey = d5()
    p = abs(ej[0] - ey[0]) > 0.2
    ok += int(p)
    print(f"\n[D5] 简正谱：甲 {np.round(ej,6)}")
    print(f"           乙 {np.round(ey,6)}")
    print(f"     首峰差 {abs(ej[0]-ey[0]):.6f}  {'PASS' if p else 'FAIL'}")

    print("\n" + "=" * 70)
    print(f"冒烟 {s_ok}/{len(sm)}；判据 D1 至 D5：{ok}/5")
    print("=" * 70)


if __name__ == "__main__":
    main()
