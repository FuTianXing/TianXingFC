"""第 1182 号：波扇区格点落点侦察轮（判据 N1 至 N5）

三代模态在格点上的落点构型分歧：逐代顶点（甲）对共享顶点（乙）。
理论期望见内部草稿/判据设计-波扇区格点落点侦察轮（第1182号）。md。
"""
import numpy as np

K0 = 1.0
SQ2 = np.sqrt(2.0)
W0 = 2.0 * np.pi / 3.0
NC = 3
PHIS = np.linspace(0.0, 2.0 * np.pi, 241, endpoint=False)


def theta_k(phi, w=W0):
    return phi + np.arange(NC) * w


def r_of(th):
    return 1.0 + SQ2 * np.cos(th)


def V_jia(phi, chi, K=K0):
    return K * np.sum(1.0 - np.cos(phi - chi))


def V_yi(phi, chi, K=K0):
    return K * (1.0 - np.cos(np.sum(phi) - chi))


def V_gauss(phi, chi, K=K0):
    return K * np.sum(1.0 - np.exp(-0.5 * (phi - chi) ** 2))


# ---------------- 冒烟 ----------------
def smoke():
    d = 1e-3
    out = []
    f = lambda x: x * x
    v = (f(d) + f(-d) - 2.0 * f(0.0)) / d ** 2
    out.append(("M1 二阶差分 q^2 -> 2", abs(v - 2.0) < 1e-9, v))
    g = lambda a, b: a * b
    v = (g(d, d) - g(d, -d) - g(-d, d) + g(-d, -d)) / (4 * d * d)
    out.append(("M2 混合二阶 q*chi -> 1", abs(v - 1.0) < 1e-9, v))
    h = lambda a, b: a * a * b * b
    v = (h(d, d) + h(d, -d) + h(-d, d) + h(-d, -d)
         - 2.0 * (h(d, 0.0) + h(-d, 0.0) + h(0.0, d) + h(0.0, -d))
         + 4.0 * h(0.0, 0.0)) / d ** 4
    out.append(("M3 四阶混合 q^2chi^2 -> 4", abs(v - 4.0) < 1e-6, v))
    step = PHIS[1] - PHIS[0]
    out.append(("M4 相位覆盖 241 点等距", len(PHIS) == 241
                and abs(step - 2 * np.pi / 241) < 1e-15, step))
    out.append(("M5 归一断言 K=1", K0 == 1.0
                and abs(r_of(np.array([0.0]))[0] - 1.0 - SQ2) < 1e-15, (1.0 + SQ2)))
    return out


# ---------------- N1 三点几何兑现 ----------------
def n1():
    s1 = np.zeros(len(PHIS)); s2 = np.zeros(len(PHIS))
    s4 = np.zeros(len(PHIS)); sc = np.zeros(len(PHIS))
    rat = []
    for i, p in enumerate(PHIS):
        th = theta_k(p)
        r = r_of(th)
        c = np.cos(th)
        s1[i] = r.sum(); s2[i] = (r ** 2).sum()
        s4[i] = (r ** 4).sum(); sc[i] = c.sum()
        M = np.cos(th[:, None] - th[None, :])
        Mr = M @ r
        for k in range(NC):
            if abs(c[k]) > 1e-6:
                rat.append(Mr[k] / c[k])
    rat = np.array(rat)
    pred = 1.5 * SQ2
    err_core = max(abs(s1 - 3.0).max(), abs(s2 - 6.0).max(),
                   abs(sc).max(), abs(rat - pred).max())
    pred4 = 25.5 + 6.0 * SQ2 * np.cos(3.0 * PHIS)
    err4 = abs(s4 - pred4).max()
    amp4 = 0.5 * (s4.max() - s4.min())
    ctl = [abs(r_of(theta_k(p, W0 + 0.1)).sum() - 3.0) for p in PHIS]
    return dict(err=err_core, err4=err4, amp4=amp4, ratio_mean=rat.mean(),
                ratio_n=rat.size, ctlmin=min(ctl), ctlmax=max(ctl),
                s1=s1.mean(), s2=s2.mean(), s4=s4.mean())


# ---------------- N2 轨道盲的几何实现 ----------------
def n2():
    A = 1.0
    lin = np.zeros(len(PHIS)); nrm = np.zeros(len(PHIS))
    for i, p in enumerate(PHIS):
        ph = A * np.cos(theta_k(p))
        lin[i] = abs(ph.sum()) / A
        nrm[i] = (ph ** 2).sum() / A ** 2
    ctl = [abs((A * np.cos(theta_k(p, W0 + 0.1))).sum()) / A for p in PHIS]
    return dict(linmax=lin.max(), nrmdev=abs(nrm - 1.5).max(),
                ctlmin=min(ctl), ctlmax=max(ctl))


# ---------------- N3 二阶通道矩阵分歧 ----------------
def channel(Vfun, d=1e-3, K=K0):
    C = np.zeros((NC, NC)); G = np.zeros(NC)
    for k in range(NC):
        ek = np.zeros(NC); ek[k] = d
        G[k] = (Vfun(ek, d) - Vfun(ek, -d) - Vfun(-ek, d) + Vfun(-ek, -d)) / (4 * d * d)
        for l in range(NC):
            el = np.zeros(NC); el[l] = d
            C[k, l] = (Vfun(ek + el, 0.0) - Vfun(ek - el, 0.0)
                       - Vfun(-ek + el, 0.0) + Vfun(-ek - el, 0.0)) / (4 * d * d)
    return C, G


def n3():
    res = {}
    for name, Vfun in (("甲", V_jia), ("乙", V_yi)):
        C, G = channel(Vfun)
        dg = np.diag(C).mean()
        od = np.max(np.abs(C - np.diag(np.diag(C))))
        ev = np.linalg.eigvalsh(C)
        rank = int(np.sum(np.abs(ev) > 1e-6))
        res[name] = dict(diag=dg, off=od, ratio=od / abs(dg),
                         eig=ev, rank=rank, gmix=G.mean())
    ctl = {}
    for K in (0.5, 2.0):
        C, _ = channel(lambda p, c: V_jia(p, c, K))
        ctl[K] = (np.diag(C).mean(), np.max(np.abs(C - np.diag(np.diag(C)))))
    return res, ctl


# ---------------- N4 凝聚曲率的构型分歧 ----------------
def n4():
    res = {}
    As = (1e-3, 3e-3, 1e-2)
    for name, Vfun in (("甲", V_jia), ("乙", V_yi)):
        Ms = []
        for A in As:
            vals = []
            for p in PHIS:
                phi = A * np.cos(theta_k(p))
                h = 1e-4
                vals.append((Vfun(phi, h) - 2.0 * Vfun(phi, 0.0) + Vfun(phi, -h)) / h ** 2)
            Ms.append(np.mean(vals))
        Ms = np.array(Ms)
        pred = np.array([3.0 - 0.75 * A ** 2 + 3.0 / 64.0 * A ** 4 for A in As]) \
            if name == "甲" else np.ones(len(As))
        slope = (Ms[-1] - Ms[0]) / (As[-1] ** 2 - As[0] ** 2)
        res[name] = dict(As=As, M=Ms, pred=pred, err=abs(Ms - pred).max(), slope=slope)
    return res


# ---------------- N5 四阶指纹的射程 ----------------
def mixed4(Vfun, k, d=1e-3):
    def f(a, b):
        phi = np.zeros(NC); phi[k] = a
        return Vfun(phi, b)
    return (f(d, d) + f(d, -d) + f(-d, d) + f(-d, -d)
            - 2.0 * (f(d, 0.0) + f(-d, 0.0) + f(0.0, d) + f(0.0, -d))
            + 4.0 * f(0.0, 0.0)) / d ** 4


def n5():
    out = {}
    for name, Vfun in (("甲", V_jia), ("乙", V_yi), ("高斯", V_gauss)):
        m4 = np.mean([mixed4(Vfun, k) for k in range(NC)])
        C, G = channel(Vfun)
        gc = abs(G.mean())
        hd = -m4 / 4.0
        out[name] = dict(m4=m4, hd=hd, gc=gc, ratio=hd / gc)
    return out


# ---------------- N6 三阶范数顶点的结构零 ----------------
def V_odd(phi, chi, K=K0, eps=0.01):
    x = np.sum(phi) - chi
    return K * (1.0 - np.cos(x)) + eps * x ** 3


def third_mixed(Vfun, k, h=1e-3, d=1e-3):
    def f(a, b):
        phi = np.zeros(NC); phi[k] = a
        return Vfun(phi, b)
    return (f(h, d) - 2.0 * f(0.0, d) + f(-h, d)
            - f(h, -d) + 2.0 * f(0.0, -d) - f(-h, -d)) / (2.0 * h * h * d)


def n6():
    out = {}
    for name, Vfun in (("甲", V_jia), ("乙", V_yi), ("高斯", V_gauss),
                       ("奇次对照", V_odd)):
        out[name] = np.mean([third_mixed(Vfun, k) for k in range(NC)])
    return out


def main():
    print("=" * 66)
    print("第 1182 号 波扇区格点落点侦察轮")
    print("=" * 66)
    ok = 0
    sm = smoke()
    s_ok = sum(1 for _, g, _ in sm if g)
    for nm, good, val in sm:
        print(f"[冒烟] {nm:28s} {'PASS' if good else 'FAIL'}  {val:.12g}")

    r = n1()
    p = (r["err"] < 1e-12 and r["err4"] < 1e-11 and r["ctlmax"] > 1e-3)
    ok += int(p)
    print(f"\n[N1] 相位盲量偏差 {r['err']:.3e}（sum r、sum r^2、sum cos 与共线比例 "
          f"{r['ratio_mean']:.12f}，{r['ratio_n']} 点）")
    print(f"     四阶和偏差 {r['err4']:.3e}  调制幅度 {r['amp4']:.9f}"
          f"（解析 6sqrt2={6 * SQ2:.9f}）")
    print(f"     恒真对照 等距破坏后 |sum r - 3| 最大 {r['ctlmax']:.6f}  "
          f"{'PASS' if p else 'FAIL'}")

    r = n2()
    p = r["linmax"] < 1e-14 and r["nrmdev"] < 1e-14 and r["ctlmax"] > 1e-2
    ok += int(p)
    print(f"\n[N2] 线性通道 |sum phi|/A 最大 {r['linmax']:.3e}  "
          f"范数偏差 {r['nrmdev']:.3e}")
    print(f"     恒真对照 等距破坏后线性通道最大 {r['ctlmax']:.6f}  "
          f"{'PASS' if p else 'FAIL'}")

    res, ctl = n3()
    a, b = res["甲"], res["乙"]
    p = (abs(a["ratio"]) < 1e-5 and a["rank"] == 3
         and abs(b["ratio"] - 1.0) < 1e-5 and b["rank"] == 1
         and abs(a["gmix"] + 1.0) < 1e-5 and abs(b["gmix"] + 1.0) < 1e-5)
    ok += int(p)
    print(f"\n[N3] 甲 对角 {a['diag']:.9f} 非对角 {a['off']:.3e} "
          f"比值 {a['ratio']:.3e} 秩 {a['rank']} 本征 {a['eig']}")
    print(f"     乙 对角 {b['diag']:.9f} 非对角 {b['off']:.9f} "
          f"比值 {b['ratio']:.9f} 秩 {b['rank']} 本征 {b['eig']}")
    print(f"     混合块 甲 {a['gmix']:.9f} 乙 {b['gmix']:.9f}  "
          f"K 档对照 {[(k, v[0], v[1]) for k, v in ctl.items()]}")
    print(f"     {'PASS' if p else 'FAIL'}")

    res = n4()
    p = res["甲"]["err"] < 1e-6 and res["乙"]["err"] < 1e-6
    ok += int(p)
    print(f"\n[N4] 甲 M_chi 五档 {res['甲']['M']}  解析对表偏差 {res['甲']['err']:.3e}")
    print(f"     甲 斜率 (A^2) {res['甲']['slope']:.9f}（解析 -0.75）")
    print(f"     乙 M_chi {res['乙']['M']}  半解析偏差 {res['乙']['err']:.3e}  "
          f"斜率 {res['乙']['slope']:.3e}")
    print(f"     {'PASS' if p else 'FAIL'}")

    res = n5()
    p = (abs(res["甲"]["m4"] + 1.0) < 1e-3 and abs(res["乙"]["m4"] + 1.0) < 1e-3
         and abs(res["高斯"]["m4"] + 3.0) < 1e-3
         and abs(res["甲"]["ratio"] - 0.25) < 1e-3
         and abs(res["乙"]["ratio"] - 0.25) < 1e-3)
    ok += int(p)
    for nm in ("甲", "乙", "高斯"):
        d = res[nm]
        print(f"\n[N5] {nm} 混合四阶导 {d['m4']:.9f}  h_d {d['hd']:.6f}  "
              f"g_c {d['gc']:.6f}  h_d/g_c {d['ratio']:.9f}")
    print(f"     {'PASS' if p else 'FAIL'}")

    res = n6()
    p = (all(abs(res[nm]) < 1e-6 for nm in ("甲", "乙", "高斯"))
         and abs(res["奇次对照"] + 0.06) < 1e-4)
    ok += int(p)
    print(f"\n[N6] 三阶范数顶点 d3V/dchi dphi_k^2：甲 {res['甲']:.3e}  "
          f"乙 {res['乙']:.3e}  高斯 {res['高斯']:.3e}")
    print(f"     奇次对照（+0.01 x^3）{res['奇次对照']:.9f}（解析 -0.06）  "
          f"{'PASS' if p else 'FAIL'}")

    print("\n" + "=" * 66)
    print(f"冒烟 {s_ok}/{len(sm)}；判据 N1 至 N6：{ok}/6")
    print("=" * 66)


if __name__ == "__main__":
    main()
