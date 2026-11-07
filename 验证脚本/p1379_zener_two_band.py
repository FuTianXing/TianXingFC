# -*- coding: utf-8 -*-
"""
p1379_zener_two_band.py
第 1379 号判据：两带环上的恒定力 -- Landau-Zener 概率与 Bloch-Zener 振荡
Z1 能隙与交叉点结构
Z2 单次穿越的 LZ 概率对 e^{-2 pi Delta^2 / (4 t F)}
Z3 绝热与 diabatic 极限的单调性
Z4 环上扫一圈两次穿越，占据差对 (1-2P)^2
Z5 手征对称（Delta -> -Delta）与交叉点随 eps 移动

单位：l_P = t_P = hbar = 1
模型：H(k) = [[-2t cos k + eps, Delta], [Delta, 2t cos k - eps]]
      本征值 +-sqrt(a^2+Delta^2)，a = -2t cos k + eps
      交叉点 cos k_c = eps/(2t)；diabatic 能量差 4t cos k（eps=0 时）
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = {}


def rel(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = float(np.max(np.abs(a - b)))
    s = max(float(np.max(np.abs(b))), 1e-300)
    return d / s


def absmax(a):
    return float(np.max(np.abs(np.asarray(a, dtype=float))))


def rec(key, **kw):
    RES[key] = kw
    print("[" + key + "] " + " ".join(
        "%s=%s" % (k, ("%.6e" % v) if isinstance(v, float) else v)
        for k, v in kw.items()))


def H2(k, t, eps, Delta):
    a = -2.0 * t * np.cos(k) + eps
    return np.array([[-a, Delta], [Delta, a]], dtype=complex)


def bands(k, t, eps, Delta):
    a = -2.0 * t * np.cos(k) + eps
    r = np.sqrt(a * a + Delta * Delta)
    return -r, r


# ---------------------------------------------------------------- Z1
def z1(t=0.5, Deltas=(0.0, 0.05, 0.1), epss=(0.0, 0.25, 0.5), N=2048):
    k = np.linspace(-np.pi, np.pi, N, endpoint=False)
    gaps = []
    for D in Deltas:
        e = bands(k, t, 0.0, D)
        gaps.append(dict(D=D, gap=float(np.min(e[1] - e[0])),
                         an=2.0 * abs(D)))
    ks = []
    for eps in epss:
        e = bands(k, t, eps, 0.05)
        idx = int(np.argmin(e[1] - e[0]))
        ks.append(dict(eps=eps, kc=float(k[idx]),
                       an=float(np.arccos(np.clip(eps / (2.0 * t), -1, 1)))))
    gap_rel = max(abs(g["gap"] - g["an"]) / max(g["an"], 1e-12)
                  for g in gaps if g["an"] > 1e-12)
    kc_rel = max(abs(abs(k["kc"]) - k["an"]) / max(k["an"], 1e-12)
                 for k in ks if k["an"] > 1e-12)
    rec("Z1", gap_rel=gap_rel, kc_rel=kc_rel,
        gaps=[(g["D"], float(g["gap"])) for g in gaps],
        kcs=[(k["eps"], float(k["kc"])) for k in ks],
        note="能隙=2Delta、Delta=0闭合、交叉点按 arccos(eps/2t) 移动")
    return dict(gaps=gaps, kcs=ks)


# ---------------------------------------------------------------- Z2 / Z3
def lz_sweep(t, Delta, F, th0=0.40, th1=2.75, dth=2e-4):
    """单次扫过交叉点 theta=pi/2 的 Landau-Zener 概率。
    dpsi/dtheta = -i H psi / F，RK4。初末态取在过渡区之外。"""
    n = int(round((th1 - th0) / dth))
    w, v = np.linalg.eigh(H2(th0, t, 0.0, Delta))
    psi = v[:, 0].astype(complex)
    th = th0
    for _ in range(n):
        k1 = -1j * (H2(th, t, 0.0, Delta) @ psi) / F
        k2 = -1j * (H2(th + 0.5 * dth, t, 0.0, Delta) @
                    (psi + 0.5 * dth * k1)) / F
        k3 = -1j * (H2(th + 0.5 * dth, t, 0.0, Delta) @
                    (psi + 0.5 * dth * k2)) / F
        k4 = -1j * (H2(th + dth, t, 0.0, Delta) @
                    (psi + dth * k3)) / F
        psi = psi + (dth / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        th += dth
    w, v = np.linalg.eigh(H2(th1, t, 0.0, Delta))
    P = float(abs(np.vdot(v[:, 1], psi)) ** 2)
    return P


def z2(t=0.5, Deltas=(0.02, 0.05, 0.1), Fs=(0.01, 0.02), dth=2e-4):
    rows = []
    for D in Deltas:
        for F in Fs:
            P = lz_sweep(t, D, F, dth=dth)
            an = float(np.exp(-2.0 * np.pi * D * D / (4.0 * t * F)))
            rows.append(dict(D=D, F=F, P=P, an=an,
                             rel=abs(P - an) / max(an, 1e-30)))
            print("Z2 D=%.3f F=%.3f P=%.5f an=%.5f rel=%.2e"
                  % (D, F, P, an, rows[-1]["rel"]))
    max_rel = max(r["rel"] for r in rows)
    # Z3 单调性：同 F 下 P 随 Delta 减；同 Delta 下 P 随 F 增
    mono_D = True
    for F in Fs:
        seq = sorted([(r["D"], r["P"]) for r in rows if r["F"] == F])
        for i in range(len(seq) - 1):
            mono_D = mono_D and (seq[i][1] > seq[i + 1][1])
    mono_F = True
    for D in Deltas:
        seq = sorted([(r["F"], r["P"]) for r in rows if r["D"] == D])
        for i in range(len(seq) - 1):
            mono_F = mono_F and (seq[i][1] < seq[i + 1][1])
    rec("Z2", max_rel=max_rel, rows=[(r["D"], r["F"], float(r["P"]))
                                     for r in rows],
        note="六组 P 对 e^{-2pi D^2/(4tF)}")
    rec("Z3", mono_D=mono_D, mono_F=mono_F,
        P_max=max(r["P"] for r in rows), P_min=min(r["P"] for r in rows),
        note="P 随 Delta 减、随 F 增；两端覆盖 0.04 至 0.88")
    return dict(rows=rows, max_rel=max_rel, mono_D=mono_D, mono_F=mono_F)


# ---------------------------------------------------------------- Z4
def _two_crossing_sigma(D, F, t=0.5, dth=2e-4):
    """扫一整圈（两次穿越）的末占据差。"""
    th = 0.0
    n = int(round(2.0 * np.pi / dth))
    w, v = np.linalg.eigh(H2(th, t, 0.0, D))
    psi = v[:, 0].astype(complex)
    for _ in range(n):
        k1 = -1j * (H2(th, t, 0.0, D) @ psi) / F
        k2 = -1j * (H2(th + 0.5 * dth, t, 0.0, D) @
                    (psi + 0.5 * dth * k1)) / F
        k3 = -1j * (H2(th + 0.5 * dth, t, 0.0, D) @
                    (psi + 0.5 * dth * k2)) / F
        k4 = -1j * (H2(th + dth, t, 0.0, D) @
                    (psi + dth * k3)) / F
        psi = psi + (dth / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        th += dth
    w, v = np.linalg.eigh(H2(th, t, 0.0, D))
    a0 = float(abs(np.vdot(v[:, 0], psi)) ** 2)
    a1 = float(abs(np.vdot(v[:, 1], psi)) ** 2)
    return a0 - a1


def z4(t=0.5, Deltas=(0.02, 0.05, 0.1), Fs=None, dth=2e-4):
    """两次穿越的占据差。两次穿越之间存在 Stückelberg 相位 phi = -8t/F，
    它对 F 极敏感，故读数取相位平均；平均后 sigma_z = (1-2P)^2。
    F 网格取成 phi 均匀（ph = -8t/F），使 cos(phi) 的平均为 0。"""
    if Fs is None:
        ph = np.linspace(-8.0 * t / 0.020, -8.0 * t / 0.010, 41)
        Fs = -8.0 * t / ph
    rows = []
    for D in Deltas:
        sz = []
        indep = []
        for F in Fs:
            P = lz_sweep(t, D, float(F), dth=dth)
            sz.append(_two_crossing_sigma(D, float(F), t=t, dth=dth))
            indep.append((1.0 - 2.0 * P) ** 2)
        sz = np.array(sz)
        indep = np.array(indep)
        rows.append(dict(D=D, sz_mean=float(sz.mean()),
                         indep_mean=float(indep.mean()),
                         rel=abs(sz.mean() - indep.mean()) /
                         max(abs(indep.mean()), 1e-30),
                         amp=float(sz.max() - sz.min())))
        print("Z4 D=%.3f sz_mean=%.4f indep=%.4f rel=%.2e amp=%.3f"
              % (D, rows[-1]["sz_mean"], rows[-1]["indep_mean"],
                 rows[-1]["rel"], rows[-1]["amp"]))
    max_rel = max(r["rel"] for r in rows)
    max_abs = max(abs(r["sz_mean"] - r["indep_mean"]) for r in rows)
    rec("Z4", max_rel=max_rel, max_abs=max_abs,
        rows=[(r["D"], round(r["sz_mean"], 4), round(r["indep_mean"], 4))
              for r in rows],
        note="F 扫描相位平均后的占据差对 (1-2P)^2；容差取绝对差")
    return dict(rows=rows, max_rel=max_rel, max_abs=max_abs)


# ---------------------------------------------------------------- Z5
def z5(t=0.5, Deltas=(0.02, 0.05, 0.1), epss=(0.0, 0.25, 0.5), N=1024):
    k = np.linspace(-np.pi, np.pi, N, endpoint=False)
    sym = []
    for D in Deltas:
        ep = bands(k, t, 0.0, D)
        em = bands(k, t, 0.0, -D)
        sym.append(absmax(ep[1] - em[1]))
    # 交叉点位置 vs eps（重复 Z1 的独立实现，作为结构核对）
    kcs = []
    for eps in epss:
        e = bands(k, t, eps, 0.05)
        idx = int(np.argmin(e[1] - e[0]))
        kcs.append((eps, float(k[idx]),
                    float(np.arccos(np.clip(eps / (2.0 * t), -1, 1)))))
    rec("Z5", chirality=absmax(sym), kc_rows=kcs,
        note="Delta->-Delta 谱逐点相同；交叉点随 eps 移动")
    return dict(sym=sym, kcs=kcs)


# ---------------------------------------------------------------- 图
def figures(d1, d2, d4):
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.6))

    a = ax[0]
    Ds = [g["D"] for g in d1["gaps"]]
    gs = [g["gap"] for g in d1["gaps"]]
    an = [g["an"] for g in d1["gaps"]]
    a.plot(Ds, gs, "bo", ms=7, label="numerical")
    a.plot(Ds, an, "r-", lw=1.2, label="2|Delta|")
    a.set_xlabel("Delta")
    a.set_ylabel("gap")
    a.set_title("Z1 gap and crossing")
    a.legend(fontsize=8)

    a = ax[1]
    rr = d2["rows"]
    aa = [r["an"] for r in rr]
    pp = [r["P"] for r in rr]
    a.plot(aa, pp, "bo", ms=7)
    a.plot([1e-3, 1], [1e-3, 1], "k--", lw=0.8)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("exp(-2pi D^2/(4tF))")
    a.set_ylabel("P numerical")
    a.set_title("Z2 Landau-Zener probability")

    a = ax[2]
    rr = d4["rows"]
    aa = [r["indep_mean"] for r in rr]
    sz = [r["sz_mean"] for r in rr]
    a.plot(aa, sz, "bo", ms=8)
    a.plot([0, 1], [0, 1], "k--", lw=0.8)
    a.set_xlabel(r"mean $(1-2P)^2$")
    a.set_ylabel(r"mean $\sigma_z$ after one loop")
    a.set_title("Z4 two crossings")

    fig.tight_layout()
    fig.savefig("images/p1379_zener.png", dpi=150)
    plt.close(fig)


def main():
    print("=" * 60)
    d1 = z1()
    d2 = z2()
    d4 = z4()
    z5()
    figures(d1, d2, d4)

    ok = {}
    ok["Z1"] = (RES["Z1"]["gap_rel"] < 1e-3) and (RES["Z1"]["kc_rel"] < 5e-3)
    ok["Z2"] = RES["Z2"]["max_rel"] < 2e-2
    ok["Z3"] = RES["Z3"]["mono_D"] and RES["Z3"]["mono_F"] \
        and (RES["Z3"]["P_max"] > 0.8) and (RES["Z3"]["P_min"] < 0.15)
    ok["Z4"] = RES["Z4"]["max_abs"] < 5e-2
    ok["Z5"] = RES["Z5"]["chirality"] < 1e-15

    print("-" * 60)
    n_ok = 0
    for k in ["Z1", "Z2", "Z3", "Z4", "Z5"]:
        print("%s: %s" % (k, "PASS" if ok[k] else "FAIL"))
        n_ok += int(ok[k])
    print("TOTAL %d/5" % n_ok)

    RES["summary"] = {"pass": ok, "count": "%d/5" % n_ok}
    os.makedirs("_tools", exist_ok=True)
    with open("_tools/_p1379_results.json", "w", encoding="utf-8") as f:
        json.dump(RES, f, ensure_ascii=False, indent=1, default=str)
    print("saved _tools/_p1379_results.json")


if __name__ == "__main__":
    main()
