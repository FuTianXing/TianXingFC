# -*- coding: utf-8 -*-
"""第 1141 号：净口径轮——局域密度形式对照（回写实现的规范问题）。

承接第 1136 号 S6' 的口径耦合发现。深化诊断：势形式（泊松回写）的势
零点是规范自由度——口径甲（探针区参考）与口径乙（径向均值）之分歧即
规范差（1135 号 0.57% 对 2.02%）。本轮补第三点：**局域密度形式**，
零自由参数——

    δc²/c² = −ρ_u^3D(r) / ρ_src^3D = −ρ_1D(r)·a_src³ / (3·MTOT·r²)

（两个 3D 密度之比，G=1 装置单位；无泊松、无背景参考、严格局域）。
三点（势甲/势乙/局域）定回写强度区间；局域形式的标度律天然是
η_loc 的 MTOT^(1/3)（ρ_1D∝MTOT^{4/3} 除以源密度 MTOT）。

判据：
  N1  局域形式漂移按 MTOT^(1/3) 标度（三档散布 <0.30）——口径耦合
      的翻案检验（1136 号 S6' 非单调的对照）
  N2  局域形式 MTOT=1 档漂移 ∈ [0.3%, 3%]（与势形式包络相容）
  N3  局域形式非对称比（口径唯一）登记，对照势形式 −4.07/−1.05
  N4  恒真替身：漏 r² 换算的 1D 密度误用（全域常数偏移）显著变形
  N5  局域 A 档 κ 双窗口稳定 <1.5%（协议）

运行：python 验证脚本/p1141_local_form.py
确定性（无随机数）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import importlib.util

spec = importlib.util.spec_from_file_location(
    "p1078", "验证脚本/p1078_inner_boundary_5pt.py")
p1078 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p1078)

A_SRC = p1078.A_SRC
FAIL = []
H = 0.1
NR = 800
DT = 0.01
TMAX = 150.0
WIN = (100.0, 145.0)
W1, W2 = (100.0, 125.0), (125.0, 150.0)
OM = 1.0
ELL = 2
MTOTS = [0.3, 0.7, 1.0]
TAU_AVG = np.pi / OM
R_SPONGE = 60.0
GAMMA_MAX = 0.5


def gamma_prof(r):
    g = np.zeros_like(r)
    m = r >= R_SPONGE
    g[m] = GAMMA_MAX * ((r[m] - R_SPONGE) / (NR * H - R_SPONGE)) ** 2
    return g


def run(mtot, feedback=0, form="local", tmax=TMAX):
    """局域密度形式（form='local'）回写；feedback=±1 正/反号。

    local: coef = 1 − feedback · ρ_1D(r)·a_src³/(3·MTOT·r²)（零自由参数）
    """
    p1078.MTOT = mtot
    p1078.OM = OM / 2.0
    p1078.W0 = OM
    r = (np.arange(NR) + 0.5) * H
    geo = ELL * (ELL + 1.0) / r ** 2
    gam = gamma_prof(r)
    a_k = (mtot / p1078.OM ** 2) ** (1.0 / 3.0)
    Aq = 2 * p1078.MU * a_k ** 2 * p1078.OM ** 2
    W = p1078.shell(r, A_SRC)
    src_amp = 8 * np.pi * Aq * W * r
    ipr = int(np.argmin(np.abs(r - p1078.R_PROBE)))
    nsteps = int(tmax / DT)
    rho_avg = np.zeros(NR)
    v0 = np.zeros(NR)
    v1 = np.zeros(NR)
    rec = np.zeros(nsteps)
    P_in_t = np.zeros(nsteps)
    for k in range(nsteps):
        tk = (k + 1) * DT
        src = src_amp * np.sin(OM * tk)
        if feedback:
            rho3d_ratio = rho_avg * A_SRC ** 3 / (3.0 * mtot * r ** 2)
            coef = 1.0 - feedback * rho3d_ratio
        else:
            coef = 1.0
        rhs = coef * (p1078.lap5(v1, ELL) - geo * v1) + src
        v2 = (2 * v1 - v0 + DT ** 2 * rhs + gam * DT * v0) / (1 + gam * DT)
        v0, v1 = v1, v2
        ut = (v2 - v0) / (2 * DT)
        ur = np.gradient(v2, H)
        rho = 0.5 * (ut ** 2 + ur ** 2 + geo * v2 ** 2)
        rho_avg += (rho - rho_avg) * (DT / TAU_AVG)
        P_in_t[k] = np.sum(src * ut) * H
        rec[k] = v1[ipr]
    t = (np.arange(nsteps) + 1) * DT
    return dict(t=t, P_in=P_in_t, rec=rec, Aq=Aq)


def amp_cplx_local(t, u, win):
    msk = (t >= win[0]) & (t <= win[1])
    tt = t[msk]
    M = np.column_stack([np.cos(OM * tt), np.sin(OM * tt), np.ones_like(tt)])
    coef, *_ = np.linalg.lstsq(M, u[msk], rcond=None)
    z = coef[0] + 1j * coef[1]
    return z * np.exp(-1j * OM * p1078.R_PROBE)


def main():
    r_g = (np.arange(NR) + 0.5) * H
    print("=" * 78)
    print("第 1141 号：净口径轮——局域密度形式对照（回写实现的规范问题）")
    print("=" * 78)
    print("  形式：δc²/c² = −ρ_1D·a_src³/(3·MTOT·r²)（零自由参数，G=1）")

    # ---------------- 主扫：局域形式三档 ----------------
    print("\n[N1/N2] 局域形式三档漂移与标度")
    devs = []
    for mtot in MTOTS:
        db = run(mtot)
        zb = amp_cplx_local(db["t"], db["rec"], WIN)
        Q = 8 * np.pi * db["Aq"] * 4 * np.pi * np.sum(
            p1078.shell(r_g, A_SRC) * r_g ** 4 * H)
        kap_b = abs(zb) / (2 * OM ** 2 * Q)
        dp = run(mtot, feedback=+1)
        zp = amp_cplx_local(dp["t"], dp["rec"], WIN)
        kap_a = abs(zp) / (2 * OM ** 2 * Q)
        dev = abs(kap_a / kap_b - 1.0)
        devs.append(dev)
        print("  MTOT=%.1f: κ=%.6f→%.6f  漂移=%.4f%%"
              % (mtot, kap_b, kap_a, dev * 100))
    ms = np.array(MTOTS, dtype=float)
    sc = np.array(devs) / ms ** (1.0 / 3.0)
    d1 = max(sc) / min(sc) - 1.0 if min(sc) > 0 else float("inf")
    n1 = d1 < 0.30
    for m, dv, s in zip(MTOTS, devs, sc):
        print("  MTOT=%.1f: /MTOT^(1/3)=%.4f" % (m, s))
    print("  标度散布 %.4f（限 0.30）" % d1)
    print("  [N1] %s  ——局域形式标度干净（对照势形式非单调）"
          % ("PASS" if n1 else "FAIL"))
    if not n1:
        FAIL.append("N1")
    dev1 = devs[-1]
    n2 = 0.003 <= dev1 <= 0.03
    print("  MTOT=1 漂移 %.4f%%（带 [0.3%%, 3%%]；势形式包络 0.57%%–2.02%%）"
          % (dev1 * 100))
    print("  [N2] %s" % ("PASS" if n2 else "FAIL"))
    if not n2:
        FAIL.append("N2")

    # ---------------- N3 非对称比（口径唯一） ----------------
    print("\n[N3] 局域形式非对称比（口径唯一）")
    db = run(1.0)
    zb = amp_cplx_local(db["t"], db["rec"], WIN)
    Q = 8 * np.pi * db["Aq"] * 4 * np.pi * np.sum(
        p1078.shell(r_g, A_SRC) * r_g ** 4 * H)
    kap_b = abs(zb) / (2 * OM ** 2 * Q)
    dp = run(1.0, feedback=+1)
    zp = amp_cplx_local(dp["t"], dp["rec"], WIN)
    dm = run(1.0, feedback=-1)
    zm = amp_cplx_local(dm["t"], dm["rec"], WIN)
    dev_p = abs(abs(zp) / abs(zb) - 1.0)
    dev_m = abs(abs(zm) / abs(zb) - 1.0)
    rsign = -dev_m / dev_p if dev_p > 0 else 0.0
    print("  势阱漂移=%.4f%%  势垒漂移=%.4f%%  比=%.3f"
          % (dev_p * 100, dev_m * 100, rsign))
    print("  对照势形式：−4.07（甲）/−1.05（乙）——局域值落在两势值之间为相容")
    n3 = -4.5 <= rsign <= -0.8
    print("  [N3] %s  非对称比三点定案（局域/势甲/势乙）"
          % ("PASS" if n3 else "FAIL"))
    if not n3:
        FAIL.append("N3")

    # ---------------- N4 恒真替身：漏 r² 的 1D 误用 ----------------
    print("\n[N4] 恒真替身：1D 密度误用（漏 r² 换算，全域常数偏移）")
    dg = run(1.0, feedback=+1)
    # 重跑替换 coef：手动构造（全域 ρ_1D·a³/(3MTOT)，无 r²）
    p1078.MTOT = 1.0
    p1078.OM = 0.5
    p1078.W0 = 1.0
    r = r_g
    geo = ELL * (ELL + 1.0) / r ** 2
    gam = gamma_prof(r)
    a_k = (1.0 / 0.25) ** (1.0 / 3.0)
    Aq = 2 * p1078.MU * a_k ** 2 * 0.25
    W = p1078.shell(r, A_SRC)
    src_amp = 8 * np.pi * Aq * W * r
    rho_avg = np.zeros(NR)
    v0 = np.zeros(NR)
    v1 = np.zeros(NR)
    rec = np.zeros(int(TMAX / DT))
    for k in range(int(TMAX / DT)):
        tk = (k + 1) * DT
        src = src_amp * np.sin(OM * tk)
        coef = 1.0 - rho_avg * A_SRC ** 3 / (3.0 * 1.0)  # 无 r²——替身
        rhs = coef * (p1078.lap5(v1, ELL) - geo * v1) + src
        v2 = (2 * v1 - v0 + DT ** 2 * rhs + gam * DT * v0) / (1 + gam * DT)
        v0, v1 = v1, v2
        ut = (v2 - v0) / (2 * DT)
        rho = 0.5 * (ut ** 2 + ur_calc(v2, H) ** 2 + geo * v2 ** 2)
        rho_avg += (rho - rho_avg) * (DT / TAU_AVG)
        rec[k] = v1[p1078.R_PROBE and int(np.argmin(np.abs(r - 40.0)))]
    z4 = amp_cplx_local((np.arange(len(rec)) + 1) * DT, rec, WIN)
    kap4 = abs(z4) / (2 * OM ** 2 * Q)
    dev4 = abs(kap4 / kap_b - 1.0)
    ratio4 = dev4 / dev_p if dev_p > 0 else 0.0
    n4 = ratio4 > 2.0 or abs(dev4 - dev_p) > 0.01
    print("  替身漂移=%.4f%%  对正读数 %.4f%%  比=%.2f（替身显著变形即过）"
          % (dev4 * 100, dev_p * 100, ratio4))
    print("  [N4] %s  ——N1 的换算内容非恒真" % ("PASS" if n4 else "FAIL"))
    if not n4:
        FAIL.append("N4")

    # ---------------- N5 协议稳定 ----------------
    print("\n[N5] 局域 A 档 κ 双窗口稳定（限 1.5%）")
    za1 = amp_cplx_local(dp["t"], dp["rec"], W1)
    za2 = amp_cplx_local(dp["t"], dp["rec"], W2)
    dev_st = abs(abs(za2) / abs(za1) - 1.0)
    n5 = dev_st < 0.015
    print("  相对漂移 %.5f" % dev_st)
    print("  [N5] %s" % ("PASS" if n5 else "FAIL"))
    if not n5:
        FAIL.append("N5")

    print("\n判据 %d/5" % (5 - len(FAIL))
          + ("，FAIL: %s" % FAIL if FAIL else ""))
    if FAIL:
        sys.exit(1)
    print("第 1141 号：检验执行完成——回写强度三点区间定案。")


def ur_calc(v, h):
    return np.gradient(v, h)


if __name__ == "__main__":
    main()
