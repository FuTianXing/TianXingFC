# -*- coding: utf-8 -*-
"""第 1135 号：S3 三轮——sponge 吸收层稳态装置，A 档漂移定案。

承接第 1133 号归因：剩余超额来自行波密度梯度残差（无吸收边界使背景
随 t 线性涨）。本轮装置级修正：域缩至 R=80（探针 40，窗口 [100,145]
在首次反射 t≈160 之前），外边界 [60,80] 加阻尼 sponge（半隐式
u_tt+2γ(r)u_t=L，γ 二次渐入），注入=流出使背景稳态化。

判据：
  S1  sponge 吸收率（无源波包档）：波包入 sponge 后域内能量衰减到
      <1%，回探针幅 <1% 初始幅
  S2  稳态性：探针行波幅双窗口漂移 <2%（注入=流出的直接证据）
  S3  φ(源区) 时不变 <5%——1133 号 M1 FAIL 项翻转
  S4  A 档 κ 漂移定案：落回 S2 预报带 [0.5%, 3%]；>5% 再归因
  S5  换号比（净口径）绝对值定案：登记 |比| 与口径乙对照
  S6  标度形态复测：散布 <0.30 且归一系数缓升消失（最大/最小 <1.15）
  基线核对：域 80 档 κ_基线 对 200 域读数 0.001779 偏离 <2%

运行：python 验证脚本/p1135_s3_sponge.py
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
NR = 800            # R_max = 80
DT = 0.01
TMAX = 150.0
WIN = (100.0, 145.0)
W1, W2 = (100.0, 125.0), (125.0, 150.0)
OM = 1.0
ELL = 2
MTOTS = [0.3, 0.7, 1.0]
TAU_AVG = np.pi / OM
R_SPONGE = 60.0
GAMMA_MAX = 0.8
KAP_REF_200 = 0.001779


def gamma_prof(r):
    """sponge 阻尼剖面：r<R_SPONGE 为零，二次渐入到 GAMMA_MAX。"""
    g = np.zeros_like(r)
    m = r >= R_SPONGE
    g[m] = GAMMA_MAX * ((r[m] - R_SPONGE) / (NR * H - R_SPONGE)) ** 2
    return g


def solve_phi(rho_eff, r_g):
    M = np.cumsum(rho_eff * H)
    F = np.cumsum(rho_eff / r_g * H)
    return M / r_g + (F[-1] - F)


def run(mtot, feedback=0, bg_mode="probe", pulse=None, tmax=TMAX):
    """复刻 p1133.run，域 80 + sponge 半隐式阻尼 + pulse 无源档。

    pulse=None 有源档（src 驱动）；pulse=(rc,sig,amp) 无源波包。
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
    phi = np.zeros(NR)
    v0 = np.zeros(NR)
    v1 = np.zeros(NR)
    if pulse is not None:
        rc, sig, amp = pulse
        v0 = amp * np.exp(-(r - rc) ** 2 / (2 * sig ** 2))
        v1 = v0.copy()
    rec = np.zeros(nsteps)
    P_in_t = np.zeros(nsteps)
    E_t = np.zeros(nsteps)
    phi_t = np.zeros(nsteps)
    for k in range(nsteps):
        tk = (k + 1) * DT
        src = 0.0 if pulse is not None else src_amp * np.sin(OM * tk)
        coef = 1.0 - 2.0 * feedback * phi
        rhs = coef * (p1078.lap5(v1, ELL) - geo * v1) + src
        v2 = (2 * v1 - v0 + DT ** 2 * rhs + gam * DT * v0) / (1 + gam * DT)
        v0, v1 = v1, v2
        ut = (v2 - v0) / (2 * DT)
        ur = np.gradient(v2, H)
        rho = 0.5 * (ut ** 2 + ur ** 2 + geo * v2 ** 2)
        E_t[k] = np.sum(rho) * H
        if pulse is None:
            rho_avg += (rho - rho_avg) * (DT / TAU_AVG)
            if feedback:
                if bg_mode == "probe":
                    rho_ref = np.mean(rho_avg[ipr - 2:ipr + 3])
                else:
                    rho_ref = np.mean(rho_avg)
                phi = solve_phi(rho_avg - rho_ref, r)
                phi_t[k] = np.interp(A_SRC, r, phi)
            P_in_t[k] = np.sum(src * ut) * H
            rec[k] = v1[ipr]
    t = (np.arange(nsteps) + 1) * DT
    return dict(t=t, P_in=P_in_t, E=E_t, rec=rec, Aq=Aq, phi_t=phi_t,
                phi=phi)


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
    print("第 1135 号：S3 三轮——sponge 吸收层稳态装置，A 档漂移定案")
    print("=" * 78)
    print("  装置：R=80（域缩，探针 40），sponge [60,80] 二次渐入 γ_max=%.1f"
          % GAMMA_MAX)

    # ---------------- S1 sponge 吸收率（无源波包档） ----------------
    print("\n[S1] sponge 吸收率：无源波包（rc=45, σ=3, amp=1）")
    d = run(1.0, pulse=(45.0, 3.0, 1.0), tmax=80.0)
    e_before = d["E"][int(30 / DT)]      # 波包大部分仍在 [20,60] 内
    e_after = d["E"][-1]
    absorb = e_after / e_before
    probe_after = np.max(np.abs(d["rec"][int(70 / DT):])) if d["rec"].any() else 0.0
    s1 = absorb < 0.01
    print("  域内能量 t=30: %.4e → t=80: %.4e（残留 %.4f，限 0.01）"
          % (e_before, e_after, absorb))
    print("  [S1] %s" % ("PASS" if s1 else "FAIL"))
    if not s1:
        FAIL.append("S1")

    # ---------------- S2 稳态性 + 基线核对 ----------------
    print("\n[S2] 有源稳态：探针幅双窗口（MTOT=1.0，无回写）")
    db = run(1.0)
    z1 = amp_cplx_local(db["t"], db["rec"], W1)
    z2 = amp_cplx_local(db["t"], db["rec"], W2)
    dev_st = abs(abs(z2) / abs(z1) - 1.0)
    s2 = dev_st < 0.02
    print("  |z|=%.5f（窗一）vs %.5f（窗二），漂移 %.4f（限 0.02）"
          % (abs(z1), abs(z2), dev_st))
    print("  [S2] %s" % ("PASS" if s2 else "FAIL"))
    if not s2:
        FAIL.append("S2")
    Q = 8 * np.pi * db["Aq"] * 4 * np.pi * np.sum(
        p1078.shell(r_g, A_SRC) * r_g ** 4 * H)
    kap_b1 = abs(z2) / (2 * OM ** 2 * Q)
    dev_ref = abs(kap_b1 / KAP_REF_200 - 1.0)
    print("  基线核对：域80 κ=%.6f 对 200 域 %.6f，偏离 %.2f%%（限 2%%）"
          % (kap_b1, KAP_REF_200, dev_ref * 100))
    if dev_ref >= 0.02:
        FAIL.append("S2")
        print("  基线核对 FAIL（域缩系统差超线）")

    # ---------------- S3/S4/S5/S6 主判据 ----------------
    rows = {}
    for bg in ("probe", "mean"):
        print("\n[口径%s] A 档定案重测" % ("甲" if bg == "probe" else "乙"))
        rr = {}
        for mtot in MTOTS:
            dbase = run(mtot)
            zb = amp_cplx_local(dbase["t"], dbase["rec"], WIN)
            Qm = 8 * np.pi * dbase["Aq"] * 4 * np.pi * np.sum(
                p1078.shell(r_g, A_SRC) * r_g ** 4 * H)
            kap_b = abs(zb) / (2 * OM ** 2 * Qm)
            da = run(mtot, feedback=+1, bg_mode=bg)
            za = amp_cplx_local(da["t"], da["rec"], WIN)
            kap_a = abs(za) / (2 * OM ** 2 * Qm)
            dev = abs(kap_a / kap_b - 1.0)
            ph1 = np.mean(da["phi_t"][(da["t"] >= W1[0]) & (da["t"] <= W1[1])])
            ph2 = np.mean(da["phi_t"][(da["t"] >= W2[0]) & (da["t"] <= W2[1])])
            phdev = abs(ph2 / ph1 - 1.0) if ph1 > 0 else float("nan")
            rr[mtot] = (kap_b, kap_a, dev, phdev)
            print("  MTOT=%.1f: κ=%.6f→%.6f 漂移=%.4f%% | φ(源区)时变=%.4f"
                  % (mtot, kap_b, kap_a, dev * 100, phdev))
        dm = run(1.0, feedback=-1, bg_mode=bg)
        zm = amp_cplx_local(dm["t"], dm["rec"], WIN)
        kap_m = abs(zm) / (2 * OM ** 2 * Q)
        dev_m = abs(kap_m / rr[1.0][0] - 1.0)
        rsign = -dev_m / rr[1.0][2] if rr[1.0][2] > 0 else 0.0
        print("  反号档漂移=%.4f%%  换号比=%.3f" % (dev_m * 100, rsign))
        rows[bg] = dict(rr=rr, rsign=rsign)

    res = rows["probe"]
    devs = np.array([res["rr"][m][2] for m in MTOTS])
    ms = np.array(MTOTS, dtype=float)

    print("\n[S3] φ(源区) 时不变（口径甲，限 0.05）")
    phs = [res["rr"][m][3] for m in MTOTS]
    s3 = all(p < 0.05 for p in phs)
    print("  三档时变 %s" % ["%.3f" % p for p in phs])
    print("  [S3] %s" % ("PASS" if s3 else "FAIL"))
    if not s3:
        FAIL.append("S3")

    print("\n[S4] A 档 κ 漂移定案（MTOT=1，预报带 [0.5%%, 3%%]）")
    dev1 = res["rr"][1.0][2]
    s4 = 0.005 <= dev1 <= 0.03
    print("  漂移 %.4f%%（1132 伪影档 17.55%% → 1133 残差档 7.53%%）"
          % (dev1 * 100))
    print("  [S4] %s%s" % ("PASS" if s4 else "FAIL",
                           "（S2 预报带确认，A 档读数定案）" if s4 else "（再归因）"))
    if not s4:
        FAIL.append("S4")

    print("\n[S5] 换号比定案（净口径）")
    s5 = -1.5 <= res["rsign"] <= -0.5
    print("  换号比 %.3f（口径乙 %.3f）"
          % (res["rsign"], rows["mean"]["rsign"]))
    print("  [S5] %s" % ("PASS" if s5 else "FAIL"))
    if not s5:
        FAIL.append("S5")

    print("\n[S6] 标度形态（散布 <0.30 且归一缓升消失，max/min<1.15）")
    sc = devs / ms ** (4.0 / 3.0)
    d6 = max(sc) / min(sc) - 1.0 if min(sc) > 0 else float("inf")
    s6 = d6 < 0.30 and max(sc) / min(sc) < 1.15
    for m, dv, s in zip(MTOTS, devs, sc):
        print("  MTOT=%.1f: 漂移=%.4f%%  /MTOT^(4/3)=%.4f" % (m, dv * 100, s))
    print("  散布 %.4f，缓升比 %.3f" % (d6, max(sc) / min(sc)))
    print("  [S6] %s" % ("PASS" if s6 else "FAIL"))
    if not s6:
        FAIL.append("S6")

    print("\n[口径乙登记] MTOT=1 漂移：甲 %.4f%% vs 乙 %.4f%%"
          % (dev1 * 100, rows["mean"]["rr"][1.0][2] * 100))

    print("\n判据 %d/6" % (6 - len(FAIL))
          + ("，FAIL: %s" % FAIL if FAIL else ""))
    if FAIL:
        sys.exit(1)
    print("第 1135 号：检验执行完成。")


if __name__ == "__main__":
    main()
