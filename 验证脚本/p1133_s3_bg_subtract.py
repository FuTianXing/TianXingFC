# -*- coding: utf-8 -*-
"""第 1133 号：S3 二轮——A 回写档减行波背景重测（口径修正轮）。

承接第 1132 号 K2/K5 FAIL 的归因：φ_u 由满域行波能量主导（背景截断
伪影），修正口径 = 回写密度减行波背景，只让驻留涨落入泊松（第 1118 号
动态源减均值同款先例）。两个候选背景口径并列实测：
  甲  远场参考：ρ_ref = 探针区（r_p±2h）滑动平均密度的均值——行波纯净区
  乙  径向均值：ρ_ref = mean(ρ_avg)（全域平均，远场点数主导，近似甲）
ρ_eff = ρ_avg − ρ_ref（可负，泊松线性处理；负值 = 内边界侧行波密度的
形式修正，物理对应「均匀背景不入势」）。

判据：
  M1  背景减除后 φ 形态：峰位置在源区（r ∈ [1, 3]）且双窗口时不变
      （漂移 <10%）——伪影消除的直接证据
  M2  A 档 κ 相对漂移重测：|Δκ/κ| < 5%（超 5% 仍有未除净背景）；
      读数落回 [0.5%, 3%] 预报带则 S2 量纲预期确认，<2% 恢复上界确认
  M3  换号比（φ 反号替身）在净口径下定案：∈ [−1.5, −0.5]
  M4  漂移对 MTOT^(4/3) 标度：三档散布 <30%
  M5  t_rr 窗口稳定性（基线档双窗口）：<5%

运行：python 验证脚本/p1133_s3_bg_subtract.py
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

H = p1078.H
A_SRC = p1078.A_SRC
FAIL = []
DT = 0.01
NR = 2000
TMAX = 150.0
WIN = (100.0, 145.0)
W1, W2 = (100.0, 125.0), (125.0, 150.0)
OM = 1.0
ELL = 2
MTOTS = [0.3, 0.7, 1.0]
TAU_AVG = np.pi / OM
R_PROBE = p1078.R_PROBE
BG_MODES = ["probe", "mean"]


def solve_phi(rho_eff, r_g):
    """球对称泊松（3D 口径换算后）：M=∫ρ_eff dr'，尾积分 ∫ρ_eff/r' dr'。"""
    M = np.cumsum(rho_eff * H)
    F = np.cumsum(rho_eff / r_g * H)
    return M / r_g + (F[-1] - F)


def run(mtot, feedback=0, bg_mode="probe"):
    """复刻 p1132.run，加背景减除（bg_mode）与 φ 形态记录。"""
    p1078.MTOT = mtot
    p1078.OM = OM / 2.0
    p1078.W0 = OM
    r = (np.arange(NR) + 0.5) * H
    geo = ELL * (ELL + 1.0) / r ** 2
    a_k = (mtot / p1078.OM ** 2) ** (1.0 / 3.0)
    Aq = 2 * p1078.MU * a_k ** 2 * p1078.OM ** 2
    W = p1078.shell(r, A_SRC)
    src_amp = 8 * np.pi * Aq * W * r
    ipr = int(np.argmin(np.abs(r - R_PROBE)))
    nsteps = int(TMAX / DT)
    rho_avg = np.zeros(NR)
    phi = np.zeros(NR)
    v0 = np.zeros(NR)
    v1 = np.zeros(NR)
    rec = np.zeros(nsteps)
    P_in_t = np.zeros(nsteps)
    phi_t = np.zeros(nsteps)     # φ(源区 2.2) 时程（M1 时不变判据）
    phi_peak_r = np.nan          # 收尾峰值位置（M1 形态判据）
    for k in range(nsteps):
        tk = (k + 1) * DT
        src = src_amp * np.sin(OM * tk)
        coef = 1.0 - 2.0 * feedback * phi
        v2 = 2 * v1 - v0 + DT ** 2 * (coef * (p1078.lap5(v1, ELL) - geo * v1)
                                      + src)
        v0, v1 = v1, v2
        ut = (v2 - v0) / (2 * DT)
        ur = np.gradient(v2, H)
        rho = 0.5 * (ut ** 2 + ur ** 2 + geo * v2 ** 2)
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
    if feedback:
        jpk = int(np.argmax(phi))
        phi_peak_r = r[jpk]
    t = (np.arange(nsteps) + 1) * DT
    return dict(t=t, P_in=P_in_t, rec=rec, Aq=Aq, phi_t=phi_t,
                phi_peak_r=phi_peak_r, phi=phi)


def amp_cplx_local(t, u, win):
    msk = (t >= win[0]) & (t <= win[1])
    tt = t[msk]
    M = np.column_stack([np.cos(OM * tt), np.sin(OM * tt), np.ones_like(tt)])
    coef, *_ = np.linalg.lstsq(M, u[msk], rcond=None)
    z = coef[0] + 1j * coef[1]
    return z * np.exp(-1j * OM * R_PROBE)


def main():
    r_g = (np.arange(NR) + 0.5) * H
    print("=" * 78)
    print("第 1133 号：S3 二轮——A 回写档减行波背景重测（口径修正轮）")
    print("=" * 78)

    # ---------------- M5 基线档：t_rr 窗口稳定性 ----------------
    print("\n[M5] 基线档 t_rr 窗口稳定性（MTOT=1.0，双窗口）")
    d = run(1.0)
    pr1 = np.mean(d["P_in"][(d["t"] >= W1[0]) & (d["t"] <= W1[1])])
    pr2 = np.mean(d["P_in"][(d["t"] >= W2[0]) & (d["t"] <= W2[1])])
    dev5 = abs(pr2 / pr1 - 1.0)
    t_rr = 1.0 / pr1
    m5 = dev5 < 0.05
    print("  P_in=%.4e（窗口一）vs %.4e（窗口二），漂移 %.4f（限 0.05）"
          % (pr1, pr2, dev5))
    print("  t_rr=%.1f（E_scale=MTOT 保守口径）" % t_rr)
    print("  [M5] %s" % ("PASS" if m5 else "FAIL"))
    if not m5:
        FAIL.append("M5")

    # ---------------- M1/M2/M3/M4：背景减除档 ----------------
    results = {}
    for bg in BG_MODES:
        print("\n[口径%s] A 回写档重测（背景参考=%s）"
              % ("甲" if bg == "probe" else "乙",
                 "探针区" if bg == "probe" else "径向均值"))
        rows = {}
        for mtot in MTOTS:
            db = run(mtot)
            za = amp_cplx_local(db["t"], db["rec"], WIN)
            Q = 8 * np.pi * db["Aq"] * 4 * np.pi * np.sum(
                p1078.shell(r_g, A_SRC) * r_g ** 4 * H)
            kap_b = abs(za) / (2 * OM ** 2 * Q)
            da = run(mtot, feedback=+1, bg_mode=bg)
            za2 = amp_cplx_local(da["t"], da["rec"], WIN)
            kap_a = abs(za2) / (2 * OM ** 2 * Q)
            dev = abs(kap_a / kap_b - 1.0)
            ph1 = np.mean(da["phi_t"][(da["t"] >= W1[0]) & (da["t"] <= W1[1])])
            ph2 = np.mean(da["phi_t"][(da["t"] >= W2[0]) & (da["t"] <= W2[1])])
            phdev = abs(ph2 / ph1 - 1.0)
            rows[mtot] = (kap_b, kap_a, dev, da["phi_peak_r"], phdev)
            print("  MTOT=%.1f: κ=%.6f→%.6f 漂移=%.4f%% | φ峰@r=%.2f "
                  "φ(源区)时变=%.4f" % (mtot, kap_b, kap_a, dev * 100,
                                        da["phi_peak_r"], phdev))
        dm = run(1.0, feedback=-1, bg_mode=bg)
        zm = amp_cplx_local(dm["t"], dm["rec"], WIN)
        Q1 = 8 * np.pi * dm["Aq"] * 4 * np.pi * np.sum(
            p1078.shell(r_g, A_SRC) * r_g ** 4 * H)
        kap_m = abs(zm) / (2 * OM ** 2 * Q1)
        dev_m = abs(kap_m / rows[1.0][0] - 1.0)
        rsign = -dev_m / rows[1.0][2] if rows[1.0][2] > 0 else 0.0
        print("  反号档漂移=%.4f%%  换号比=%.2f" % (dev_m * 100, rsign))
        results[bg] = dict(rows=rows, rsign=rsign)

    # 判据（主口径甲；口径乙作不确定度登记）
    res = results["probe"]
    devs = np.array([res["rows"][m][2] for m in MTOTS])
    ms = np.array(MTOTS, dtype=float)

    print("\n[M1] φ 形态检验（伪影消除证据，口径甲）")
    peak_in = all(1.0 <= res["rows"][m][3] <= 3.0 for m in MTOTS)
    steady = all(res["rows"][m][4] < 0.10 for m in MTOTS)
    m1 = peak_in and steady
    print("  峰位置三档均在源区 [1,3]：%s；φ(源区)双窗口时变 <10%%：%s"
          % (peak_in, steady))
    print("  [M1] %s" % ("PASS" if m1 else "FAIL"))
    if not m1:
        FAIL.append("M1")

    print("\n[M2] A 档 κ 漂移重测（MTOT=1，上界线 5%%、预报带 [0.5%%,3%%]）")
    dev1 = res["rows"][1.0][2]
    inband = 0.005 <= dev1 <= 0.03
    m2 = dev1 < 0.05
    print("  漂移 %.4f%%（1132 号伪影档 17.55%%）——预报带内：%s"
          % (dev1 * 100, inband))
    print("  [M2] %s%s" % ("PASS" if m2 else "FAIL",
                           "（且 S2 量纲预期确认）" if inband else ""))
    if not m2:
        FAIL.append("M2")

    print("\n[M3] 换号比（净口径）∈ [−1.5, −0.5]")
    m3 = -1.5 <= res["rsign"] <= -0.5
    print("  换号比 %.2f" % res["rsign"])
    print("  [M3] %s" % ("PASS" if m3 else "FAIL"))
    if not m3:
        FAIL.append("M3")

    print("\n[M4] 漂移对 MTOT^(4/3) 标度（散布 <0.30）")
    sc = devs / ms ** (4.0 / 3.0)
    d4 = max(sc) / min(sc) - 1.0 if min(sc) > 0 else float("inf")
    m4 = d4 < 0.30
    for m, dv, s in zip(MTOTS, devs, sc):
        print("  MTOT=%.1f: 漂移=%.4f%%  /MTOT^(4/3)=%.4f" % (m, dv * 100, s))
    print("  散布 %.4f" % d4)
    print("  [M4] %s" % ("PASS" if m4 else "FAIL"))
    if not m4:
        FAIL.append("M4")

    print("\n[口径乙登记] 主读数对口径甲/乙的稳定度")
    dev1b = results["mean"]["rows"][1.0][2]
    print("  MTOT=1 漂移：甲 %.4f%% vs 乙 %.4f%%（口径不确定度 %.2f%%）"
          % (dev1 * 100, dev1b * 100, abs(dev1b - dev1) * 100))

    print("\n判据 %d/5" % (5 - len(FAIL))
          + ("，FAIL: %s" % FAIL if FAIL else ""))
    if FAIL:
        sys.exit(1)
    print("第 1133 号：检验执行完成。")


if __name__ == "__main__":
    main()
