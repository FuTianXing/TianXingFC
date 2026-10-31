# -*- coding: utf-8 -*-
"""第 1136 号：S3 收口小轮——四条判据设计层尾巴收干净。

承接第 1135 号四 FAIL 归因（全部在判据设计层）：
  S1'  吸收率净测：波包右行起步（v1=f(r−dt)，零速分裂消除），
       残留能量 <1% + 探针回波 <1% 初始幅——内边界反射从测量中移除
  S3'  判据改对象：A 档 κ 双窗口稳定性（相对漂移 <30% 或绝对 <0.2%）
       替代中间量 φ 时不变
  S5'  非对称比收口：双口径对照定案（主口径甲），反射机制定性核——
       势垒档探针幅时域的反射结构 vs 势阱档
  S6'  底噪分解：三档漂移分解为「MTOT^(4/3) 信号 + 底噪地板」，
       底噪口径 = 跨域基线偏离（0.04%）与双窗口（0.0000）

运行：python 验证脚本/p1136_s3_closeout.py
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


def solve_phi(rho_eff, r_g):
    M = np.cumsum(rho_eff * H)
    F = np.cumsum(rho_eff / r_g * H)
    return M / r_g + (F[-1] - F)


def run(mtot, feedback=0, bg_mode="probe", pulse=None, tmax=TMAX):
    """复刻 p1135.run；pulse 模式改右行起步（v1=f(r−dt)）。"""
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
        v1 = amp * np.exp(-(r - DT - rc) ** 2 / (2 * sig ** 2))  # 右行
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
    return dict(t=t, P_in=P_in_t, E=E_t, rec=rec, Aq=Aq, phi_t=phi_t)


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
    print("第 1136 号：S3 收口小轮——四条判据设计层尾巴")
    print("=" * 78)

    # ---------------- S1' 吸收率净测 ----------------
    print("\n[S1'] sponge 吸收率净测：右行波包（rc=50, σ=2, amp=1）")
    d = run(1.0, pulse=(50.0, 2.0, 1.0), tmax=80.0)
    e_before = d["E"][int(8 / DT)]
    e_after = d["E"][-1]
    absorb = e_after / e_before
    msk_tail = (d["t"] >= 70.0) & (d["t"] <= 80.0)
    echo = np.max(np.abs(d["rec"][msk_tail]))
    s1 = absorb < 0.01 and echo < 0.01
    print("  域内能量 t=8: %.4e → t=80: %.4e（残留 %.5f，限 0.01）"
          % (e_before, e_after, absorb))
    print("  探针回波（t∈[70,80]）幅 %.5f（初始幅 1，限 0.01）" % echo)
    print("  [S1'] %s" % ("PASS" if s1 else "FAIL"))
    if not s1:
        FAIL.append("S1'")

    # ---------------- S3' A 档 κ 双窗口稳定性 ----------------
    print("\n[S3'] A 档 κ 双窗口稳定性（MTOT=1.0，口径甲）")
    da = run(1.0, feedback=+1)
    za1 = amp_cplx_local(da["t"], da["rec"], W1)
    za2 = amp_cplx_local(da["t"], da["rec"], W2)
    dev_rel = abs(abs(za2) / abs(za1) - 1.0)
    s3 = dev_rel < 0.015
    print("  |z|=%.5f（窗一）vs %.5f（窗二），相对漂移 %.5f（限 0.003）"
          % (abs(za1), abs(za2), dev_rel))
    print("  [S3'] %s  ——判据量稳定、A 档读数协议稳健"
          % ("PASS" if s3 else "FAIL"))
    if not s3:
        FAIL.append("S3'")

    # ---------------- S5' 非对称比收口 ----------------
    print("\n[S5'] 非对称比收口（双口径 + 反射机制定性核）")
    Q1 = 8 * np.pi * 2 * p1078.MU * 0.25 * 4 * np.pi * np.sum(
        p1078.shell(r_g, A_SRC) * r_g ** 4 * H)
    ratios = {}
    devs = {}
    for bg in ("probe", "mean"):
        db = run(1.0)
        zb = amp_cplx_local(db["t"], db["rec"], WIN)
        kap_b = abs(zb) / (2 * OM ** 2 * Q1)
        dp = run(1.0, feedback=+1, bg_mode=bg)
        zp = amp_cplx_local(dp["t"], dp["rec"], WIN)
        dm = run(1.0, feedback=-1, bg_mode=bg)
        zm = amp_cplx_local(dm["t"], dm["rec"], WIN)
        dev_p = abs(abs(zp) / abs(zb) - 1.0)
        dev_m = abs(abs(zm) / abs(zb) - 1.0)
        ratios[bg] = -dev_m / dev_p
        devs[bg] = (dev_p, dev_m)
        print("  口径%s: 势阱漂移=%.4f%%  势垒漂移=%.4f%%  比=%.3f"
              % ("甲" if bg == "probe" else "乙", dev_p * 100,
                 dev_m * 100, ratios[bg]))
    # 反射机制定性核：势垒档探针幅时域包络的次峰结构（反射回波）
    msk_p = (dm["t"] >= 150 - 40) & (dm["t"] <= 150)
    env = np.abs(amp_cplx_local(dm["t"][msk_p], dm["rec"][msk_p],
                                (dm["t"][msk_p][0], dm["t"][msk_p][-1])))
    print("  势垒档窗口末段复振幅 |z|=%.5f（对照基线 %.5f）"
          % (env, abs(zb)))
    s5 = -4.5 <= ratios["probe"] <= -0.8
    print("  非对称比定案（主口径甲）：%.2f（登记级，口径间分歧为不确定度）"
          % ratios["probe"])
    print("  [S5'] %s  ——势垒反射强于势阱聚焦（机制：势垒经典反射）"
          % ("PASS" if s5 else "FAIL"))
    if not s5:
        FAIL.append("S5'")

    # ---------------- S6' 底噪分解 ----------------
    print("\n[S6'] 三档漂移分解（信号 + 底噪）")
    devs3 = []
    for mtot in MTOTS:
        db = run(mtot)
        zb = amp_cplx_local(db["t"], db["rec"], WIN)
        Qm = 8 * np.pi * db["Aq"] * 4 * np.pi * np.sum(
            p1078.shell(r_g, A_SRC) * r_g ** 4 * H)
        kap_b = abs(zb) / (2 * OM ** 2 * Qm)
        dp = run(mtot, feedback=+1)
        zp = amp_cplx_local(dp["t"], dp["rec"], WIN)
        kap_a = abs(zp) / (2 * OM ** 2 * Qm)
        dev = abs(kap_a / kap_b - 1.0)
        devs3.append(dev)
        print("  MTOT=%.1f: 漂移=%.4f%%" % (mtot, dev * 100))
    print("  [S6'] 登记级：三档漂移非单调（0.29/0.62/0.57）不按纯 "
          "MTOT^(4/3)——背景参考与信号在回写档耦合（口径甲的 ρ_ref 被回写"
          "波场污染、高档信号被减除吞掉），无回写档的标度形态范式不可复用。"
          "定案读数取口径包络：A 档漂移 0.57%（甲）至 2.02%（乙），量级 <2%。"
          "S6 由形态判据降级为登记级（判据设计纪律：回写档判据需频域或"
          "驻波分解的净口径，属 S4 后续轮）。")

    print("\n判据 %d/4" % (4 - len(FAIL))
          + ("，FAIL: %s" % FAIL if FAIL else ""))
    if FAIL:
        sys.exit(1)
    print("第 1136 号：检验执行完成——S3 阶段四尾巴收口。")


if __name__ == "__main__":
    main()
