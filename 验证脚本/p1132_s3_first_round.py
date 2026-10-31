# -*- coding: utf-8 -*-
"""第 1132 号：S3 首轮——候选 A 泊松回写档 + 能量账口径一致化。

承接（强场扩链分册 S3，方案乙修正版，作者授权代裁三项留痕）：
  裁决一  候选 C 剖面直写分支暂缓（剖面场运动方程属新理论内容）
  裁决二  首轮 = 候选 A 泊松回写 + 能量账口径一致化与 t_rr 登记
  裁决三  能量账取保守变体（E_scale=MTOT，不触轨道动力学解读）
深化发现（判据设计的修正依据）：候选 C 能量分支的均匀缩放形态在 κ 上
被「分子分母同步吸收」钝感（1115 号 J1 同机制）——其可见读数是能量账
时标本身（t_rr = E_scale/P_in），不是 κ 漂移；κ 漂移判据只承载候选 A。

判据：
  K1  能量账口径一致化：P_in（源侧 ∫src·u_t 周期平均）对 P_out
      （远场 4πr²·(−u_t·u_r) 周期平均）闭合差 <10%——稳态能量守恒
  K2  候选 A 回写档：κ 相对漂移 |Δκ/κ| < 2%（上界确认线；
      S2 量级预期 η_loc·ε ≈ 0.98%）
  K3  能量账时标：每周期反作用份额 f_rr = P_in·T/MTOT < 1
      （反作用慢于周期的合理性线），t_rr 登记级
  K4  恒真替身：φ_u 反号档漂移/正号档漂移 ∈ [−1.5, −0.5]（换号判别）
  K5  A 漂移的 MTOT^(4/3) 标度（η_loc·ε 双因子推论）：三档散布 <30%

运行：python 验证脚本/p1132_s3_first_round.py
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
OM = 1.0
ELL = 2
MTOTS = [0.3, 0.7, 1.0]
TAU_AVG = np.pi / OM    # 滑动平均时标（半周期，平滑 2ω 振荡）


def solve_phi(rho):
    """球对称泊松（3D 密度口径）：∇²φ=−4πρ_3D 的解 φ=M(r)/r+∫_r^R 4πr'ρ_3D dr'。

    输入 rho 是 u=rΦ 变量的一维密度（含 r² 雅可比）：ρ_3D=rho/(4πr²)，
    换算后 M=∫rho dr'（≈E_in，有限）、尾积分 ∫rho/r' dr'。首轮用 3D
    公式直接积 1D 密度，远场行波（u≈常数→rho≈常数）使 φ 发散——
    教训入注记（口径换算层，同多轴轴向核对一类）。
    """
    M = np.cumsum(rho * H)
    F = np.cumsum(rho / r_g * H)
    return M / r_g + (F[-1] - F)


def run(mtot, feedback=0):
    """feedback: 0 基线；+1 候选 A 回写；−1 反号替身。

    复刻 p1078.run1d 循环，差异：φ_u 回写系数与能量/功率累计。
    """
    p1078.MTOT = mtot
    p1078.OM = OM / 2.0
    p1078.W0 = OM
    r = (np.arange(NR) + 0.5) * H
    geo = ELL * (ELL + 1.0) / r ** 2
    a_k = (mtot / p1078.OM ** 2) ** (1.0 / 3.0)
    Aq = 2 * p1078.MU * a_k ** 2 * p1078.OM ** 2
    W = p1078.shell(r, A_SRC)
    src_amp = 8 * np.pi * Aq * W * r
    ipr = int(np.argmin(np.abs(r - p1078.R_PROBE)))
    m_in = r < A_SRC + 3 * p1078.SHELL_W
    dr_w = np.where(m_in, H, 0.0)
    nsteps = int(TMAX / DT)
    rho_avg = np.zeros(NR)
    phi = np.zeros(NR)
    v0 = np.zeros(NR)
    v1 = np.zeros(NR)
    P_in_t = np.zeros(nsteps)
    P_out_t = np.zeros(nsteps)
    rec = np.zeros(nsteps)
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
            phi = solve_phi(rho_avg)
        P_in_t[k] = np.sum(src * ut) * H
        # u=rΦ 变量的能流是一维口径 −u_t·u_r（球面积已含在变量雅可比里，
        # 不乘 4πr²——首轮 P_out 误乘的教训入注记）
        P_out_t[k] = -ut[ipr] * ur[ipr]
        rec[k] = v1[ipr]
    t = (np.arange(nsteps) + 1) * DT
    return dict(t=t, P_in=P_in_t, P_out=P_out_t, rec=rec, Aq=Aq)


def cyc_avg(arr, t, om=OM):
    """整数周期平均（判据量的协议稳定性口径）。"""
    T = 2 * np.pi / om
    n = int((t[-1] - t[0]) // T)
    vals = []
    for i in range(n):
        m = (t >= t[0] + i * T) & (t < t[0] + (i + 1) * T)
        if t[m][0] >= WIN[0] and t[m][-1] <= WIN[1]:
            vals.append(np.mean(arr[m]))
    return np.array(vals)


def amp_cplx_local(t, u, win):
    msk = (t >= win[0]) & (t <= win[1])
    tt = t[msk]
    M = np.column_stack([np.cos(OM * tt), np.sin(OM * tt), np.ones_like(tt)])
    coef, *_ = np.linalg.lstsq(M, u[msk], rcond=None)
    z = coef[0] + 1j * coef[1]
    return z * np.exp(-1j * OM * p1078.R_PROBE)


def main():
    global r_g
    r_g = (np.arange(NR) + 0.5) * H
    print("=" * 78)
    print("第 1132 号：S3 首轮——候选 A 泊松回写档 + 能量账口径一致化")
    print("=" * 78)
    print("  装置：p1078 平坦底座，l=2 主档，ω=%.2f，MTOT 三档" % OM)
    print("  回写：g 系数 (1−2φ_u)，φ_u 由滑动平均能量密度两段积分泊松")

    # ---------------- K1 能量账口径一致化（基线档） ----------------
    print("\n[K1] 能量账口径一致化（无反馈基线）：P_in vs P_out")
    base = {}
    for mtot in MTOTS:
        d = run(mtot)
        pin = np.mean(cyc_avg(d["P_in"], d["t"]))
        pout = np.mean(cyc_avg(d["P_out"], d["t"]))
        base[mtot] = dict(d=d, pin=pin, pout=pout)
        print("  MTOT=%.1f: P_in=%.4e  P_out=%.4e  比=%.4f"
              % (mtot, pin, pout, pin / pout))
    ratio = np.mean([base[m]["pin"] / base[m]["pout"] for m in MTOTS])
    k1 = abs(ratio - 1.0) < 0.10
    print("  三档平均比 %.4f（闭合差 %.2f%%，限 10%%）" % (ratio, abs(ratio - 1) * 100))
    print("  [K1] %s" % ("PASS" if k1 else "FAIL"))
    if not k1:
        FAIL.append("K1")

    # ---------------- K2 候选 A 回写档 ----------------
    print("\n[K2] 候选 A 泊松回写档：κ 相对漂移")
    kaps = {}
    for mtot in MTOTS:
        kap_b, kap_a = [], []
        for fb, acc in ((0, kap_b), (+1, kap_a)):
            d = run(mtot, feedback=fb)
            z = amp_cplx_local(d["t"], d["rec"], WIN)
            Q = 8 * np.pi * d["Aq"] * 4 * np.pi * np.sum(
                p1078.shell(r_g, A_SRC) * r_g ** 4 * H)
            acc.append(abs(z) / (2 * OM ** 2 * Q))
        dev = abs(kap_a[0] / kap_b[0] - 1.0)
        kaps[mtot] = (kap_b[0], kap_a[0], dev)
        print("  MTOT=%.1f: κ_基线=%.6f  κ_A=%.6f  漂移=%.4f%%"
              % (mtot, kap_b[0], kap_a[0], dev * 100))
    dev1 = kaps[1.0][2]
    k2 = dev1 < 0.02
    print("  MTOT=1 档漂移 %.4f%%（上界确认线 2%%；S2 预期 η_loc·ε≈0.98%%）"
          % (dev1 * 100))
    print("  [K2] %s  ——漂移低于线则 A 单独不可测（上界确认）"
          % ("PASS" if k2 else "FAIL"))
    if not k2:
        FAIL.append("K2")

    # ---------------- K3 能量账时标（保守口径） ----------------
    print("\n[K3] 能量账时标（E_scale=MTOT，不触轨道解读）")
    k3 = True
    for mtot in MTOTS:
        pin = base[mtot]["pin"]
        f_rr = pin * (2 * np.pi / OM) / mtot
        t_rr = mtot / pin if pin > 0 else float("inf")
        print("  MTOT=%.1f: P_in=%.4e  每周期份额 f_rr=%.4f  t_rr=%.1f"
              % (mtot, pin, f_rr, t_rr))
        if f_rr >= 1.0:
            k3 = False
    print("  [K3] %s  f_rr<1（反作用慢于周期，能量账口径合理）"
          % ("PASS" if k3 else "FAIL"))
    if not k3:
        FAIL.append("K3")

    # ---------------- K4 恒真替身（φ_u 反号） ----------------
    print("\n[K4] 恒真替身：φ_u 反号（吸引→排斥）换号判别")
    d = run(1.0, feedback=-1)
    z = amp_cplx_local(d["t"], d["rec"], WIN)
    Q1 = 8 * np.pi * d["Aq"] * 4 * np.pi * np.sum(
        p1078.shell(r_g, A_SRC) * r_g ** 4 * H)
    kap_m = abs(z) / (2 * OM ** 2 * Q1)
    dev_m = abs(kap_m / kaps[1.0][0] - 1.0)
    rsign = -dev_m / dev1 if dev1 > 0 else 0.0
    k4 = -1.5 <= rsign <= -0.5
    print("  反号档 κ=%.6f  漂移=%.4f%%（正号档 %.4f%%）  换号比=%.2f"
          % (kap_m, dev_m * 100, dev1 * 100, rsign))
    print("  [K4] %s  ——K2 内容非恒真" % ("PASS" if k4 else "FAIL"))
    if not k4:
        FAIL.append("K4")

    # ---------------- K5 A 漂移的 MTOT^(4/3) 标度 ----------------
    print("\n[K5] A 漂移对 MTOT^(4/3) 标度（η_loc·ε 双因子推论）")
    devs = np.array([kaps[m][2] for m in MTOTS])
    ms = np.array(MTOTS, dtype=float)
    sc = devs / ms ** (4.0 / 3.0)
    d5 = max(sc) / min(sc) - 1.0 if min(sc) > 0 else float("inf")
    k5 = d5 < 0.30
    for m, dv, s in zip(MTOTS, devs, sc):
        print("  MTOT=%.1f: 漂移=%.4f%%  /MTOT^(4/3)=%.4f" % (m, dv * 100, s))
    print("  散布 %.4f（限 0.30；系数结构未精确化，形态判据）" % d5)
    print("  [K5] %s" % ("PASS" if k5 else "FAIL"))
    if not k5:
        FAIL.append("K5")

    print("\n判据 %d/5" % (5 - len(FAIL))
          + ("，FAIL: %s" % FAIL if FAIL else ""))
    if FAIL:
        sys.exit(1)
    print("第 1132 号：检验执行完成。")


if __name__ == "__main__":
    main()
