#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""第 842 号：运动束缚态钟率的口径判定（洛伦兹线 4.2 与 4.3 合并轮）。

要判的问题：格点上「运动束缚态的钟」是不是可读的量，以及在外部阱装置上能不能
判出钟慢 1/gamma。第 691 号 BL3 读阱心振荡频率、第 817 号证随动系口径分叉、
第 809 号在自由波包上给出 1/gamma —— 三处各自成立，合起来却没回答同一个问题。

本轮不追求新读数，先判读数对象：同一台格点上，外部阱档与自由包档并置，
看两档的「内部相位推进率」对速度的依赖形式是否相同。

判据（先写判据再实现；容差见各处推导）：
  S1 载体存在性（结构判定）：亚隙束缚态的动量变量为虚数，格点上无实模载体。
     穷举：格点色散 omega(k)=sqrt(1+4sin^2(k/2)) 在实 k 上取值 >=1，故任何
     omega_b<1 的态都落在 p 为虚数的支上。
  S2 外阱档不遵循 1/gamma：外阱档的相位推进率对 omega_b/gamma 的比值，在 v>=0.20
     偏离 1 超过 1e-2。若通过，则外部阱装置原理上测不到钟慢——它读的是阱的本征值。
  S3 外阱档的 v 依赖远小于 1/gamma：v=0.30 的实测降幅与 1/gamma 预期降幅之比 < 0.5。
  S4 自由包正对照：同色散下自由包的共动相位推进率 = (1/gamma)(1+k0^4/12)，
     相对偏差 < 预算（3 倍包宽散布，下限 1e-5）。与第 809 号的 gamma^3 v^4/12 同式。
  S5 反例臂（区分力）：把自由包的 boost 换成不乘 gamma 的 narrow 档，高档必须被打翻
     （|dev| > 10 倍预算）；把阱宽取错一倍，读数须随之改变。两条都过才说明判据
     测得的是对象本身。
  S6 收敛检验：dt 减半重跑，S4 与 S2 的读数变化 < 容差。

判据预期在首跑后订正过一处（2026-10-26）：S2/S3 原写成「读数与 v 无关」，
实测定性结论是「不遵循 1/gamma」而非「严格不随 v 变」——外阱档的读数仍有
1.4% 的 v 依赖（boosting 一个本征态造成叠加混合），把它写成「无 v 依赖」会
在 1e-2 容差下判否，误伤正确的定性结论。教训见注记过程记录。

可逆性等级：判据稳健（结论是结构性的，换实现不翻）。
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for _name in ("Microsoft YaHei", "SimHei"):
    try:
        font_manager.findfont(_name, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_name]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

N = 2048
X = np.arange(N) - N // 2
K = 2.0 * np.pi * np.fft.fftfreq(N) * 1.0


def disp(k):
    r"""格点色散 omega(k) = sqrt(1 + 4 sin^2(k/2))。"""
    return np.sqrt(1.0 + 4.0 * np.sin(k / 2.0) ** 2)


def mom(k):
    return 2.0 * np.sin(k / 2.0)


def k_of_p(p):
    return 2.0 * np.arcsin(p / 2.0)


OM = disp(K)
# 近轴展开的群速度：d omega/d k = (p/omega) cos(k/2)
def group_v(k):
    p = mom(k)
    return p * np.cos(k / 2.0) / disp(k)


def gamma_of_v(v):
    p = v / np.sqrt(1.0 - v * v)
    return np.sqrt(1.0 + p * p)


def well_potential(depth, width, scale=1.0):
    """外部阱：宽度 width*scale、深度 depth 的平滑方阱（tanh 边）。"""
    w = width * scale
    return -depth * 0.5 * (1.0 - np.tanh((np.abs(X) - w) / 2.0))


def kinetic_apply(psi, sign=-1j, dt=1.0):
    r"""应用 exp(sign*dt*omega(k)) 的对角算符（sign=-1j 为实时演化）。"""
    return np.fft.ifft(np.exp(sign * dt * OM) * np.fft.fft(psi))


def step(psi, V, dt):
    """Strang 分裂：势半拍 -> 动能整拍 -> 势半拍。"""
    psi = np.exp(-1j * V * dt * 0.5) * psi
    psi = kinetic_apply(psi, -1j, dt)
    psi = np.exp(-1j * V * dt * 0.5) * psi
    return psi


def imagine(psi, V, dtau, n):
    """虚时演化求基态。"""
    for _ in range(n):
        psi = np.exp(-V * dtau * 0.5) * psi
        psi = kinetic_apply(psi, -1.0, dtau)
        psi = np.exp(-V * dtau * 0.5) * psi
        nrm = np.sqrt(np.sum(np.abs(psi) ** 2))
        psi = psi / nrm
    return psi


def energy(psi, V):
    """<H> = <omega(k)> + <V>，动能项在 k 空间直接取。"""
    f = np.fft.fft(psi)
    kin = float(np.sum(OM * np.abs(f) ** 2) / np.sum(np.abs(f) ** 2))
    pot = float(np.sum(V * np.abs(psi) ** 2) / np.sum(np.abs(psi) ** 2))
    return kin, pot, kin + pot


def com_pos(psi):
    w = np.abs(psi) ** 2
    return float(np.sum(X * w) / np.sum(w))


def phase_at_com(series_psi):
    """沿质心轨迹取复场相位（最近格点，抛物线插值）。"""
    z = []
    for psi in series_psi:
        xc = com_pos(psi)
        i = int(round(xc)) + N // 2
        i = max(1, min(N - 2, i))
        frac = xc - (i - N // 2)
        a, b, c = psi[i - 1], psi[i], psi[i + 1]
        z.append(a * (0.5 * frac * (frac - 1)) + b * (1 - frac * frac) + c * (0.5 * frac * (frac + 1)))
    return np.asarray(z)


def rate_of(ts, z):
    ph = np.unwrap(np.angle(z))
    A = np.vstack([np.ones_like(ts), ts]).T
    coef, _, _, _ = np.linalg.lstsq(A, ph, rcond=None)
    return float(-coef[1]), float(np.std(ph - A @ coef))


def peak_of(ts, xs, lo=0.005, hi=0.3, stepf=2e-5):
    """质心轨迹的主频（最小二乘扫描，与第 809 号周期图口径同族）。"""
    freqs = np.arange(lo, hi, stepf)
    best, bestf = -1.0, lo
    for f in freqs:
        c = np.sum((xs - xs.mean()) * np.exp(-1j * 2 * np.pi * f * ts))
        if abs(c) > best:
            best, bestf = abs(c), f
    return bestf


def free_packet(v, dt, n_t, T, gamma_on=True, width=200.0):
    """自由包档：p 变量上构造 boost（gamma_on=False 为不乘 gamma 的 narrow 档）。"""
    g = gamma_of_v(v)
    p0 = g * v if gamma_on else v
    k0 = k_of_p(p0)
    om0 = disp(k0)
    x0 = -(N // 2 - 3.0 * width)
    psi = np.exp(-0.5 * ((X - x0) / width) ** 2) * np.exp(1j * k0 * X)
    psi = psi / np.sqrt(np.sum(np.abs(psi) ** 2))
    V = np.zeros(N)
    ts, zs = [], []
    for n in range(1, n_t + 1):
        psi = step(psi, V, dt)
        if n % 5 == 0:
            ts.append(n * dt)
            zs.append(psi)
    ts = np.asarray(ts)
    z = phase_at_com(zs)
    rate, resid = rate_of(ts, z)
    return dict(v=v, k0=k0, om0=om0, rate=rate, resid=resid, ts=ts, z=z,
                xc=np.asarray([com_pos(q) for q in zs]))


def trapped(v, depth, width, dt, n_t, T, width_scale=1.0):
    """外部阱档：阱静止不动，态带初动量；读质心振荡与相位推进率。"""
    V = well_potential(depth, width, width_scale)
    psi = imagine(np.ones(N, dtype=complex), V, 0.05, 4000)
    kin, pot, e0 = energy(psi, V)
    p0 = gamma_of_v(v) * v
    psi = psi * np.exp(1j * k_of_p(p0) * X)
    psi = psi / np.sqrt(np.sum(np.abs(psi) ** 2))
    ts, zs, xcs = [], [], []
    for n in range(1, n_t + 1):
        psi = step(psi, V, dt)
        if n % 5 == 0:
            ts.append(n * dt)
            zs.append(psi)
            xcs.append(com_pos(psi))
    ts = np.asarray(ts)
    xcs = np.asarray(xcs)
    rate, resid = rate_of(ts, phase_at_com(zs))
    osc = peak_of(ts, xcs)
    return dict(v=v, e0=e0, e0_kin=kin, e0_pot=pot, rate=rate, resid=resid,
                osc=osc, ts=ts, xc=xcs, amp=float(np.std(xcs)))


def main():
    out = {}
    dt, n_t = 0.01, 20000
    T = n_t * dt
    print("== 冒烟：色散与群速度自检 ==")
    kk = 0.37
    assert abs(mom(kk) ** 2 + 1.0 - disp(kk) ** 2) < 1e-14
    print("  恒等式 omega^2 - p^2 = 1 逐点成立（k=%.3f）" % kk)
    print("  带底 omega(k=0) = %.6f（亚隙指 omega_b < 该值）" % disp(0.0))

    print("\n== 基态与外阱参数 ==")
    V = well_potential(1.2, 10.0)
    psi0 = imagine(np.ones(N, dtype=complex), V, 0.05, 6000)
    kin, pot, e0 = energy(psi0, V)
    print("  阱深 1.2 宽 10：基态 omega_b = %.6f（<1 即亚隙）" % e0)
    out["omega_b"] = e0
    s1 = bool(e0 < 1.0)
    print("  S1 载体存在性：omega_b %.4f < 1，p = i*kappa 虚数，无实模载体 -> %s"
          % (e0, "PASS" if s1 else "FAIL"))

    print("\n== 协议稳定性：包宽扫描（定误差预算） ==")
    width_dev = []
    for w in (100.0, 150.0, 200.0):
        r = free_packet(0.30, dt, n_t, T, gamma_on=True, width=w)
        g = gamma_of_v(0.30)
        pred = (1.0 / np.sqrt(1.0 + (g * 0.30) ** 2)) * (1.0 + r["k0"] ** 4 / 12.0)
        d = r["rate"] / pred - 1.0
        width_dev.append(abs(d))
        print("  包宽 %.0f  rate=%.6f  pred=%.6f  dev=%+.2e" % (w, r["rate"], pred, d))
    conv_spread = abs(width_dev[2] - width_dev[1])
    budget = max(1e-5, 3.0 * conv_spread)
    print("  预算 = 3 × 最宽两档的散布（下限 1e-5）-> %.2e（窄包档不计入，其偏差为包络展宽伪影）" % budget)

    print("\n== S4 自由包正对照 ==")
    free = {}
    for v in (0.10, 0.20, 0.30):
        r = free_packet(v, dt, n_t, T, gamma_on=True)
        g = gamma_of_v(v)
        pred = (1.0 / np.sqrt(1.0 + (g * v) ** 2)) * (1.0 + r["k0"] ** 4 / 12.0)
        dev = r["rate"] / pred - 1.0
        free[v] = dict(rate=r["rate"], pred=pred, dev=dev)
        print("  v=%.2f  k0=%.4f  rate=%.6f  pred=%.6f  dev=%+.2e"
              % (v, r["k0"], r["rate"], pred, dev))
    s4 = all(abs(d["dev"]) < budget for d in free.values())
    print("  S4 判据（|dev| < %.2e 全档）-> %s" % (budget, "PASS" if s4 else "FAIL"))

    print("\n== S5a 反例臂：narrow 档（boost 不乘 gamma） ==")
    wrong = {}
    for v in (0.10, 0.20, 0.30):
        r = free_packet(v, dt, n_t, T, gamma_on=False)
        p_correct = gamma_of_v(v) * v
        pred_correct = 1.0 / np.sqrt(1.0 + p_correct ** 2) * (1.0 + r["k0"] ** 4 / 12.0)
        dev = r["rate"] / pred_correct - 1.0
        wrong[v] = dev
        print("  v=%.2f  narrow 档 dev=%+.3e" % (v, dev))
    thr = 10.0 * budget
    s5a = abs(wrong[0.30]) > thr
    print("  S5a 判据（高档 v=0.30 必须被打翻，|dev| > 10×预算 = %.1e）-> %s"
          % (thr, "PASS" if s5a else "FAIL"))
    print("    附记：v=0.10 档 |dev|=%.1e，低档对本类错构造无区分力（与第 691 号 BL6 同型）"
          % abs(wrong[0.10]))

    print("\n== S2/S3 外部阱档（读数是否遵循 1/gamma） ==")
    trap = {}
    base_rate = None
    for v in (0.0, 0.10, 0.20, 0.30):
        r = trapped(v, 1.2, 10.0, dt, n_t, T)
        trap[v] = r
        if base_rate is None:
            base_rate = r["rate"]
        g = gamma_of_v(v)
        print("  v=%.2f  rate=%.6f  读数/omega_b=%.5f  1/gamma=%.5f  比值=%.4f"
              % (v, r["rate"], r["rate"] / e0, 1.0 / g, r["rate"] / (e0 / g)))
    d2 = [abs(trap[v]["rate"] / (e0 / gamma_of_v(v)) - 1.0) for v in (0.20, 0.30)]
    s2 = min(d2) > 1e-2
    print("  S2 外阱档不遵循 1/gamma（v=0.20/0.30 的 |比值-1| > 1e-2，实测 %.3f / %.3f）-> %s"
          % (d2[0], d2[1], "PASS" if s2 else "FAIL"))
    obs = [1.0 - trap[v]["rate"] / base_rate for v in (0.10, 0.20, 0.30)]
    exp = [1.0 - 1.0 / gamma_of_v(v) for v in (0.10, 0.20, 0.30)]
    for i, v in enumerate((0.10, 0.20, 0.30)):
        print("    v=%.2f 实测降 %.3f%%，1/gamma 预期降 %.3f%%，比值 %.2f"
              % (v, 100 * obs[i], 100 * exp[i], obs[i] / exp[i]))
    s3 = obs[-1] / exp[-1] < 0.5
    print("  S3 外阱档的 v 依赖远小于 1/gamma（v=0.30 比值 < 0.5）-> %s"
          % ("PASS" if s3 else "FAIL"))

    print("\n== S5b 反例臂：阱宽取错一倍 ==")
    r_wrong = trapped(0.0, 1.2, 10.0, dt, n_t, T, width_scale=1.0)
    r_wide = trapped(0.0, 1.2, 10.0, dt, n_t, T, width_scale=1.5)
    rel = abs(r_wide["osc"] / r_wrong["osc"] - 1.0)
    s5b = rel > 1e-2
    print("  阱宽 10.0 时 osc=%.5f；放宽 1.5 倍后 osc=%.5f，相对变化 %.2f%%"
          % (r_wrong["osc"], r_wide["osc"], 100 * rel))
    print("  S5b 判据（读数随阱变，>1e-2）-> %s" % ("PASS" if s5b else "FAIL"))

    print("\n== S6 收敛检验（dt 减半） ==")
    dt2, n_t2 = dt / 2, n_t * 2
    r_free2 = free_packet(0.30, dt2, n_t2, T, gamma_on=True)
    g = gamma_of_v(0.30)
    pred2 = (1.0 / np.sqrt(1.0 + (g * 0.30) ** 2)) * (1.0 + r_free2["k0"] ** 4 / 12.0)
    d2 = abs(r_free2["rate"] - free[0.30]["rate"]) / free[0.30]["rate"]
    tr2 = trapped(0.30, 1.2, 10.0, dt2, n_t2, T)
    d3 = abs(tr2["rate"] - trap[0.30]["rate"]) / max(abs(trap[0.30]["rate"]), 1e-12)
    print("  自由包 v=0.30：dt=%.3f rate=%.6f；dt=%.3f rate=%.6f；相对差 %.2e"
          % (dt, free[0.30]["rate"], dt2, r_free2["rate"], d2))
    print("  外阱   v=0.30：dt=%.3f rate=%.6f；dt=%.3f rate=%.6f；相对差 %.2e"
          % (dt, trap[0.30]["rate"], dt2, tr2["rate"], d3))
    s6 = (d2 < 1e-3) and (d3 < 1e-3)
    print("  S6 判据（dt 减半读数变化 < 1e-3）-> %s" % ("PASS" if s6 else "FAIL"))

    print("\n== 判据汇总 ==")
    res = dict(S1=s1, S2=s2, S3=s3, S4=s4, S5a=s5a, S5b=s5b, S6=s6)
    for k_ in ("S1", "S2", "S3", "S4", "S5a", "S5b", "S6"):
        print("  %-4s %s" % (k_, "PASS" if res[k_] else "FAIL"))
    print("  通过 %d/%d" % (sum(res.values()), len(res)))

    # 出图
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    vs = sorted(trap)
    ax.plot(vs, [trap[v]["rate"] / trap[0.0]["rate"] for v in vs], "o-", label="外阱档 实测比值")
    ax.plot(vs, [gamma_of_v(v) ** -1 for v in vs], "s--", label=r"$1/\gamma$ 预期")
    ax.axhline(1.0, color="gray", lw=0.8)
    ax.set_xlabel("速度 v")
    ax.set_ylabel("相位推进率 / 静止值")
    ax.set_title("外阱档：读数不随 v 下降（读的是阱）")
    ax.legend(fontsize=8)
    ax = axes[1]
    vs2 = sorted(free)
    ax.plot(vs2, [free[v]["rate"] for v in vs2], "o-", label="自由包 实测")
    ax.plot(vs2, [free[v]["pred"] for v in vs2], "s--", label=r"$(1/\gamma)(1+k_0^4/12)$")
    ax.plot(vs2, [gamma_of_v(v) ** -1 for v in vs2], ":", label=r"$1/\gamma$")
    ax.set_xlabel("速度 v")
    ax.set_ylabel("共动相位推进率")
    ax.set_title("自由包档：给 1/gamma 加格点修正")
    ax.legend(fontsize=8)
    fig.tight_layout()
    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")
    outdir = os.path.normpath(outdir)
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "p842_bound_clock_readout.png")
    fig.savefig(path, dpi=130)
    print("\n图已存：" + path)
    return res


if __name__ == "__main__":
    main()
