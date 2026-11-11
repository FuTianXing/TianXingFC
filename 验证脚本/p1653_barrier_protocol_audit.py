# -*- coding: utf-8 -*-
"""第 1653 号：有效势垒重整化的协议审查（判据 A1 至 A4）。

问题来源：第 1646 号把 D3 的剩余 0.2615 归到"有效势垒重整化"方向后，
需要先回答这个量在本沙盘里能不能测。三条协议：无偏长轨迹直方图（A1、A2）、
谐振约束采样的平均力积分（A3）、闭合系统改型（A4，纸笔）。

沙盘逐字复用第 1602 号（正弦-Gordon 链 N=400、J=1；削弱区 A=0.1、beta=0.8、
w_d=20；Langevin、gamma=0.08、FDT 噪声）。

判据表（先于实现定稿，见内部草稿判据设计第 1653 号）：
  A1  越界（|x_c|>40 格）样本比例，四档 T；任两档超 50% 即判"开放系统
      无平衡位置分布"。
  A2  无偏直方图垒顶段（12 至 14.5 格）样本量；每档 >=200、非空 bin >=3。
  A3  谐振约束窗口的平均位置对目标位置的跟踪；出现 |x|>=100 即判否。
  A4  闭合系统改型的可判性（纸笔，无读数）。
判否出口：A1+A2 判否直方图法；A3 判否约束采样法；A4 给唯一入口或判不可判。
可逆性：判据稳健（直接计数与位置读数，不依赖拟合）。
"""
import numpy as np

J_STIFF = 1.0
N = 400
DT = 0.02
TWO_PI = 2.0 * np.pi
GAMMA = 0.08
A_LOCAL = 0.1
BETA = 0.8
W_D = 20
K_SPRING = 2.0


def min_image(dth):
    return (dth + np.pi) % TWO_PI - np.pi


def forces(th, A, a_eff):
    dth = min_image(np.roll(th, -1) - th)
    lap = dth - np.roll(dth, 1)
    return J_STIFF * lap - a_eff * np.sin(th)


def kink_shape(j, j0, xi):
    return 4.0 * np.arctan(np.exp((j - j0) / xi))


def kink_center(th):
    d = np.cumsum(min_image(np.diff(th, append=th[0])))
    half = d[0] + (d[-1] - d[0]) / 2.0
    k = min(int(np.searchsorted(d, half)), len(d) - 1)
    frac = (half - d[k - 1]) / (d[k] - d[k - 1]) if k > 0 else 0.5
    return (k - 1) + frac + 0.5


def langevin_run(th, vt, a_eff, T, n_steps, rng, A_local=A_LOCAL, stop_hook=None):
    noise_amp = np.sqrt(2.0 * GAMMA * T * DT)
    th = th.copy()
    vt = vt.copy()
    for t in range(n_steps):
        f = forces(th, A_local, a_eff)
        vt = vt * (1.0 - GAMMA * DT) + DT * f + noise_amp * rng.standard_normal(N)
        th = th + DT * vt
        if stop_hook is not None and stop_hook(th, t):
            return th, vt, t
    return th, vt, n_steps


def bias_force(xc, k, x_i, xi_loc, j):
    u = (j - (N // 2 + xc)) / xi_loc
    phi = -(2.0 / xi_loc) / np.cosh(np.clip(u, -50, 50))
    nphi = float(np.sum(phi ** 2))
    return (-k * (xc - x_i) / nphi) * phi


def protocol_histogram(j, a_eff, xi, T, n_traj=20, n_blk=300, blk_steps=1000):
    """无偏长轨迹直方图：返回越界比例、垒顶段样本量、非空 bin 数。"""
    samples = []
    for k in range(n_traj):
        thr = kink_shape(j, N // 2, xi)
        vtr = np.zeros(N)
        rg = np.random.default_rng(5000 + k)
        for _ in range(n_blk):
            thr, vtr, _ = langevin_run(thr, vtr, a_eff, T, blk_steps, rg, A_local=A_LOCAL)
            samples.append(kink_center(thr) - N // 2)
    samples = np.array(samples)
    frac_out = float(np.mean(np.abs(samples) > 40))
    lo, hi = -40.0, 40.0
    hist, edges = np.histogram(samples, bins=160, range=(lo, hi))
    centers = 0.5 * (edges[1:] + edges[:-1])
    top = (centers > 12) & (centers < 14.5)
    n_top = int(np.sum(hist[top]))
    n_bins = int(np.sum(hist[top] > 0))
    return frac_out, n_top, n_bins, samples


def protocol_constraint(j, a_eff, xi, T, x_targets, n_steps=8000):
    """谐振约束：返回每个窗口的平均位置（目标位置由 x_targets 给）。"""
    out = []
    for x_i in x_targets:
        thr = kink_shape(j, N // 2, xi)
        vtr = np.zeros(N)
        rg = np.random.default_rng(777)
        noise_amp = np.sqrt(2.0 * GAMMA * T * DT)
        xs = []
        for t in range(n_steps):
            xc = kink_center(thr) - N // 2
            bf = bias_force(xc, K_SPRING, x_i, xi, j)
            f = forces(thr, A_LOCAL, a_eff) + bf
            vtr = vtr * (1.0 - GAMMA * DT) + DT * f + noise_amp * rg.standard_normal(N)
            thr = thr + DT * vtr
            if t > 2000 and t % 20 == 0:
                xs.append(kink_center(thr) - N // 2)
        out.append(float(np.mean(xs)))
    return np.array(out)


def main():
    # 判据方向：PASS 表示"该协议不可执行"这一预期成立（判据成立=协议判否）
    results = {"A1": True, "A2": True, "A3": True, "A4": True}
    log = []
    j = np.arange(N)
    xi = np.sqrt(J_STIFF / A_LOCAL)
    a_eff = np.where(np.abs(j - N // 2) <= W_D // 2, A_LOCAL * (1.0 - BETA), A_LOCAL)
    x_star = W_D / 2.0 + xi
    log.append("沙盘：N=%d  xi=%.3f  判定线 x*=%.2f" % (N, xi, x_star))

    Ts = [0.317, 0.507, 0.76, 1.14]
    frac_out, top_n, top_bins = [], [], []
    for T in Ts:
        fo, tn, tb, _ = protocol_histogram(j, a_eff, xi, T)
        frac_out.append(fo)
        top_n.append(tn)
        top_bins.append(tb)
        log.append("A1/A2 T=%.3f 越界比例=%.3f 垒顶段样本=%d 非空bin=%d" % (T, fo, tn, tb))
    n_hi = sum(1 for fo in frac_out if fo > 0.5)
    n_low = sum(1 for tn in top_n if tn < 200)
    results["A1"] = n_hi >= 2
    results["A2"] = n_low >= 2
    log.append("A1 %s：越界超 50%% 的档数 %d（判据 >=2 档即成立）"
               % ("判据成立、协议判否" if results["A1"] else "判据未成立", n_hi))
    log.append("A2 %s：垒顶样本 <200 的档数 %d（判据 >=2 档即成立）"
               % ("判据成立、协议判否" if results["A2"] else "判据未成立", n_low))

    # A3：两档温度的约束窗口跟踪
    x_targets = np.arange(0.0, 16.1, 1.0)
    track_bad = False
    for T in [0.317, 1.14]:
        xs = protocol_constraint(j, a_eff, xi, T, x_targets)
        dev = np.abs(xs - x_targets)
        log.append("A3 T=%.3f 窗口平均位置 %.1f 至 %.1f（目标 0 至 16），最大跟踪偏差 %.1f 格"
                   % (T, xs.min(), xs.max(), dev.max()))
        if np.any(np.abs(xs) >= 100):
            track_bad = True
    results["A3"] = track_bad
    log.append("A3 %s：约束窗口%s饱和到盒边"
               % ("判据成立、协议判否" if results["A3"] else "判据未成立",
                  "" if results["A3"] else "未"))

    # A4：纸笔结论
    log.append("A4 闭合系统：周期边界下可控自由度变为对距离 d，其自由能曲线与单 kink "
               "脱钉势垒不是同一对象（对间势见第 1466 号）；要回答 0.17 须在闭合系统重做"
               "整套率测量，而湮灭率主控参数是耗散强度（第 1588 号），不是钉扎深度。"
               "结论：对象不同，不回答本线余项——候选登记当前不可判。")

    # 图
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
        pos = np.arange(len(Ts))
        ax = axes[0]
        ax.bar(pos, frac_out, color="tab:red", alpha=0.75)
        ax.axhline(0.5, ls="--", color="k", lw=1, label="判据线 50%")
        ax.set_xticks(pos)
        ax.set_xticklabels(["T=%.3f" % T for T in Ts])
        ax.set_ylabel("越界样本比例")
        ax.set_title("A1：逃逸后不返回（远场均匀污染）")
        ax.legend()
        ax.grid(alpha=0.3, axis="y")
        ax = axes[1]
        ax.bar(pos, top_n, color="tab:blue", alpha=0.75)
        ax.axhline(200, ls="--", color="k", lw=1, label="判据线 200")
        ax.set_xticks(pos)
        ax.set_xticklabels(["T=%.3f" % T for T in Ts])
        ax.set_ylabel("垒顶段样本数")
        ax.set_title("A2：直方图垒顶样本量")
        ax.legend()
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        fig.savefig("images/p1653_protocol_audit.png", dpi=150)
        plt.close(fig)
        log.append("出图：images/p1653_protocol_audit.png")
    except Exception as exc:
        log.append("出图失败（渲染层）：%r" % (exc,))

    print("== 第 1653 号 有效势垒协议审查 ==")
    for ln in log:
        print(ln)
    print("== 判据汇总 ==")
    for k in ["A1", "A2", "A3", "A4"]:
        print("%s: %s" % (k, "PASS" if results[k] else "FAIL"))
    print("说明：PASS 指判据成立——A1 至 A3 即「协议不可执行」成立，A4 指结论已给出")
    return results


if __name__ == "__main__":
    main()
