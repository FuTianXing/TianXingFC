# -*- coding: utf-8 -*-
"""
p2196_defect_line_pair_interaction_recon.py -- 缺陷线相互作用首轮侦察：涡线对的吸引、质心不动与湮灭（判据第 2196 号）

背景：第 2188 号给出 3D 缺陷线（U(1) 相位涡线）的拓扑形态（面元绕数、世界面 2-链），
第 2192 号完成三维非微扰大振幅的格距收敛；缺陷线自驱动/相互作用动力学尚未展开。
本轮做首轮侦察：沿 z 均匀的直涡线对约化为 2D 相位波方程
    theta_ddot = sum_{mu=x,y} [sin(theta_{x+e_mu}-theta_x) - sin(theta_x-theta_{x-e_mu})]
（与 3D 方程 uniform-z 解逐拍一致，S1(a) 验证），初始为中性涡线对 phase_pair
theta = atan2(y-y1, x-x1) - atan2(y-y2, x-x2)（+1 与 -1 两核），零初速。

判据表（先于实现写死）：
  S1(a) 3D-2D 约化冒烟：N=8，T=5，A=1.3，3D uniform-z 演化与 2D 演化最大差 <1e-12。
  S1(b) 绕数冒烟：N=32，d=6，两核 +1/-1 位于 (10,16)/(16,16)，取整残差 <1e-12，
       总绕数 0；光滑相位对照 theta=0.5 cos(2pi x/N) 绕数全零。
  S1(c) 无核对照：光滑相位演化 T=10 不产生核，能量相对漂移 <1e-4。
  C1 吸引与湮灭：d0=4,6,8,10,12 五档，N=32，dt=0.005，T=45；
       两核存在期间分离非增，最终核数=0；湮灭时刻 t_ann 随 d0 严格递增。
  C2 质心不动：两核中点（格点坐标）相对初始中点偏移 <=1.0 格。
  C3 能量守恒：每档总能量（场能+动能）相对漂移 <=1e-4。
  C4 钉扎读数：分离以整格跳变方式下降（d0=6 档逐 0.5 拍记录，分离序列为整数且非增）。

边界声明：判据稳健（拓扑核数、质心、能量为结构/守恒读数）；本轮只到相互作用形态与
运动学读数，未导出闭式运动方程、有效质量或连续极限，辐射与量子层不在本轮。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = "D:/software/TianXingFC/images/p2196_defect_line_pair_interaction_recon.png"
PASS, FAIL = [], []


def report(name, ok, detail):
    (PASS if ok else FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

def principal(d):
    return (d + np.pi) % (2 * np.pi) - np.pi


def phase_pair(N, x1, y1, x2, y2):
    x, y = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    return np.arctan2(y - y1, x - x1) - np.arctan2(y - y2, x - x2)


def wind2d(th):
    dx = principal(np.roll(th, -1, axis=0) - th)
    dy = principal(np.roll(th, -1, axis=1) - th)
    raw = (dx + np.roll(dy, -1, axis=0) - np.roll(dx, -1, axis=1) - dy) / (2 * np.pi)
    return np.rint(raw).astype(np.int64), float(np.max(np.abs(raw - np.rint(raw))))


def energy2d(th, v=None):
    e = 0.0
    for ax in (0, 1):
        e += float(np.sum(1.0 - np.cos(np.roll(th, -1, axis=ax) - th)))
    if v is not None:
        e += 0.5 * float(np.sum(v * v))
    return e

def cores(w):
    pc, nc = [], []
    for i, j in np.argwhere(w != 0):
        if w[i, j] > 0:
            pc.append((int(i), int(j), int(w[i, j])))
        else:
            nc.append((int(i), int(j), int(w[i, j])))
    return pc, nc


def unwrap_idx(i, ref, N):
    if i - ref > N // 2:
        i -= N
    elif i - ref < -N // 2:
        i += N
    return i


def accel2d(th):
    out = np.zeros_like(th)
    for ax in (0, 1):
        fwd = np.roll(th, -1, axis=ax) - th
        bwd = th - np.roll(th, 1, axis=ax)
        out += np.sin(fwd) - np.sin(bwd)
    return out


def evolve2d(N, th0, dt=0.005, T=45.0, sample=0.5):
    th = th0.copy()
    v = np.zeros_like(th)
    nstep = int(round(T / dt))
    ns = int(round(sample / dt))
    E0 = energy2d(th, v)
    hist = []
    for s in range(nstep + 1):
        if s % ns == 0:
            w, err = wind2d(th)
            pc, nc = cores(w)
            hist.append((s * dt, w, pc, nc, energy2d(th, v), err))
        if s == nstep:
            break
        v += 0.5 * dt * accel2d(th)
        th += dt * v
        v += 0.5 * dt * accel2d(th)
    return hist, E0

def run_s1():
    N = 8
    x1, y1 = 2.5, 4.5
    th0 = phase_pair(N, x1, y1, x1 + 2, y1)
    # 2D evolution
    ts2, hist2 = None, None
    th = th0.copy()
    v = np.zeros_like(th)
    dt, T = 0.005, 5.0
    nstep = int(round(T / dt))
    th3 = np.repeat(th[:, :, None], N, axis=2)
    v3 = np.zeros_like(th3)
    for s in range(nstep):
        v += 0.5 * dt * accel2d(th)
        th += dt * v
        v += 0.5 * dt * accel2d(th)
        a3 = np.zeros_like(th3)
        for ax in (0, 1, 2):
            fwd = np.roll(th3, -1, axis=ax) - th3
            bwd = th3 - np.roll(th3, 1, axis=ax)
            a3 += np.sin(fwd) - np.sin(bwd)
        v3 += 0.5 * dt * a3
        th3 += dt * v3
        a3 = np.zeros_like(th3)
        for ax in (0, 1, 2):
            fwd = np.roll(th3, -1, axis=ax) - th3
            bwd = th3 - np.roll(th3, 1, axis=ax)
            a3 += np.sin(fwd) - np.sin(bwd)
        v3 += 0.5 * dt * a3
    diff = float(np.max(np.abs(th - th3[:, :, 0])))
    w, err = wind2d(th0)
    pc, nc = cores(w)
    ok = diff < 1e-12
    report("S1(a) 3D-2D uniform-z约化冒烟", ok, f"max|theta_2D-theta_3D|={diff:.2e} (thr 1e-12)")

    N = 32
    th = phase_pair(N, 10.5, 16.5, 16.5, 16.5)
    w, err = wind2d(th)
    pc, nc = cores(w)
    tot = int(w.sum())
    ok = err < 1e-12 and tot == 0 and len(pc) == 1 and len(nc) == 1
    ok = ok and pc[0][:2] == (10, 16) and nc[0][:2] == (16, 16)
    report("S1(b) 绕数冒烟（两核±1、总绕数0）", ok,
           f"err={err:.1e} pc={pc} nc={nc} tot={tot}")

    # smooth control no cores and no creation
    th0 = 0.5 * np.cos(2 * np.pi * np.arange(N) / N)[:, None] + 0 * np.zeros((N, N))
    hist, E0 = evolve2d(N, th0, T=10.0)
    maxw = max(int(np.max(np.abs(h[1]))) for h in hist)
    drift = max(abs(h[4] - E0) / abs(E0) for h in hist)
    ok = maxw == 0 and drift < 1e-4
    report("S1(c) 光滑相位无核对照", ok, f"max|w|={maxw} drift={drift:.2e} (thr 1e-4)")

def run_main():
    N = 32
    dlist = (4, 6, 8, 10, 12)
    data = {}
    for d0 in dlist:
        th = phase_pair(N, 10.5, 16.5, 10.5 + d0, 16.5)
        hist, E0 = evolve2d(N, th, dt=0.005, T=45.0, sample=0.5)
        sep, mid_dev, drift = [], [], []
        mid0 = 10.0 + 0.5 * d0
        tann = None
        for t, w, pc, nc, E, err in hist:
            drift.append(abs(E - E0) / abs(E0))
            if len(pc) == 1 and len(nc) == 1:
                xp = unwrap_idx(pc[0][0], 10, N)
                xn = unwrap_idx(nc[0][0], 10, N)
                if xn < xp:
                    xp, xn = xn, xp
                sep.append((t, xn - xp))
                mid_dev.append(abs(0.5 * (xp + xn) - mid0))
            elif len(pc) == 0 and len(nc) == 0:
                if tann is None:
                    tann = t
        data[d0] = {"hist": hist, "E0": E0, "sep": sep, "mid_dev": mid_dev,
                    "drift": drift, "tann": tann}
    return N, dlist, data

def report_main(N, dlist, data):
    ok1 = all(data[d]["tann"] is not None for d in dlist)
    det1 = [f"d0={d}: tann={data[d]['tann']}" for d in dlist]
    for d in dlist:
        s = [v for _, v in data[d]["sep"]]
        ok1 = ok1 and all(s[i + 1] <= s[i] for i in range(len(s) - 1))
        ok1 = ok1 and s[-1] == 2
    tlist = [data[d]["tann"] for d in dlist]
    ok1 = ok1 and all(tlist[i + 1] > tlist[i] for i in range(len(tlist) - 1))
    report("C1 吸引与湮灭（d0=4..12）", ok1, "; ".join(det1) + " (tann 严格递增)")

    ok2 = True
    det2 = []
    for d in dlist:
        md = max(data[d]["mid_dev"]) if data[d]["mid_dev"] else 0.0
        ok2 = ok2 and md <= 1.0
        det2.append(f"d0={d}: max_mid_dev={md:.2f}")
    report("C2 质心不动（中点偏移<=1格）", ok2, "; ".join(det2))

    ok3 = True
    det3 = []
    for d in dlist:
        dr = max(data[d]["drift"])
        ok3 = ok3 and dr <= 1e-4
        det3.append(f"d0={d}: drift={dr:.2e}")
    report("C3 能量守恒（相对漂移<=1e-4）", ok3, "; ".join(det3))

    s6 = [v for _, v in data[6]["sep"]]
    ch = sorted(set(s6[i + 1] - s6[i] for i in range(len(s6) - 1)))
    ok4 = all(v % 2 == 0 for v in s6) and set(ch).issubset({0, -2})
    report("C4 分离整格跳变读数（d0=6）", ok4, f"sep={s6} changes={ch}")

def make_figure(N, dlist, data):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    cols = {4: "#2a7f2a", 6: "#c0392b", 8: "#2b6cb0", 10: "#805ad5", 12: "#b7791f"}
    for d in dlist:
        ts = [t for t, _ in data[d]["sep"]]
        ss = [s for _, s in data[d]["sep"]]
        ax[0].plot(ts, ss, "o-", ms=3, color=cols[d], label=f"d0={d}")
        th = [t for t, _, _, _, _, _ in data[d]["hist"]]
        ax[1].semilogy(th, data[d]["drift"], color=cols[d], label=f"d0={d}")
    ax[0].set_xlabel("t")
    ax[0].set_ylabel("core separation")
    ax[0].set_title("C1 separation vs time")
    ax[0].legend(fontsize=8)
    ax[1].set_xlabel("t")
    ax[1].set_ylabel("|E-E0|/E0")
    ax[1].set_title("C3 energy drift")
    ax[1].legend(fontsize=8)
    th0 = phase_pair(N, 10.5, 16.5, 16.5, 16.5)
    w, _ = wind2d(th0)
    ax[2].imshow(np.mod(th0, 2 * np.pi), origin="lower", cmap="twilight")
    ax[2].set_title("initial vortex pair phase (d0=6)")
    ax[2].set_xlabel("x")
    ax[2].set_ylabel("y")
    plt.tight_layout()
    plt.savefig(IMG, dpi=150)
    print(f"saved figure: {IMG}")


if __name__ == "__main__":
    print("=" * 72)
    print("criterion 2196: defect-line pair interaction recon")
    print("=" * 72)
    run_s1()
    N, dlist, data = run_main()
    report_main(N, dlist, data)
    make_figure(N, dlist, data)
    print("-" * 72)
    print(f"summary: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        raise SystemExit(1)

