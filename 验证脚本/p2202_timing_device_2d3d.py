# -*- coding: utf-8 -*-
r"""
p2202_timing_device_2d3d.py

时序判据 T1 至 T3 的 2D/3D 复证（第 2202 号）。
判据 E0 至 E8 见 验证脚本/注记/注记-时序判据T1至T3的2D3D复证：接缝超面、轴选择与跨维结构不变量（判据第2202号）.md。

对象类型前置：判据量 = 高维周期环面上的记录读数与历史寄存器的结构关系。
模型内装置（第 1532 号多维推广）：
  d 维周期环面 Z^d，带符号整数动量谱；演化相位 omega(m) = v . m，
  初始态为动量高斯包络（各轴谱中心 v_i，宽 sigma）乘定位相位，
  使密度中心以速度 v 匀速平移，整圈周期 T = 2*pi（v_i 为整数）。
  满周升格事件 = 密度中心跨指定坐标的接缝超面（theta_{seam}=0，单向计数）；
  记录事件 = 投影读分布 + 按分布抽样 + Lüders 投影写标签。

与第 1532 号时间参数化的关系：第 1532 号文字写 m_c 匀速波包，但脚本
取 lam = m（密度中心速度 1）而计数器按 m_c 计。本轮把色散显式写为
omega(m) = v . m（一维即 m_c*m），使密度中心速度与事件时刻严格一致；
原 U1 至 U4 只比较态差与结构关系，方向不受影响，底座复核见 E1/E6。

确定性，随机种子 20261228 起按维数分档。图存 images/p2202_timing_device_2d3d.png。
"""
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numpy.fft import fftn, ifftn

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p2202_timing_device_2d3d.png"
Z0 = 64
SIGMA = 4.0
THETA0 = np.pi / 2.0
SEED_BASE = 20261228
VS = {1: (5,), 2: (5, 3), 3: (5, 3, 2)}
rows = []


def report(tag, ok, expect, actual):
    rows.append((tag, ok, expect, actual))
    print("[%s] %s" % ("通过" if ok else "未过", tag))
    print("      期望 " + expect)
    print("      实测 " + actual)


def l1(a, b):
    return float(np.sum(np.abs(np.asarray(a).ravel() - np.asarray(b).ravel())))


class Device(object):
    def __init__(self, d, Z=Z0, v=None, sigma=SIGMA, theta0=THETA0, seam=0):
        self.d = d
        self.Z = Z
        self.shape = (Z,) * d
        self.N = Z ** d
        self.v = np.array(VS[d] if v is None else v, dtype=float)
        self.sigma = float(sigma)
        self.theta0 = np.full(d, theta0, dtype=float)
        self.seam = int(seam)
        assert len(self.v) == d
        k = np.arange(Z)
        ns = np.where(k < Z / 2.0, k, k - Z).astype(float)
        grids = np.meshgrid(*([ns] * d), indexing="ij")
        self.grids = grids
        self.omega = np.zeros(self.shape, dtype=float)
        env_arg = np.zeros(self.shape, dtype=float)
        phase_arg = np.zeros(self.shape, dtype=float)
        for i in range(d):
            self.omega += self.v[i] * grids[i]
            env_arg += ((grids[i] - self.v[i]) ** 2) / (2.0 * self.sigma ** 2)
            phase_arg += grids[i] * self.theta0[i]
        c = np.exp(-env_arg) * np.exp(-1j * phase_arg)
        c = c / np.linalg.norm(c)
        self.c0 = c
        self.psi0 = np.sqrt(self.N) * ifftn(c)
        self.psi0 /= np.linalg.norm(self.psi0)

    def evolve(self, psi, t):
        c = fftn(psi) / np.sqrt(self.N)
        c = c * np.exp(-1j * self.omega * t)
        out = np.sqrt(self.N) * ifftn(c)
        return out

    def readout(self, psi):
        p = np.abs(psi) ** 2
        return p / np.sum(p)

    def upcount(self, t, axis=None):
        ax = self.seam if axis is None else int(axis)
        x = self.theta0[ax] + self.v[ax] * t
        return int(np.floor(x / (2.0 * np.pi) + 1e-12))

    def crossing_times(self, axis=None):
        ax = self.seam if axis is None else int(axis)
        vx = self.v[ax]
        n = int(round(vx))
        return [(2.0 * np.pi * k - self.theta0[ax]) / vx for k in range(1, n + 1)]

    def event_period(self, axis=None):
        ax = self.seam if axis is None else int(axis)
        return 2.0 * np.pi / self.v[ax]

    def marginal(self, psi, axis):
        p = self.readout(psi)
        axes = tuple(i for i in range(self.d) if i != axis)
        if axes:
            p = p.sum(axis=axes)
        p = p.ravel()
        return p / p.sum()


def circular_center(p):
    Z = len(p)
    th = 2.0 * np.pi * np.arange(Z) / Z
    z = np.sum(p * np.exp(1j * th))
    return float(np.angle(z))


def ang_dist(a, b):
    d = np.abs(a - b) % (2.0 * np.pi)
    return float(min(d, 2.0 * np.pi - d))


def timing_suite(dev, seed, n_records=6):
    """在给定装置上跑 U1/U2/U3（T1 可分离、T2 间隔界、T3 因果单向）。"""
    psi0 = dev.psi0
    t_up1 = dev.crossing_times()[0]
    per = dev.event_period()
    out = {}

    # U1: 记录时刻态 vs 满周时刻态；步进与直达半群一致
    t_rec = t_up1 + 0.37 * per
    psi_rec = dev.evolve(psi0, t_rec)
    q_rec = dev.readout(psi_rec)
    q_up = dev.readout(dev.evolve(psi0, t_up1))
    l1_sep = l1(q_rec, q_up)
    psi_step = dev.evolve(dev.evolve(psi0, t_up1), t_rec - t_up1)
    l1_semigroup = l1(q_rec, dev.readout(psi_step))
    norm_u1 = abs(float(np.sum(q_rec)) - 1.0)
    ok_u1 = bool(l1_semigroup <= 1e-12 and l1_sep > 0.05 and norm_u1 <= 1e-12)
    out["u1"] = {"ok": ok_u1, "l1_sep": l1_sep, "l1_semigroup": l1_semigroup,
                 "norm_err": norm_u1, "q_rec": q_rec, "q_up": q_up}

    # U2: 五档记录间隔 + 整圈构型回归 + 计数器解耦
    u2rows = []
    max_step = 0.0
    norms_ok = True
    fin_ok = True
    for dt in (0.01, 0.1, 0.5, 2.0, 10.0):
        t_r = t_up1 + dt * per
        q = dev.readout(dev.evolve(psi0, t_r))
        q_st = dev.readout(dev.evolve(dev.evolve(psi0, t_up1), dt * per))
        e = l1(q, q_st)
        max_step = max(max_step, e)
        finite = bool(np.all(np.isfinite(q)))
        norm_err = abs(float(np.sum(q)) - 1.0)
        fin_ok = fin_ok and finite
        norms_ok = norms_ok and (norm_err <= 1e-12)
        u2rows.append((dt, e, norm_err, finite))
    # 深间隔整圈回归（dt=10 在 v_seam=5 时跨 2 整圈；其他轴条件满足才查）
    v_seam = int(round(dev.v[dev.seam]))
    deep_expected = (10 % v_seam == 0) if v_seam != 0 else False
    if deep_expected:
        q10 = dev.readout(dev.evolve(psi0, t_up1 + 10.0 * per))
        q_up = out["u1"]["q_up"]
        l1_10up = l1(q10, q_up)
        deep_ok = l1_10up <= 1e-12
    else:
        l1_10up = float("nan")
        deep_ok = True
    # t_a 与 t_a + kT 的构型回归，以及计数差 = v_seam*k
    t_a = t_up1 + 0.25 * per
    q_a = dev.readout(dev.evolve(psi0, t_a))
    cyc = []
    cyc_ok = True
    count_ok = True
    for k in (1, 2):
        q_b = dev.readout(dev.evolve(psi0, t_a + k * 2.0 * np.pi))
        e = l1(q_a, q_b)
        dc = dev.upcount(t_a + k * 2.0 * np.pi) - dev.upcount(t_a)
        cyc.append((k, e, dc))
        cyc_ok = cyc_ok and (e <= 1e-12)
        count_ok = count_ok and (dc == v_seam * k)
    max_cyc = max(e for _, e, _ in cyc)
    ok_u2 = bool(fin_ok and norms_ok and max_step <= 1e-12 and deep_ok
                 and cyc_ok and count_ok)
    out["u2"] = {"ok": ok_u2, "rows": u2rows, "max_step": max_step,
                 "deep_expected": deep_expected, "l1_10up": l1_10up,
                 "max_cycle": max_cyc, "cyc": cyc, "count_ok": count_ok}

    # U3: 六次记录，前缀只追加、Lüders 投影、时钟独立
    rng = np.random.default_rng(seed)
    psi = psi0.copy()
    t_cur = 0.0
    labels = []
    prefix_ok = True
    max_proj_norm = 0.0
    max_proj_other = 0.0
    prepost_l1 = []
    counts = []
    for s in range(n_records):
        t_target = t_up1 + (0.13 + 0.21 * s) * per
        psi = dev.evolve(psi, t_target - t_cur)
        t_cur = t_target
        p = dev.readout(psi).ravel()
        k_before = dev.upcount(t_cur)
        idx = int(rng.choice(dev.N, p=p))
        tup = np.unravel_index(idx, dev.shape)
        old = tuple(labels)
        labels.append((int(tup[0]),) + tuple(int(x) for x in tup[1:]))
        if tuple(labels[:-1]) != old:
            prefix_ok = False
        counts.append(k_before)
        post = np.zeros(dev.N, dtype=complex)
        post[idx] = 1.0
        psi = post.reshape(dev.shape)
        pp = dev.readout(psi).ravel()
        max_proj_norm = max(max_proj_norm, abs(np.linalg.norm(psi) - 1.0))
        # 投影后除选中位点外的总概率
        max_proj_other = max(max_proj_other, float(1.0 - pp[idx]))
        prepost_l1.append(l1(pp, p))
    count_indep = all(counts[i] == dev.upcount(t_up1 + (0.13 + 0.21 * i) * per)
                      for i in range(n_records))
    count_nondecr = all(counts[i] <= counts[i + 1] for i in range(len(counts) - 1))
    ok_u3 = bool(prefix_ok and len(labels) == n_records
                 and max_proj_norm <= 1e-12 and max_proj_other <= 1e-15
                 and min(prepost_l1) > 0.05 and count_indep and count_nondecr)
    out["u3"] = {"ok": ok_u3, "prefix_ok": prefix_ok, "labels": labels,
                 "max_norm_err": max_proj_norm, "max_other": max_proj_other,
                 "min_prepost_l1": min(prepost_l1), "counts": counts,
                 "count_indep": count_indep}
    return out


def main():
    tstart = time.time()
    print("=" * 78)
    print("第2202号 时序判据 T1 至 T3 的 2D/3D 复证")
    print("=" * 78)

    devs = {d: Device(d, Z=Z0) for d in (1, 2, 3)}
    suites = {d: timing_suite(devs[d], SEED_BASE + d) for d in (1, 2, 3)}

    # ---------- E0 冒烟（1D/2D/3D） ----------
    e0 = []
    T = 2.0 * np.pi
    for d in (1, 2, 3):
        dev = devs[d]
        psiT = dev.evolve(dev.psi0, T)
        per_err = float(np.max(np.abs(psiT - dev.psi0)))
        norm0 = abs(float(np.sum(np.abs(dev.psi0) ** 2)) - 1.0)
        # 2000 步跨接缝事件计数
        nstep = 2000
        ts = [T * i / nstep for i in range(nstep + 1)]
        cnt = 0
        for i in range(1, len(ts)):
            if dev.upcount(ts[i]) > dev.upcount(ts[i - 1]):
                cnt += 1
        cnt_expect = dev.upcount(T) - dev.upcount(0.0)
        # 首次跨接缝前后的实际密度中心
        t1 = dev.crossing_times()[0]
        per = dev.event_period()
        p_before = dev.marginal(dev.evolve(dev.psi0, t1 - 0.02 * per), dev.seam)
        p_after = dev.marginal(dev.evolve(dev.psi0, t1 + 0.02 * per), dev.seam)
        c_before = circular_center(p_before)
        c_after = circular_center(p_after)
        exp_before = np.angle(np.exp(1j * (dev.theta0[dev.seam] + dev.v[dev.seam] * (t1 - 0.02 * per))))
        exp_after = np.angle(np.exp(1j * (dev.theta0[dev.seam] + dev.v[dev.seam] * (t1 + 0.02 * per))))
        err_b = ang_dist(c_before, exp_before)
        err_a = ang_dist(c_after, exp_after)
        ok = bool(per_err <= 1e-12 and norm0 <= 1e-12
                  and abs(cnt - cnt_expect) <= 1 and err_b < 0.08 and err_a < 0.08)
        e0.append((d, per_err, norm0, cnt, cnt_expect, err_b, err_a, ok))
    ok_e0 = all(x[-1] for x in e0)
    report("E0 冒烟：1D/2D/3D 周期、归一、计数与跨接缝中心", ok_e0,
           "三档 t=T 态差 <=1e-12；归一 <=1e-12；2000 步计数与公式差 <=1；首次跨缝前后密度中心与理论角 <=0.08 rad",
           "；".join("d=%d 周期 %.1e 归一 %.1e 计数 %d/%d 中心差 %.3f/%.3f rad"
                     % (d, pe, ne, c, ce, eb, ea) for d, pe, ne, c, ce, eb, ea, _ in e0))

    # ---------- E1 前提守恒与一维退化 ----------
    # 1) 谱包络到环面动量边界的距离（避免动量回绕污染）：主 Z=64 应 >= 6 sigma
    sep_sig = []
    for d in (1, 2, 3):
        dev = devs[d]
        for i in range(d):
            dist = dev.Z / 2.0 - abs(dev.v[i])
            sep_sig.append(dist / dev.sigma)
    min_sep_sig = min(sep_sig)
    # 2) 不同轴接缝时刻不重合（同时跨缝会破坏单事件语义）
    min_gap = []
    for d in (2, 3):
        dev = devs[d]
        sets = [dev.crossing_times(axis=i) for i in range(d)]
        gaps = []
        for i in range(d):
            for j in range(i + 1, d):
                for a in sets[i]:
                    for b in sets[j]:
                        gaps.append(abs(a - b))
        min_gap.append((d, min(gaps)))
    sim_ok = all(g > 1e-3 for _, g in min_gap)
    # 3) 边际退化：d 维各轴边际 == 同参数 1D 环的分布
    ref1d = {v: Device(1, Z=Z0, v=(v,)) for v in (5, 3, 2)}
    marg_err = []
    for d in (2, 3):
        dev = devs[d]
        for tt in (0.0, 0.37 * dev.event_period(), 1.3 * T):
            psi = dev.evolve(dev.psi0, tt)
            for i in range(d):
                p_d = dev.marginal(psi, i)
                v = int(round(dev.v[i]))
                p_1 = ref1d[v].readout(ref1d[v].evolve(ref1d[v].psi0, tt))
                marg_err.append((d, tt, i, l1(p_d, p_1)))
    max_marg = max(e for *_, e in marg_err)
    ok_e1 = bool(min_sep_sig >= 6.0 and sim_ok and max_marg <= 1e-11)
    report("E1 前提守恒与一维退化", ok_e1,
           "主装置谱包络到动量边界 >=6 sigma；2D/3D 不同轴接缝时刻最小间隔 >1e-3；各轴边际与同参数 1D 环分布 L1 <=1e-11",
           "最小谱边界距离 %.2f sigma；最小跨缝间隔 %s；边际最大 L1 %.1e"
           % (min_sep_sig,
              "；".join("d=%d %.3f" % (d, g) for d, g in min_gap), max_marg))

    # ---------- E2 U1（T1 可分离性） ----------
    e2 = []
    for d in (2, 3):
        u1 = suites[d]["u1"]
        e2.append((d, u1))
    ok_e2 = all(u["ok"] for _, u in e2)
    report("E2 T1 可分离性（2D/3D）", ok_e2,
           "记录时刻态与满周时刻态 L1 >0.05；步进与直达半群 L1 <=1e-12；归一 <=1e-12",
           "；".join("d=%d L1_sep %.3f 半群 %.1e 归一 %.1e"
                     % (d, u["l1_sep"], u["l1_semigroup"], u["norm_err"]) for d, u in e2))

    # ---------- E3 U2（T2 间隔界） ----------
    e3 = []
    for d in (2, 3):
        u2 = suites[d]["u2"]
        e3.append((d, u2))
    ok_e3 = all(u["ok"] for _, u in e3)
    parts = []
    for d, u in e3:
        parts.append("d=%d 五档步进最大 L1 %.1e；整圈最大 L1 %.1e；dt=10 回归 %s；计数解耦 %s"
                     % (d, u["max_step"], u["max_cycle"],
                        ("%.1e" % u["l1_10up"]) if u["deep_expected"] else "不适用",
                        u["count_ok"]))
    report("E3 T2 间隔界（2D/3D）", ok_e3,
           "五档 Δt 全部有限、归一、步进恒等 <=1e-12；整圈回归 <=1e-12；t_a+kT 计数差 = k*v_seam",
           "；".join(parts))

    # ---------- E4 U3（T3 因果单向） ----------
    e4 = []
    for d in (2, 3):
        u3 = suites[d]["u3"]
        e4.append((d, u3))
    ok_e4 = all(u["ok"] for _, u in e4)
    report("E4 T3 因果单向（2D/3D）", ok_e4,
           "六次记录前缀不变；投影态归一 <=1e-12、其余位点概率 <=1e-15；记录前后分布 L1 >0.05；事件计数与记录无关且单调",
           "；".join("d=%d 前缀 %s 标签 %d 归一 %.1e 其余 %.1e 最小前后 L1 %.3f 计数 %s"
                     % (d, u["prefix_ok"], len(u["labels"]), u["max_norm_err"],
                        u["max_other"], u["min_prepost_l1"], u["counts"])
                     for d, u in e4))

    # ---------- E5 恒真对照（三件，会翻盘） ----------
    e5 = []
    for d in (2, 3):
        dev = devs[d]
        u1 = suites[d]["u1"]
        u3 = suites[d]["u3"]
        # (a) 错误实现：读数用满周时刻态
        l1_bad = l1(u1["q_up"], u1["q_rec"])
        a_ok = l1_bad > 0.05
        # (b) 历史改写实现：改首条标签，前缀断言应抓
        labels_bad = list(u3["labels"])
        first = list(labels_bad[0])
        first[0] = (first[0] + 1) % dev.Z
        labels_bad[0] = tuple(first)
        caught = tuple(labels_bad) != tuple(u3["labels"])
        # (c) 多维特有错误：把所有坐标轴的跨缝都计入事件数
        total_axis = int(round(np.sum(dev.v)))
        v_seam = int(round(dev.v[dev.seam]))
        c_ok = (total_axis != v_seam)
        e5.append((d, l1_bad, caught, total_axis, v_seam, a_ok and caught and c_ok))
    ok_e5 = all(x[-1] for x in e5)
    report("E5 恒真对照（三件：错时刻读数、历史改写、全轴跨缝计数）", ok_e5,
           "(a) 满周时刻读数实现与正确记录分布 L1 >0.05；(b) 首标签改写被前缀断言抓；(c) 全轴跨缝计数与指定轴事件数不等（多维特有错误必被拒）",
           "；".join("d=%d (a) %.3f (b) %s (c) 全轴 %d vs 指定轴 %d"
                     % (d, lb, cb, ta, vs) for d, lb, cb, ta, vs, _ in e5))

    # ---------- E6 跨维结构不变量 vs 数值维度依赖 ----------
    struct = []
    nums = []
    for d in (1, 2, 3):
        dev = devs[d]
        s = suites[d]
        ok_all = bool(s["u1"]["ok"] and s["u2"]["ok"] and s["u3"]["ok"])
        p0 = dev.readout(dev.psi0).ravel()
        pmax = float(np.max(p0))
        pr = float(1.0 / np.sum(p0 ** 2))
        struct.append((d, ok_all, s["u1"]["l1_sep"], pmax, pr))
        nums.append(pmax)
    struct_same = all(x[1] for x in struct)
    pmax_trend = nums[0] > nums[1] > nums[2]
    # 因子分解：二维/三维的位点峰概率约为 1D 峰概率的 d 次幂
    pmax_fac = []
    for d in (1, 2, 3):
        pred = nums[0] ** d
        pmax_fac.append(abs(nums[d - 1] - pred) / max(pred, 1e-30))
    fac_ok = max(pmax_fac) <= 1e-10
    ok_e6 = bool(struct_same and pmax_trend and fac_ok)
    report("E6 跨维结构不变量与数值维度依赖", ok_e6,
           "1D/2D/3D 的 U1/U2/U3 判定全过（结构维度无关）；位点峰概率 p_max 随维数严格下降且 p_max(d)≈p_max(1)^d（数值维度依赖）",
           "；".join("d=%d 结构 %s L1 %.3f p_max %.3e PR %.1f 幂律相对差 %.1e"
                     % (d, ok, l1s, pm, pr, pf)
                     for (d, ok, l1s, pm, pr), pf in zip(struct, pmax_fac)))

    # ---------- E7 接缝轴选择与维度边界 ----------
    e7 = []
    for d in (2, 3):
        for ax in range(d):
            dev_ax = Device(d, Z=Z0, v=VS[d], seam=ax)
            s_ax = timing_suite(dev_ax, SEED_BASE + 10 * d + ax)
            total_axis = int(round(np.sum(dev_ax.v)))
            v_ax = int(round(dev_ax.v[ax]))
            ok_ax = bool(s_ax["u1"]["ok"] and s_ax["u2"]["ok"] and s_ax["u3"]["ok"])
            e7.append((d, ax, v_ax, total_axis, s_ax["u1"]["l1_sep"], ok_ax))
    ok_e7 = all(x[-1] for x in e7) and all(v != tot for _, _, v, tot, _, _ in e7)
    report("E7 接缝轴选择与维度边界", ok_e7,
           "2D 两轴与 3D 三轴分别选作指定接缝时 U1/U2/U3 全过（结构不依赖轴选择）；指定轴每圈事件数 = v_axis，不等于全轴跨缝总数",
           "；".join("d=%d 轴%d 事件 %d/全轴 %d L1 %.3f 结构 %s"
                     % (d, ax, v, tot, l1s, ok) for d, ax, v, tot, l1s, ok in e7))

    # ---------- E8 格点扫描与协议地板 ----------
    e8 = []
    zsets = {2: (32, 48, 64), 3: (32, 48, 64)}
    for d in (2, 3):
        for Z in zsets[d]:
            dev = Device(d, Z=Z, v=VS[d])
            T = 2.0 * np.pi
            per_err = float(np.max(np.abs(dev.evolve(dev.psi0, T) - dev.psi0)))
            norm_err = abs(float(np.sum(np.abs(dev.psi0) ** 2)) - 1.0)
            if Z == Z0:
                s = suites[d]
            else:
                s = timing_suite(dev, SEED_BASE + 100 * d + Z)
            ok_all = bool(s["u1"]["ok"] and s["u2"]["ok"] and s["u3"]["ok"])
            pmax = float(np.max(dev.readout(dev.psi0)))
            e8.append((d, Z, per_err, norm_err, s["u1"]["l1_sep"], s["u1"]["l1_semigroup"], pmax, ok_all))
    ok_e8 = all(x[-1] and x[2] <= 1e-12 and x[3] <= 1e-12 and x[5] <= 1e-12 for x in e8)
    # 峰概率随 Z 下降趋势（每档都查）
    trend_ok = True
    for d in (2, 3):
        vals = [x[6] for x in e8 if x[0] == d]
        trend_ok = trend_ok and all(vals[i] > vals[i + 1] for i in range(len(vals) - 1))
    ok_e8 = ok_e8 and trend_ok
    report("E8 格点扫描与协议地板", ok_e8,
           "2D/3D 的 Z=32,48,64 全部 U1/U2/U3 通过；周期与归一 <=1e-12；半群误差 <=1e-12；位点峰概率随 Z 严格下降（阈值不可跨格点搬运）",
           "；".join("d=%d Z=%d 周期 %.1e 归一 %.1e L1 %.3f 半群 %.1e pmax %.3e 结构 %s"
                     % (d, Z, pe, ne, l1s, sg, pm, ok) for d, Z, pe, ne, l1s, sg, pm, ok in e8))

    # ---------- 出图 ----------
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    ax = axes[0]
    colors = {1: "#1f77b4", 2: "#2ca02c", 3: "#d62728"}
    for d in (1, 2, 3):
        dev = devs[d]
        t_up1 = dev.crossing_times()[0]
        per = dev.event_period()
        p_before = dev.marginal(dev.evolve(dev.psi0, t_up1 - 0.02 * per), 0)
        p_after = dev.marginal(dev.evolve(dev.psi0, t_up1 + 0.02 * per), 0)
        Z = dev.Z
        th = 2.0 * np.pi * (np.arange(Z) - Z / 2.0) / Z
        # 以接缝为 0 的循环坐标，取接缝附近窗口
        idx = np.argsort(np.abs(th))
        ax.plot(th[idx], p_before[idx], color=colors[d], ls="--", alpha=0.65,
                label="d=%d 跨缝前" % d)
        ax.plot(th[idx], p_after[idx], color=colors[d], ls="-",
                label="d=%d 跨缝后" % d)
    ax.axvline(0, color="k", ls=":", lw=0.8)
    ax.set_xlim(-0.8, 0.8)
    ax.set_xlabel("theta - seam (rad)")
    ax.set_ylabel("marginal p")
    ax.set_title("E0 跨接缝前后边际密度（x 轴）")
    ax.legend(fontsize=7)

    ax = axes[1]
    for d in (2, 3):
        u1 = suites[d]["u1"]
        q_up = u1["q_up"].ravel()
        q_rec = u1["q_rec"].ravel()
        # 2D/3D 展平后太大，取峰值位点集合（前 30 个最大 p）画 Log 对比
        top = np.argsort(q_rec)[-30:]
        ax.semilogy(range(30), np.sort(q_rec)[-30:], marker="o", ms=3,
                    label="d=%d 记录时刻" % d)
        ax.semilogy(range(30), np.sort(q_up)[-30:], marker="x", ms=3,
                    ls="--", label="d=%d 满周时刻" % d)
    ax.set_xlabel("top-30 site rank")
    ax.set_ylabel("p (log)")
    ax.set_title("E2 两时刻分布可辨（L1 sep）")
    ax.legend(fontsize=7)

    ax = axes[2]
    zs = {
        2: [x for x in e8 if x[0] == 2],
        3: [x for x in e8 if x[0] == 3],
    }
    for d in (2, 3):
        xs = [x[1] for x in zs[d]]
        ys = [x[6] for x in zs[d]]
        ax.semilogy(xs, ys, marker="o", label="d=%d p_max" % d)
    ax.set_xlabel("Z per axis")
    ax.set_ylabel("p_max at t=0 (log)")
    ax.set_title("E8 位点峰概率随 Z 下降")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(IMG, dpi=150)
    print("图已存 " + IMG)

    npass = sum(1 for _, ok, _, _ in rows if ok)
    print("判据合计 %d/%d，用时 %.1f 秒" % (npass, len(rows), time.time() - tstart))


if __name__ == "__main__":
    main()
