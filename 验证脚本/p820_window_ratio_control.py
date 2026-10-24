"""第 820 号：窗口覆盖宽度数是阶次候选的控参量吗（判定轮）

起因
  第 811 号在两类探测窗口协议上测同一模型的偏离度标度幂次，得到两个不同
  的读数：随半宽缩放窗口（W = 26.65 * ell）给 dev ∝ x^(+0.4813)，固定格数
  窗口（W = 30 格）给 dev ∝ x^(+0.8625)。两轮之差 - 折算到 (a/ell) 口径后
  - 一个接近整幂 1（半阶），一个接近整幂 2（四阶差分类误差）。第 811 号
  结论其七据此提出一个假设：窗口覆盖宽度数 W/ell 是阶次候选的控参量，故
  判定哪个阶次候选为真，须固定 W/ell 后再读幂次。本轮就是那个判定轮。

理论期望（先立，后实现）
  第 811 号的两类协议在 W/ell 轴上并非两个点，而是两种「走法」：固定格数
  窗口下 W/ell 随 K 单调变（k = 4 档实测 6.664、9.425、13.329、18.850），
  随半宽缩放窗口下 W/ell 恒为 26.65。两者混用了「窗口半径」与「窗口覆盖
  宽度数」两个变量，故两读数之差无法归给任何一个。本轮把两者分开：让
  W/ell 成为一个可独立设定的控制轴，在一个固定 k 档上把它从 6 扫到 40，
  每个 W/ell 点上照常扫 K 并将 dev 对 x = K/k 拟合。

  若 W/ell 果真是阶次控参量，则须同时出现三件事：
  (1) 幂次随 W/ell 单调过渡，且过渡区间落在两类协议各自的 W/ell 之间；
  (2) 在同一 W/ell 上，两个不同 k 档给出同一幂次（W/ell 只依赖无量纲组
      与窗口设定，故同 W/ell 的两档是同一测量条件）；
  (3) 幂次在 W/ell 的两端趋于稳定值（大 W/ell 端应回到半阶一侧，小 W/ell
      端应回到四阶差一侧），即在两端出现平台。

  若 W/ell 不是控参量，则幂次应随 W/ell 基本不动，两 k 档的读数差也就不能
  归给窗口覆盖宽度数，第 811 号结论其七的判定轮提议即被否证。判否不等于
  判负：判否说明「阶次候选」这个提法本身须另找控制量，而不是说明哪个阶次
  为真。

  须先排掉一个混淆。窗口半径同时影响两件事：一是窗口内包含多少结构（由
  W/ell 度量），二是窗口边界的势能面是否切在 kink 尾巴上（由 W 的绝对值
  与 kink 衰减长度之比度量，即 W/ell 本身）。两者在本模型里不是独立的：
  kink 的衰减长度就是 ell，故 W/ell 同时是「覆盖多少」与「切在哪」。这一
  点无法在本轮内分开，须在注记的边界声明里写明：本轮测的是「窗口半径
  按半宽折算后的倍数」这一单一控制量，不主张它等于「覆盖的结构数」。

判据量（逐字继承，不改）
  相对论形状偏离度 dev = rms(R) / mean(|dE|)，其中 R = dE - M*g1，
  g1 = c_s^2 * (1/sqrt(1 - (v/c_s)^2) - 1)，M = sum(g1*dE)/sum(g1^2)。
  deviation 函数逐字继承第 810、811 号实现，一行不改。

判据
  Q1 幂次随 W/ell 的单调性：把各 W/ell 点的幂次按 W/ell 升序排列，须单调
     递减（允许相邻点逆序幅度不超过容差）。方向由第 811 号已测的两端定：
     固定格数窗口一侧（小 W/ell）幂次大（+0.8625），随半宽缩放窗口一侧
     （大 W/ell）幂次小（+0.4813）。故「W/ell 增大则幂次减小」是这条控制
     轴的预期方向，反方向出现才算异常。
  Q2 平台检验：第 811 号结论其七把两个阶次候选说成两个稳定端，若此图像成立，
     则幂次在扫程两端应各自趋于常值（端内极差远小于过渡段的变化）。本轮把
     它写成可判否的形式：两端各自做分段斜率，端段斜率的绝对值须小于中段
     斜率绝对值的一半。若两端斜率反而更陡，则「两个稳定端」的图像不成立，
     读数沿这条轴连续滑动而不收敛到两个候选之一。
  Q3 过渡段位置：幂次跨越两端参照值中点的位置落在两类协议各自的 W/ell
     之间（6.664 至 26.65 之间）。此条判的是「差能被这条轴解释」，不要求
     中点有精确解析值。
  Q4 跨 k 档同一性：在同一 W/ell 上，k = 4 与 k = 2 两档的幂次之差须在容差
     内。此条是 Q1 至 Q3 的前提：若同 W/ell 不同 k 给出不同幂次，则 W/ell
     不是完整控制量，Q1 至 Q3 的过渡不能归给它。
  Q5 恒真替身：只微调拟合区间、物理协议不动，幂次偏移须远小于过渡段总变化
     量。此条保证 Q1 至 Q3 看到的过渡不是拟合区间的伪影。
  Q6 描述读数（不判）：大 W/ell 端的幂次是否落回 +0.4813 附近（第 810 号
     基线），小 W/ell 端是否落到 +0.8625 附近（第 811 号 A 档）。只报不判，
     因为两端的稳定值本身是待测量。

容差预算
  幂次容差取 0.06。来源：第 810 号实测幂次标准误 0.0536（k = 4 档，四点
  拟合），第 811 号 k = 4 各协议标准误 0.1149 至 0.1216（同为四点）。故
  单点幂次的 2 sigma 约 0.11，但单调性与平台判据比较的是相邻点与端内点，
  其共同系统项（同一 k 档、同一速度档、同一静置协议）会抵消，只剩统计项。
  取 0.06 约为单点 1 sigma 的量级，用于「相邻点逆序」与「端内极差」两类
  判据；跨 k 档同一性（Q4）不比同一批数据的两份实现，故放宽到 0.15
  （两档各自 2 sigma 之和的方根）。
  Q2 的「三分之一」与 Q3 的区间取自第 811 号的实现读数，不是调出来的：过渡
  段总变化量的期望值是两类协议之差 0.3812，其一约为 0.127。
  Q5 的替身偏移门槛取过渡段总变化量的五分之一（约 0.076）。

模型与跨轮声明
  FK 链：位点势深 K、键刚度 k、格距 a，无量纲组 x = K/k，kink 半宽
  ell = sqrt(k)/(2*pi*sqrt(K))（格），格点能隙 2*pi*sqrt(K)。本轮只动窗口
  半径与 k 档，判据量、速度档、静置协议一律沿用第 810 号基线，不重开机制
  归属。读数与第 767、810、811 号不逐位可比（k 档集合不同），只在包络
  意义上核对（Q6 与两处参照值）。

窗口半径的整数化
  W 以格为单位取整，故给定 W/ell 时 W = max(10, int(round(ratio * ell)))，
  实际覆盖宽度数为 W/ell 而非设定值。小 ell 档（k = 4、K = 0.04 档 ell =
  1.5915 格）的量化偏差最大：ratio 取 6 时 W = 10（下限所致），实际 W/ell
  = 6.283；ratio 取 40 时 W = 64，实际 40.21。故本轮一律按实际 W/ell 记录
  并作图，判据用实际值，不用设定值。

可逆性等级：判据稳健（判据量逐字继承，控制轴显式标注实际值）。
"""

import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

N = 1400
cN = 700
dt = 0.01

# 两个 k 档用于跨档同一性；K 档按 k 取使 x = K/k 落在同一集合上
KSETS = {
    4.0: (0.005, 0.01, 0.02, 0.04),
    2.0: (0.0025, 0.005, 0.01, 0.02),
}

BETAS = (0.20, 0.35, 0.50, 0.65, 0.80)
GAMMA = 0.05
REL_REF = 0.02
NREL_REF = 12000
NB0 = 60000

# 窗口覆盖宽度数扫描轴（设定值；实际值按 ell 整数化后记录）
RATIOS = (6.0, 8.0, 10.0, 13.0, 17.0, 21.0, 26.65, 33.0, 40.0)

FIT_LO, FIT_HI = 1.0 / 3.0, 2.0 / 3.0
FIT_LO_FAKE, FIT_HI_FAKE = 0.32, 0.68

SLOPE_TOL = 0.06
CROSS_K_TOL = 0.15
FAKE_FRAC = 5.0

REF_810 = 0.4813      # 第 810 号 k=4 基线幂次
REF_811_A = 0.8625    # 第 811 号 k=4 A 档（固定 W=30 格）幂次
REF_RATIO_SELF = 26.65
REF_RATIO_FIXED_LO = 6.664
REF_RATIO_FIXED_HI = 18.850

IMG_820 = r"D:\software\TianXingFC\images\p820_window_ratio_control.png"

k = 1.0
K = 0.0
w2 = 0.0
c_s = 1.0
ell = 1.0
Wd = 30


def set_params(kv, Kv):
    """设参数并按半宽自相似地定窗口半径（随后由调用方按协议覆盖）。"""
    global k, K, w2, c_s, ell, Wd
    k = float(kv)
    K = float(Kv)
    w2 = 2 * np.pi * K
    c_s = np.sqrt(k)
    ell = 1.0 / (2 * np.pi * np.sqrt(K / k))
    Wd = max(10, int(round(26.65 * ell)))


def set_window_ratio(ratio):
    """按设定的 W/ell 定窗口半径，返回实际覆盖宽度数。"""
    global Wd
    Wd = max(10, int(round(ratio * ell)))
    return Wd / ell


def accel(u, v):
    a = np.zeros_like(u)
    a[1:-1] = k * (u[2:] + u[:-2] - 2 * u[1:-1]) - w2 * np.sin(2 * np.pi * u[1:-1])
    return a


def kink_profile(x0):
    n = np.arange(N)
    el = 1.0 / (2 * np.pi * np.sqrt(K / k))
    return n + (2 / np.pi) * np.arctan(np.exp(np.clip((n - x0) / el, -700.0, 700.0)))


def center(u, half=8):
    w = u[1:] - u[:-1] - 1.0
    ks = int(np.argmax(w))
    lo, hi = max(0, ks - half), min(len(w), ks + half + 1)
    ww = np.clip(w[lo:hi], 0.0, None)
    return (np.arange(lo, hi) * ww).sum() / ww.sum() if ww.sum() > 1e-12 else np.nan


def window_energy(u, v, xc, wd):
    n = np.arange(N)
    ms = np.abs(n - xc) <= wd
    b = np.arange(N - 1)
    mb = np.abs(b + 0.5 - xc) <= wd
    E = 0.5 * np.sum(v[ms] ** 2) + np.sum(K * (1 - np.cos(2 * np.pi * u[ms])))
    E += 0.5 * k * np.sum((u[b[mb] + 1] - u[b[mb]] - 1.0) ** 2)
    return E


def relax_kink(nsteps, snap_at=0, gamma=GAMMA):
    """Verlet 静置，返回 (u, v, 快照)。gamma 仅作用于静置阶段。"""
    u = kink_profile(cN * 1.0)
    v = np.zeros(N)
    a = accel(u, v)
    snap = None
    for t in range(nsteps):
        u = u + dt * v + 0.5 * dt ** 2 * a
        a_new = accel(u, v + dt * a)
        v = v + 0.5 * dt * (a + a_new)
        if gamma:
            v = v * (1.0 - gamma * dt)
        u[0], u[-1] = 0.0, float(N)
        v[0] = v[-1] = 0.0
        a = a_new
        if snap_at and t + 1 == snap_at:
            snap = u.copy()
    return u, np.zeros(N), snap


def relax_steps():
    """静置步数按格点能隙 2*pi*sqrt(K) 的时间尺度 sqrt(1/K) 缩放。"""
    return max(3000, int(NREL_REF * np.sqrt(REL_REF / K)))


def run_boost(u_rest, v0, steps, wd, sample=20):
    """无阻尼推进，返回采样时间、质心位置、窗能量。"""
    u = u_rest.copy()
    v = -v0 * np.gradient(u_rest - np.arange(N))
    v[0] = v[-1] = 0.0
    a = accel(u, v)
    ts, xs, Ews = [], [], []
    for t in range(steps):
        u = u + dt * v + 0.5 * dt ** 2 * a
        a_new = accel(u, v + dt * a)
        v = v + 0.5 * dt * (a + a_new)
        u[0], u[-1] = 0.0, float(N)
        v[0] = v[-1] = 0.0
        a = a_new
        if t % sample == 0:
            xc = center(u)
            ts.append(t * dt)
            xs.append(xc)
            Ews.append(window_energy(u, v, xc, wd))
            if not np.isnan(xc) and xc > N - 100:
                break
    return np.array(ts), np.array(xs), np.array(Ews)


def deviation(v, dE):
    """返回 (M, 偏离度 rms 相对量, 相对论拟合相对残差)。逐字继承。"""
    g1 = c_s ** 2 * (1.0 / np.sqrt(1.0 - (v / c_s) ** 2) - 1.0)
    M = float(np.sum(g1 * dE) / np.sum(g1 ** 2))
    R = dE - M * g1
    dev = float(np.sqrt(np.mean(R ** 2)) / np.mean(np.abs(dE)))
    res = float(np.max(np.abs(R)) / np.max(np.abs(dE)))
    return M, dev, res


def loglin(x, y):
    """对数线性拟合，返回 (斜率, 截距, 残差平方和, 斜率标准误)。"""
    lx, ly = np.log(x), np.log(y)
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    rss = float(np.sum((ly - pred) ** 2))
    n = len(lx)
    if n > 2:
        s2 = rss / (n - 2)
        sxx = float(np.sum((lx - lx.mean()) ** 2))
        se = float(np.sqrt(s2 / sxx)) if sxx > 0 else float("inf")
    else:
        se = float("inf")
    return float(slope), float(intercept), rss, se


def dev_with_fit(raws, fit_lo, fit_hi):
    """按给定拟合区间由原始采样序列算 (dev, M, res, v_max)。"""
    rows = []
    for b, ts, xs, Ews, E_rest_w in raws:
        n1, n2 = int(len(ts) * fit_lo), int(len(ts) * fit_hi)
        ok = ~np.isnan(xs[n1:n2])
        if ok.sum() < 5:
            continue
        v_meas = np.polyfit(ts[n1:n2][ok], xs[n1:n2][ok], 1)[0]
        Ew_avg = np.mean(Ews[n2:]) if n2 < len(Ews) else np.mean(Ews[n1:])
        rows.append((b, v_meas, Ew_avg - E_rest_w))
    if len(rows) < 3:
        return float("nan"), float("nan"), float("nan"), float("nan")
    arr = np.array(rows)
    M, dev, res = deviation(arr[:, 1], arr[:, 2])
    return dev, M, res, float(arr[:, 1].max())


def measure_slope(kval, kv_ratio):
    """在给定 k 档与窗口覆盖宽度数上扫 K，返回 (幂次, 标准误, 实际 W/ell, devs)。"""
    devs = {}
    ratios = []
    for Kv in KSETS[kval]:
        set_params(kval, Kv)
        actual = set_window_ratio(kv_ratio)
        ratios.append(actual)
        nrel = relax_steps()
        u_rest, _, _ = relax_kink(2 * nrel, snap_at=nrel, gamma=GAMMA)
        x0 = center(u_rest)
        E_rest_w = window_energy(u_rest, np.zeros(N), x0, Wd)
        steps = max(6000, int(NB0 / np.sqrt(k)))
        raws = []
        for b in BETAS:
            ts, xs, Ews = run_boost(u_rest, b * c_s, steps, Wd)
            raws.append((b, ts, xs, Ews, E_rest_w))
        d, M, res, vmax = dev_with_fit(raws, FIT_LO, FIT_HI)
        if d == d:
            devs[Kv] = d
    if len(devs) < 3:
        return float("nan"), float("nan"), float(np.mean(ratios)), devs
    xs = np.array(sorted(devs)) / kval
    ys = np.array([devs[kk] for kk in sorted(devs)])
    sl, ic, rss, se = loglin(xs, ys)
    return sl, se, float(np.mean(ratios)), devs


def main():
    print("== 第 820 号：窗口覆盖宽度数是否为阶次控参量 ==")
    print(f"扫描轴 W/ell 设定值：{RATIOS}")
    print(f"k 档：{sorted(KSETS)}（K 档 {KSETS}）")

    rows = []          # (kval, ratio_set, ratio_actual, slope, se)
    for kval in sorted(KSETS.keys()):
        for r in RATIOS:
            sl, se, act, devs = measure_slope(kval, r)
            rows.append(dict(kval=kval, rset=r, ract=act, slope=sl, se=se,
                             devs=devs))
            if sl != sl:
                print(f"  k={kval} W/ell设定={r:.2f} 实际 {act:.3f}  速度档不足")
            else:
                ds = "  ".join(f"{kk:.5f}:{devs[kk] * 100:.4f}%"
                               for kk in sorted(devs))
                print(f"  k={kval} W/ell设定={r:.2f} 实际 {act:.3f}"
                      f"  幂次 {sl:+.4f}（标准误 {se:.4f}）")
                print(f"      dev {ds}")

    ok = [r for r in rows if r["slope"] == r["slope"]]

    # ---------- Q1 单调性 ----------
    def series(kval):
        s = [r for r in ok if r["kval"] == kval]
        s.sort(key=lambda z: z["ract"])
        return s

    print("\n[判据]")
    mono_pass = True
    mono_detail = []
    for kval in sorted(KSETS.keys()):
        s = series(kval)
        if len(s) < 4:
            mono_pass = False
            mono_detail.append((kval, "点数不足"))
            continue
        worst = 0.0
        for a, b in zip(s, s[1:]):
            d = b["slope"] - a["slope"]
            if d > SLOPE_TOL:
                worst = max(worst, d)
        mono_detail.append((kval, round(worst, 4)))
        if worst > SLOPE_TOL:
            mono_pass = False
    print(f"  Q1 幂次随 W/ell 单调递减（允许逆序 <= {SLOPE_TOL}）："
          f"{'PASS' if mono_pass else 'FAIL'}"
          f"  各档最大逆序幅度 {mono_detail}")

    # ---------- Q2 平台检验（分段斜率） ----------
    plate_pass = True
    plate_detail = []
    for kval in sorted(KSETS.keys()):
        s = series(kval)
        if len(s) < 7:
            plate_pass = False
            plate_detail.append((kval, "点数不足"))
            continue
        lr = np.log([z["ract"] for z in s])
        sl_v = np.array([z["slope"] for z in s])
        n = len(s)
        i1, i2 = n // 3, 2 * n // 3
        seg_lo = np.polyfit(lr[:i1 + 1], sl_v[:i1 + 1], 1)[0]
        seg_mid = np.polyfit(lr[i1:i2 + 1], sl_v[i1:i2 + 1], 1)[0]
        seg_hi = np.polyfit(lr[i2:], sl_v[i2:], 1)[0]
        ok_lo = abs(seg_lo) <= abs(seg_mid) / 2.0
        ok_hi = abs(seg_hi) <= abs(seg_mid) / 2.0
        plate_detail.append((kval, round(seg_lo, 4), round(seg_mid, 4),
                             round(seg_hi, 4), ok_lo, ok_hi))
        if not (ok_lo and ok_hi):
            plate_pass = False
    print(f"  Q2 平台检验（端段斜率绝对值 <= 中段绝对值的一半）："
          f"{'PASS' if plate_pass else 'FAIL'}")
    print(f"     明细 (k, 低端斜率, 中段斜率, 高端斜率, 低端平台, 高端平台)")
    for d in plate_detail:
        print(f"     {d}")

    # ---------- Q3 过渡段位置 ----------
    trans_pass = True
    trans_detail = []
    for kval in sorted(KSETS.keys()):
        s = series(kval)
        if len(s) < 4:
            trans_pass = False
            continue
        mid = 0.5 * (s[0]["slope"] + s[-1]["slope"])
        idx = None
        for i in range(len(s) - 1):
            a, b = s[i]["slope"], s[i + 1]["slope"]
            if (a - mid) * (b - mid) <= 0:
                idx = i
                break
        if idx is None:
            trans_detail.append((kval, None, None))
            trans_pass = False
            continue
        r1, r2 = s[idx]["ract"], s[idx + 1]["ract"]
        trans_detail.append((kval, round(r1, 3), round(r2, 3)))
        if not (REF_RATIO_FIXED_LO <= r2 and r1 <= REF_RATIO_SELF):
            trans_pass = False
    print(f"  Q3 过渡中点落在两类协议各自的 W/ell "
          f"({REF_RATIO_FIXED_LO} 至 {REF_RATIO_SELF}) 之间："
          f"{'PASS' if trans_pass else 'FAIL'}  明细 {trans_detail}")

    # ---------- Q4 跨 k 档同一性 ----------
    pairs = []
    for r_target in RATIOS:
        vals = {}
        for kval in sorted(KSETS.keys()):
            cand = [z for z in ok if z["kval"] == kval
                    and abs(z["rset"] - r_target) < 1e-9]
            if cand:
                vals[kval] = cand[0]["slope"]
        if len(vals) >= 2:
            ks = sorted(vals)
            pairs.append((r_target, ks[0], vals[ks[0]], ks[1], vals[ks[1]],
                          abs(vals[ks[0]] - vals[ks[1]])))
    max_gap = max((p[5] for p in pairs), default=float("inf"))
    cross_pass = bool(pairs) and max_gap <= CROSS_K_TOL
    print(f"  Q4 跨 k 档同一性（同 W/ell 上两档幂次之差 <= {CROSS_K_TOL}）："
          f"{'PASS' if cross_pass else 'FAIL'}  最大差 {max_gap:.4f}")
    for p in pairs:
        print(f"     W/ell设定 {p[0]:.2f}: k={p[1]} {p[2]:+.4f} vs "
              f"k={p[3]} {p[4]:+.4f}  差 {p[5]:.4f}")

    # ---------- Q5 恒真替身 ----------
    kval0 = sorted(KSETS.keys())[0]
    r_mid = min(RATIOS, key=lambda z: abs(z - REF_RATIO_SELF))
    fake_devs = {}
    for Kv in KSETS[kval0]:
        set_params(kval0, Kv)
        set_window_ratio(r_mid)
        nrel = relax_steps()
        u_rest, _, _ = relax_kink(2 * nrel, snap_at=nrel, gamma=GAMMA)
        x0 = center(u_rest)
        E_rest_w = window_energy(u_rest, np.zeros(N), x0, Wd)
        steps = max(6000, int(NB0 / np.sqrt(k)))
        raws = []
        for b in BETAS:
            ts, xs, Ews = run_boost(u_rest, b * c_s, steps, Wd)
            raws.append((b, ts, xs, Ews, E_rest_w))
        d, M, res, vmax = dev_with_fit(raws, FIT_LO_FAKE, FIT_HI_FAKE)
        if d == d:
            fake_devs[Kv] = d
    base_row = [z for z in ok if z["kval"] == kval0
                and abs(z["rset"] - r_mid) < 1e-9]
    base_sl = base_row[0]["slope"] if base_row else float("nan")
    if len(fake_devs) >= 3:
        fx = np.array(sorted(fake_devs)) / kval0
        fy = np.array([fake_devs[kk] for kk in sorted(fake_devs)])
        fsl, _, _, _ = loglin(fx, fy)
    else:
        fsl = float("nan")
    s0 = series(kval0)
    total0 = abs(s0[-1]["slope"] - s0[0]["slope"]) if len(s0) >= 2 else 0.0
    fake_off = abs(fsl - base_sl) if (fsl == fsl and base_sl == base_sl) else float("inf")
    fake_need = total0 / FAKE_FRAC
    fake_pass = fake_off <= fake_need
    print(f"  Q5 恒真替身：拟合区间 {FIT_LO_FAKE:.2f}-{FIT_HI_FAKE:.2f} 对 "
          f"{FIT_LO:.4f}-{FIT_HI:.4f}")
    print(f"     基线幂次 {base_sl:+.4f}，替身幂次 {fsl:+.4f}，"
          f"偏移 {fake_off:.4f}（门槛 过渡总变化/{FAKE_FRAC:.0f} = {fake_need:.4f}）："
          f"{'PASS' if fake_pass else 'FAIL'}")

    # ---------- Q6 描述读数 ----------
    print("\n  Q6 描述读数（不判）：")
    for kval in sorted(KSETS.keys()):
        s = series(kval)
        if len(s) >= 2:
            print(f"     k={kval} 低端(W/ell={s[0]['ract']:.2f}) 幂次 "
                  f"{s[0]['slope']:+.4f}；高端(W/ell={s[-1]['ract']:.2f}) 幂次 "
                  f"{s[-1]['slope']:+.4f}")
    print(f"     参照：第 810 号 k=4 基线 {REF_810:+.4f}（W/ell=26.65）；"
          f"第 811 号 k=4 A 档 {REF_811_A:+.4f}（W=30 格，W/ell 6.664 至 18.850）")

    npass = sum([mono_pass, plate_pass, trans_pass, cross_pass, fake_pass])
    print(f"\n总判据 {npass}/5")

    # ---------- 出图 ----------
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    colors = {4.0: "steelblue", 2.0: "darkorange"}
    for kval in sorted(KSETS.keys()):
        s = series(kval)
        if not s:
            continue
        rx = [z["ract"] for z in s]
        ry = [z["slope"] for z in s]
        ax[0].plot(rx, ry, marker="o", color=colors.get(kval), label=f"k = {kval}")
    ax[0].axhline(REF_810, color="darkgreen", ls="--", lw=0.9,
                  label=f"810 号 {REF_810:+.4f}")
    ax[0].axhline(REF_811_A, color="firebrick", ls="--", lw=0.9,
                  label=f"811 号 A 档 {REF_811_A:+.4f}")
    ax[0].axvspan(REF_RATIO_FIXED_LO, REF_RATIO_SELF, color="gray", alpha=0.12)
    ax[0].set_xlabel("窗口覆盖宽度数 W/ell（实际值）")
    ax[0].set_ylabel("偏离度对 x 的幂次")
    ax[0].set_title("(a) 幂次随窗口覆盖宽度数的过渡")
    ax[0].legend(fontsize=8)

    for kval in sorted(KSETS.keys()):
        s = series(kval)
        if not s:
            continue
        for z in s:
            ks = sorted(z["devs"])
            ax[1].plot(np.array(ks) / kval, np.array([z["devs"][kk] for kk in ks]) * 100,
                       marker=".", lw=0.8, color=colors.get(kval), alpha=0.5)
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("x = K/k")
    ax[1].set_ylabel("dev (%)")
    ax[1].set_title("(b) 各 W/ell 点的偏离度曲线")

    if pairs:
        px = [p[0] for p in pairs]
        py = [p[2] - p[4] for p in pairs]
        ax[2].bar(range(len(px)), py, color="slateblue")
        ax[2].axhline(CROSS_K_TOL, color="firebrick", ls="--", lw=0.9,
                      label=f"容差 {CROSS_K_TOL}")
        ax[2].axhline(-CROSS_K_TOL, color="firebrick", ls="--", lw=0.9)
        ax[2].set_xticks(range(len(px)))
        ax[2].set_xticklabels([f"{v:.1f}" for v in px], fontsize=8, rotation=45)
        ax[2].set_xlabel("W/ell 设定值")
        ax[2].set_ylabel("两 k 档幂次之差")
        ax[2].set_title("(c) 跨 k 档同一性")
        ax[2].legend(fontsize=8)
    fig.tight_layout()
    d = os.path.dirname(IMG_820)
    if d and not os.path.isdir(d):
        os.makedirs(d, exist_ok=True)
    fig.savefig(IMG_820, dpi=150)
    print(f"\n图已存 {IMG_820}")


if __name__ == "__main__":
    main()
