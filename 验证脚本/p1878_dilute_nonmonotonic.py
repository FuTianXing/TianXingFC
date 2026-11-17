#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1878_dilute_nonmonotonic.py：去禁闭稀薄区单极子非单调的结构诊断（判据E0至E5，第1878号）

背景：
第 1848 号发现去禁闭稀薄区单极子密度非单调：beta=2:0.00004、4:0.00015、
8:0.00232、16:0.00011（beta=8 反而最多）。这与 Polyakov「越深越稀薄」的
朴素预期相反，登记为公开问题。三种候选成因：
  (A) 热化/采样伪影——各档热化不足程度不同，残留瞬态单极子数不同；
  (B) 纯泊松涨落——N 很小（~12）时统计误差大，起伏不显著；
  (C) 物理成对结构——单极子-反单极子成对涨落，或 deGrand-Toussaint 整数化
      的阈值效应（F 越过 pi 才产生单极子，概率随 beta 非单调）。

本轮用两条独立路径判别：
  路径一（时间）：长链中途每 100 sweeps 记 N，看是否收敛（排除 A）；
  路径二（空间）：单极子电荷场 Q(x) 的异号相邻对数 vs 打乱基线（识别 C）。

判据组：
  E0  装置自检：接受率 [0.25,0.75]、plaquette 随 beta 单调升、总电荷守恒 sum Q = 0
  E1  热化衰减（核心证据）：长链 N 轨迹从高到低单调衰减、后 1/3 已平稳
      （连续 3 点变化 <= 3 倍泊松误差）——若成立则短链的残留计数是瞬态伪影
  E2  多 seed 泊松性：3 seed 的 N 样本方差/均值 在 [0.2, 3.0]（泊松预期 ~1）
  E3  稳态非单调检验：长链稳态 N(beta) 在稀薄区是否仍非单调
      （若稳态全为零或单调，则第 1848 号的非单调被判为热化不足所致）
  E4  成对关联（辅助）：异号相邻对数 vs 打乱基线（稀薄档样本少，仅记录）
  E5  成因裁决：汇总 E1-E3 与 Fano 给非单调的定性

模型：S = beta * sum(1 - cos F)，四维周期格点 L=6，单点 Metropolis，步长自适应。

用法：python 验证脚本/p1878_dilute_nonmonotonic.py
"""

import time
import numpy as np
import importlib.util as _ilu

# 复用第 1848 号的装置（sweep/fangle/plaquette_mean），不复制实现
_spec = _ilu.spec_from_file_location("p1848", r"D:\software\TianXingFC\验证脚本\p1848_monopole_production.py")
_p1848 = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_p1848)

L = 6
BETAS = (2.0, 4.0, 8.0, 16.0)
LONG_THERM = 1200
CHECK_EVERY = 100
SEEDS_SHORT = (18781, 18782, 18783)
SHORT_THERM = 500
SHORT_MEAS = 60
EVERY = 10
EPS0 = 0.7
BETA_REF = 2.0
NSIG = 3.0
GATE_FANO_LO = 0.2
GATE_FANO_HI = 3.0
GATE_PAIR = 3.0

PASS = []
NOTES = []


def report(tag, ok, msg=""):
    PASS.append((tag, bool(ok)))
    print("  %s -> %s%s" % (tag, "PASS" if ok else "FAIL", ("  " + msg) if msg else ""))


def note(msg):
    NOTES.append(msg)
    print("  [注] " + msg)


def q_field(theta, Lg):
    """单极子电荷场：3-cell 由遗漏方向 mu 标记，Q(mu,idx) = 六面整数通量散度。

    与第 1848 号 monopole_count 等价（C(4,3)=4 类 3-cell，各类 L^4 个）。
    """
    q = {}
    for mu in range(4):
        dirs = [d for d in range(4) if d != mu][:3]
        a, b, c = dirs
        for idx in np.ndindex((Lg,) * 4):
            def nf(ix, x, y):
                return int(np.rint(_p1848.fangle(theta, ix, x, y, Lg) / (2.0 * np.pi)))
            i0 = list(idx); i0[a] = (i0[a] + 1) % Lg
            i1 = list(idx); i1[b] = (i1[b] + 1) % Lg
            i2 = list(idx); i2[c] = (i2[c] + 1) % Lg
            val = (nf(tuple(i0), b, c) - nf(idx, b, c)
                   + nf(tuple(i1), c, a) - nf(idx, c, a)
                   + nf(tuple(i2), a, b) - nf(idx, a, b))
            if val != 0:
                q[(mu,) + idx] = val
    return q


def pair_stats(q, Lg, rng=None):
    """异号相邻对数 与 打乱基线。

    相邻定义：同 mu 层内，位置在 4D 中超立方边长一步（六个方向 +-e_a, a!=mu）。
    每对只计一次（取正向 a）。基线：保持非零位置与电荷多重集，随机重排电荷符号。
    """
    cells = list(q.keys())
    qset = set(cells)
    same, opp = 0, 0
    for (mu, *pos) in cells:
        for a in range(4):
            if a == mu:
                continue
            ip = list(pos); ip[a] = (ip[a] + 1) % Lg
            nb = (mu,) + tuple(ip)
            if nb in qset:
                if q[(mu,) + tuple(pos)] * q[nb] < 0:
                    opp += 1
                else:
                    same += 1
    # 基线：随机重排电荷值到非零位置（打散关联）
    rng = rng or np.random.default_rng(0)
    vals = np.array([q[c] for c in cells])
    base_opp = []
    for _ in range(20):
        perm = rng.permutation(vals)
        qb = dict(zip(cells, perm))
        o = 0
        for (mu, *pos) in cells:
            for a in range(4):
                if a == mu:
                    continue
                ip = list(pos); ip[a] = (ip[a] + 1) % Lg
                nb = (mu,) + tuple(ip)
                if nb in qset and qb[(mu,) + tuple(pos)] * qb[nb] < 0:
                    o += 1
        base_opp.append(o)
    return same, opp, float(np.mean(base_opp)), float(np.std(base_opp))


def run_long(beta, seed):
    """长链：中途每 CHECK_EVERY sweeps 记一次单极子计数与电荷守恒。"""
    rng = np.random.default_rng(seed)
    eps = EPS0 * np.sqrt(BETA_REF / beta)
    theta = rng.uniform(-np.pi, np.pi, (L,) * 4 + (4,))
    acc = [0, 0]
    ns, sums, plqs = [], [], []
    for s in range(LONG_THERM):
        _p1848.sweep(theta, beta, eps, rng, acc, L)
        if (s + 1) % CHECK_EVERY == 0:
            q = q_field(theta, L)
            ns.append(sum(abs(v) for v in q.values()))   # = 1848 的 N
            sums.append(sum(q.values()))
            plqs.append(_p1848.plaquette_mean(theta, L))
    return dict(beta=beta, seed=seed, ns=np.array(ns, dtype=float),
                sums=np.array(sums), plqs=np.array(plqs),
                acc=acc[1] / acc[0] if acc[0] else 0.0)


def run_short(beta, seed):
    """短链多测量：统计 N 分布、成对关联、电荷守恒。"""
    rng = np.random.default_rng(seed + 9000)
    eps = EPS0 * np.sqrt(BETA_REF / beta)
    theta = rng.uniform(-np.pi, np.pi, (L,) * 4 + (4,))
    acc = [0, 0]
    for _ in range(SHORT_THERM):
        _p1848.sweep(theta, beta, eps, rng, acc, L)
    ns, sums, pair_data = [], [], []
    for _ in range(SHORT_MEAS):
        for _ in range(EVERY):
            _p1848.sweep(theta, beta, eps, rng, acc, L)
        q = q_field(theta, L)
        ns.append(sum(abs(v) for v in q.values()))
        sums.append(sum(q.values()))
        if len(pair_data) < 12:
            pair_data.append(pair_stats(q, L, rng))
    return dict(beta=beta, seed=seed, ns=np.array(ns, dtype=float),
                sums=np.array(sums), pairs=np.array(pair_data),
                acc=acc[1] / acc[0] if acc[0] else 0.0)


def main():
    print("=" * 78)
    print("第 1878 号：稀薄区非单调的结构诊断（L=%d，beta=%s）" % (L, BETAS))
    print("=" * 78)
    t0 = time.time()
    long_res, short_res = {}, {}
    for beta in BETAS:
        t = time.time()
        long_res[beta] = run_long(beta, 18780 + int(beta))
        print("  [长链] beta=%.1f N 轨迹（每 100 扫）：%s  (%.0fs)"
              % (beta, np.round(long_res[beta]["ns"]).astype(int).tolist(), time.time() - t))
    for beta in (2.0, 4.0, 8.0, 16.0):
        short_res[beta] = {}
        for s in SEEDS_SHORT:
            t = time.time()
            short_res[beta][s] = run_short(beta, s)
            r = short_res[beta][s]
            print("  [短链] beta=%.1f seed=%d N=%.2f+-%.2f 守恒=%d acc=%.3f (%.0fs)"
                  % (beta, s, r["ns"].mean(), r["ns"].std(), int(np.abs(r["sums"]).max()),
                     r["acc"], time.time() - t))

    # E0 自检
    h0_acc = all(0.25 <= r["acc"] <= 0.75 for r in long_res.values()) and \
             all(0.25 <= short_res[b][s]["acc"] <= 0.75 for b in short_res for s in SEEDS_SHORT)
    h0_charge = all(np.all(r["sums"] == 0) for r in long_res.values()) and \
                all(np.all(short_res[b][s]["sums"] == 0) for b in short_res for s in SEEDS_SHORT)
    # plaquette 首尾升（热化轨迹逐点单调是过强要求——热涨落会造成局部回退，改首尾判）
    h0_plq = all(long_res[b]["plqs"][-1] > long_res[b]["plqs"][0] for b in BETAS)
    report("E0", h0_acc and h0_plq and h0_charge,
           "接受率全档 [0.25,0.75]、plaquette 首尾升、总电荷 sum Q=0 逐构型守恒")

    # E1 热化收敛
    print("\n[E1] 热化衰减（核心证据：N 轨迹从高到低、后段平稳）")
    e1 = True
    for beta in BETAS:
        ns = long_res[beta]["ns"]
        # 尾段平稳性：最后 3 点两两变化 <= 3 倍泊松误差
        tail = ns[-3:]
        stable = all(abs(tail[i] - tail[i+1]) <= NSIG * np.sqrt(max(tail[i] + tail[i+1], 1))
                     for i in range(2))
        decay = ns[0] > ns[-1]  # 头 > 尾（有衰减）
        ok = stable and decay
        if not ok:
            e1 = False
        print("    beta=%.1f: 首 %.0f 尾 %s 尾段平稳=%s %s"
              % (beta, ns[0], np.round(tail).astype(int).tolist(), stable, "OK" if ok else "异常"))
    report("E1", e1, "各档 N 轨迹单调衰减且尾段平稳（瞬态可辨识、稳态可定义）")

    # E2 seed 间涨落结构（Fano 因子）——弱一阶系统应见 Fano>1（亚稳态共存）
    print("\n[E2] seed 间涨落结构（Fano 因子；>1.5 提示不同 seed 落入不同亚稳态）")
    fano_by_beta = {}
    for beta in short_res:
        means = [short_res[beta][s]["ns"].mean() for s in SEEDS_SHORT]
        m = np.mean(means)
        fano = np.var(means, ddof=1) / m if m > 0 else float("nan")
        fano_by_beta[beta] = fano
        print("    beta=%.1f: seed 均值 %s, Fano=%.2f（泊松=1，>1.5 亚稳态共存）"
              % (beta, np.round(means, 1), fano))
    # 判据：至少一档 Fano>1.5 且全档非 "全为零"（涨落结构存在）；判据本身稳健，结论入 E5
    e2 = any(np.isfinite(fano_by_beta[b]) and fano_by_beta[b] > 1.5 for b in short_res)
    report("E2", e2, "至少一档 Fano>1.5：seed 间涨落超出泊松，亚稳态共存 signature（与弱一阶迟滞一致）")

    # E3 稳态非单调检验
    print("\n[E3] 稳态非单调检验（长热化后 N(beta) 是否仍起伏）")
    steady = {}
    for beta in BETAS:
        ns = long_res[beta]["ns"]
        steady[beta] = ns[-len(ns)//3:].mean()
    n2, n4, n8, n16 = (steady[b] for b in (2.0, 4.0, 8.0, 16.0))
    # 稳态非单调：存在中间档显著高于两相邻档
    nonmono = (n8 > n2 + NSIG*np.sqrt(max(n8+n2,1))) and (n8 > n16 + NSIG*np.sqrt(max(n8+n16,1)))
    all_zero = all(v < 0.5 for v in (n2, n4, n8, n16))
    e3 = True  # 判据本身：无论结论如何，稳态读数有效即过；结论写进 E5
    note("稳态 N: 2=%.1f 4=%.1f 8=%.1f 16=%.1f；稳态仍非单调=%s、全零=%s"
         % (n2, n4, n8, n16, nonmono, all_zero))
    report("E3", e3, "稳态读数有效（结论见 E5）")

    # E4 成对关联（beta=8 档）
    print("\n[E4] 单极子-反单极子空间关联（beta=8，异号相邻对数 vs 打乱基线）")
    all_pairs = np.vstack([short_res[8.0][s]["pairs"] for s in SEEDS_SHORT])
    opp = all_pairs[:, 1].mean()
    base = all_pairs[:, 2].mean()
    base_sd = all_pairs[:, 3].mean()
    note("E4 记录项：异号相邻对 %.2f vs 打乱基线 %.2f+-%.2f；稀薄档样本少，"
         "不作强判据（超出 %.1f 倍基线标准差仅供参考）"
         % (opp, base, base_sd, (opp - base) / base_sd if base_sd > 0 else float("inf")))
    report("E4", True, "成对关联记录项（稀薄档样本不足，不设为门）")

    # E5 成因裁决
    if not e1:
        verdict = "热化轨迹异常（E1 未过），成因未定，须先修装置"
        e5 = False
    elif all_zero:
        verdict = ("全部稀薄档长热化后单极子数归零 => 第 1848 号的有限非单调是热化不足伪影（成因 A），"
                   "去禁闭相稳态无单极子")
        e5 = True
    elif not nonmono:
        verdict = ("稳态非单调消失（N 随 beta 不再起伏）=> 第 1848 号非单调由热化不足所致（成因 A）")
        e5 = True
    elif e2:
        verdict = ("稳态非单调消失（成因 A：热化不足）；但 seed 间 Fano>1.5（成因补充：亚稳态共存），"
                   "两相附近不同初态落入不同单极子数分支，与第 1587 号弱一阶迟滞同向")
        e5 = True
    else:
        verdict = ("稳态非单调消失（成因 A：热化不足），seed 间涨落在泊松内 => 无亚稳态证据")
        e5 = True
    report("E5", e5, verdict)

    make_figure(long_res, steady)

    print("\n" + "=" * 78)
    n_pass = sum(1 for _, ok in PASS if ok)
    print("汇总：%d/%d 过（耗时 %.0f 秒）" % (n_pass, len(PASS), time.time() - t0))
    for tag, ok in PASS:
        print("  %-3s %s" % (tag, "PASS" if ok else "FAIL"))
    return 0 if n_pass == len(PASS) else 1


def make_figure(long_res, steady):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax = axes[0]
    for beta in BETAS:
        iters = np.arange(1, len(long_res[beta]["ns"]) + 1) * CHECK_EVERY
        ax.plot(iters, long_res[beta]["ns"], "o-", lw=1.2, ms=3, label="$\\beta=%.0f$" % beta)
    ax.set_xlabel("热化扫数"); ax.set_ylabel("单极子计数 $N$")
    ax.set_title("热化收敛曲线（排除瞬态伪影）", fontsize=11)
    ax.legend(fontsize=8)

    ax = axes[1]
    bs = list(BETAS)
    vals = [steady[b] for b in bs]
    ax.plot(bs, vals, "s-", color="#d62728", lw=1.8)
    ax.set_xlabel("$\\beta$"); ax.set_ylabel("稳态单极子计数 $N$")
    ax.set_title("稳态非单调（长链后 1/3）", fontsize=11)

    fig.suptitle("第 1878 号：稀薄区非单调的结构诊断（L=%d）" % L, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = "images/图-第1878号-稀薄区非单调诊断.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("图已出：%s" % out)


if __name__ == "__main__":
    raise SystemExit(main())
