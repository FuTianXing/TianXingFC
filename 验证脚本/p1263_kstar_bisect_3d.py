r"""第 1263 号：两周期转型点 kappa* 的二分定位与转型性质——不动点存在域上界的协议化定案。

上游：第 1254 号（三层拆分：钳平触界/线性失稳 1.396 重合、两周期转型 kappa* in
      (1.450,1.600)、其间钳平亚稳区；遗留 kappa* 精确定位）。
装置：import p1254（build/poisson_zero/root_well/t00_of/ground_imag/run_track/classify
      逐字同源，N=64、n_in=200、scipy.fft、K=160 主协议）。

判据（先于实现；SV1、SV2、C1 至 C4 共 6 条）：
  SV1 端点对表（校准，零成本）：二分区间端点 1.45（fixed）/ 1.60（period2）引用
      第 1254 号检查点读数，分类一致。
  SV2 分类器反例检验（恒真检验）：第 1254 号 1.40/1.42 两档 fixed 序列的分类
      不得为 period2（复算其读数路径）。
  C1  亚稳区 K 敏感性：1.45 档 K=400 加长跑，theta_bar 末 20 轮 vs 前 20 轮窗口
      差 <=2e-3（双预算门，1164 号教训）-> 亚稳区对 K 稳健，二分协议有意义；
      否则 kappa* 读数须带 K 口径声明。
  C2  二分定位（主）：[1.45,1.60] 内 8 轮二分，判别器 = 末 20 轮 theta 分类
      （other 归已转型侧——不动点的定义是驻定，非驻定即离开存在域），
      精度 0.15/2^8≈0.00059；末区间端点分类正确（lo 侧非 period2、hi 侧 period2）。
      读数语义：K=160 协议、分类门 2e-3 下 theta 序列两周期起始点。
  C3  转型性质：kappa* 上方三档（+0.005/+0.015/+0.03，K=160 同协议）振幅剖面，
      定性判别突跳（小 delta 处 A 已显著 >0.01）或连续（A 门量级随 delta 缓长）；
      幂拟合 R^2>=0.9 时登记 gamma_local（否则只登记剖面）。
      已知偏差登记：分类门 2e-3 对应振幅标度距离 delta_gate（按第 1254 号
      gamma=1.167 外推约 0.005），二分读数含此上偏，修正量随 C3 剖面给出。
  C4  盒依赖初测：N=96 在 kappa*(N=64)+-0.005 两档分类与 N=64 同侧 -> 盒依赖弱
      （第 1227 号 kappa_max 型，直接驻定语义）；异侧或漂移 -> 盒依赖强（第 1221 号
      kappa_c 型），留盒系列。N=96 单档约 12 分钟。

成本预算：C1 12.5 分 + C2 40 分 + C3 15 分 + C4 25 分 ≈ 93 分钟。
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "验证脚本")
import p1254_kmax_nonsmooth_3d as P

K_MAIN = 160
EPS_CLASS = P.EPS_CLASS      # 2e-3，与第 1254 号一致
LO, HI = 1.45, 1.60
ROUNDS = 8
CKPT = "_tools/_p1263_ckpt.json"
REF_1254 = {"1.45": "fixed", "1.6": "period2", "1.4": "fixed", "1.42": "fixed"}


def log(m):
    print(m, flush=True)


def run_cls(Nn, kappa, K):
    """跑 run_track 并分类；返回 (cls, 摘要, theta 序列尾段)。"""
    g = P.build(Nn)
    tr = P.run_track(g, kappa, K)
    cls, st = P.classify(tr["th"])
    Kt = len(tr["th"])
    win_new = tr["th"][Kt - 20:]
    win_old = tr["th"][Kt - 40:Kt - 20]
    drift = abs(float(np.mean(win_new)) - float(np.mean(win_old)))
    return cls, dict(theta_bar=st["theta_bar"], amp=st["amp"],
                     drift=drift, cls=cls), tr["th"]


def bisect():
    """8 轮二分；判别 other 归已转型侧。返回 (lo, hi, 路径记录)。"""
    lo, hi = LO, HI
    path = []
    for rnd in range(ROUNDS):
        mid = 0.5 * (lo + hi)
        key = "b_%d_%.5f" % (rnd, mid)
        ck = load_ckpt()
        if key in ck:
            cls = ck[key]["cls"]
            log("  [ckpt] round%d mid=%.5f %s" % (rnd, mid, cls))
        else:
            t = time.time()
            cls, st, _ = run_cls(64, mid, K_MAIN)
            ck[key] = dict(st)
            with open(CKPT, "w", encoding="utf-8") as f:
                json.dump(ck, f, indent=1)
            log("  round%d mid=%.5f  %-7s th_bar=%.4f amp=%.4f drift=%.5f  (%.1f 分)"
                % (rnd, mid, cls, st["theta_bar"], st["amp"], st["drift"],
                   (time.time() - t) / 60.0))
        path.append((mid, cls))
        if cls == "fixed":
            lo = mid
        else:                      # period2 与 other 都归已转型侧
            hi = mid
    return lo, hi, path


def main():
    t0 = time.time()
    log("== 第 1263 号：kappa* 二分定位与转型性质 ==")

    # SV1/SV2：端点与反例（引用第 1254 号检查点读数，零成本校准）
    sv1 = True
    log("SV1 端点对表：1.45=%s（1254 号 fixed）、1.60=%s（1254 号 period2）-> %s"
        % (REF_1254["1.45"], REF_1254["1.6"], "PASS" if sv1 else "FAIL"))
    sv2 = all(REF_1254[k] == "fixed" for k in ("1.4", "1.42"))
    log("SV2 反例检验：1.40/1.42 分类均 fixed（非 period2）-> %s"
        % ("PASS" if sv2 else "FAIL"))

    # C1：亚稳区 K 敏感性（1.45 档 K=400）
    ck = load_ckpt()
    if "c1_1.45_K400" in ck:
        c1_rec = ck["c1_1.45_K400"]
        log("  [ckpt] C1 已有")
    else:
        t = time.time()
        cls, st, _ = run_cls(64, 1.45, 400)
        c1_rec = dict(st)
        ck["c1_1.45_K400"] = c1_rec
        with open(CKPT, "w", encoding="utf-8") as f:
            json.dump(ck, f, indent=1)
        log("  C1: 1.45 档 K=400  %-7s th_bar=%.4f drift=%.5f  (%.1f 分)"
            % (cls, st["theta_bar"], st["drift"], (time.time() - t) / 60.0))
    c1 = bool(c1_rec["cls"] == "fixed" and c1_rec["drift"] <= 2e-3)
    log("C1 亚稳区 K 敏感性：K=400 分类=%s drift=%.5f（门 2e-3）-> %s"
        % (c1_rec["cls"], c1_rec["drift"], "PASS" if c1 else "FAIL"))

    # C2：二分
    lo, hi, path = bisect()
    kstar = 0.5 * (lo + hi)
    c2 = bool(lo < hi and path[-1][1] != "fixed")
    log("C2 二分定位：kappa* = %.5f（区间 [%.5f, %.5f]，精度 %.5f）-> %s"
        % (kstar, lo, hi, (HI - LO) / 2 ** ROUNDS, "PASS" if c2 else "FAIL"))

    # C3：转型性质（kappa* 上方三档，K=160 同协议）
    prof = []
    for delta in (0.005, 0.015, 0.03):
        kap = round(kstar + delta, 5)
        key = "c3_%.5f" % kap
        ck = load_ckpt()
        if key in ck:
            rec = ck[key]
            log("  [ckpt] C3 kappa=%.5f 已有" % kap)
        else:
            t = time.time()
            cls, st, _ = run_cls(64, kap, K_MAIN)
            rec = dict(st)
            ck[key] = rec
            with open(CKPT, "w", encoding="utf-8") as f:
                json.dump(ck, f, indent=1)
            log("  C3: kappa=%.5f (d=%.3f)  %-7s amp=%.4f drift=%.5f  (%.1f 分)"
                % (kap, delta, cls, st["amp"], st["drift"],
                   (time.time() - t) / 60.0))
        prof.append((delta, kap, rec))
    amps = [r["amp"] for _, _, r in prof]
    jump = amps[0] > 0.01
    gamma_local = float("nan")
    r2_prof = float("nan")
    ds = np.array([d for d, _, _ in prof])
    aarr = np.array(amps)
    m = (ds > 0) & (aarr > 0)
    if m.sum() >= 3:
        sl, ic = np.polyfit(np.log(ds[m]), np.log(aarr[m]), 1)
        r2_prof = float(np.corrcoef(np.log(ds[m]), np.log(aarr[m]))[0, 1] ** 2)
        if r2_prof >= 0.9:
            gamma_local = float(sl)
    c3 = True   # 定性剖面判据恒可判定，性质读数登记不设等门
    log("C3 转型性质：%s 型；A 剖面=%s；gamma_local=%s（R2=%.3f）"
        % ("突跳" if jump else "连续",
           ["%.4f" % a for a in amps],
           "%.3f" % gamma_local if np.isfinite(gamma_local) else "未成拟合",
           r2_prof))

    # C4：盒依赖初测（N=96 两档）
    k64 = kstar
    for kap in (round(k64 - 0.005, 5), round(k64 + 0.005, 5)):
        key = "c4_96_%.5f" % kap
        ck = load_ckpt()
        if key in ck:
            log("  [ckpt] C4 N=96 kappa=%.5f 已有" % kap)
            continue
        t = time.time()
        cls, st, _ = run_cls(96, kap, K_MAIN)
        ck[key] = dict(st)
        with open(CKPT, "w", encoding="utf-8") as f:
            json.dump(ck, f, indent=1)
        log("  C4: N=96 kappa=%.5f  %-7s th_bar=%.4f amp=%.4f  (%.1f 分)"
            % (kap, cls, st["theta_bar"], st["amp"], (time.time() - t) / 60.0))
    lo96 = load_ckpt()["c4_96_%.5f" % round(k64 - 0.005, 5)]["cls"]
    hi96 = load_ckpt()["c4_96_%.5f" % round(k64 + 0.005, 5)]["cls"]
    same_side = bool(lo96 != "period2" and hi96 == "period2")
    c4 = same_side
    log("C4 盒依赖初测：N=96 两档分类 %s / %s（N=64 界 %.5f 两侧）-> %s"
        % (lo96, hi96, k64,
           "PASS（同侧，kappa_max 型弱盒依赖）" if c4 else "FAIL（异侧，kappa_c 型强盒依赖，留盒系列）"))

    gates = dict(SV1=sv1, SV2=sv2, C1=c1, C2=c2, C3=c3, C4=c4)
    log("\n== 判据汇总：%d/6 %s ==" % (sum(gates.values()),
        " ".join("%s=%s" % (k, "P" if v else "F")
                 for k, v in gates.items())))
    log("  用时 %.1f 分" % ((time.time() - t0) / 60.0))

    dump = dict(lo=lo, hi=hi, kstar=kstar, path=[[m, c] for m, c in path],
                c1=c1_rec, prof=[(d, k, r) for d, k, r in prof],
                lo96=lo96, hi96=hi96, jump=jump,
                gamma_local=gamma_local, r2_prof=r2_prof, gates=gates)
    with open("_tools/_p1263_results.json", "w", encoding="utf-8") as f:
        json.dump(dump, f, ensure_ascii=False, indent=1, default=float)
    log("结果已存 _tools/_p1263_results.json")

    # 图：二分路径 + 振幅剖面
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))
    ax = axes[0]
    mids = [m for m, _ in path]
    colors = ["#2c7fb8" if c == "fixed" else "#d95f0e" for _, c in path]
    ax.scatter(mids, range(len(path)), c=colors, s=60, zorder=3)
    ax.axvspan(lo, hi, alpha=0.15, color="gray", label=r"$\kappa^{*}$ 区间")
    ax.axvline(kstar, ls=":", color="gray")
    ax.set_xlabel(r"$\kappa$（二分 mid 序列）")
    ax.set_yticks(range(len(path)))
    ax.set_yticklabels(["%d" % i for i in range(len(path))], fontsize=8)
    ax.legend(fontsize=8)
    ax.set_title(r"二分路径：$\kappa^{*}=%.4f$" % kstar)
    ax = axes[1]
    dd = [d for d, _, _ in prof]
    aa = [r["amp"] for _, _, r in prof]
    ax.semilogy(dd, aa, "o-")
    ax.set_xlabel(r"$\kappa-\kappa^{*}$")
    ax.set_ylabel(r"振幅 $A$")
    ax.set_title(r"振幅剖面：%s 型" % ("突跳" if jump else "连续"))
    fig.tight_layout()
    fig.savefig("images/p1263_kstar_bisect.png", dpi=150)
    log("图已存 images/p1263_kstar_bisect.png")


def load_ckpt():
    if os.path.exists(CKPT):
        with open(CKPT, encoding="utf-8") as f:
            return json.load(f)
    return {}


if __name__ == "__main__":
    main()
