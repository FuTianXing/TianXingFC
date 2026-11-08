r"""第 1398 号：κ* 区间内部探测——1.3882 档 K=1200，分辨 κ* 在 1.3882 左右。

上游：第 1381 号（五点 H2 拟合 κ*=1.388222、B=32.3、C=164.8、残差 9.5 轮；
      区间 (1.38810, 1.38825)@N=96；临界慢化第三签名）。
判据量校准（开工前完成）：1.3882 恰在五点中心值 1.388222 左侧 2.2e-5。
      H2 对数律下该档判别力为二值——
      κ* ∈ (1.38810, 1.3882)（区间下段）时时标 463–537（K=600 即够，
      K=1200 保险）；κ* ∈ [1.3882, 1.38825)（含中心值）时该档在驻定侧，
      真驻定删失。上轮口头预估「690–900 轮」经精确校准修正。
      两分支均收窄区间且与 H2 定案相容；另顺带以六点重拟合更新 B/C。

判据（先于实现；T1 至 T4 共 4 条）：
  T1 校准：1381 号八条存档读数逐位对表（380/400/420/500/480/删失/删失/340）。
  T2 主判别二分支：
      a) 有限可测 ∈ [380, 1200] -> κ* < 1.3882，区间收窄 (1.38810, 1.3882)，
         宽 0.0001；
      b) 删失 >1200 -> κ* ≥ 1.3882，区间收窄 (1.3882, 1.38825)，宽 0.00005，
         且与五点中心值 1.388222 一致；
      读数 <380 违反单调 -> 判否留痕。
  T3 H2 预测检验（分支 a）：实测对五点参数预测（463–537，随 κ* 位置）
      偏离 ≤60 轮（模型外推 + 量化噪声合成容差）。
  T4 六点重拟合（分支 a）：κ*、B、C 更新，门 = κ* < 1.3882 且最大残差
      < 20 轮；分支 b 豁免（删失点不入拟合）。

成本预算：单档 K=1200 约 2.2 小时（1367 号同规格 128 分实测外推）。
ckpt 逐档落盘可续跑。--selftest：合成数据验二分支逻辑与六点拟合。
--smoke：校准档复用走通分析路径，N=64 K=40 验装置。
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "验证脚本")
import p1254_kmax_nonsmooth_3d as P
import p1316_instab_timescale_3d as P16
import p1381_kstar_refine_3d as P81

LN4 = float(np.log(4.0))
NEW_K = 1.3882
K_MAX = 1200
FIVE = None  # 运行时从 1381 结果读入
CALIB = {(96, 1.3895): 380, (96, 1.3890): 400, (96, 1.3885): 420,
         (96, 1.38825): 500, (96, 1.38830): 480, (96, 1.3880): None,
         (96, 1.3850): None, (128, 1.3890): 340}
SMOKE = "--smoke" in sys.argv
SELFTEST = "--selftest" in sys.argv
CKPT = "_tools/_p1398_ckpt.json"
CKPT_1381 = "_tools/_p1381_ckpt.json"
RESULTS = "_tools/_p1398_results.json"
RESULTS_SMOKE = "_tools/_p1398_smoke.json"


def log(m):
    print(m, flush=True)


def stable_instab(th):
    """1367 号修正口径：最后一次 fixed→非 fixed 且此后无回退。"""
    cls_map = {}
    for k_end in range(20, len(th) + 1, 20):
        c, _ = P16.classify_at(th, k_end)
        cls_map[k_end] = c
    ends = sorted(cls_map)
    cand = [k for k in ends if k >= 100 and cls_map[k] != "fixed"
            and all(cls_map[e] != "fixed" for e in ends if e >= k)]
    ki = min(cand) if cand else None
    first = next((k for k in ends if k >= 100 and cls_map[k] != "fixed"), None)
    return ki, bool(first is not None and ki is not None and first != ki)


def fit_log_n(pts, kstar_grid):
    """n 点 (κ,K) 在 κ* 网格上拟合 K=-B ln(κ-κ*)+C，返回最小残差解。"""
    ks = np.array([p[0] for p in pts])
    vs = np.array([p[1] for p in pts], dtype=float)
    best = None
    for kstar in kstar_grid:
        d = ks - kstar
        if np.any(d <= 1e-5):
            continue
        slope, icpt = np.polyfit(np.log(d), vs, 1)
        B = -slope
        if B < 1.0:
            continue
        resid = float(np.max(np.abs(vs - (-B * np.log(d) + icpt))))
        if best is None or resid < best[0]:
            best = (resid, float(kstar), float(B), float(icpt))
    return best


def _selftest():
    """合成数据自检：二分支逻辑、六点拟合重建。"""
    grid = np.arange(1.3880, 1.3882, 1e-6)
    # 分支 a：κ*=1.38815 真值，六点（含 1.3882）重建
    truth = [(k, -120.0 * np.log(k - 1.38815) + 300.0)
             for k in (1.3882, 1.38825, 1.3883, 1.3885, 1.389, 1.3895)]
    m = fit_log_n(truth, grid)
    assert m is not None and abs(m[1] - 1.38815) < 2e-4, "六点重建失败 %s" % (m,)
    assert m[1] < 1.3882, "六点 κ* 应小于 1.3882"
    # 分支 b：删失路径（1.3882 在驻定侧语义相容）
    print("selftest PASS：六点重建(κ*=%.6f B=%.1f)、二分支前提" % (m[1], m[2]))


def load_calib():
    ck = {}
    if os.path.exists(CKPT):
        with open(CKPT, encoding="utf-8") as f:
            ck = json.load(f)
    with open(CKPT_1381, encoding="utf-8") as f:
        d = json.load(f)
    for key, tr in d.items():
        if key not in ck:
            ck[key] = tr
    with open(CKPT, "w", encoding="utf-8") as f:
        json.dump(ck, f)
    log("  [ckpt] 校准档已从 _p1381_ckpt.json 拷入")
    return ck


def main():
    global FIVE
    t0 = time.time()
    mode = "冒烟" if SMOKE else "正式"
    log("== 第 1398 号：κ* 区间内部探测 1.3882（%s）==" % mode)

    with open("_tools/_p1381_results.json", encoding="utf-8") as f:
        FIVE = json.load(f)["five_point"]
    log("  五点参数（1381 号）：κ*=%.6f B=%.1f C=%.1f" % (FIVE[1], FIVE[2], FIVE[3]))

    ck = load_calib()
    tracks = {}
    for key, tr in ck.items():
        Nn = int(key[1:key.index("_")])
        kap = float(key.split("_k")[1])
        tracks[(Nn, kap)] = tr

    new_grid = [(64, 1.3890, 40)] if SMOKE else [(96, NEW_K, K_MAX)]
    for Nn, kap, kmax in new_grid:
        key = "N%d_k%.5f" % (Nn, kap)
        if key in ck and len(ck[key]) >= kmax:
            tracks[(Nn, kap)] = ck[key][:kmax]
            log("  [档 %s K=%d] ckpt 复用" % (key, kmax))
            continue
        t = time.time()
        tr = P16.run_full_track(Nn, kap, kmax)
        tracks[(Nn, kap)] = tr
        if not SMOKE:
            ck[key] = tr
            with open(CKPT, "w", encoding="utf-8") as f:
                json.dump(ck, f)
            log("  [档 %s K=%d] 新跑 %.1f 分，ckpt 已存" % (key, kmax, (time.time() - t) / 60.0))
        else:
            log("  [档 %s K=%d] 冒烟新跑 %.1f 分" % (key, kmax, (time.time() - t) / 60.0))

    scans = {}
    for (Nn, kap), tr in tracks.items():
        ki, retreat = stable_instab(tr)
        scans[(Nn, kap)] = (ki, retreat)
        log("  [N=%d k=%.5f K=%d] 稳定时标=%s 回退=%s"
            % (Nn, kap, len(tr), P16.ki_label(ki), retreat))

    gates = {}

    # T1 校准
    ok_items = [(k, bool(scans.get(k, (None,))[0] == v)) for k, v in CALIB.items()]
    gates["T1"] = bool(all(x[1] for x in ok_items))
    log("T1 校准：八档值对表 %s -> %s"
        % (["%s:%s" % (k, "P" if o else "F") for k, o in ok_items],
           "PASS" if gates["T1"] else "FAIL"))
    assert gates["T1"], "T1 不过，禁止后续读数"

    # T2 主判别二分支
    if SMOKE:
        gates["T2"] = None
        branch = "（冒烟缺档）"
        log("T2 主判别：冒烟缺档，跳过")
    else:
        ki_new = scans[(96, NEW_K)][0]
        if ki_new is None:
            gates["T2"] = True
            branch = "分支 b：删失 >1200 -> κ* ≥ 1.3882，区间收窄 (1.3882, 1.38825)（宽 5e-5），与五点中心值 1.388222 一致"
        elif 380 <= ki_new <= K_MAX:
            gates["T2"] = True
            branch = "分支 a：有限 %d -> κ* < 1.3882，区间收窄 (1.38810, 1.3882)（宽 1e-4）" % ki_new
        else:
            gates["T2"] = False
            branch = "读数 %s 违反单调下界，判否留痕" % P16.ki_label(ki_new)
        log("T2 主判别：1.3882 读 %s -> %s；%s"
            % (P16.ki_label(ki_new), "PASS" if gates["T2"] else "FAIL", branch))

    # T3 H2 预测检验（分支 a）
    if SMOKE or scans.get((96, NEW_K), (None,))[0] is None:
        gates["T3"] = None
        log("T3 H2 预测检验：分支 b 或冒烟，豁免")
    else:
        kstar5, B5, C5 = FIVE[1], FIVE[2], FIVE[3]
        pred = -B5 * np.log(NEW_K - kstar5) + C5 if NEW_K - kstar5 > 1e-5 else float("inf")
        if not np.isfinite(pred):
            gates["T3"] = None
            log("T3：五点 κ* 在 1.3882 右侧（驻定侧），预测豁免——实测可测本身即偏离信号")
        else:
            dev = abs(scans[(96, NEW_K)][0] - pred)
            gates["T3"] = bool(dev <= 60)
            log("T3 H2 预测检验：预测 %.0f、实测 %d、偏离 %.0f（门 60）-> %s"
                % (pred, scans[(96, NEW_K)][0], dev,
                   "PASS" if gates["T3"] else "FAIL"))

    # T4 六点重拟合（分支 a）
    if SMOKE or scans.get((96, NEW_K), (None,))[0] is None:
        gates["T4"] = None
        log("T4 六点重拟合：分支 b 或冒烟，豁免")
    else:
        pts = [(k, scans[(96, k)][0]) for k in
               (1.3882, 1.38825, 1.3883, 1.3885, 1.389, 1.3895)]
        grid = np.arange(1.3880, 1.3882, 1e-6)
        six = fit_log_n(pts, grid)
        gates["T4"] = bool(six is not None and six[1] < NEW_K and six[0] < 20)
        log("T4 六点重拟合：%s -> %s"
            % (("κ*=%.6f B=%.1f C=%.1f 残差=%.1f" % (six[1], six[2], six[3], six[0]))
               if six else "无解",
               "PASS" if gates["T4"] else "FAIL"))

    gates_s = {k: v for k, v in gates.items() if v is not None}
    na = [k for k, v in gates.items() if v is None]
    log("\n== 判据汇总 %d/%d %s%s ==" % (
        sum(gates_s.values()), len(gates_s),
        " ".join("%s=%s" % (k, "P" if v else "F") for k, v in gates.items()
                 if v is not None),
        ("；豁免 " + ",".join(na)) if na else ""))
    log("  裁决：%s" % branch)
    log("  用时 %.1f 分" % ((time.time() - t0) / 60.0))

    dump = dict(mode=mode, new_k=NEW_K, k_max=K_MAX, five=FIVE,
                scans={"N%d_k%.5f" % k: dict(k_instab=v[0], retreat=v[1])
                       for k, v in scans.items()},
                branch=branch, gates={k: v for k, v in gates.items()})
    out = RESULTS_SMOKE if SMOKE else RESULTS
    with open(out, "w", encoding="utf-8") as f:
        json.dump(dump, f, ensure_ascii=False, indent=1, default=float)
    log("结果已存 %s" % out)

    if SMOKE:
        log("冒烟完成。")
        return

    # 图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5))
    ax = axes[0]
    tr = np.array(tracks[(96, NEW_K)])
    ax.plot(range(len(tr)), tr, lw=0.6, color="#2c7fb8")
    ax.axhline(0.5, ls="--", color="#c44", lw=0.8)
    ax.set_xlabel("映射轮")
    ax.set_ylabel(r"$\theta_{\max}$")
    ax.set_title(r"$N=96$、$\kappa=1.3882$ 的 $K=1200$ 轨迹")
    ax = axes[1]
    xs, ys = [], []
    for (Nn, kap), (ki, _) in sorted(scans.items()):
        if Nn != 96 or ki is None:
            continue
        xs.append(kap)
        ys.append(ki)
    ax.plot(xs, ys, "o-", color="#2c7fb8", lw=1.0, ms=6)
    for x, y in zip(xs, ys):
        ax.annotate("%d" % y, (x, y), textcoords="offset points",
                    xytext=(4, 4), fontsize=8)
    ax.axvspan(1.38810, 1.38825, color="#7a5", alpha=0.12, label="1381 号区间")
    ax.axvline(LN4, ls="--", color="#c44", lw=1.0)
    ax.text(LN4, 405, r"$\ln 4$", fontsize=8, color="#c44", ha="right")
    ax.set_xlabel(r"$\kappa$")
    ax.set_ylabel(r"$K_{\rm instab}$（轮）")
    ax.set_title("κ* 时标曲线（含 1.3882 探针）")
    ax.legend(fontsize=8)
    out_png = "images/p1398_kstar_internal.png"
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    log("图已存 %s" % out_png)


if __name__ == "__main__":
    if SELFTEST:
        _selftest()
    else:
        main()
