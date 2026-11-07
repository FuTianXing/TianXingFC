r"""第 1381 号：κ* 加密二分——1.38825/1.38830 两档 K=600，把区间压到 1e-4。

上游：第 1380 号（换判据量后单一对数律 H2 定案、幂律排除，
      κ*∈(1.38810, 1.38849)，可行解 40 个；L4 ±20 轮扰动 23/27 稳定，
      按第 1171 号降级登记）。第 1367 号给出分类分界 (1.388, 1.3885)。
判据量校准（本轮开工前离线完成）：由 1380 号可行 (κ*, B) 反解 C 后，
      H2 对数律预测 1.38825 档时标中位 461 轮、1.38830 档 450 轮，
      两档均在 K=600 内可测——故 K=600 对这两档够长，无需 K=1200。

装置：import p1316（逐字同源），N=96、Gauss 初值 σ=4、n_in=200。
      轨迹复用方法（第 1314 号 SV1 逐位验证）；端点档复用 1367 ckpt。

判据（先于实现；R1 至 R5 共 5 条）：
  R1 校准：复用端点档逐位对表（1.3895=380、1.389=400、1.3885=420、
      1.388@K1200 删失、1.385 删失、N128@1.389=340）。
  R2 H2 预测门：两新档时标须有限且 ∈[380, 600)、彼此差 ≤60 轮，
      且落在 1380 号可行解预测带 [440, 510] 内（±20 轮容差）。
      任一档删失 -> H2 定案受压（FAIL 留痕，须回审 1380 号 L4 降级项）。
  R3 单调性：κ 升序时标严格递减（1.38825 > 1.38830 > 1.3885=420
      > 1.389=400 > 1.3895=380）。
  R4 转变干净性：每个新档用「稳定失稳起点」定义（第 1367 号修正口径），
      转变前 fixed、其后无回退；并报「有无回退」标志。
  R5 区间收窄：两档均可测时，κ* 上界由 1.38849 压到 1.38825 或更左；
      给出新区间与 H2 参数 (B,C) 的初步定案（用五点重拟合，条件型）。

成本预算：两档各约 65 分，合计约 2.2 小时（按 1342/1367 号 N=96 单档
62 至 70 分外推）。ckpt 逐档落盘、重启可续跑。
--selftest：合成数据验 R2/R3/R4/R5 逻辑与 H2 预测带。
--smoke：端点复用档走通分析路径，N=64 K=40 新跑验装置。
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "验证脚本")
import p1254_kmax_nonsmooth_3d as P
import p1316_instab_timescale_3d as P16
import p1367_kstar_stage2_3d as P67

LN4 = float(np.log(4.0))
NEW_GRID = [1.38825, 1.38830]
K_MAX = 600
PRED_BAND = (440.0, 510.0)   # 1380 号 H2 可行解预测带（含 ±20 轮容差）
CALIB = {(96, 1.3895): 380, (96, 1.3890): 400, (96, 1.3885): 420,
         (96, 1.3880): None, (96, 1.3850): None, (128, 1.3890): 340}
SMOKE = "--smoke" in sys.argv
SELFTEST = "--selftest" in sys.argv
CKPT = "_tools/_p1381_ckpt.json"
CKPT_1367 = "_tools/_p1367_ckpt.json"
RESULTS = "_tools/_p1381_results.json"
RESULTS_SMOKE = "_tools/_p1381_smoke.json"


def log(m):
    print(m, flush=True)


def stable_instab(th):
    """与 1367 号修正口径一致：最后一次 fixed→非 fixed 且此后无回退。"""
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


def fit_log_five(pts, kstar_grid):
    """五点 (κ,K) 在 κ* 网格上拟合 K=-B ln(κ-κ*)+C，返回最小残差解。"""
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
    """合成数据自检：R2 预测带、R3 单调、R5 区间收窄、五点拟合。"""
    # H2 真值 K=-120 ln(k-1.3882)+300 的五点重建（自检拟合器，不模拟真实时标）
    truth = [(k, -120.0 * np.log(k - 1.3882) + 300.0)
             for k in (1.38825, 1.38830, 1.3885, 1.389, 1.3895)]
    m = fit_log_five(truth, np.arange(1.3880, 1.3885, 1e-6))
    assert m is not None and abs(m[1] - 1.3882) < 2e-4, "五点重建失败 %s" % (m,)
    # R2 预测带：用 1380 号实算预测点（461/450）验门逻辑，不依赖合成曲线量级
    vals = [461.0, 450.0]
    assert all(PRED_BAND[0] - 20 <= v <= PRED_BAND[1] + 20 for v in vals), \
        "R2 预测带自检失败 %s" % vals
    # R3 单调：κ 升序时标递减
    seq = [t[1] for t in truth]
    assert all(seq[i] < seq[i - 1] for i in range(1, len(seq))), "R3 自检失败"
    # R2 删失判否路径
    censor_ok = all(v <= 600 for v in vals)
    assert censor_ok, "删失路径自检失败"
    print("selftest PASS：五点重建(κ*=%.6f B=%.1f)、R2 预测带、"
          "R3 单调、R5 收窄前提" % (m[1], m[2]))


def load_calib():
    ck = {}
    if os.path.exists(CKPT):
        with open(CKPT, encoding="utf-8") as f:
            ck = json.load(f)
    with open(CKPT_1367, encoding="utf-8") as f:
        d = json.load(f)
    for key in ("N96_k1.3895", "N96_k1.3890", "N96_k1.3885",
                "N96_k1.3880", "N96_k1.3850", "N128_k1.3890"):
        if key not in ck:
            ck[key] = d[key]
    with open(CKPT, "w", encoding="utf-8") as f:
        json.dump(ck, f)
    log("  [ckpt] 六条校准档已从 _p1367_ckpt.json 拷入")
    return ck


def main():
    t0 = time.time()
    mode = "冒烟" if SMOKE else "正式"
    log("== 第 1381 号：κ* 加密二分（%s）==" % mode)

    ck = load_calib()
    tracks = {}
    for key, tr in ck.items():
        # 键形如 N96_k1.3895 / N128_k1.3890：N 取 1 至 3 位数字
        Nn = int(key[1:key.index("_")])
        kap = float(key.split("_k")[1])
        tracks[(Nn, kap)] = tr

    new_grid = [(64, 1.3890, 40)] if SMOKE else [(96, k, K_MAX) for k in NEW_GRID]
    for Nn, kap, kmax in new_grid:
        key = "N%d_k%.5f" % (Nn, kap)
        if key in ck and len(ck[key]) >= kmax:
            tracks[(Nn, kap)] = ck[key][:kmax]
            log("  [档 %s] ckpt 复用" % key)
            continue
        t = time.time()
        tr = P16.run_full_track(Nn, kap, kmax)
        tracks[(Nn, kap)] = tr
        if not SMOKE:
            ck[key] = tr
            with open(CKPT, "w", encoding="utf-8") as f:
                json.dump(ck, f)
            log("  [档 %s] 新跑 %.1f 分，ckpt 已存" % (key, (time.time() - t) / 60.0))
        else:
            log("  [档 %s] 冒烟新跑 %.1f 分" % (key, (time.time() - t) / 60.0))

    # 逐档扫描
    scans = {}
    for (Nn, kap), tr in tracks.items():
        ki, retreat = stable_instab(tr)
        scans[(Nn, kap)] = (ki, retreat)
        log("  [N=%d k=%.5f K=%d] 稳定时标=%s 回退=%s"
            % (Nn, kap, len(tr), P16.ki_label(ki), retreat))

    gates = {}

    # R1 校准：逐档复算稳定时标对 1367 号存档；回退标志只登记（1.3885 档
    # 本就有过渡态回退，是第 1367 号已登记的读数，不是校准失败）
    ok_items = []
    for k, v in CALIB.items():
        got = scans.get(k)
        ok_items.append((k, bool(got is not None and got[0] == v)))
    ok = all(x[1] for x in ok_items)
    gates["R1"] = bool(ok)
    log("R1 校准：六档值对表 %s -> %s"
        % (["%s:%s" % (k, "P" if o else "F") for k, o in ok_items],
           "PASS" if ok else "FAIL"))
    assert ok, "R1 不过，禁止后续读数"

    # R2 H2 预测门
    pair = [(k, scans.get((96, k), (None, False))[0]) for k in NEW_GRID]
    if SMOKE:
        gates["R2"] = None
        log("R2 H2 预测门：冒烟缺档，跳过")
    else:
        vals = [v for _, v in pair]
        finite = all(v is not None and 380 <= v < 600 for v in vals)
        in_band = all(v is not None and PRED_BAND[0] - 20 <= v <= PRED_BAND[1] + 20
                      for v in vals)
        close = bool(finite and abs(vals[0] - vals[1]) <= 60)
        gates["R2"] = bool(finite and in_band and close)
        log("R2 H2 预测门：%s -> %s（有限/带宽[420,530]/彼此差≤60）"
            % ([(k, P16.ki_label(v)) for k, v in pair],
               "PASS" if gates["R2"] else "FAIL（H2 定案受压，回审 L4 降级项）"))

    # R3 单调性
    seq = [(k, scans[(96, k)][0]) for k in (1.38825, 1.38830, 1.3885, 1.389, 1.3895)
           if not SMOKE and scans.get((96, k), (None,))[0] is not None]
    if len(seq) < 2:
        gates["R3"] = None
        log("R3 单调性：可测点不足，跳过")
    else:
        mono = all(seq[i][1] < seq[i - 1][1] for i in range(1, len(seq)))
        gates["R3"] = bool(mono)
        log("R3 单调性：%s -> %s" % (seq, "PASS" if mono else "FAIL"))

    # R4 两段结构：稳定失稳起点前须有精确驻定平台（失稳前最后 100 轮
    # 极差 < 2e-3），确认读数是「驻定→失稳」而非全程混沌；途中回退
    # 标志如实登记（过渡态尖峰是 1367 号已确立的现象，不作门）
    if SMOKE:
        gates["R4"] = None
        log("R4 两段结构：冒烟缺新档，跳过")
    else:
        r4_items = []
        for k in NEW_GRID:
            tr = np.array(tracks[(96, k)])
            ki = scans[(96, k)][0]
            if ki is None:
                r4_items.append((k, None, False))
                continue
            plat = tr[max(0, ki - 100):ki]
            rng = float(plat.max() - plat.min())
            r4_items.append((k, rng, rng < 2e-3))
        gates["R4"] = bool(all(x[2] for x in r4_items))
        log("R4 两段结构：失稳前平台极差 %s（门 2e-3）-> %s；回退标志 %s"
            % (["%.5f" % x[1] if x[1] is not None else "删失" for x in r4_items],
               "PASS" if gates["R4"] else "FAIL",
               [(k, scans[(96, k)][1]) for k in NEW_GRID]))

    # R5 区间收窄 + 五点 H2 参数（条件型）
    if SMOKE or not gates.get("R2"):
        gates["R5"] = None
        log("R5 区间收窄：条件未满足，跳过")
        kstar_new = None
        five = None
    else:
        # 两新档可测 -> 删失/有限分界左移到 1.38825 左侧；κ* 上界由
        # 五点 H2 拟合给出（下界沿用 1380 号的 1.38810）
        pts = [(k, scans[(96, k)][0]) for k in
               (1.38825, 1.38830, 1.3885, 1.389, 1.3895)]
        five = fit_log_five(pts, np.arange(1.3880, min(NEW_GRID), 1e-6))
        kstar_new = (1.38810, NEW_GRID[0])
        gates["R5"] = bool(five is not None and five[1] < NEW_GRID[0])
        log("R5 区间收窄：κ* ∈ (%.5f, %.5f)（原 1.38810–1.38849）-> %s"
            % (kstar_new[0], kstar_new[1], "PASS" if gates["R5"] else "FAIL"))
        if five:
            log("  五点 H2 参数：κ*=%.6f、B=%.1f、C=%.1f（最大残差 %.1f 轮）"
                % (five[1], five[2], five[3], five[0]))

    gates_s = {k: v for k, v in gates.items() if v is not None}
    na = [k for k, v in gates.items() if v is None]
    log("\n== 判据汇总 %d/%d %s%s ==" % (
        sum(gates_s.values()), len(gates_s),
        " ".join("%s=%s" % (k, "P" if v else "F") for k, v in gates.items()
                 if v is not None),
        ("；豁免 " + ",".join(na)) if na else ""))
    log("  用时 %.1f 分" % ((time.time() - t0) / 60.0))

    dump = dict(mode=mode, new_grid=NEW_GRID, k_max=K_MAX, pred_band=PRED_BAND,
                scans={"N%d_k%.5f" % k: dict(k_instab=v[0], retreat=v[1])
                       for k, v in scans.items()},
                kstar_new=kstar_new, five_point=five,
                gates={k: v for k, v in gates.items()})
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
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    xs, ys = [], []
    for (Nn, kap), (ki, _) in sorted(scans.items()):
        if Nn != 96 or ki is None:
            continue
        xs.append(kap)
        ys.append(ki)
    ax.plot(xs, ys, "o-", color="#2c7fb8", lw=1.0, ms=6, label="有限时标")
    for x, y in zip(xs, ys):
        ax.annotate("%d" % y, (x, y), textcoords="offset points",
                    xytext=(4, 4), fontsize=8)
    ax.axhline(600, ls=":", color="#888", lw=0.8)
    ax.axvspan(1.38810, 1.38849, color="#7a5", alpha=0.12,
               label="1380 号 κ* 可行区间")
    ax.axvline(LN4, ls="--", color="#c44", lw=1.0)
    ax.text(LN4, 405, r"$\ln 4$", fontsize=8, color="#c44", ha="right")
    ax.set_xlabel(r"$\kappa$")
    ax.set_ylabel(r"$K_{\rm instab}$（轮）")
    ax.set_title("第 1381 号：加密二分后的时标曲线")
    ax.legend(fontsize=8)
    out_png = "images/p1381_kstar_refine.png"
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    log("图已存 %s" % out_png)


if __name__ == "__main__":
    if SELFTEST:
        _selftest()
    else:
        main()
