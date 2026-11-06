r"""第 1342 号：κ* 上界二分阶段 1——区间 (1.385, 1.3895) 内四档 K=600，钉时标发散点。

上游：第 1316 号（G1 发散趋势触发：1.385 及更低三档 K=600 全程驻定、1.3895 档
      K_instab=380；上界以「时标发散点」κ* = sup{κ: K_instab→∞} 严格定义；现行
      区间 (1.385, 1.3895)@N=96、K=600 宽 0.0045）。
问题：区间内的时标曲线长什么样？κ* 钉到哪一位小数？发散律是幂律还是对数？
      以及 1.39 族对应的首检——外推 κ* 与 ln4=1.38629 的距离（升级门 0.5%，
      见内部草稿注记-第四个1.39）。
方法：区间内等距四档 κ ∈ {1.386, 1.387, 1.388, 1.389} 各跑 K=600（约 60 分/档，
      ckpt 逐档落盘）；端点两档（1.3895 时标 380、1.385 删失 >600）直接复用
      第 1316 号 ckpt 轨迹作零成本校准档。装置与扫描逻辑 import p1316 单源
      （TRANSIENT=100、STEP=20、classify 沿 p1254）。

判据（先于实现；B1 至 B4 加 E1 共 5 条，另附 ln4 相容性读数）：
  B1 端点校准（复用合法性）：1.3895 档 K_instab=380 且 K=600 视图 amp 逐位对
      0.025927；1.385 档 K=600 内全程 fixed（K_instab 删失）。两项全过才允许
      新档读数进入外推。
  B2 可测性：每个新档时标要么有限且 >380（单调下界），要么删失（K=600 内全程
      fixed，读 >600）；出现 <380 的读数即违反第 1316 号单调趋势，判否留痕。
  B3 单调性：全部可得读数（含端点 380）随 κ 严格单调——κ 减小时标不降。
  B4 转变干净性：每个有限时标档在 K_instab 处前扫描点 fixed、其后无回退
      （与第 1316 号 S4 同型）；全程 fixed 档豁免。
  E1 外推自洽（条件型）：有限读数 ≥3 点时，幂律 K=A(κ−κ*)^(−p) 与对数
      K=−B·ln(κ−κ*)+C 两模型在 κ* 网格上分别拟合，取残差最小者；门 = 拟合
      κ* < min(有限读数的 κ)（发散点必在有限时标区左侧——恒真检验：数据
      非单调时最贴合解会被拉出此约束）。<3 点时 E1 豁免（NA），如实登记，
      不强行外推（第 1171 号不可判定纪律）。
  相容性读数（不作门）：外推 κ* 与 ln4=1.38629 的距离对照 0.5% 升级门
      （0.0069），只报数不定案。

成本预算：四档各约 60 至 70 分，合计 4 至 4.7 小时（按第 1316 号 N=96 三档
62 至 70 分实测外推）。--smoke：复用端点轨迹走通全部分析与外推路径（秒级），
N=64 K=40 新跑验装置与 ckpt 代码；端点校准与外推豁免路径均走通。
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "验证脚本")
import p1254_kmax_nonsmooth_3d as P
import p1316_instab_timescale_3d as P16

REF_KINSTAB_1316 = 380
REF_AMP_600_1316 = 0.025927
LN4 = float(np.log(4.0))          # 1.386294...（相容性读数用）
UPGRADE_GATE = 0.0069             # 0.5% 升级门（对 1.3895 口径）
KAPPA_END_LO = 1.385              # 区间下端（删失档）
KAPPA_END_HI = 1.3895             # 区间上端（380 档）
NEW_GRID = [1.386, 1.387, 1.388, 1.389]
K_MAX = 600

SMOKE = "--smoke" in sys.argv
CKPT = "_tools/_p1342_ckpt.json"
CKPT_1316 = "_tools/_p1316_ckpt.json"
RESULTS = "_tools/_p1342_results.json"
RESULTS_SMOKE = "_tools/_p1342_smoke.json"


def log(m):
    print(m, flush=True)


def load_endpoint_tracks():
    """从 p1316 ckpt 拷入端点轨迹（600 轮），写入本号 ckpt 后返回。"""
    ck = {}
    if os.path.exists(CKPT):
        with open(CKPT, encoding="utf-8") as f:
            ck = json.load(f)
    with open(CKPT_1316, encoding="utf-8") as f:
        d16 = json.load(f)
    for key in ("N96_k1.3895", "N96_k1.3850"):
        if key not in ck:
            tr = d16.get(key)
            if not tr or len(tr) != K_MAX:
                raise RuntimeError("p1316 ckpt 缺 %s 或长度非 %d" % (key, K_MAX))
            ck[key] = tr
    with open(CKPT, "w", encoding="utf-8") as f:
        json.dump(ck, f)
    log("  [ckpt] 端点轨迹已从 _p1316_ckpt.json 拷入（1.3895 / 1.385 各 600 轮）")
    return ck


P_MIN = 0.05      # 幂律指数工作下限：p 更小的「发散」在可达动态范围内无发散语义（防平解冒充）
B_MIN = 1.0       # 对数幅度工作下限（单位：轮）


def fit_power(kappas, ks, kstar_grid):
    """K = A (k-k*)^{-p}：对每个 k* 在 log-log 空间线性拟合，取残差平方和最小。

    p < P_MIN 的解弃用（平幂律无发散语义，会被非单调平坦数据选中冒充）。
    """
    best = None
    for kstar in kstar_grid:
        d = np.array(kappas) - kstar
        if np.any(d <= 0):
            continue
        x = np.log(d)
        y = np.log(np.array(ks, dtype=float))
        slope, icpt = np.polyfit(x, y, 1)
        p = -slope
        if p < P_MIN:
            continue
        ss = float(np.sum((y - (slope * x + icpt)) ** 2))
        if best is None or ss < best[0]:
            best = (ss, float(kstar), float(p), float(np.exp(icpt)))
    return best  # (ss, kstar, p, A) 或 None


def fit_logmodel(kappas, ks, kstar_grid):
    """K = -B ln(k-k*) + C：对每个 k* 在半对数空间线性拟合。

    B < B_MIN 的解弃用（同上，防平解冒充）。
    """
    best = None
    for kstar in kstar_grid:
        d = np.array(kappas) - kstar
        if np.any(d <= 0):
            continue
        x = np.log(d)
        y = np.array(ks, dtype=float)
        slope, icpt = np.polyfit(x, y, 1)
        b = -slope
        if b < B_MIN:
            continue
        ss = float(np.sum((y - (slope * x + icpt)) ** 2))
        if best is None or ss < best[0]:
            best = (ss, float(kstar), float(b), float(icpt))
    return best  # (ss, kstar, B, C) 或 None


def predict_k(model, kind, k):
    """模型在 κ=k 处的预测时标。kind='power'/'log'。"""
    _, kstar, a, b = model
    d = k - kstar
    if d <= 0:
        return float("inf")
    if kind == "power":
        return b / (d ** a)
    return a * np.log(d) + b


def censored_ok(model, kind, censored_kappas, k_max):
    """删失相容：每档 pred >= k_max 或该档在 κ* 驻定侧。"""
    for kd in censored_kappas:
        pred = predict_k(model, kind, kd)
        if pred != float("inf") and pred < k_max:
            return False
    return True


def main():
    t0 = time.time()
    mode = "冒烟" if SMOKE else "正式"
    log("== 第 1342 号：κ* 上界二分阶段 1（%s）==" % mode)

    ck = load_endpoint_tracks()
    tracks = {}

    # 端点档：直接复用
    for key, kap in (("N96_k1.3895", KAPPA_END_HI), ("N96_k1.3850", KAPPA_END_LO)):
        tracks[(96, kap)] = ck[key][:K_MAX]
        log("  [档 %s] 端点复用（600 轮）" % key)

    # 新档：smoke 下换 N=64 小 K 验装置
    new_grid = [(64, 1.387, 40)] if SMOKE else [(96, k, K_MAX) for k in NEW_GRID]
    for Nn, kap, kmax in new_grid:
        key = "N%d_k%.4f" % (Nn, kap)
        if not SMOKE and key in ck and len(ck[key]) >= kmax:
            tracks[(Nn, kap)] = ck[key][:kmax]
            log("  [档 %s] ckpt 复用（%d 轮）" % (key, len(tracks[(Nn, kap)])))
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
            log("  [档 %s] 冒烟新跑 %.1f 分，不写 ckpt" % (key, (time.time() - t) / 60.0))

    # 逐档扫描
    scans = {}
    for (Nn, kap), tr in tracks.items():
        sc = P16.scan_track(tr)
        scans[(Nn, kap)] = sc
        v6 = sc["view600"]
        log("  [N=%d kappa=%.4f] K_instab=%s t_relax=%s K=600视图=%s "
            "amp=%.5f th_bar=%.4f flips=%s"
            % (Nn, kap, P16.ki_label(sc["k_instab"]),
               "?" if sc["t_relax"] is None else sc["t_relax"],
               v6[0], v6[1]["amp"], v6[1]["theta_bar"],
               [(k, c) for k, c in sc["flips"]]))

    gates = {}

    # B1 端点校准
    sc_hi = scans[(96, KAPPA_END_HI)]
    sc_lo = scans[(96, KAPPA_END_LO)]
    ok_hi = bool(sc_hi["k_instab"] == REF_KINSTAB_1316
                 and abs(sc_hi["view600"][1]["amp"] - REF_AMP_600_1316) <= 1e-6)
    ok_lo = bool(sc_lo["k_instab"] is None and sc_lo["view600"][0] == "fixed")
    gates["B1"] = bool(ok_hi and ok_lo)
    log("B1 端点校准：1.3895 对表(%s)、1.385 全程 fixed(%s) -> %s"
        % (ok_hi, ok_lo, "PASS" if gates["B1"] else "FAIL"))

    # B2 可测性（新档）
    b2_items = []
    for (Nn, kap), sc in scans.items():
        if (Nn, kap) in ((96, KAPPA_END_HI), (96, KAPPA_END_LO)):
            continue
        ki = sc["k_instab"]
        ok = bool(ki is None or ki > REF_KINSTAB_1316)
        b2_items.append((Nn, kap, ki, ok))
    if not b2_items:
        gates["B2"] = None
        log("B2 可测性：无新档，跳过")
    else:
        gates["B2"] = bool(all(x[3] for x in b2_items))
        for Nn, kap, ki, ok in b2_items:
            log("B2 可测性：N=%d kappa=%.4f 读 %s -> %s"
                % (Nn, kap, P16.ki_label(ki),
                   "PASS" if ok else "FAIL（违反单调下界）"))

    # B3 单调性：全部可得读数（含端点 380）。物理方向：κ 越大越不稳、时标越短
    # （1.3895→380、1.385→>600），故 κ 升序时时标须严格递减。
    pts = [(kap, sc["k_instab"]) for (Nn, kap), sc in sorted(scans.items())
           if Nn == 96 and sc["k_instab"] is not None]
    mono = True
    for i in range(1, len(pts)):
        # pts 按 κ 升序：后项（更大 κ）时标必须严格更小
        if pts[i][1] >= pts[i - 1][1]:
            mono = False
    if len(pts) < 2:
        gates["B3"] = None
        log("B3 单调性：有限读数不足两点，跳过")
    else:
        gates["B3"] = bool(mono)
        log("B3 单调性：%s -> %s"
            % ([(k, v) for k, v in pts], "PASS" if mono else "FAIL"))

    # B4 转变干净性
    s4_items = []
    for (Nn, kap), sc in scans.items():
        ki = sc["k_instab"]
        if ki is None:
            continue
        cm = sc["cls_map"]
        ends = sorted(cm)
        idx = ends.index(ki)
        prev_ok = idx > 0 and cm[ends[idx - 1]] == "fixed"
        no_back = all(cm[e] != "fixed" for e in ends[idx:])
        s4_items.append((Nn, kap, ki, bool(prev_ok and no_back)))
    gates["B4"] = bool(s4_items) and all(x[3] for x in s4_items)
    for Nn, kap, ki, ok in s4_items:
        log("B4 干净性：N=%d kappa=%.4f K_instab=%d 干净=%s" % (Nn, kap, ki, ok))
    log("B4 -> %s" % ("PASS" if gates["B4"] else "FAIL"))

    # E1 外推自洽（条件型）+ ln4 相容性读数
    fin_k = [k for k, v in pts]
    fin_v = [v for k, v in pts]
    censored_k = [kap for (Nn, kap), sc in sorted(scans.items())
                  if Nn == 96 and sc["k_instab"] is None]
    e1_report = {}
    if len(fin_k) < 3:
        gates["E1"] = None
        log("E1 外推自洽：有限读数 %d 点（<3），豁免——不强行外推（第 1171 号纪律）"
            % len(fin_k))
    else:
        kmin = min(fin_k)
        kstar_grid = np.arange(KAPPA_END_LO, KAPPA_END_HI, 1e-5)
        rp = fit_power(fin_k, fin_v, kstar_grid)
        rl = fit_logmodel(fin_k, fin_v, kstar_grid)
        # 采纳模型：残差最小者；门 = κ* < min(有限κ) 且全部删失档预测相容
        cand = []
        if rp is not None:
            cand.append(("power", rp))
        if rl is not None:
            cand.append(("log", rl))
        if not cand:
            gates["E1"] = False
            log("E1 外推自洽：两模型均无发散语义解（P_MIN=%.2f/B_MIN=%.1f）-> FAIL"
                % (P_MIN, B_MIN))
        else:
            kind, model = min(cand, key=lambda c: c[1][0])
            kp = model[1]
            self_ok = bool(kp < kmin and censored_ok(model, kind, censored_k, K_MAX))
            gates["E1"] = self_ok
            e1_report = dict(
                n_finite=len(fin_k), finite_pts=[[k, v] for k, v in pts],
                censored=censored_k, adopted=kind,
                power=dict(ss=rp[0], kstar=rp[1], p=rp[2], A=rp[3]) if rp else None,
                logmodel=dict(ss=rl[0], kstar=rl[1], B=rl[2], C=rl[3]) if rl else None)
            pred_s = ("A=%.1f p=%.2f" % (model[3], model[2])) if kind == "power" \
                else ("B=%.1f C=%.1f" % (model[2], model[3]))
            log("E1 外推自洽：采纳%s κ*=%.5f（%s），门=κ*<%.4f 且删失档 %s 预测≥%d -> %s"
                % ({"power": "幂律", "log": "对数"}[kind], kp, pred_s, kmin,
                   ["%.4f" % c for c in censored_k], K_MAX,
                   "PASS" if self_ok else "FAIL（拟合与证据矛盾）"))
            # ln4 相容性读数
            d4 = abs(kp - LN4)
            log("  ln4 相容性：κ*=%.5f 对 %.5f 差 %.5f（升级门 %.4f）-> %s"
                % (kp, LN4, d4, UPGRADE_GATE,
                   "门内" if d4 <= UPGRADE_GATE else "门外（仅读数，不定案）"))

    gates_s = {k: v for k, v in gates.items() if v is not None}
    na = [k for k, v in gates.items() if v is None]
    log("\n== 判据汇总：%d/%d %s%s ==" % (
        sum(1 for v in gates_s.values() if v), len(gates_s),
        " ".join("%s=%s" % (k, "P" if v else "F") for k, v in gates.items()
                 if v is not None),
        ("；豁免 " + ",".join(na)) if na else ""))
    log("  用时 %.1f 分" % ((time.time() - t0) / 60.0))

    dump = dict(
        mode=mode, kappa_lo=KAPPA_END_LO, kappa_hi=KAPPA_END_HI,
        new_grid=NEW_GRID, k_max=K_MAX,
        scans={"N%d_k%.4f" % k: dict(
            k_instab=v["k_instab"], flips=v["flips"], t_relax=v["t_relax"],
            view600=(list(v["view600"][0]), v["view600"][1]))
            for k, v in scans.items()},
        finite_pts=[[k, v] for k, v in pts],
        e1_report=e1_report,
        gates={k: v for k, v in gates.items()},
    )
    out = RESULTS_SMOKE if SMOKE else RESULTS
    with open(out, "w", encoding="utf-8") as f:
        json.dump(dump, f, ensure_ascii=False, indent=1, default=float)
    log("结果已存 %s" % out)

    # 图（冒烟也走通绘图路径）
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5))
    ax = axes[0]
    for (Nn, kap), tr in sorted(tracks.items()):
        arr = np.array(tr)
        ax.plot(range(len(arr)), arr, lw=0.7,
                label="N=%d, $\\kappa$=%.4f" % (Nn, kap))
    ax.axhline(0.5, ls="--", color="#c44", lw=0.8)
    ax.set_xlabel("映射轮")
    ax.set_ylabel(r"$\theta_{\max}$")
    ax.set_title("区间内四档加两端点（K=600）" if not SMOKE else "冒烟：轨迹预览")
    ax.legend(fontsize=7)
    ax = axes[1]
    xs_del, ys_del, xs_fin, ys_fin = [], [], [], []
    for (Nn, kap), sc in sorted(scans.items()):
        if Nn != 96:
            continue
        ki = sc["k_instab"]
        if ki is None:
            xs_del.append(kap)
            ys_del.append(620)
        else:
            xs_fin.append(kap)
            ys_fin.append(ki)
    ax.plot(xs_del, ys_del, "^", color="#e69f00", ms=8,
            label="删失（>600）")
    ax.plot(xs_fin, ys_fin, "o", color="#2c7fb8", ms=7, label="有限时标")
    for x, y in zip(xs_fin, ys_fin):
        ax.annotate("%d" % y, (x, y), textcoords="offset points",
                    xytext=(4, 4), fontsize=8)
    ax.axhline(600, ls=":", color="#888", lw=0.8)
    ax.axvline(LN4, ls="--", color="#7a5", lw=1.0)
    ax.text(LN4, 405, r"$\ln 4$", fontsize=8, color="#7a5", ha="right")
    ax.set_xlabel(r"$\kappa$")
    ax.set_ylabel(r"$K_{\rm instab}$（轮）")
    ax.set_title(r"$N=96$ 时标曲线与 $\kappa_*$ 外推")
    ax.legend(fontsize=8)
    out_png = "images/p1342_kstar_refine.png"
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    log("图已存 %s" % out_png)
    if SMOKE:
        log("冒烟完成：分析全路径走通，确认无误后去掉 --smoke 正式跑。")


def _selftest():
    """合成数据自检：单调性方向、拟合器重建、E1 判否路径（不触碰真实轨迹）。"""
    # 单调性：κ 升序时标递减 -> PASS；反例 -> FAIL
    good = [(1.386, 900), (1.387, 500), (1.3895, 380)]
    bad = [(1.386, 380), (1.3895, 900)]
    g_mono = all(good[i][1] < good[i - 1][1] for i in range(1, len(good)))
    b_mono = all(bad[i][1] < bad[i - 1][1] for i in range(1, len(bad)))
    assert g_mono and not b_mono, "B3 方向自检失败"
    # 幂律真值重建：K=1.2*(k-1.3863)^-1 三点，κ* 与 p 均应贴真值且 < min(k)
    truth = [(1.387, 1.2 * (1.387 - 1.3863) ** -1),
             (1.388, 1.2 * (1.388 - 1.3863) ** -1),
             (1.389, 1.2 * (1.389 - 1.3863) ** -1)]
    ks = [t[0] for t in truth]
    vs = [t[1] for t in truth]
    grid = np.arange(1.385, 1.3895, 1e-5)
    rp = fit_power(ks, vs, grid)
    assert rp is not None and rp[1] < min(ks), "幂律拟合自检失败：%s" % (rp,)
    assert abs(rp[1] - 1.3863) < 2e-4, "幂律 κ* 重建偏差过大：%s" % (rp,)
    assert abs(rp[2] - 1.0) < 0.15, "幂律指数重建偏差过大：%s" % (rp,)
    assert censored_ok(rp, "power", [1.385], 600), "幂律删失相容自检失败"
    # 对数拟合器路径
    rl = fit_logmodel(ks, vs, grid)
    assert rl is not None and rl[1] < min(ks), "对数拟合自检失败：%s" % (rl,)
    # E1 判否路径一：反向数据（时标随 κ 递增）→ 两模型均无发散语义解
    bad2 = [(1.386, 400.0), (1.387, 410.0), (1.389, 420.0)]
    rp2 = fit_power([t[0] for t in bad2], [t[1] for t in bad2], grid)
    rl2 = fit_logmodel([t[0] for t in bad2], [t[1] for t in bad2], grid)
    assert rp2 is None and rl2 is None, "反向数据应双模型弃用：%s %s" % (rp2, rl2)
    # E1 判否路径二之外的弱约束情形：平坦数据允许弱对数解，但采纳解须过自洽门
    bad3 = [(1.386, 420.0), (1.387, 410.0), (1.389, 400.0)]
    rp3 = fit_power([t[0] for t in bad3], [t[1] for t in bad3], grid)
    rl3 = fit_logmodel([t[0] for t in bad3], [t[1] for t in bad3], grid)
    for m, kind in ((rp3, "power"), (rl3, "log")):
        if m is not None:
            assert m[1] < min(t[0] for t in bad3), "弱解 κ* 越界：%s" % (m,)
            assert censored_ok(m, kind, [1.385], 600), "弱解删失不相容：%s" % (m,)
    # 删失矛盾判否路径：发散区右侧的删失档预测不足（K=0.05·d^-1，1.388 处仅 29）
    m = (0.0, 1.3863, 1.0, 0.05)
    assert not censored_ok(m, "power", [1.388], 600), "删失矛盾路径自检失败"
    # 驻定侧删失档（κ_del < κ*）本就相容，不判否
    assert censored_ok(m, "power", [1.385], 600), "驻定侧删失档误判否"
    print("selftest 7/7 PASS：B3 方向、幂律重建(κ*=%.5f p=%.2f)、删失相容、"
          "对数拟合、反向数据双弃、弱解自洽门、删失矛盾与驻定侧" % (rp[1], rp[2]))


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        main()
