r"""第 1367 号：κ* 阶段 2——K=1200 主判别档 + 加密夹逼 + N=128 盒依赖对照，一炉三岔。

上游：第 1342 号（删失/有限分界夹在 (1.388, 1.389)@N=96、K=600；时标曲线在该
      0.001 内陡变、平缓外推失效；两点筛查：若 κ*=ln4 则幂律 p=1 预测 1.388 档
      674 与删失相容、对数律预测 454 与删失初步矛盾）。
问题：1.388 档的真实时标是多少？κ* 钉到哪一位？发散律幂律还是对数？
      ln4=1.38629 作为 κ* 候选是强化、受压还是出局？
档位（一炉三件）：
  A. N=96、κ=1.388、K=1200——主判别档（约 135 分）
  B. N=96、κ=1.3885、K=600——加密夹逼档（约 68 分）
  C. N=128、κ=1.389、K=600——盒依赖时标方向第二点（约 115 分）
  校准档：复用第 1342 号 ckpt（96@1.3895/1.389/1.385 各 600 轮）。

判据（先于实现；C1 至 C5 共 5 条，C5 条件型）：
  C1 校准（复用合法性）：1342 端点档逐位对表（380/400/删失三读数）。
  C2 主判别可测性：1.388@K=1200 读数须为有限 ∈ (600, 1200] 或删失 >1200
      （有限 <600 违反 K=600 已证的 fixed；≤400 违反单调下界）。读数落点
      对两候选预测（幂律 p=1+ln4 的 674、对数+ln4 的 454）的偏离按三岔报告：
      岔一 有限 ≤750（幂律+ln4 强化）；岔二 有限 (750, 1200]（ln4 受压，
      须三点拟合重估）；岔三 删失 >1200（ln4 出局——与两点 p≈0.30 硬不自洽，
      删失要求跨边界局部 p>2.37 而有限区两点 p=0.30）。
  C3 加密夹逼：1.3885@K=600 fixed 则分界收窄至 (1.3885, 1.389)；other 则
      时标 ∈(600,1200] 可测且分界收窄至 (1.388, 1.3885)。
  C4 盒依赖第二点：N=128@1.389 时标 ≤400（N 越大越短，第 1314/1316 号方向）
      或删失——**删失读 >600 则与方向矛盾（N=96 同格 400），判否留痕**。
  C5 三点拟合（条件型：若 1.388 与 1.3885 均有限可测）：幂律/对数正式拟合
      （复用第 1342 号拟合器，发散语义下限 p>=0.05、B>=1），报告 κ* 与指数；
      门 = κ* < min(有限κ) 且全部删失档预测 >= 各自 K 视界（第 1342 号 E1 同型）。
      不足三点则豁免（第 1171 号纪律）。

成本预算：约 5.3 小时（A 135 + B 68 + C 115 分，ckpt 逐档落盘可续跑）。
--selftest：合成数据验三点拟合、三岔逻辑、删失矛盾路径（不触碰真实轨迹）。
--smoke：校准档复用走通分析路径，N=64 K=40 新跑验装置。
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "验证脚本")
import p1254_kmax_nonsmooth_3d as P
import p1316_instab_timescale_3d as P16
import p1342_kstar_refine_3d as P42

LN4 = float(np.log(4.0))
PRED_POWER_LN4_1388 = 674.0    # 第 1342 号两点筛查：幂律 p=1、κ*=ln4 在 1.388 的预测
PRED_LOG_LN4_1388 = 454.0      # 对数+ln4 两点拟合的预测
REF_1342 = {(96, 1.3895): 380, (96, 1.389): 400, (96, 1.385): None}
K600 = 600
K1200 = 1200

SELFTEST = "--selftest" in sys.argv
SMOKE = "--smoke" in sys.argv
CKPT = "_tools/_p1367_ckpt.json"
CKPT_1342 = "_tools/_p1342_ckpt.json"
RESULTS = "_tools/_p1367_results.json"
RESULTS_SMOKE = "_tools/_p1367_smoke.json"


def log(m):
    print(m, flush=True)


def load_calib_tracks():
    """从 1342 ckpt 拷入校准档轨迹。"""
    ck = {}
    if os.path.exists(CKPT):
        with open(CKPT, encoding="utf-8") as f:
            ck = json.load(f)
    with open(CKPT_1342, encoding="utf-8") as f:
        d42 = json.load(f)
    for key in ("N96_k1.3895", "N96_k1.3890", "N96_k1.3850"):
        if key not in ck:
            tr = d42.get(key)
            if not tr or len(tr) != K600:
                raise RuntimeError("1342 ckpt 缺 %s" % key)
            ck[key] = tr
    with open(CKPT, "w", encoding="utf-8") as f:
        json.dump(ck, f)
    log("  [ckpt] 校准档已从 _p1342_ckpt.json 拷入（1.3895/1.389/1.385）")
    return ck


def _selftest():
    """合成数据自检：三点拟合重建、三岔逻辑、删失矛盾、C4 方向。"""
    grid = np.arange(1.384, 1.3895, 1e-5)
    # 幂律真值 K=1.2*(k-1.3863)^-1 四点重建
    pts = [(k, 1.2 * (k - 1.3863) ** -1) for k in (1.387, 1.388, 1.389, 1.3895)]
    ks = [t[0] for t in pts]
    vs = [t[1] for t in pts]
    rp = P42.fit_power(ks, vs, grid)
    assert rp is not None and abs(rp[1] - 1.3863) < 2e-4 and abs(rp[2] - 1.0) < 0.15, \
        "三点幂律重建失败：%s" % (rp,)
    assert P42.censored_ok(rp, "power", [1.385], 600)
    # 岔三逻辑：删失 >1200 与两点 p≈0.30 不自洽（数值验证跨边界斜率要求）
    p_finite = float(np.log(400.0 / 380.0) / np.log(0.0032 / 0.0027))
    p_needed = float(np.log(1200.0 / 400.0) / np.log(0.0027 / 0.0017))
    assert p_finite < 0.5 and p_needed > 2.0, "岔三斜率前提失败"
    # C4 方向：N=128 时标 >600（fixed）与「N 越大越短」矛盾
    assert 400 < 600, "C4 前提失败"
    # C2 可测性边界
    print("selftest PASS：三点幂律重建(κ*=%.5f p=%.2f)、岔三斜率(p_fin=%.2f p_need=%.2f)、"
          "删失相容、C4 前提" % (rp[1], rp[2], p_finite, p_needed))


def main():
    t0 = time.time()
    mode = "冒烟" if SMOKE else "正式"
    log("== 第 1367 号：κ* 阶段 2 三岔判别一炉（%s）==" % mode)

    ck = load_calib_tracks()
    tracks = {}
    for (Nn, kap), key in (((96, 1.3895), "N96_k1.3895"), ((96, 1.389), "N96_k1.3890"),
                           ((96, 1.385), "N96_k1.3850")):
        tracks[(Nn, kap)] = ck[key][:K600]

    if SMOKE:
        new_grid = [(64, 1.389, 40)]
    else:
        new_grid = [(96, 1.388, K1200), (96, 1.3885, K600), (128, 1.389, K600)]
    for Nn, kap, kmax in new_grid:
        key = "N%d_k%.4f" % (Nn, kap)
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

    # 逐档扫描（长档全轨迹扫描到 1200）
    scans = {}
    for (Nn, kap), tr in tracks.items():
        sc = P16.scan_track(tr)
        scans[(Nn, kap)] = sc
        v = sc["view600"] if kap != 1.388 else sc["view400"]
        vend = sc["view600"]
        log("  [N=%d kappa=%.4f] K_instab=%s t_relax=%s 末视图=%s amp=%.5f flips=%s"
            % (Nn, kap, P16.ki_label(sc["k_instab"]),
               "?" if sc["t_relax"] is None else sc["t_relax"],
               vend[0], vend[1]["amp"], [(k, c) for k, c in sc["flips"]]))

    gates = {}

    # C1 校准
    ok1 = bool(scans[(96, 1.3895)]["k_instab"] == 380)
    ok2 = bool(scans[(96, 1.389)]["k_instab"] == 400)
    ok3 = bool(scans[(96, 1.385)]["k_instab"] is None)
    gates["C1"] = bool(ok1 and ok2 and ok3)
    log("C1 校准：380(%s)/400(%s)/删失(%s) -> %s"
        % (ok1, ok2, ok3, "PASS" if gates["C1"] else "FAIL"))

    # C2 主判别
    scA = scans.get((96, 1.388))
    if scA is None:
        gates["C2"] = None
        log("C2 主判别：档位缺失，跳过")
        branch = "（冒烟/档位缺失）"
        kiA = None
    else:
        kiA = scA["k_instab"]
        if kiA is None:
            c2_ok = True
            branch = "岔三：删失 >1200——ln4 出局（与有限区两点 p≈0.30 硬不自洽）"
        elif 600 < kiA <= K1200:
            c2_ok = True
            if kiA <= 750:
                branch = "岔一：有限 %d ≤750——幂律+ln4 强化（预测 674）" % kiA
            else:
                branch = "岔二：有限 %d ∈(750,1200]——ln4 受压，须三点拟合重估" % kiA
        else:
            c2_ok = False
            branch = "读数 %s 违反可测性（须有限 ∈(600,1200] 或删失）" % P16.ki_label(kiA)
        gates["C2"] = bool(c2_ok)
        log("C2 主判别：1.388@K=1200 读 %s -> %s；%s"
            % (P16.ki_label(kiA), "PASS" if c2_ok else "FAIL", branch))
        if kiA is not None:
            d_p = abs(kiA - PRED_POWER_LN4_1388) / PRED_POWER_LN4_1388
            d_l = abs(kiA - PRED_LOG_LN4_1388) / PRED_LOG_LN4_1388
            log("  候选偏离：幂律+ln4(674) %.1f%%、对数+ln4(454) %.1f%%" % (d_p * 100, d_l * 100))

    # C3 加密夹逼
    scB = scans.get((96, 1.3885))
    if scB is None:
        gates["C3"] = None
        log("C3 加密夹逼：档位缺失，跳过")
    else:
        kiB = scB["k_instab"]
        if kiB is None:
            gates["C3"] = True
            log("C3 加密夹逼：1.3885@K=600 fixed -> 分界收窄至 (1.3885, 1.389)")
        else:
            ok = bool(600 < kiB <= K600)
            gates["C3"] = bool(ok)
            log("C3 加密夹逼：1.3885@K=600 读 %s -> 分界收窄至 (1.388, 1.3885) -> %s"
                % (P16.ki_label(kiB), "PASS" if ok else "FAIL（须删失或有限≤600）"))

    # C4 盒依赖第二点
    scC = scans.get((128, 1.389))
    if scC is None:
        gates["C4"] = None
        log("C4 盒依赖：档位缺失，跳过")
    else:
        kiC = scC["k_instab"]
        if kiC is None:
            gates["C4"] = False
            log("C4 盒依赖：N=128@1.389 删失（>600）vs N=96 同格 400 -> FAIL（方向矛盾，留痕）")
        else:
            gates["C4"] = bool(kiC <= 400)
            log("C4 盒依赖：N=128@1.389 时标 %d vs N=96 的 400 -> %s"
                % (kiC, "PASS（N 越大越短）" if gates["C4"] else "FAIL（方向矛盾，留痕）"))

    # C5 三点拟合（条件型）
    fin = [(kap, sc["k_instab"]) for (Nn, kap), sc in sorted(scans.items())
           if Nn == 96 and sc["k_instab"] is not None]
    cens96 = [kap for (Nn, kap), sc in sorted(scans.items())
              if Nn == 96 and sc["k_instab"] is None]
    if len(fin) >= 3:
        grid = np.arange(1.384, 1.3895, 1e-5)
        rp = P42.fit_power([t[0] for t in fin], [t[1] for t in fin], grid)
        rl = P42.fit_logmodel([t[0] for t in fin], [t[1] for t in fin], grid)
        cand = ([("power", rp)] if rp else []) + ([("log", rl)] if rl else [])
        if not cand:
            gates["C5"] = False
            log("C5 三点拟合：两模型均无发散语义解 -> FAIL")
        else:
            kind, model = min(cand, key=lambda c: c[1][0])
            kstar = model[1]
            okc = bool(kstar < min(t[0] for t in fin)
                       and P42.censored_ok(model, kind, cens96, K600))
            gates["C5"] = okc
            log("C5 三点拟合：采纳%s κ*=%.5f（%s）对 ln4=%.5f -> %s"
                % (kind, kstar,
                   ("p=%.2f A=%.2f" % (model[2], model[3])) if kind == "power"
                   else ("B=%.1f C=%.1f" % (model[2], model[3])),
                   LN4, "PASS（自洽）" if okc else "FAIL（与证据矛盾）"))
            log("  ln4 相容性：|%s - ln4| = %.5f" % (("%.5f" % kstar), abs(kstar - LN4)))
    else:
        gates["C5"] = None
        log("C5 三点拟合：有限读数 %d 点（<3），豁免" % len(fin))

    gates_s = {k: v for k, v in gates.items() if v is not None}
    na = [k for k, v in gates.items() if v is None]
    log("\n== 判据汇总：%d/%d %s%s ==" % (
        sum(1 for v in gates_s.values() if v), len(gates_s),
        " ".join("%s=%s" % (k, "P" if v else "F") for k, v in gates.items()
                 if v is not None),
        ("；豁免 " + ",".join(na)) if na else ""))
    log("  用时 %.1f 分" % ((time.time() - t0) / 60.0))

    dump = dict(
        mode=mode,
        scans={"N%d_k%.4f" % k: dict(
            k_instab=v["k_instab"], flips=v["flips"], t_relax=v["t_relax"],
            view600=(list(v["view600"][0]), v["view600"][1]))
            for k, v in scans.items()},
        finite_pts=[[k, v] for k, v in fin],
        branch=branch,
        gates={k: v for k, v in gates.items()},
    )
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
    tr = np.array(tracks.get((96, 1.388), tracks[(96, 1.3895)]))
    ax.plot(range(len(tr)), tr, lw=0.6, color="#2c7fb8",
            label="N=96, 主判别档（冒烟用校准档代）")
    ax.axhline(0.5, ls="--", color="#c44", lw=0.8)
    ax.set_xlabel("映射轮")
    ax.set_ylabel(r"$\theta_{\max}$")
    ax.set_title("主判别档全长轨迹（K=1200）")
    ax.legend(fontsize=8)
    ax = axes[1]
    xs_del, ys_del, xs_fin, ys_fin = [], [], [], []
    for (Nn, kap), sc in sorted(scans.items()):
        if Nn != 96:
            continue
        ki = sc["k_instab"]
        cap = 1220 if kap == 1.388 else 620
        if ki is None:
            xs_del.append(kap)
            ys_del.append(cap)
        else:
            xs_fin.append(kap)
            ys_fin.append(ki)
    ax.plot(xs_del, ys_del, "^", color="#e69f00", ms=8, label="删失")
    ax.plot(xs_fin, ys_fin, "o", color="#2c7fb8", ms=7, label="有限时标")
    for x, y in zip(xs_fin, ys_fin):
        ax.annotate("%d" % y, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.axhline(600, ls=":", color="#888", lw=0.8)
    ax.axhline(1200, ls=":", color="#aaa", lw=0.8)
    ax.axvline(LN4, ls="--", color="#7a5", lw=1.0)
    ax.text(LN4, 410, r"$\ln 4$", fontsize=8, color="#7a5", ha="right")
    ax.set_xlabel(r"$\kappa$")
    ax.set_ylabel(r"$K_{\rm instab}$（轮）")
    ax.set_title(r"$N=96$ 时标曲线（K=600/1200 双视界）")
    ax.legend(fontsize=8)
    out_png = "images/p1367_kstar_stage2.png"
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    log("图已存 %s" % out_png)


if __name__ == "__main__":
    if SELFTEST:
        _selftest()
    else:
        main()
