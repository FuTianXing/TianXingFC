r"""第 1316 号：失稳时标的 κ 依赖——五档 K=600 一炉，判「上界=时标发散点」还是「时标谱」。

上游：第 1314 号（1.3895@N=96 失稳时标 380 轮；驻定是有限时长的——「定态域上界」
      语义重构为「失稳时标 = 观察窗长」的等值线）；第 1301 号（N=96 的定态上界落
      开区间 (1.37, 1.3895)）。
问题：K_instab(kappa, N) 随 kappa 怎么变？若 kappa 趋近上界时 K_instab 发散，则
      「定态上界」可被严格定义（时标趋于无穷处），上界概念保住；若不发散，则
      上界概念撤销、改报时标谱——任何读数必为 (N, K) 双标签。
方法：五档一炉。迭代映射确定性，一次 K=600 轨迹给出全部截断视图（轨迹复用方法
      已在第 1314 号 SV1 逐位验证）。1.3895@N=96 直接复用第 1314 号 ckpt 轨迹，
      以 S1 对已知答案（K_instab=380、amp=0.0248）校准——校准不过则全部重跑。
档位：N=96 × {1.37, 1.38, 1.385, 1.3895(复用)} + N=64 × {1.3895}。
      区间内三档新点钉时标曲线形状；N=64 一档验证盒依赖的时标方向
      （第 1314 号推测 N=64 时标 >400）。

判据（先于实现；S1 至 S4 加 G1/G2 判别，共 6 条）：
  S1 校准（复用合法性）：1314 轨迹离线复算 K=400 视图为 other 且 amp 对 0.0248
      差 <=0.005、K_instab=380、K=600 视图为 other。三项全过才允许其余档位读数
      进入判别。
  S2 低档下界（期望型）：1.37@N=96 在 K=600 内 fixed（期望失稳时标 >600）。
      实测 other 则 FAIL 留痕——长窗内失稳，与第 1301 号 T5 的 K=400 fixed 并置
      归因，本身是发现。
  S3 盒依赖时标方向：K_instab(N=64, 1.3895) > K_instab(N=96, 1.3895) = 380
      （K=600 内 fixed 亦过，读作 >600）。检验「N 越大失稳越早」的时标表述。
  S4 转变干净性：每档若测得 K_instab，则该截断点分类为 other、前一扫描点为
      fixed、且其后至 K_MAX 无回退（与第 1314 号 W2 同型）；全程 fixed 档豁免。
  G1 发散趋势（与 G2 互斥）：内点 1.385 档 K_instab > 380，且 1.38 档严格更大；
      或两内点在 K=600 内均全程 fixed（>600，强加速分支）——时标随 kappa 下降
      单调加速，支持「上界 = 时标发散点」。
  G2 饱和：两内点读数均可得且全部 < 500（对 380 增长不足 1.32 倍）——同量级
      缓变，支持「时标谱」。
  两门均不成立时报「不可判别」，如实登记，不强行归边。

K_instab 定义与第 1314 号一致：排除前 100 轮瞬态（TRANSIENT=100），以 20 轮步长
扫描截断视图，首个非 fixed 的 k_end。顺手登记每档的瞬态段长度 t_relax（滑动
20 轮极差首次 < EPS_CLASS 的轮数——遗留项「瞬态段长度的参数依赖」第一批读数）。

模式：正式跑约 3.8 小时（N=96 三档各约 68 分 + N=64 一档约 22 分，按第 1301/1314
号实测线性外推）。--dryrun 双档冒烟：1314 真轨迹复用档走通 S1/S4/图/dump 全部
分析路径（秒级），N=64 K=40 新跑档走通迭代与 ckpt 代码（约 2 分），档位缺失的
判据容错跳过——正式跑档位齐全，不受影响。
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "验证脚本")
import p1254_kmax_nonsmooth_3d as P

EPS_CLASS = P.EPS_CLASS          # 2e-3
TRANSIENT = 100                  # 瞬态豁免轮数（与第 1314 号一致）
STEP = 20
TAIL = 20
REF_AMP_1314 = 0.0248            # 第 1314 号 SV1 / 第 1301 号 T4
REF_KINSTAB_1314 = 380
CKPT = "_tools/_p1316_ckpt.json"
CKPT_1314 = "_tools/_p1314_ckpt.json"
RESULTS = "_tools/_p1316_results.json"
RESULTS_DRY = "_tools/_p1316_dryrun.json"

DRYRUN = "--dryrun" in sys.argv

# 档位表：(N, kappa, K, 来源)——reuse=复用 1314 轨迹，fresh=新跑
if DRYRUN:
    RUN_GRID = [
        (96, 1.3895, 600, "reuse"),
        (64, 1.3895, 40, "fresh"),
    ]
else:
    RUN_GRID = [
        (96, 1.3895, 600, "reuse"),
        (64, 1.3895, 600, "fresh"),
        (96, 1.385, 600, "fresh"),
        (96, 1.38, 600, "fresh"),
        (96, 1.37, 600, "fresh"),
    ]


def log(m):
    print(m, flush=True)


def run_full_track(Nn, kappa, K):
    """跑 K 轮并记录全长 theta_max 序列（与第 1314 号 run_full_track 逐字同源）。"""
    g = P.build(Nn)
    psi = np.exp(-0.5 * (g["R"] / 4.0) ** 2).astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    V = np.zeros_like(g["R"])
    th = []
    for _ in range(K):
        theta = P.poisson_zero(g, P.t00_of(psi, V, g), kappa)
        V = P.root_well(theta)
        psi = P.ground_imag(psi, V, g)
        th.append(float(theta.max()))
    return th


def classify_at(th, k_end, tail=TAIL):
    """取前 k_end 轮、末 tail 轮分类（等价于独立跑 k_end 轮的末段）。"""
    seg = th[k_end - tail:k_end]
    return P.classify(seg, tail=tail)


def scan_track(th):
    """对一条全长轨迹扫 K_instab、翻转序列、瞬态段长度与关键视图。

    返回 dict(k_instab, flips, t_relax, view400, view600, cls_map)。
    cls_map 是全部扫描点的截断分类表（k_end -> cls），供 S4 干净性检查。
    """
    cls_map = {}
    flips = []
    prev = None
    for k_end in range(TAIL, len(th) + 1, STEP):
        c, _ = classify_at(th, k_end)
        cls_map[k_end] = c
        if c != prev:
            flips.append((k_end, c))
            prev = c
    k_instab = None
    for k_end in range(TRANSIENT, len(th) + 1, STEP):
        c, _ = classify_at(th, k_end)
        if c != "fixed":
            k_instab = k_end
            break
    # 瞬态段长度：滑动 TAIL 轮极差首次降到分类门以下的 k_end
    t_relax = None
    for k_end in range(TAIL, len(th) + 1, STEP):
        seg = th[k_end - TAIL:k_end]
        if float(np.max(seg) - np.min(seg)) < EPS_CLASS:
            t_relax = k_end
            break
    v400 = classify_at(th, min(400, len(th))) if len(th) >= 400 else None
    v600 = classify_at(th, len(th))
    return dict(k_instab=k_instab, flips=flips, t_relax=t_relax,
                view400=v400, view600=v600, cls_map=cls_map)


def load_tracks():
    """读 ckpt；1.3895@N=96 若缺则从 1314 ckpt 拷贝。返回 dict[(N,kappa)]->track。"""
    ck = {}
    if os.path.exists(CKPT):
        with open(CKPT, encoding="utf-8") as f:
            ck = json.load(f)
    key = "N96_k1.3895"
    if key not in ck:
        with open(CKPT_1314, encoding="utf-8") as f:
            d14 = json.load(f)
        tr = d14.get("track")
        if not tr or len(tr) != 600:
            raise RuntimeError("1314 轨迹缺失或长度非 600，须重跑该档")
        ck[key] = tr
        with open(CKPT, "w", encoding="utf-8") as f:
            json.dump(ck, f)
        log("  [ckpt] 已从 _p1314_ckpt.json 拷入 N96/1.3895 轨迹（600 轮）")
    return ck


def ki_label(ki):
    return ">600" if ki is None else str(ki)


def main():
    t0 = time.time()
    mode = "冒烟" if DRYRUN else "正式"
    log("== 第 1316 号：失稳时标的 kappa 依赖（%s）==" % mode)

    ck = load_tracks()
    tracks = {}
    for Nn, kap, K_MAX, src in RUN_GRID:
        key = "N%d_k%.4f" % (Nn, kap)
        if src == "reuse" or (key in ck and len(ck[key]) >= K_MAX):
            tracks[(Nn, kap)] = ck[key][:K_MAX]
            log("  [档 %s K=%d] ckpt 复用（%d 轮）"
                % (key, K_MAX, len(tracks[(Nn, kap)])))
            continue
        t = time.time()
        tr = run_full_track(Nn, kap, K_MAX)
        tracks[(Nn, kap)] = tr
        if not DRYRUN:
            ck[key] = tr
            with open(CKPT, "w", encoding="utf-8") as f:
                json.dump(ck, f)
            log("  [档 %s K=%d] 新跑 %.1f 分，ckpt 已存"
                % (key, K_MAX, (time.time() - t) / 60.0))
        else:
            log("  [档 %s K=%d] 冒烟新跑 %.1f 分，不写 ckpt"
                % (key, K_MAX, (time.time() - t) / 60.0))

    # 逐档扫描
    scans = {}
    for (Nn, kap), tr in tracks.items():
        sc = scan_track(tr)
        scans[(Nn, kap)] = sc
        v6 = sc["view600"]
        log("  [N=%d kappa=%.4f] K_instab=%s t_relax=%s K=600视图=%s "
            "amp=%.4f th_bar=%.4f flips=%s"
            % (Nn, kap, ki_label(sc["k_instab"]),
               "?" if sc["t_relax"] is None else sc["t_relax"],
               v6[0], v6[1]["amp"], v6[1]["theta_bar"],
               [(k, c) for k, c in sc["flips"]]))

    gates = {}

    # S1 校准
    sc = scans.get((96, 1.3895))
    if sc is None or sc["view400"] is None:
        gates["S1"] = None
        log("S1 校准：档位缺失，跳过")
    else:
        ok_a = bool(sc["view400"][0] == "other"
                    and abs(sc["view400"][1]["amp"] - REF_AMP_1314) <= 0.005)
        ok_k = bool(sc["k_instab"] == REF_KINSTAB_1314)
        ok_6 = bool(sc["view600"][0] == "other")
        gates["S1"] = bool(ok_a and ok_k and ok_6)
        log("S1 校准：amp对表=%s K_instab对表(%s)=%s K=600视图=%s -> %s"
            % (ok_a, sc["k_instab"], ok_k, ok_6,
               "PASS" if gates["S1"] else "FAIL"))

    # S2 低档下界（期望型）
    sc = scans.get((96, 1.37))
    if sc is None:
        gates["S2"] = None
        log("S2 低档下界：档位缺失，跳过")
    else:
        gates["S2"] = bool(sc["k_instab"] is None and sc["view600"][0] == "fixed")
        log("S2 低档下界：1.37@N=96 在 K=600 内 %s（K_instab=%s）-> %s"
            % (sc["view600"][0], ki_label(sc["k_instab"]),
               "PASS（时标>600）" if gates["S2"]
               else "FAIL（长窗内失稳，与第 1301 号 T5 的 K=400 fixed 并置归因——发现）"))

    # S3 盒依赖时标方向
    sc64 = scans.get((64, 1.3895))
    if sc64 is None or sc is None:
        gates["S3"] = None
        log("S3 盒依赖时标方向：档位缺失，跳过")
    else:
        ki64 = sc64["k_instab"]
        lo64 = 600 if ki64 is None else ki64
        gates["S3"] = bool(lo64 > REF_KINSTAB_1314)
        log("S3 盒依赖时标方向：N=64 读 %s 对 N=96 的 380 -> %s"
            % (ki_label(ki64), "PASS" if gates["S3"] else "FAIL"))

    # S4 转变干净性：K_instab 处 other、前一扫描点 fixed、其后无回退
    s4_items = []
    for (Nn, kap), scx in scans.items():
        ki = scx["k_instab"]
        if ki is None:
            continue
        cm = scx["cls_map"]
        ends = sorted(cm)
        idx = ends.index(ki)
        prev_ok = idx > 0 and cm[ends[idx - 1]] == "fixed"
        cur_ok = cm[ki] != "fixed"
        no_back = all(cm[e] != "fixed" for e in ends[idx:])
        s4_items.append((Nn, kap, ki, bool(prev_ok and cur_ok and no_back)))
    if not s4_items:
        gates["S4"] = None
        log("S4 转变干净性：无可检档（全程 fixed 或档位缺失），跳过")
    else:
        gates["S4"] = bool(all(x[3] for x in s4_items))
        for Nn, kap, ki, ok in s4_items:
            log("S4 转变干净性：N=%d kappa=%.4f K_instab=%d 干净=%s"
                % (Nn, kap, ki, ok))
        log("S4 -> %s" % ("PASS" if gates["S4"] else "FAIL"))

    # G1/G2 判别（互斥）
    sc_1385 = scans.get((96, 1.385))
    sc_138 = scans.get((96, 1.38))
    if sc_1385 is None or sc_138 is None:
        gates["G1"] = gates["G2"] = None
        log("G1/G2 判别：内点档位缺失，跳过")
    else:
        ki_1385 = sc_1385["k_instab"]
        ki_138 = sc_138["k_instab"]
        lo_1385 = 600 if ki_1385 is None else ki_1385
        lo_138 = 600 if ki_138 is None else ki_138
        g1 = bool((lo_1385 > REF_KINSTAB_1314 and lo_138 > lo_1385)
                  or (ki_1385 is None and ki_138 is None))
        g2 = bool(ki_1385 is not None and ki_138 is not None
                  and ki_1385 < 500 and ki_138 < 500)
        gates["G1"], gates["G2"] = g1, g2
        log("G1 发散趋势：1.385 档读 %s、1.38 档读 %s -> %s"
            % (ki_label(ki_1385), ki_label(ki_138),
               "触发" if g1 else "未触发"))
        log("G2 饱和：两内点读数均 <500 -> %s" % ("触发" if g2 else "未触发"))
        if g1 and not g2:
            verdict = ("发散趋势成立：时标随 kappa 下降单调加速，"
                       "上界可望定义为时标发散点")
        elif g2 and not g1:
            verdict = "饱和成立：时标同量级缓变，支持时标谱——上界概念撤销"
        else:
            verdict = "不可判别：两门均未按设计触发，须加密档位或延长观察窗"
        log("判别裁决：%s" % verdict)

    gates_s = {k: v for k, v in gates.items() if v is not None}
    log("\n== 判据汇总：%d/%d %s ==" % (
        sum(1 for v in gates_s.values() if v),
        len(gates_s),
        " ".join("%s=%s" % (k, "P" if v else "F")
                 for k, v in gates.items() if v is not None)))
    log("  用时 %.1f 分" % ((time.time() - t0) / 60.0))

    dump = dict(
        mode=mode, transient=TRANSIENT, step=STEP, tail=TAIL,
        grid=[[Nn, kap, K, src] for Nn, kap, K, src in RUN_GRID],
        scans={"N%d_k%.4f" % k: dict(
            k_instab=v["k_instab"], flips=v["flips"], t_relax=v["t_relax"],
            cls_map={str(e): c for e, c in v["cls_map"].items()},
            view400=(list(v["view400"][0]), v["view400"][1]) if v["view400"] else None,
            view600=(list(v["view600"][0]), v["view600"][1]))
            for k, v in scans.items()},
        gates={k: v for k, v in gates.items()},
    )
    out_json = RESULTS_DRY if DRYRUN else RESULTS
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(dump, f, ensure_ascii=False, indent=1, default=float)
    log("结果已存 %s" % out_json)

    # 图（冒烟也生成，走通绘图代码）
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
    ax.set_title("五档全长轨迹（K=600）" if not DRYRUN else "冒烟：轨迹预览")
    ax.legend(fontsize=7)
    ax = axes[1]
    pts = []
    for (Nn, kap), scx in sorted(scans.items()):
        if Nn != 96:
            continue
        ki = scx["k_instab"]
        pts.append((kap, 620 if ki is None else ki))
    for x, y in pts:
        ax.plot([x], [y], "o", color="#2c7fb8")
        ax.annotate("%.0f" % y if y < 620 else ">600",
                    (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
    xs = [p[0] for p in pts if p[1] < 620]
    ys = [p[1] for p in pts if p[1] < 620]
    if len(xs) >= 2:
        order = np.argsort(xs)
        ax.plot(np.array(xs)[order], np.array(ys)[order],
                "-", color="#2c7fb8", lw=0.8, alpha=0.5)
    ax.axhline(600, ls=":", color="#888", lw=0.8)
    ax.set_xlabel(r"$\kappa$")
    ax.set_ylabel(r"$K_{\rm instab}$（轮）")
    ax.set_title(r"$N=96$ 失稳时标对 $\kappa$")
    out = "images/p1316_instab_timescale.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    log("图已存 %s" % out)
    if DRYRUN:
        log("冒烟完成：分析全路径走通，确认无误后去掉 --dryrun 正式跑。")


if __name__ == "__main__":
    main()
