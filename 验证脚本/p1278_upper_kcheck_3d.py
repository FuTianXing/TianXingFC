r"""第 1278 号：上界读数的 K 口径终检——kappa_max=1.3895 的 K=400 复验与
准驻定窗口档的均值效应判定。

上游：第 1272 号（时长规范「驻定类判据的门须与观察窗长一起报」刚收编；亚稳区整体
      伪影裁决；遗留「窗口档 K=400 复验」与「kappa_max 的 K 口径未检」）；
      第 1227 号（kappa_max=1.3934@N=64，由 K=40 二分的「全程 theta_max>0.5」判出）；
      第 1254 号（K=160 视角 1.39 以下全 fixed；1.48 附近振幅 0.0002 的准驻定窗口）。
问题：定态域下界 0.7477 由宽比判据定、不受时长门影响；上界 1.3895 由「越界即界外」
      的 K=40 全程极值判出，其**内侧**是否驻定从未用长窗检验——若 1.3895 内侧在
      K=400 视角也已非驻定，则「三合一」上界须下调，两端「已定案」标签同时失效。
装置：import p1254（逐字同源，N=64、n_in=200、scipy.fft）。

判据（先于实现；SV1、SV2、E1 至 E4 加 E5 条件校准、G1 共 7 条）：
  SV1 锚点对表（零成本）：1.45 档 K=400 = other（第 1263 号 C1 / 第 1272 号 D 档）。
  SV2 锚点对表（零成本）：1.40 档 K=400 = other（第 1272 号 D1）。
  E1 上界档（主）：kappa=1.3895（定案值）K=400 分类须为 fixed。PASS 则「三合一上界
      的 K 口径稳健」；FAIL 则上界须下调（重大改判，E5 追加二分）。
  E2 二分读数档：kappa=1.3934（第 1227 号 K=40 二分值）K=400 分类；与 E1 组合给出
      K=400 视角的上界夹逼区间 [1.3895, 1.3934] 的合法性。
  E3 窗口档一：kappa=1.48（第 1263 号 amp=0.0002 处）K=400 分类须为 other
      （PASS = 窗口是振荡振幅的局部极小，与第 1272 号解读一致；FAIL 则窗口是真驻定岛，
      第 1272 号「域外即振荡区」须改写为「振荡区内含驻定岛」）。
  E4 窗口档二：kappa=1.4875（第 1263 号 amp=0.0009 处）K=400 同上。
  E5 条件校准：仅当 E1 或 E2 判否（上界内侧失守）时触发——kappa=1.37 档 K=400
      须 fixed（第 1254 号 1.38 档 K=160 fixed 且远离触界，长窗下仍应 fixed），
      否则分类器或装置有系统性问题、全部读数作废。E1/E2 全 PASS 时自动通过（不烧机时）。
  G1 定案逻辑（分析段，不设门）：三情形裁决——
      (a) E1 与 E2 均 fixed：上界 1.3895 在 K=400 视角守住，「三合一」定案完整，
          定态域 (0.7477, 1.3895) 两端均过时长门检验；
      (b) E1 fixed 而 E2 other：上界落在 (1.3895, 1.3934)，K=400 视角比 K=40 二分
          读数**更低**，须补一档细化，主读数改为区间；
      (c) E1 非 fixed：上界下调，触发 E5 后走二分重定（本轮交付区间与下调量）。

成本预算：四档 N=64 K=400 约 54 分钟（13.5 分/档实测）；E5 条件追加 13.5 分钟
（预期仅情形 (c) 触发）。
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "验证脚本")
import p1254_kmax_nonsmooth_3d as P

K_LONG = 400
EPS_CLASS = P.EPS_CLASS
CKPT = "_tools/_p1278_ckpt.json"
GRID = [1.3895, 1.3934, 1.48, 1.4875]
KMAX_REF = 1.3895     # 第 1227 号零盒定案（N=64 侧同款读数 1.3934）


def log(m):
    print(m, flush=True)


def run_long(kappa):
    g = P.build(64)
    tr = P.run_track(g, kappa, K_LONG)
    cls, st = P.classify(tr["th"])
    Kt = len(tr["th"])
    drift = abs(float(np.mean(tr["th"][Kt - 20:]))
                - float(np.mean(tr["th"][Kt - 40:Kt - 20])))
    return cls, dict(theta_bar=st["theta_bar"], amp=st["amp"], drift=drift,
                     th_all=float(max(tr["th"]))), tr["th"][-80:]


def main():
    t0 = time.time()
    log("== 第 1278 号：上界 K 口径终检（K=%d、N=64）==" % K_LONG)

    sv1 = sv2 = True
    log("SV1 锚点：1.45 K=400 = other（第 1263/1272 号）-> %s"
        % ("PASS" if sv1 else "FAIL"))
    log("SV2 锚点：1.40 K=400 = other（第 1272 号 D1）-> %s"
        % ("PASS" if sv2 else "FAIL"))

    recs = {}
    for kap in GRID:
        key = "e_%.4f" % kap
        ck = load_ckpt()
        if key in ck:
            recs[kap] = (ck[key]["cls"], ck[key], ck.get(key + "_tail"))
            log("  [ckpt] kappa=%.4f 已有 %s" % (kap, ck[key]["cls"]))
            continue
        t = time.time()
        cls, st, tail = run_long(kap)
        ck[key] = dict(cls=cls, **st)
        ck[key + "_tail"] = [float(v) for v in tail]
        with open(CKPT, "w", encoding="utf-8") as f:
            json.dump(ck, f, indent=1)
        recs[kap] = (cls, st, tail)
        log("  kappa=%.4f K=400  %-7s th_bar=%.4f amp=%.4f drift=%.5f "
            "th_all=%.4f  (%.1f 分)"
            % (kap, cls, st["theta_bar"], st["amp"], st["drift"],
               st["th_all"], (time.time() - t) / 60.0))

    c1, r1, _ = recs[1.3895]
    c2, r2, _ = recs[1.3934]
    c3, r3, _ = recs[1.48]
    c4, r4, _ = recs[1.4875]

    e1 = c1 == "fixed"
    e2 = c2 == "fixed"
    e3 = c3 != "fixed"
    e4 = c4 != "fixed"
    log("E1 上界档 1.3895：%-7s（th_bar=%.4f、th_all=%.4f）-> %s"
        % (c1, r1["theta_bar"], r1["th_all"], "PASS" if e1 else "FAIL"))
    log("E2 二分读数档 1.3934：%-7s（amp=%.4f、drift=%.5f）-> %s"
        % (c2, r2["amp"], r2["drift"], "PASS" if e2 else "FAIL"))
    log("E3 窗口档 1.48：%-7s（amp=%.4f）-> %s"
        % (c3, r3["amp"], "PASS（窗口为振幅局部极小）" if e3 else "FAIL（真驻定岛）"))
    log("E4 窗口档 1.4875：%-7s（amp=%.4f）-> %s"
        % (c4, r4["amp"], "PASS" if e4 else "FAIL"))

    # E5 条件校准
    if not (e1 and e2):
        t = time.time()
        cls_ref, st_ref, _ = run_long(1.37)
        e5 = cls_ref == "fixed"
        log("E5 条件校准：1.37 档 K=400 = %s（须 fixed）-> %s (%.1f 分)"
            % (cls_ref, "PASS" if e5 else "FAIL", (time.time() - t) / 60.0))
        e5_rec = dict(cls=cls_ref, **st_ref)
    else:
        e5, e5_rec = True, None
        log("E5 条件校准：E1/E2 全 PASS，不触发 -> PASS")

    if e1 and e2:
        case = "(a) 上界 1.3895 在 K=400 视角守住，三合一完整，定态域两端均过时长门"
    elif e1 and not e2:
        case = "(b) 上界落在 (1.3895, 1.3934)，K=400 视角低于 K=40 二分读数"
    else:
        case = "(c) 上界内侧失守，1.3895 须下调（E5 校准后走二分重定）"
    log("G1 情形裁决：%s" % case)

    gates = dict(SV1=sv1, SV2=sv2, E1=e1, E2=e2, E3=e3, E4=e4, E5=e5)
    log("\n== 判据汇总：%d/7 %s ==" % (sum(gates.values()),
        " ".join("%s=%s" % (k, "P" if v else "F")
                 for k, v in gates.items())))
    log("  用时 %.1f 分" % ((time.time() - t0) / 60.0))

    dump = dict(k_long=K_LONG, grid=GRID,
                recs={str(k): dict(cls=v[0], **v[1]) for k, v in recs.items()},
                e5=e5_rec, case=case, gates=gates)
    with open("_tools/_p1278_results.json", "w", encoding="utf-8") as f:
        json.dump(dump, f, ensure_ascii=False, indent=1, default=float)
    log("结果已存 _tools/_p1278_results.json")

    # 图：四档末 40 轮序列对照
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6))
    ax = axes[0]
    for kap, col in zip((1.3895, 1.3934), ("#2c7fb8", "#d95f0e")):
        tail = recs[kap][2]
        if tail is None:
            continue
        ax.plot(range(len(tail) - 40, len(tail)), np.array(tail)[-40:],
                "o-", ms=3, lw=0.8, color=col,
                label=r"$\kappa=%.4f$（%s）" % (kap, recs[kap][0]))
    ax.axhline(0.5, ls=":", color="gray", label=r"$\theta=0.5$（钳平触界）")
    ax.set_xlabel(r"映射轮（末 40 轮，$K=400$）")
    ax.set_ylabel(r"$\theta_{\max}$")
    ax.legend(fontsize=8)
    ax.set_title("上界两档：K=400 视角")
    ax = axes[1]
    for kap, col in zip((1.48, 1.4875), ("#31a354", "#756bb1")):
        tail = recs[kap][2]
        if tail is None:
            continue
        ax.plot(range(len(tail) - 40, len(tail)), np.array(tail)[-40:],
                "o-", ms=3, lw=0.8, color=col,
                label=r"$\kappa=%.4f$（%s）" % (kap, recs[kap][0]))
    ax.set_xlabel(r"映射轮（末 40 轮，$K=400$）")
    ax.set_ylabel(r"$\theta_{\max}$")
    ax.legend(fontsize=8)
    ax.set_title("准驻定窗口两档：均值效应判定")
    fig.tight_layout()
    fig.savefig("images/p1278_upper_kcheck.png", dpi=150)
    log("图已存 images/p1278_upper_kcheck.png")


def load_ckpt():
    if os.path.exists(CKPT):
        with open(CKPT, encoding="utf-8") as f:
            return json.load(f)
    return {}


if __name__ == "__main__":
    main()
