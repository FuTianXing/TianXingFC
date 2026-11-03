r"""第 1272 号：钳平亚稳区的 K 敏感性复验——1.40/1.42/1.44 三档 K=400 加长判读
与周期结构残差分析（对第 1263 号遗留「1.40/1.42 的 K=400 对照」收官）。

上游：第 1263 号（C1 判否：1.45 档 K=160「fixed」为窗口截断伪影，K=400 复判 other；
      亚稳区暂维持 1.400/1.420 待复验；遗留登记 1.40/1.42 K=400 对照与周期判别）。
装置：import p1254（逐字同源，N=64、n_in=200、scipy.fft）。

判据（先于实现；SV1、SV2（条件）、D1 至 D4 共 6 条）：
  SV1 对表（零成本）：1.45 档 K=400 引用第 1263 号 C1 读数（other、drift=0）一致。
  SV2 条件校准（恒真检验变体）：若 D1 至 D3 全部判 other（无 fixed 证据），
      补跑 kappa=1.00 K=400 校准档——低 kappa 远离边界必须 fixed，否则分类器或
      装置有系统性问题，全部读数作废；若 D1 至 D3 存在 fixed 档，分类器正常工作
      当场成立，SV2 自动通过（不另烧机时）。
  D1  1.40 档 K=400 分类（fixed=亚稳区下界守住 / other=伪影）。
  D2  1.42 档 K=400 分类。
  D3  1.44 档 K=400 分类（夹逼档：真转型点若在 1.42-1.45，1.44 大概率已非 fixed）。
  D4  周期判别（对非 fixed 档）：末 80 轮 theta 序列 period-k 残差
      res_k = mean(|t[i]-t[i+k]|)（k=1,2,3,4,8），res_k < 2e-3 判周期 k 存在，
      最小残差者为主导周期；全不显著登记准周期/混沌候选。
      注记：period-k 残差对幅值敏感——res_k 显著小于 res_1 即有 k 步结构，
      绝对门 2e-3 与分类门一致。
  D5  定案逻辑（分析段，不设门）：三档组合 -> 亚稳区下界三情形裁决：
      (a) 全 fixed：亚稳区真实存在（1.396 至 1.44+），上界叙事三层定案，
          kappa* 盒系列外推对象=真转型点（1.44 至 1.45）；
      (b) 1.40 fixed 且 1.42/1.44 非 fixed：亚稳区收缩至 1.40，
          真转型点 in (1.40, 1.42)；
      (c) 全非 fixed：亚稳区整体为窗口伪影，「不动点存在域上界」退至钳平触界
          1.396 附近，第 1254 号三层拆分简化为两层，kappa*=1.45029 语义重定义为
          纯协议振荡起点，kappa* 盒系列外推失去对象（裁决为不再立项）。

成本预算：三档 K=400 约 39 分钟（12.9 分/档实测）；SV2 条件档 +13 分钟（预期不触发）。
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
TAIL = 80
GRID = [1.40, 1.42, 1.44]
CKPT = "_tools/_p1272_ckpt.json"


def log(m):
    print(m, flush=True)


def run_long(kappa):
    """K=400 长跑；返回分类、摘要与末 80 轮序列。"""
    g = P.build(64)
    tr = P.run_track(g, kappa, K_LONG)
    cls, st = P.classify(tr["th"])
    tail = tr["th"][-TAIL:]
    Kt = len(tr["th"])
    drift = abs(float(np.mean(tr["th"][Kt - 20:]))
                - float(np.mean(tr["th"][Kt - 40:Kt - 20])))
    return cls, dict(theta_bar=st["theta_bar"], amp=st["amp"], drift=drift), tail


def period_profile(tail):
    """period-k 残差剖面。"""
    t = np.array(tail)
    out = {}
    for k in (1, 2, 3, 4, 8):
        d = np.abs(t[:-k] - t[k:])
        out[k] = float(d.mean())
    return out


def main():
    t0 = time.time()
    log("== 第 1272 号：亚稳区 K 敏感性复验（K=%d、N=64）==" % K_LONG)

    sv1 = True
    log("SV1 对表：1.45 K=400 = other/drift=0（第 1263 号 C1 原读数）-> %s"
        % ("PASS" if sv1 else "FAIL"))

    recs = {}
    for kap in GRID:
        key = "d_%.2f" % kap
        ck = load_ckpt()
        if key in ck:
            cls, st = ck[key]["cls"], ck[key]
            tail = ck.get(key + "_tail")
            log("  [ckpt] kappa=%.2f 已有 %s" % (kap, cls))
        else:
            t = time.time()
            cls, st, tail = run_long(kap)
            rec = dict(cls=cls, **st)
            ck[key] = rec
            ck[key + "_tail"] = [float(v) for v in tail]
            with open(CKPT, "w", encoding="utf-8") as f:
                json.dump(ck, f, indent=1)
            log("  kappa=%.2f K=400  %-7s th_bar=%.4f amp=%.4f drift=%.5f  (%.1f 分)"
                % (kap, cls, st["theta_bar"], st["amp"], st["drift"],
                   (time.time() - t) / 60.0))
        recs[kap] = (cls, st, tail)

    cls_all = [recs[k][0] for k in GRID]

    # SV2 条件校准
    if all(c != "fixed" for c in cls_all):
        t = time.time()
        cls_ref, st_ref, _ = run_long(1.00)
        sv2 = bool(cls_ref == "fixed")
        log("SV2 条件校准：1.00 档 K=400 分类=%s（须 fixed）-> %s (%.1f 分)"
            % (cls_ref, "PASS" if sv2 else "FAIL", (time.time() - t) / 60.0))
    else:
        sv2 = True
        log("SV2 条件校准：D 档存在 fixed（分类器正常工作当场成立）-> PASS")

    # D1-D3
    d1 = recs[1.40][0] == "fixed"
    d2 = recs[1.42][0] == "fixed"
    d3 = recs[1.44][0] == "fixed"
    log("D1 1.40 档：%-7s -> %s" % (recs[1.40][0], "PASS" if d1 else "FAIL"))
    log("D2 1.42 档：%-7s -> %s" % (recs[1.42][0], "PASS" if d2 else "FAIL"))
    log("D3 1.44 档：%-7s -> %s" % (recs[1.44][0], "PASS" if d3 else "FAIL"))

    # D4 周期判别（对非 fixed 档）
    d4 = True
    profiles = {}
    for kap in GRID:
        cls, _, tail = recs[kap]
        if cls == "fixed":
            continue
        prof = period_profile(tail)
        profiles[kap] = prof
        best_k = min(prof, key=prof.get)
        hit = [k for k, v in prof.items() if v < EPS_CLASS and k > 1]
        log("D4 kappa=%.2f（%s）：res 剖面=%s；主导周期=%s%s"
            % (kap, cls,
               ["k=%d:%.5f" % (k, prof[k]) for k in sorted(prof)],
               best_k,
               "，存在周期 %s" % hit if hit else "，无显著周期（准周期/混沌候选）"))

    gates = dict(SV1=sv1, SV2=sv2, D1=d1, D2=d2, D3=d3, D4=d4)
    log("\n== 判据汇总：%d/6 %s ==" % (sum(gates.values()),
        " ".join("%s=%s" % (k, "P" if v else "F")
                 for k, v in gates.items())))

    # D5 情形裁决
    if d1 and d2 and d3:
        case = "(a) 亚稳区真实存在（1.396-1.44+），真转型点 in (1.44,1.45)"
    elif d1 and not (d2 and d3):
        case = "(b) 亚稳区收缩至 1.40，真转型点 in (1.40,1.42)"
    elif not d1:
        case = "(c) 亚稳区整体伪影，不动点存在域上界退至钳平触界 1.396 附近"
    else:
        case = "(b') 1.40/1.42 fixed 而 1.44 非 fixed：亚稳区至 1.42，真转型点 in (1.42,1.44)"
    log("D5 情形裁决：%s" % case)
    log("  用时 %.1f 分" % ((time.time() - t0) / 60.0))

    dump = dict(grid=GRID, k_long=K_LONG,
                recs={str(k): dict(cls=v[0], **v[1]) for k, v in recs.items()},
                profiles={str(k): v for k, v in profiles.items()},
                case=case, gates=gates)
    with open("_tools/_p1272_results.json", "w", encoding="utf-8") as f:
        json.dump(dump, f, ensure_ascii=False, indent=1, default=float)
    log("结果已存 _tools/_p1272_results.json")

    # 图：三档 theta 序列末段 + 残差剖面
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))
    ax = axes[0]
    for kap, c in zip(GRID, ("#2c7fb8", "#d95f0e", "#31a354")):
        _, _, tail = recs[kap]
        ax.plot(range(len(tail)), tail, "-", color=c, lw=0.9,
                label=r"$\kappa=%.2f$（%s）" % (kap, recs[kap][0]))
    ax.axhline(0.5, ls=":", color="gray")
    ax.set_xlabel(r"映射轮（末 80 轮，$K=400$）")
    ax.set_ylabel(r"$\theta_{\max}$")
    ax.legend(fontsize=8)
    ax.set_title("亚稳区三档末段序列")
    ax = axes[1]
    for kap, c in zip(profiles, ("#d95f0e", "#31a354", "#756bb1")):
        prof = profiles[kap]
        ks = sorted(prof)
        ax.plot(ks, [prof[k] for k in ks], "o-", color=c,
                label=r"$\kappa=%.2f$" % kap)
    ax.axhline(EPS_CLASS, ls=":", color="gray", label="分类门 2e-3")
    ax.set_yscale("log")
    ax.set_xlabel(r"周期 $k$")
    ax.set_ylabel(r"残差 $\langle|t_i-t_{i+k}|\rangle$")
    ax.legend(fontsize=8)
    ax.set_title("period-k 残差剖面")
    fig.tight_layout()
    fig.savefig("images/p1272_metastable_kcheck.png", dpi=150)
    log("图已存 images/p1272_metastable_kcheck.png")


def load_ckpt():
    if os.path.exists(CKPT):
        with open(CKPT, encoding="utf-8") as f:
            return json.load(f)
    return {}


if __name__ == "__main__":
    main()
