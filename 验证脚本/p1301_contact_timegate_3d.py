r"""第 1301 号：触界读数的时长门检与 N=96 严视角对照——上界叙事时长门的最后封闭。

上游：第 1254 号（触界内插 1.3970、失稳内插 1.3957，两读数均出自 K=80/160 短窗；
      两者重合是三层拆分的核心结论之一）；第 1272 号（时长规范；亚稳区整体伪影，
      κ=1.40 档 K=400 的 θ̄=0.5147 可作本轮的已知答案点）；第 1278 号（1.3895 自身
      三重零驻定，但以 N=64 宽松视角替 N≥96 严视角免检——未做项移交本处）。
问题：时长规范已回溯检验了亚稳区与上界本身，剩下两处未检——其一，触界点与失稳点
      这两个内插读数是否随观察窗移动（若移动或分离，第 1254 号的「重合」须重测）；
      其二，N≥96 的严视角下 1.3895 是否仍驻定。
装置：import p1254（逐字同源，n_in=200、scipy.fft）。

判据（先于实现；SV1、T1 至 T4、T5 条件共 6 条）：
  SV1 已知答案对表（校准，零成本）：kappa=1.40 档 K=400 分类 other 且
      theta_bar 对第 1272 号 0.5147 差 <=0.002（同装置同 K，应逐位量级）。
  T1  触界点时长稳定性：1.385/1.390/1.395/1.400 四档 K=400 的 theta_bar 线性内插
      至 0.5 得 kappa_contact，对第 1254 号 1.3970 差 <=0.005（其档距 0.01、
      内插精度约 0.005）。若四档未跨越 0.5，判据降级为「触界在四档之外」登记。
  T2  失稳点时长稳定性：四档 effective_r 内插至 1 得 kappa_instab，对 1.3957 差
      <=0.005；r 读数须过双预算门（末 20 轮与前一 20 轮差 <=0.02），未过门的档
      不参插值。
  T3  重合关系保持：|kappa_contact - kappa_instab| <= 0.005——第 1254 号「触界与
      失稳同一非光滑机制的两个读数」的时长门检验。PASS = 结论对时长稳健。
  T4  严视角对照：N=96、kappa=1.3895、K=400 分类须 fixed（第 1278 号以 N=64
      宽松视角免检的缺口，本轮用定案值本身所属的严视角补上）。
  T5  条件校准：仅当 T4 判否时触发——N=96、kappa=1.37、K=400 须 fixed，否则
      分类器或装置有系统性问题、T4 读数作废。T4 PASS 时自动通过（不烧机时）。

成本预算：四档 N=64 K=400 约 54 分钟；N=96 K=400 一档约 45 分钟；合计约 99 分钟。
T5 条件追加约 45 分钟（预期不触发）。
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "验证脚本")
import p1254_kmax_nonsmooth_3d as P

K_LONG = 400
GRID64 = [1.385, 1.390, 1.395, 1.400]
CKPT = "_tools/_p1301_ckpt.json"
REF_CONTACT = 1.3970   # 第 1254 号 K=80/160 内插
REF_INSTAB = 1.3957    # 第 1254 号 K=80/160 内插
REF_THETA_140 = 0.5147  # 第 1272 号 κ=1.40 K=400
KM_STRICT = 1.3895     # 零盒定案值（N≥96）


def log(m):
    print(m, flush=True)


def run_long(Nn, kappa, K=K_LONG):
    g = P.build(Nn)
    tr = P.run_track(g, kappa, K)
    cls, st = P.classify(tr["th"])
    r1, r2, rok = P.effective_r(tr["dpsi"])
    return cls, dict(theta_bar=st["theta_bar"], amp=st["amp"], r=r1,
                     r_prev=r2, r_ok=rok), tr["th"][-80:]


def interp_cross(xs, ys, target):
    """在 ys 中找跨越 target 的相邻两点，线性内插出 x。返回 (x, 说明)。"""
    for i in range(len(xs) - 1):
        y0, y1 = ys[i], ys[i + 1]
        if (y0 - target) * (y1 - target) <= 0 and y0 != y1:
            frac = (target - y0) / (y1 - y0)
            return float(xs[i] + frac * (xs[i + 1] - xs[i])), \
                "在 %.3f 与 %.3f 之间" % (xs[i], xs[i + 1])
    lo, hi = min(ys), max(ys)
    return None, "未跨越（读数范围 %.4f 至 %.4f）" % (lo, hi)


def main():
    t0 = time.time()
    log("== 第 1301 号：触界时长门与 N=96 严视角（K=%d）==" % K_LONG)

    recs = {}
    for kap in GRID64:
        key = "t64_%.3f" % kap
        ck = load_ckpt()
        if key in ck:
            recs[kap] = (ck[key]["cls"], ck[key], ck.get(key + "_tail"))
            log("  [ckpt] N=64 kappa=%.3f 已有 %s" % (kap, ck[key]["cls"]))
            continue
        t = time.time()
        cls, st, tail = run_long(64, kap)
        ck[key] = dict(cls=cls, **st)
        ck[key + "_tail"] = [float(v) for v in tail]
        with open(CKPT, "w", encoding="utf-8") as f:
            json.dump(ck, f, indent=1)
        recs[kap] = (cls, st, tail)
        log("  N=64 kappa=%.3f  %-7s th_bar=%.4f amp=%.4f r=%s(有效=%s)  (%.1f 分)"
            % (kap, cls, st["theta_bar"], st["amp"],
               "%.4f" % st["r"] if np.isfinite(st["r"]) else "n/a",
               st["r_ok"], (time.time() - t) / 60.0))

    # SV1
    c140, s140, _ = recs[1.400]
    sv1 = bool(c140 == "other" and abs(s140["theta_bar"] - REF_THETA_140) <= 0.002)
    log("SV1 对表：1.400 档 %s th_bar=%.4f 对第 1272 号 %.4f -> %s"
        % (c140, s140["theta_bar"], REF_THETA_140, "PASS" if sv1 else "FAIL"))

    # T1 触界
    xs = GRID64
    ths = [recs[k][1]["theta_bar"] for k in xs]
    k_contact, note1 = interp_cross(xs, ths, 0.5)
    if k_contact is None:
        t1 = False
        log("T1 触界：%s -> 登记（判据降级）" % note1)
    else:
        t1 = bool(abs(k_contact - REF_CONTACT) <= 0.005)
        log("T1 触界内插：kappa_contact=%.4f（%s）对 1.3970 差 %.4f（门 0.005）-> %s"
            % (k_contact, note1, abs(k_contact - REF_CONTACT),
               "PASS" if t1 else "FAIL"))

    # T2 失稳
    rs = [(k, recs[k][1]["r"], recs[k][1]["r_ok"]) for k in xs]
    ok_pts = [(k, r) for k, r, ok in rs if ok and np.isfinite(r)]
    log("T2 r 读数：%s" % ["%.3f:%s%s" % (k, "%.3f" % r if np.isfinite(r) else "n/a",
                                          "" if ok else "(门未过)")
                           for k, r, ok in rs])
    if len(ok_pts) >= 2:
        k_instab, note2 = interp_cross([p[0] for p in ok_pts],
                                       [p[1] for p in ok_pts], 1.0)
    else:
        k_instab, note2 = None, "有效档不足两点"
    if k_instab is None:
        t2 = False
        log("T2 失稳：%s -> FAIL" % note2)
    else:
        t2 = bool(abs(k_instab - REF_INSTAB) <= 0.005)
        log("T2 失稳内插：kappa_instab=%.4f（%s）对 1.3957 差 %.4f -> %s"
            % (k_instab, note2, abs(k_instab - REF_INSTAB),
               "PASS" if t2 else "FAIL"))

    # T3 重合
    if k_contact is not None and k_instab is not None:
        gap = abs(k_contact - k_instab)
        t3 = bool(gap <= 0.005)
        log("T3 重合关系：|接触-失稳| = %.4f（门 0.005）-> %s"
            % (gap, "PASS" if t3 else "FAIL"))
    else:
        gap = float("nan")
        t3 = False
        log("T3 重合关系：两内插缺一，无法判定 -> FAIL")

    # T4 严视角
    key = "t96_%.4f" % KM_STRICT
    ck = load_ckpt()
    if key in ck:
        cls96, st96 = ck[key]["cls"], ck[key]
        log("  [ckpt] N=96 kappa=%.4f 已有 %s" % (KM_STRICT, cls96))
    else:
        t = time.time()
        cls96, st96, tail96 = run_long(96, KM_STRICT)
        ck[key] = dict(cls=cls96, **st96)
        ck[key + "_tail"] = [float(v) for v in tail96]
        with open(CKPT, "w", encoding="utf-8") as f:
            json.dump(ck, f, indent=1)
        log("  N=96 kappa=%.4f  %-7s th_bar=%.4f amp=%.4f r=%s  (%.1f 分)"
            % (KM_STRICT, cls96, st96["theta_bar"], st96["amp"],
               "%.4f" % st96["r"] if np.isfinite(st96["r"]) else "n/a",
               (time.time() - t) / 60.0))
    t4 = cls96 == "fixed"
    log("T4 严视角：N=96 在 1.3895 档 K=400 = %s（amp=%.4f）-> %s"
        % (cls96, st96["amp"], "PASS" if t4 else "FAIL"))

    # T5 条件校准
    if not t4:
        t = time.time()
        cls_ref, st_ref, _ = run_long(96, 1.37)
        t5 = cls_ref == "fixed"
        log("T5 条件校准：N=96 在 1.37 档 = %s（须 fixed）-> %s (%.1f 分)"
            % (cls_ref, "PASS" if t5 else "FAIL", (time.time() - t) / 60.0))
        t5_rec = dict(cls=cls_ref, **st_ref)
    else:
        t5, t5_rec = True, None
        log("T5 条件校准：T4 已 PASS，不触发 -> PASS")

    gates = dict(SV1=sv1, T1=t1, T2=t2, T3=t3, T4=t4, T5=t5)
    log("\n== 判据汇总：%d/6 %s ==" % (sum(gates.values()),
        " ".join("%s=%s" % (k, "P" if v else "F")
                 for k, v in gates.items())))
    log("  用时 %.1f 分" % ((time.time() - t0) / 60.0))

    dump = dict(k_long=K_LONG, grid=GRID64,
                recs={str(k): dict(cls=v[0], **v[1]) for k, v in recs.items()},
                cls96=cls96, st96=st96, t5=t5_rec,
                k_contact=k_contact, k_instab=k_instab, gap=gap,
                ref_contact=REF_CONTACT, ref_instab=REF_INSTAB, gates=gates)
    with open("_tools/_p1301_results.json", "w", encoding="utf-8") as f:
        json.dump(dump, f, ensure_ascii=False, indent=1, default=float)
    log("结果已存 _tools/_p1301_results.json")

    # 图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5))
    ax = axes[0]
    ax.plot(xs, ths, "o-", color="#2c7fb8", label=r"$\bar\theta$（$K=400$）")
    ax.axhline(0.5, ls=":", color="gray", label="触界 0.5")
    if k_contact:
        ax.axvline(k_contact, ls="--", color="#2c7fb8", lw=1)
        ax.axvline(REF_CONTACT, ls=":", color="#888", lw=1.2)
        ax.plot([k_contact], [0.5], "o", ms=7, mfc="none", mec="#2c7fb8", mew=1.6)
    ax.set_xlabel(r"$\kappa$")
    ax.set_ylabel(r"$\bar\theta$")
    ax.legend(fontsize=8)
    ax.set_title(r"触界：$K{=}400$ 内插 %.4f（短窗 1.3970）" % (k_contact or 0))
    ax = axes[1]
    for k, r, ok in rs:
        ax.plot([k], [r], "o" if ok else "x",
                color="#2c7fb8" if ok else "#ccc", ms=7)
    ax.axhline(1.0, ls=":", color="gray", label="失稳 1")
    if k_instab:
        ax.axvline(k_instab, ls="--", color="#d95f0e", lw=1)
        ax.axvline(REF_INSTAB, ls=":", color="#888", lw=1.2)
    ax.set_xlabel(r"$\kappa$")
    ax.set_ylabel(r"衰减率 $r$")
    ax.legend(fontsize=8)
    ax.set_title(r"失稳：$K{=}400$ 内插 %.4f（短窗 1.3957）" % (k_instab or 0))
    fig.tight_layout()
    fig.savefig("images/p1301_contact_timegate.png", dpi=150)
    log("图已存 images/p1301_contact_timegate.png")


def load_ckpt():
    if os.path.exists(CKPT):
        with open(CKPT, encoding="utf-8") as f:
            return json.load(f)
    return {}


if __name__ == "__main__":
    main()
