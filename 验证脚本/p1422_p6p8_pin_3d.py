r"""第 1422 号：P6/P8 过渡点单档定位——补测 1.3975 档 K=1200，并把第 1272 号
P8 窗存量补全为 k=1..32 全剖面。

上游：第 1414 号（1.39/1.395 两档三法全票判 P3 家族 k=6，P6 复合窗右延至
      1.395，过渡夹于 (1.395, 1.40)）；第 1272 号（1.40/1.42/1.44 三档报
      P8 指纹，但只留 k=1,2,3,4,8 五档剖面与 80 轮尾部轨迹，无全长轨迹）。
本轮两件事：一、补测 1.3975 档（对数律外推时标 304.6 轮），把过渡区
从 0.005 宽压到至多 0.0025；二、用 1272 号存量 80 轮尾部补 k=1..32 全
剖面与谱双峰，把 P8 窗内部结构做成弱窗稳健性读数（零跑批）。

判据（先于实现；H1 至 H5 共 5 条）：
  H1 校准：1414 号存档十一档读数逐位对表（1.39 档 360、1.395 档 300 等）。
  H2 时标外推对表：1.3975 实测时标有限 <600，对对数律外推 304.6 的
     比值 ∈ [0.5, 2]（外推延伸宽松门）。
  H3 周期判定三法：1414 号三法（等价谷剖面、谱主次峰、前后半剖面
     相关）报锁定族；门 = 两法以上一致。
  H4 过渡定位：序列 1.3882(P6) → 1.389 → 1.395 → 1.3975 → 1.40 →
     1.42 → 1.44 的族如实报，按「最晚 P3 家族档」与「最早 P2 主支档」
     夹出过渡区；不作硬门。
  H5 P8 窗弱窗复核：1272 号三档 80 轮尾部补 k=1..32 全剖面，门 =
     三档中至少两档 res_8 < 0.6×res_1（P8 指纹在 80 轮窗下复现）；
     窗长限制显式登记，不与 1272 号原 400 轮读数混算。
  H6 P8 窗两端全长裁决（五选一，非真假门）：1.40/1.42/1.44 三档
     K=600 全长轨迹。判 P8 优先用硬锁相基周期 T（8/16/32），无硬
     锁相时退到均值族——三档全 P8 判 R1 窗成立；1.40 非 P8 判 R2
     左边界 >1.40；1.42 非 P8 判 R3 右边界 (1.40, 1.42)；1.40/1.42
     均为 P8 而 1.44 非判 R5 窗止于 1.42；其余判 R4 不定。起因：
     H5 的 80 轮弱窗把 1.42 读成 P3 家族型，而全长轨迹读成 P8——
     1272 号三档读数全部截在过渡段，须全长复算。
  H7 锁相硬度分层：硬锁相门 = 尾 300 轮窗内 max|Δ_T| < 1% 振幅，
     软锁相 = 不满足硬门但 mean 剖面有深谷族。临界区四档在 k=6 的
     max/amp 为 10.6%（1.3975）至 48%（1.3882），全部不满足硬门；
     1.42 与 1.44 为 1.7e-3 与 5e-11——「P6 复合」在临界区是均值
     意义的近似锁相，不是严格周期。

成本预算：1.3975 档约 2.2 小时；1.40/1.42/1.44 三档 K=600 各约
1.4 小时（并行）；H5 零跑批。ckpt 逐档落盘可续跑。
--selftest：合成轨迹把 H3/H5 全路径各真实执行一次，H2 门值对表。
--smoke：N=64 K=40 验装置与 ckpt 合并，分析走合成路径。
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "验证脚本")
import p1254_kmax_nonsmooth_3d as P
import p1316_instab_timescale_3d as P16
import p1412_period3_window_3d as P12
import p1414_p6p8_transition_3d as P14

KSTAR6, B6, C6 = 1.388190, 37.8, 127.8   # 1398 号六点参数
NEW_GRID = [(96, 1.3975, 1200)]
PRED = {1.3975: 304.6}
CALIB = {(96, 1.3895): 380, (96, 1.3890): 400, (96, 1.3885): 420,
         (96, 1.38830): 480, (96, 1.38825): 500, (96, 1.38820): 560,
         (96, 1.3880): None, (96, 1.3850): None, (128, 1.3890): 340,
         (96, 1.390): 360, (96, 1.395): 300}
SMOKE = "--smoke" in sys.argv
SELFTEST = "--selftest" in sys.argv
CKPT = "_tools/_p1422_ckpt.json"
CKPT_1414 = "_tools/_p1414_ckpt.json"
CKPT_1398 = "_tools/_p1398_ckpt.json"
CKPT_1272 = "_tools/_p1272_ckpt.json"
CKPT_P8FULL = "_tools/_p1422_p8full_ckpt.json"
CKPT_K140 = "_tools/_p1422_k140_ckpt.json"
RESULTS = "_tools/_p1422_results.json"
RESULTS_SMOKE = "_tools/_p1422_smoke.json"


def log(m):
    print(m, flush=True)


def judge_period(seg):
    """1412/1414 号三法周期判定，一次返回全部读数。

    三法：等价谷高 k 剖面（period_family）、谱主次峰（spectrum_peaks）、
    前后半剖面 Pearson 相关。selftest 与正式路径共用本函数。
    """
    seg = np.asarray(seg, dtype=float)
    prof = P14.res_profile(seg)
    kb, fam = P14.period_family(prof)
    per1, per2, _ = P14.spectrum_peaks(seg)
    half = len(seg) // 2
    va_ = np.array([prof[k] for k in range(2, 33)])
    b = seg[half:]
    res_b = {k: float(np.mean(np.abs(b[:len(b) - k] - b[k:])))
             for k in range(2, 33)}
    vb_ = np.array([res_b[k] for k in range(2, 33)])
    corr = float(np.corrcoef(va_, vb_)[0, 1])
    votes = sum([fam is not None,
                 any(abs(p - t) <= 1 for p in (per1, per2)
                     for t in list(P12.FAM_P3) + list(P12.FAM_P2)),
                 corr >= 0.8])
    return dict(kb=kb, fam=fam, per1=per1, per2=per2, corr=corr, votes=votes,
                prof=prof)


def review_tail(tail, kmax=32):
    """1272 号存量尾部的弱窗全剖面复核（80 轮窗，窗长限制见注记）。"""
    t = np.asarray(tail, dtype=float)
    prof = P14.res_profile(t, kmax=kmax)
    per1, per2, _ = P14.spectrum_peaks(t)
    kb, fam = P14.period_family(prof)
    ratio = float(prof[8] / prof[1]) if prof[1] > 0 else None
    return dict(n=len(t), prof=prof, ratio=ratio, per1=per1, per2=per2,
                kb=kb, fam=fam)


def hard_period(seg, win=300, tol_frac=1e-2):
    """硬锁相基周期：尾窗内首个逐点最大偏差低于振幅 1% 的 k。

    与 res_k 的均值判据不同，这里用 max 而不是 mean：均值会被大 k 的
    噪声平均压低，max 直接问「是否逐点回归」。临界区四档在 k=6 的
    max/amp 为 10.6%（1.3975）至 48%（1.3882），全部不满足硬门；
    1.42 与 1.44 分别为 1.7e-3 与 5e-11。
    """
    t = np.asarray(seg, dtype=float)
    w = t[-min(len(t), win):]
    amp = float(w.max() - w.min())
    if amp <= 0:
        return None, None
    for k in range(2, 33):
        mx = float(np.max(np.abs(w[:-k] - w[k:]))) / amp
        if mx < tol_frac:
            return k, mx
    return None, None


def lock_quality(seg):
    """锁相硬度分层：硬锁相（逐点回归）对软锁相（仅均值回归）。

    1.3975 档 res_6/res_1=0.09（均值意义深谷）却 max|Δ6|/amp=10.6%
    ——「P6 复合」在临界区是均值意义的近似锁相，不是严格周期。
    """
    t = np.asarray(seg, dtype=float)
    w = t[-min(len(t), 300):]
    amp = float(w.max() - w.min())
    prof = P14.res_profile(w)
    kb, fam = P14.period_family(prof)
    T, mx = hard_period(seg)
    if T is not None:
        return dict(kb=kb, fam=fam, T_hard=T, kind="硬锁相",
                    max_ratio=mx, mean_ratio=None)
    if kb is None or amp <= 0:
        return dict(kb=kb, fam=fam, T_hard=None, kind=None,
                    max_ratio=None, mean_ratio=None)
    d = np.abs(w[:-kb] - w[kb:])
    return dict(kb=kb, fam=fam, T_hard=None, kind="软锁相",
                max_ratio=float(d.max()) / amp,
                mean_ratio=float(d.mean()) / amp)


def decide_h6(rows):
    """H6 五选一裁决的纯函数（selftest 直接检验五支）。

    判 P8 优先用硬锁相 T（8/16/32）；无硬锁相时退到均值族
    （P2 主支）。1.44 档硬锁相 T=4，虽族属 P2 主支但不计入 P8 窗。
    """
    info = {r["kappa"]: r for r in rows if r["votes"] >= 2}

    def is_p8(r):
        if r.get("T_hard") is not None:
            return r["T_hard"] in (8, 16, 32)
        return r["fam"] == "P2 主支"

    if 1.40 not in info:
        return "R4 不定，存疑登记"
    if not is_p8(info[1.40]):
        return "R2 P8 窗左边界 >1.40（1.40 非 P8 型）"
    if 1.42 in info and not is_p8(info[1.42]):
        return "R3 P8 窗右边界收窄至 (1.40, 1.42)"
    if 1.44 in info and not is_p8(info[1.44]):
        return "R5 P8 窗 [1.40, 1.42]，1.44 换族（硬锁相 T=%s）" % info[1.44]["T_hard"]
    return "R1 P8 窗成立 [1.40, 1.44+]"


def h6_verdict():
    """P8 窗两端与内部的全长裁决（1.40/1.42/1.44 三档，两处独立 ckpt）。

    1.40 由 _p1422_k140_ckpt.json、1.42/1.44 由 _p1422_p8full_ckpt.json
    提供（两份并发跑批互不干扰）；任一文件或其档不在时返回 None，
    H6 豁免（冒烟与首跑均走此支）。
    """
    files = {1.40: CKPT_K140, 1.42: CKPT_P8FULL, 1.44: CKPT_P8FULL}
    cks = {}
    for kap in (1.40, 1.42, 1.44):
        path = files[kap]
        if not os.path.exists(path):
            return None
        if path not in cks:
            with open(path, encoding="utf-8") as f:
                cks[path] = json.load(f)
        if ("N96_k%.2f" % kap) not in cks[path]:
            return None
    rows = []
    for kap in (1.40, 1.42, 1.44):
        tr = cks[files[kap]]["N96_k%.2f" % kap]
        ki, retreat = P14.stable_instab(tr)
        if ki is None:
            rows.append(dict(kappa=kap, k_instab=None, retreat=retreat,
                             kb=None, fam=None, votes=0,
                             per1=None, per2=None, corr=None,
                             T_hard=None, lock_kind=None, max_ratio=None))
            continue
        j = judge_period(tr[ki:])
        lq = lock_quality(tr[ki:])
        rows.append(dict(kappa=kap, k_instab=ki, retreat=retreat,
                         kb=j["kb"], fam=j["fam"], votes=j["votes"],
                         per1=j["per1"], per2=j["per2"], corr=j["corr"],
                         T_hard=lq["T_hard"], lock_kind=lq["kind"],
                         max_ratio=lq["max_ratio"]))
    return dict(rows=rows, verdict=decide_h6(rows))


def _selftest():
    """合成轨迹把 H2/H3/H5 的判定函数各真实执行一次。"""
    # H2 门值对表：1414 实测 360/300 与对数律外推 366/316 的比值在门内
    assert 0.5 <= 360.0 / 366.0 <= 2.0 and 0.5 <= 300.0 / 316.0 <= 2.0
    assert abs(PRED[1.3975] - 304.6) < 1e-9
    # H3 路径：P8 合成信号的完整三法（kb 只作读数，族判定看深谷集合计数）
    rng = np.random.RandomState(11)
    t = np.arange(400)
    p8 = 0.51 + 0.02 * np.sin(2 * np.pi * t / 8) + 0.002 * rng.randn(400)
    j = judge_period(p8)
    assert j["fam"] == "P2 主支", j
    assert abs(j["per1"] - 8) <= 1, j["per1"]
    assert j["votes"] >= 2, j
    # H3 路径：P6 合成信号（P2 载波 × P3 回归的频谱指纹在 k=6）
    p6 = 0.51 + 0.02 * np.sin(2 * np.pi * t / 6) + 0.002 * rng.randn(400)
    j6 = judge_period(p6)
    assert j6["fam"] == "P3 家族" and j6["votes"] >= 2, j6
    # H5 路径：80 轮 P8 信号走 review_tail 全流程
    tail = 0.51 + 0.02 * np.sin(2 * np.pi * t[:80] / 8) + 0.002 * rng.randn(80)
    rv = review_tail(tail)
    assert rv["n"] == 80 and rv["ratio"] is not None and rv["ratio"] < 0.6, rv
    # H6 五支裁决各真实执行一次（R1/R2/R3/R4/R5）
    assert decide_h6([dict(kappa=1.40, votes=3, fam="P2 主支", T_hard=8),
                      dict(kappa=1.42, votes=3, fam="P2 主支", T_hard=8),
                      dict(kappa=1.44, votes=3, fam="P2 主支", T_hard=8)]).startswith("R1")
    assert decide_h6([dict(kappa=1.40, votes=3, fam="P3 家族", T_hard=None),
                      dict(kappa=1.42, votes=3, fam="P2 主支", T_hard=8),
                      dict(kappa=1.44, votes=3, fam="P2 主支", T_hard=4)]).startswith("R2")
    assert decide_h6([dict(kappa=1.40, votes=3, fam="P2 主支", T_hard=8),
                      dict(kappa=1.42, votes=3, fam="P3 家族", T_hard=None),
                      dict(kappa=1.44, votes=3, fam="P2 主支", T_hard=4)]).startswith("R3")
    assert decide_h6([dict(kappa=1.40, votes=3, fam="P2 主支", T_hard=8),
                      dict(kappa=1.42, votes=3, fam="P2 主支", T_hard=8),
                      dict(kappa=1.44, votes=3, fam="P2 主支", T_hard=4)]).startswith("R5")
    assert decide_h6([dict(kappa=1.40, votes=1, fam=None, T_hard=None),
                      dict(kappa=1.42, votes=1, fam=None, T_hard=None),
                      dict(kappa=1.44, votes=1, fam=None, T_hard=None)]).startswith("R4")
    # H7 路径：硬锁相与软锁相各真实执行一次
    hard = 0.51 + 0.02 * np.sin(2 * np.pi * t / 8) + 0.002 * rng.randn(400)
    lq_h = lock_quality(hard)
    assert lq_h["kind"] == "软锁相" and lq_h["T_hard"] is None, lq_h
    exact = 0.51 + 0.02 * np.sin(2 * np.pi * np.arange(400) / 8)
    lq_e = lock_quality(exact)
    assert lq_e["kind"] == "硬锁相" and lq_e["T_hard"] == 8, lq_e
    assert lock_quality(0.51 + 0.02 * np.sin(2 * np.pi * np.arange(400) / 6))["T_hard"] == 6
    print("selftest PASS：H2 门值、H3 三法（P8/P6）、H5 弱窗路径（res8/res1=%.3f）、"
          "H6 五支裁决、H7 软硬双支" % rv["ratio"])


def load_calib():
    ck = {}
    for path in (CKPT, CKPT_1414, CKPT_1398):
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        n_new = 0
        for key, tr in d.items():
            if key not in ck:
                ck[key] = tr
                n_new += 1
        log("  [ckpt] %s 载入 %d 条新轨迹" % (path, n_new))
    return ck


def main():
    t0 = time.time()
    mode = "冒烟" if SMOKE else "正式"
    log("== 第 1422 号：P6/P8 过渡点单档定位（%s）==" % mode)

    ck = load_calib()
    tracks = {}
    for key, tr in ck.items():
        Nn = int(key[1:key.index("_")])
        kap = float(key.split("_k")[1])
        tracks[(Nn, kap)] = tr

    new_grid = [(64, 1.3975, 40)] if SMOKE else NEW_GRID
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

    scans = {}
    for (Nn, kap), tr in tracks.items():
        ki, retreat = P14.stable_instab(tr)
        scans[(Nn, kap)] = (ki, retreat)
    for (Nn, kap) in sorted(scans):
        tr = tracks[(Nn, kap)]
        ki, retreat = scans[(Nn, kap)]
        log("  [N=%d k=%.5f K=%d] 稳定时标=%s 回退=%s"
            % (Nn, kap, len(tr), P16.ki_label(ki), retreat))

    gates = {}

    # H1 校准
    ok_items = [(k, bool(scans.get(k, (None,))[0] == v)) for k, v in CALIB.items()]
    gates["H1"] = bool(all(x[1] for x in ok_items))
    log("H1 校准：十一档值对表 %s -> %s"
        % (["%s:%s" % (k, "P" if o else "F") for k, o in ok_items],
           "PASS" if gates["H1"] else "FAIL"))
    assert gates["H1"], "H1 不过，禁止后续读数"

    # H2 时标外推对表
    if SMOKE:
        gates["H2"] = None
        log("H2 外推对表：冒烟缺档，跳过")
    else:
        ki = scans[(96, 1.3975)][0]
        if ki is None:
            gates["H2"] = False
            log("H2 外推对表：1.3975 档 K=1200 内未失稳（删失），对表 DENY")
        else:
            ratio = ki / PRED[1.3975]
            gates["H2"] = bool(0.5 <= ratio <= 2.0)
            log("H2 外推对表（对数律 304.6）：实测 %s 比值 %.3f -> %s"
                % (ki, ratio, "PASS" if gates["H2"] else "FAIL（外推延伸偏差，如实登记）"))

    # H3 周期判定三法
    if SMOKE:
        gates["H3"] = None
        log("H3 周期判定：冒烟缺档，跳过（合成路径见 selftest）")
    else:
        ki = scans[(96, 1.3975)][0]
        if ki is None:
            gates["H3"] = False
            log("H3 周期判定：1.3975 档无失稳后段，DENY")
        else:
            j = judge_period(tracks[(96, 1.3975)][ki:])
            gates["H3"] = bool(j["votes"] >= 2)
            log("H3 周期判定（三法投票 ≥2）：剖面 k=%d 族=%s 谱主峰 %.1f 次峰 %s "
                "相关 %.2f 投票 %d -> %s"
                % (j["kb"], j["fam"], j["per1"],
                   round(j["per2"], 1) if j["per2"] else None,
                   j["corr"], j["votes"], "PASS" if gates["H3"] else "FAIL"))

    # H5 P8 窗弱窗复核
    with open(CKPT_1272, encoding="utf-8") as f:
        c1272 = json.load(f)
    h5 = []
    for kap in (1.40, 1.42, 1.44):
        rv = review_tail(c1272["d_%.2f_tail" % kap])
        h5.append((kap, rv["n"], round(rv["ratio"], 3), round(rv["per1"], 1),
                   round(rv["per2"], 1) if rv["per2"] else None,
                   rv["kb"], rv["fam"]))
    n_ok = sum(1 for x in h5 if x[2] < 0.6)
    gates["H5"] = bool(n_ok >= 2)
    log("H5 P8 窗弱窗复核（80 轮尾部，门 2/3 档 res8<0.6res1）：%s -> %s"
        % (h5, "PASS" if gates["H5"] else "FAIL（弱窗不足，如实登记）"))

    # H6 P8 窗右边界全长裁决（三选一，非真假门）
    h6 = h6_verdict()
    gates["H6"] = None
    if h6 is None:
        log("H6 P8 窗全长裁决：全长 ckpt 不在，豁免（并行跑批落盘后重跑本脚本即入）")
    else:
        log("H6 P8 窗全长裁决（五选一）：")
        for r in h6["rows"]:
            log("    κ=%.2f 时标=%s kb=%s 族=%s 投票=%d T_hard=%s 锁相=%s max比=%s"
                % (r["kappa"], P16.ki_label(r["k_instab"]), r["kb"], r["fam"],
                   r["votes"], r["T_hard"], r["lock_kind"],
                   ("%.2e" % r["max_ratio"]) if r["max_ratio"] is not None else None))
        log("    -> %s" % h6["verdict"])

    # H7 锁相硬度分层（临界档软锁相 vs 远离档硬锁相）
    if SMOKE:
        gates["H7"] = None
        h7 = []
        log("H7 锁相硬度：冒烟缺档，跳过（合成路径见 selftest）")
    else:
        h7 = []
        if scans.get((96, 1.3975), (None,))[0] is not None:
            lq = lock_quality(tracks[(96, 1.3975)][scans[(96, 1.3975)][0]:])
            h7.append((1.3975, lq["kb"], lq["fam"], lq["T_hard"], lq["kind"],
                       round(lq["max_ratio"], 5) if lq["max_ratio"] is not None else None))
        if h6 is not None:
            for r in h6["rows"]:
                if r["k_instab"] is not None:
                    h7.append((r["kappa"], r["kb"], r["fam"], r["T_hard"],
                               r["lock_kind"],
                               round(r["max_ratio"], 8) if r["max_ratio"] is not None else None))
        gates["H7"] = None
        log("H7 锁相硬度（硬门 max|Δ_T| < 1%% 振幅）：")
        for row in h7:
            log("    %-7s kb=%s 族=%s T_hard=%s 分类=%s max比=%s" % row)

    # H4 过渡定位（序列报数，不作门；1.40+ 优先用 H6 全长读数，
    # 弱窗读数只在 H6 缺档时回落并显式标注）
    seq = []
    for kap in (1.3882, 1.390, 1.395, 1.3975):
        got = scans.get((96, kap))
        if got is None:
            seq.append((kap, "缺档", "-", "-"))
            continue
        ki = got[0]
        if kap == 1.3975 and not SMOKE and ki is not None:
            j = judge_period(tracks[(96, kap)][ki:])
            seq.append((kap, ki, j["kb"], j["fam"]))
        elif kap == 1.3975:
            seq.append((kap, P16.ki_label(ki), "-", "冒烟"))
        elif kap in (1.390, 1.395):
            seq.append((kap, P16.ki_label(ki), 6, "P3 家族"))
        else:
            seq.append((kap, P16.ki_label(ki), 6, "P6 复合（1410/1412 定案）"))
    h6_map = {r["kappa"]: r for r in h6["rows"]} if h6 else {}
    for kap in (1.40, 1.42, 1.44):
        r = h6_map.get(kap)
        if r is not None and r["k_instab"] is not None:
            seq.append((kap, r["k_instab"], r["kb"], "%s（全长 K=600）" % r["fam"]))
        else:
            rv = review_tail(c1272["d_%.2f_tail" % kap])
            seq.append((kap, "弱窗 80 轮", rv["kb"], "%s（弱窗，仅供对照）" % rv["fam"]))
    gates["H4"] = None
    log("H4 周期窗口序列：")
    for row in seq:
        log("    %-8s %s" % (row[0], row[1:]))

    gates_s = {k: v for k, v in gates.items() if v is not None}
    na = [k for k, v in gates.items() if v is None]
    log("\n== 判据汇总 %d/%d %s%s ==" % (
        sum(gates_s.values()), len(gates_s),
        " ".join("%s=%s" % (k, "P" if v else "F") for k, v in gates.items()
                 if v is not None),
        ("；豁免 " + ",".join(na)) if na else ""))
    log("  用时 %.1f 分" % ((time.time() - t0) / 60.0))

    dump = dict(mode=mode, new_grid=[[Nn, kap, kmax] for Nn, kap, kmax in NEW_GRID],
                pred=PRED, h5=h5, h6=h6, h7=h7, h4_seq=seq,
                scans={"N%d_k%.4f" % k: dict(k_instab=v[0], retreat=v[1])
                       for k, v in scans.items()},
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
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5))
    ax = axes[0]
    ki = scans[(96, 1.3975)][0]
    seg = np.asarray(tracks[(96, 1.3975)][ki:], dtype=float)
    ax.plot(np.arange(len(seg)) + ki, seg, lw=0.4, color="#c0392b")
    ax.set_xlabel("映射轮")
    ax.set_ylabel(r"$\theta_{\max}$")
    ax.set_title(r"$\kappa=1.3975$ 失稳后段（K=1200，时标 %s）" % P16.ki_label(ki))
    ax = axes[1]
    ks = list(range(2, 33))
    j = judge_period(seg)
    ax.plot(ks, [j["prof"][k] / j["prof"][1] for k in ks], "o-", ms=3, lw=1.1,
            color="#c0392b", label=r"$\kappa=1.3975$（k=%d %s）"
            % (j["kb"], j["fam"]))
    with open(CKPT_1272, encoding="utf-8") as f:
        c1272 = json.load(f)
    rv40 = review_tail(c1272["d_1.40_tail"])
    ax.plot(ks, [rv40["prof"][k] / rv40["prof"][1] for k in ks], "s--", ms=3,
            lw=0.9, color="#2980b9",
            label=r"$\kappa=1.40$（80 轮，k=%d %s）" % (rv40["kb"], rv40["fam"]))
    if h6 is not None:
        cols = {1.40: "#16a085", 1.42: "#27ae60", 1.44: "#8e44ad"}
        for r in h6["rows"]:
            if r["k_instab"] is None:
                continue
            path = CKPT_K140 if r["kappa"] == 1.40 else CKPT_P8FULL
            with open(path, encoding="utf-8") as f:
                src = json.load(f)
            tr6 = src["N96_k%.2f" % r["kappa"]]
            pp = P14.res_profile(tr6[r["k_instab"]:])
            ax.plot(ks, [pp[k] / pp[1] for k in ks], "^:", ms=3, lw=0.9,
                    color=cols[r["kappa"]], label=r"$\kappa=%.2f$（K=600，k=%s %s）"
                    % (r["kappa"], r["kb"], r["fam"]))
    ax.axvline(6, ls=":", color="#999", lw=0.7)
    ax.axvline(8, ls=":", color="#999", lw=0.7)
    ax.axvline(12, ls=":", color="#ccc", lw=0.7)
    ax.set_xlabel("k")
    ax.set_ylabel(r"$\langle|t_i-t_{i+k}|\rangle\ /\ \langle|t_i-t_{i+1}|\rangle$")
    ax.set_title("归一化高 k 剖面（灰虚线 k=6 / 8 / 12）")
    ax.legend(fontsize=7)
    out_png = "images/p1422_p6p8_pin.png"
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    log("图已存 %s" % out_png)


if __name__ == "__main__":
    if SELFTEST:
        _selftest()
    else:
        main()
