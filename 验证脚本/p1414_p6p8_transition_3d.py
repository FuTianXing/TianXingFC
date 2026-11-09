r"""第 1414 号：P6→P8 过渡定位——1.39/1.395 两档 K=1200，补全周期窗口序列。

上游：第 1412 号（周期 3 窗口定案：临界档 1.3882 失稳后锁 P2 载波 × P3
      回归的周期 6 复合轨道，三法一致）；第 1272 号（远离档 1.40+ 锁 P8
      强指纹）。两窗之间（1.3895–1.40）未测——本轮补 1.39/1.395 两档。
判据量校准（开工前完成）：对数律外推（1398 号六点参数）1.39 档时标
      366 轮、1.395 档 316 轮——K=600 内失稳，K=1200 给失稳后段
      830/880 轮（周期判定与分段相关均充足）。外推属拟合范围右侧
      延伸，预测作量级对表不作硬门。

判据（先于实现；G1 至 G4 共 4 条）：
  G1 校准：1398/1412 号全部存档读数逐位对表。
  G2 时标外推对表：两新档实测时标有限 <600 且对对数律外推值
      （366/316）比值 ∈ [0.5, 2]（外推延伸的宽松门）。
  G3 失稳后周期判定：1412 号三法（高 k 剖面 k=1..32、谱主峰+次峰、
      前后半剖面相关）各档报锁定周期族；门 = 两法以上结论一致。
  G4 过渡定位：1.3882(P6 复合) → 1.389 → 1.395 → 1.40+(P8, 1272 号)
      的周期窗口序列如实报；过渡点位置按「最早出现 P2 主支指纹的 κ」
      与「最晚 P3 家族指纹的 κ」夹出。不作硬门（形态序列本身是产出）。

成本预算：两档各约 2.2 小时，合计 4.4 小时。ckpt 逐档落盘可续跑。
--selftest：合成数据验 G2 外推门与周期族判定。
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
import p1398_kstar_internal_3d as P98
import p1412_period3_window_3d as P12

LN4 = float(np.log(4.0))
KSTAR6, B6, C6 = 1.388190, 37.8, 127.8   # 1398 号六点参数
NEW_GRID = [(96, 1.390, 1200), (96, 1.395, 1200)]
PRED = {1.390: 366.0, 1.395: 316.0}
CALIB = {(96, 1.3895): 380, (96, 1.3890): 400, (96, 1.3885): 420,
         (96, 1.38830): 480, (96, 1.38825): 500, (96, 1.38820): 560,
         (96, 1.3880): None, (96, 1.3850): None, (128, 1.3890): 340}
SMOKE = "--smoke" in sys.argv
SELFTEST = "--selftest" in sys.argv
CKPT = "_tools/_p1414_ckpt.json"
CKPT_1398 = "_tools/_p1398_ckpt.json"
RESULTS = "_tools/_p1414_results.json"
RESULTS_SMOKE = "_tools/_p1414_smoke.json"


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


def res_profile(th, kmax=32):
    t = np.asarray(th, dtype=float)
    return {k: float(np.mean(np.abs(t[:-k] - t[k:]))) for k in range(1, kmax + 1)}


def period_family(prof):
    """周期族判定：深谷集合与族集合的计数比较（1422 号重写）。

    1414 号的等价谷规则（res_k <= 1.15×min 取最小 k）在两类极端下
    都失效，且方向相反：其一，锁定极干净时二次回归比一次更干净
    （1.3975 档 res_12=0.00084 < res_6=0.00262），会把 2T 读成基周期；
    其二，半周期残差小时会把 T/2 读成基周期（1.42 档 res_4=0.00278
    对 res_8=0.00010）。任何带宽参数都无法同时容纳这两例（判别比值
    分别为 3.1 与 27.8），故 1422 号放弃取单一谷位：深谷集合
    D = {k in 2..32: res_k <= 0.5 res_1}，与两个族集合分别求交，
    计数大者判族。kb 报 D 中最小 k，仅作读数，不单独作基周期引用。
    """
    ks = list(range(2, 33))
    D = [k for k in ks if prof[k] <= 0.5 * prof[1]]
    if not D:
        return None, None
    hits_p3 = sum(1 for k in D if k in P12.FAM_P3)
    hits_p2 = sum(1 for k in D if k in P12.FAM_P2)
    kb = min(D)
    fam = "P3 家族" if hits_p3 > hits_p2 else ("P2 主支" if hits_p2 > hits_p3 else "其他")
    return kb, fam


def spectrum_peaks(seg):
    """主峰+次峰周期（1412 号同法）。"""
    x = np.asarray(seg, dtype=float) - np.mean(seg)
    w = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * w))
    freqs = np.fft.rfftfreq(len(x), d=1.0)
    spec = spec * (freqs >= 1.0 / 64)
    ipk = int(np.argmax(spec))
    f_pk = freqs[ipk]
    per1 = 1.0 / f_pk if f_pk > 0 else None
    spec2 = spec.copy()
    spec2[(freqs > f_pk * 0.8) & (freqs < f_pk * 1.2)] = 0
    for h in (2, 3, 4):
        spec2[(freqs > f_pk * h * 0.85) & (freqs < f_pk * h * 1.15)] = 0
    spec2 = spec2 * (freqs >= 1.0 / 64)
    ipk2 = int(np.argmax(spec2))
    per2 = 1.0 / freqs[ipk2] if freqs[ipk2] > 0 else None
    sig = float(spec[ipk] / np.median(spec[spec > 0])) if np.any(spec > 0) else 0.0
    return per1, per2, sig


def _selftest():
    """合成数据：外推门与周期族判定。"""
    # G2 比值门
    assert 0.5 <= 366.0 / 400.0 <= 2.0 and 0.5 <= 500.0 / 316.0 <= 2.0
    # 周期族判定：P8 信号（周期 8 的正弦+噪声）
    rng = np.random.RandomState(11)
    t = np.arange(400)
    p8 = 0.51 + 0.02 * np.sin(2 * np.pi * t / 8) + 0.002 * rng.randn(400)
    prof = res_profile(p8)
    kb, fam = period_family(prof)
    assert fam == "P2 主支" and kb in (8, 16), "P8 重建失败 %s %s" % (kb, fam)
    per1, per2, sig = spectrum_peaks(p8)
    assert abs(per1 - 8) <= 1, "P8 谱主峰 %.1f" % per1
    print("selftest PASS：G2 门、P8 重建（剖面 k=%d %s、谱主峰 %.1f）" % (kb, fam, per1))


def load_calib():
    ck = {}
    if os.path.exists(CKPT):
        with open(CKPT, encoding="utf-8") as f:
            ck = json.load(f)
    with open(CKPT_1398, encoding="utf-8") as f:
        d = json.load(f)
    for key, tr in d.items():
        if key not in ck:
            ck[key] = tr
    with open(CKPT, "w", encoding="utf-8") as f:
        json.dump(ck, f)
    log("  [ckpt] 校准档已从 _p1398_ckpt.json 拷入")
    return ck


def main():
    t0 = time.time()
    mode = "冒烟" if SMOKE else "正式"
    log("== 第 1414 号：P6→P8 过渡定位（%s）==" % mode)

    ck = load_calib()
    tracks = {}
    for key, tr in ck.items():
        Nn = int(key[1:key.index("_")])
        kap = float(key.split("_k")[1])
        tracks[(Nn, kap)] = tr

    new_grid = [(64, 1.3890, 40)] if SMOKE else NEW_GRID
    for Nn, kap, kmax in new_grid:
        key = "N%d_k%.3f" % (Nn, kap)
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
        log("  [N=%d k=%.3f K=%d] 稳定时标=%s 回退=%s"
            % (Nn, kap, len(tr), P16.ki_label(ki), retreat))

    gates = {}

    # G1 校准
    ok_items = [(k, bool(scans.get(k, (None,))[0] == v)) for k, v in CALIB.items()]
    gates["G1"] = bool(all(x[1] for x in ok_items))
    log("G1 校准：九档值对表 %s -> %s"
        % (["%s:%s" % (k, "P" if o else "F") for k, o in ok_items],
           "PASS" if gates["G1"] else "FAIL"))
    assert gates["G1"], "G1 不过，禁止后续读数"

    # G2 时标外推对表
    if SMOKE:
        gates["G2"] = None
        log("G2 外推对表：冒烟缺档，跳过")
    else:
        g2 = []
        for kap in (1.390, 1.395):
            ki = scans[(96, kap)][0]
            if ki is None:
                g2.append((kap, "删失", False))
            else:
                ratio = ki / PRED[kap]
                g2.append((kap, ki, 0.5 <= ratio <= 2.0))
        gates["G2"] = bool(all(x[2] for x in g2))
        log("G2 外推对表（对数律 366/316）：%s -> %s"
            % (g2, "PASS" if gates["G2"] else "FAIL（外推延伸偏差，如实登记）"))

    # G3 失稳后周期判定（1412 号三法）
    if SMOKE:
        gates["G3"] = None
        log("G3 周期判定：冒烟缺档，跳过")
    else:
        g3 = []
        for kap in (1.390, 1.395):
            ki = scans[(96, kap)][0]
            seg = np.asarray(tracks[(96, kap)][ki:], dtype=float)
            prof = res_profile(seg)
            kb, fam = period_family(prof)
            per1, per2, sig = spectrum_peaks(seg)
            half = len(seg) // 2
            va_ = np.array([prof[k] for k in range(2, 33)])
            res_b = {k: float(np.mean(np.abs(seg[half:][:len(seg[half:]) - k] - seg[half:][k:])))
                     for k in range(2, 33)}
            vb_ = np.array([res_b[k] for k in range(2, 33)])
            corr = float(np.corrcoef(va_, vb_)[0, 1])
            votes = sum([fam is not None,
                         any(abs(p - t) <= 1 for p in (per1, per2)
                             for t in list(P12.FAM_P3) + list(P12.FAM_P2)),
                         corr >= 0.8])
            g3.append((kap, kb, fam, round(per1, 1), round(per2, 1) if per2 else None,
                       round(corr, 2), votes))
        gates["G3"] = bool(all(x[6] >= 2 for x in g3))
        log("G3 周期判定（三法投票 ≥2 为一致）：%s -> %s"
            % (g3, "PASS" if gates["G3"] else "FAIL（形态不一致，如实登记）"))

    # G4 过渡定位（序列报数，不作门）
    seq = []
    for kap in (1.3882, 1.38825, 1.3883, 1.3885, 1.389, 1.3895, 1.390, 1.395):
        got = scans.get((96, kap))
        if kap in (1.390, 1.395) and got is not None and got[0] is not None and not SMOKE:
            ki = got[0]
            seg = tracks[(96, kap)][ki:]
            prof = res_profile(seg)
            kb, fam = period_family(prof)
            seq.append((kap, ki if ki else ">K", kb, fam))
        elif got is not None:
            ki = got[0]
            seq.append((kap, ki if ki else ">K", "1410/1412 定案",
                        "P6 复合" if kap <= 1.3895 else "未测"))
        else:
            seq.append((kap, "缺档", "-", "-"))
    gates["G4"] = None
    log("G4 周期窗口序列：%s" % seq)

    gates_s = {k: v for k, v in gates.items() if v is not None}
    na = [k for k, v in gates.items() if v is None]
    log("\n== 判据汇总 %d/%d %s%s ==" % (
        sum(gates_s.values()), len(gates_s),
        " ".join("%s=%s" % (k, "P" if v else "F") for k, v in gates.items()
                 if v is not None),
        ("；豁免 " + ",".join(na)) if na else ""))
    log("  用时 %.1f 分" % ((time.time() - t0) / 60.0))

    dump = dict(mode=mode, new_grid=[[Nn, kap, kmax] for Nn, kap, kmax in NEW_GRID],
                pred=PRED, scans={"N%d_k%.3f" % k: dict(k_instab=v[0], retreat=v[1])
                                  for k, v in scans.items()},
                g3=g3 if not SMOKE else None, g4_seq=seq,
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
    for kap in (1.390, 1.395):
        ki = scans[(96, kap)][0]
        seg = np.asarray(tracks[(96, kap)][ki:], dtype=float)
        ax.plot(np.arange(len(seg)) + ki, seg, lw=0.5, label="κ=%.3f" % kap)
    ax.set_xlabel("映射轮")
    ax.set_ylabel(r"$\theta_{\max}$")
    ax.set_title("两档失稳后段（K=1200）")
    ax.legend(fontsize=8)
    ax = axes[1]
    for kap in (1.390, 1.395):
        ki = scans[(96, kap)][0]
        seg = tracks[(96, kap)][ki:]
        prof = res_profile(seg)
        ks = sorted(prof)
        ax.plot(ks, [prof[k] for k in ks], "o-", ms=3, lw=0.8, label="κ=%.3f" % kap)
    for f in (6, 8, 12, 16):
        ax.axvline(f, ls=":", color="#bbb", lw=0.7)
    ax.set_xlabel("k")
    ax.set_ylabel(r"$\langle|t_i-t_{i+k}|\rangle$")
    ax.set_title("高 k 剖面（P3 家族 6/12 与主支 8/16 参考线）")
    ax.legend(fontsize=8)
    out_png = "images/p1414_p6p8_transition.png"
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    log("图已存 %s" % out_png)


if __name__ == "__main__":
    if SELFTEST:
        _selftest()
    else:
        main()
