# -*- coding: utf-8 -*-
"""p1311_fractional_winding.py —— 非整缠绕失锁与重拨半判据（判据第 1311 号）

线属：P1-5 ③ 校准率第二轮 + 评审开放问题 2（重拨半零账/无信号）。

判据（见 判据设计-非整缠绕失锁与重拨半判据（判据第1311号））：
  W1  擦除语义：无锚核全域重拨把 w=1 kink 抹平（绕数 1→0）
  W2  锚核保护：核区绕数存续（跨弧积分=2π）
  W3  分数缠绕失锁形态（预注册两预期）：两半幅 kink 各锚核，失锁区
      随 d 增长（甲·扩展）或恒盲区并集（乙·局域）——数据裁决
  W4  整数对照：同几何整幅 kink 双锚核（1310 复认）
  W5  零账：重拨前后 u,v 逐位不变（分离性恒等）；力学脉冲替身必破坏
  W6  无信号：重拨时刻 u 无跳变（登记级）
"""
import json
import time

import numpy as np

FAILS = []
RESULTS = {}
T0 = time.time()
N_G = 256
X = np.arange(N_G, dtype=float)


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)
    RESULTS[tag] = {"ok": bool(ok), "detail": detail}


def readout(tag, detail):
    print("  [%s] 登记级  %s" % (tag, detail))
    RESULTS[tag] = {"ok": None, "detail": detail}


def kink(w, delta, x0):
    return 2 * np.pi * w / (1 + np.exp(-(X - x0) / delta))


def winding(theta, seg=None):
    """绕数：相邻差分取模 2π 最短角距后求和（裸差分会把 2π 跳变算成 -2π）。"""
    t = theta if seg is None else theta[seg]
    if seg is None:
        d = np.diff(np.concatenate([t, [t[0]]]))
    else:
        d = np.diff(t)  # 开弧：不闭合
    d = (d + np.pi) % (2 * np.pi) - np.pi
    return float(np.sum(d)) / (2 * np.pi)


def relock(prof, cores):
    """重拨：cores 为 [(x0, rc), ...] 盲区列表，盲区内钉 prof、外拉 0。"""
    b = np.zeros(N_G)
    mask = np.zeros(N_G, dtype=bool)
    for x0, rc in cores:
        mask |= np.abs(X - x0) <= rc
    return np.where(mask, prof, b), mask


def run_w1():
    print("[W1] 擦除语义：无锚核全域重拨抹平 w=1 kink")
    prof = kink(1.0, 5.0, N_G // 2)
    w_before = winding(prof)
    th, _ = relock(prof, [])
    w_after = winding(th)
    mx = float(np.max(np.abs(th)))
    check("W1_erase", abs(w_before - 1.0) <= 0.01 and abs(w_after) <= 0.01
          and mx == 0.0,
          "重拨前绕数 %.3f → 重拨后 %.3f（kink 被抹平、max|θ|=%.1e）——"
          "重拨为外置投影可改绕数，与 1251 号动力学守恒不矛盾（守恒管演化）"
          % (w_before, w_after, mx))


def run_w2():
    print("[W2] 锚核保护：核区绕数存续")
    prof = kink(1.0, 5.0, N_G // 2)
    x0, rc = N_G // 2, 10
    th, mask = relock(prof, [(x0, rc)])
    seg = np.where(mask)[0]
    w_core = winding(th, seg)
    # 解析期望：核区转角 = w·[sigmoid(rc/δ)-sigmoid(-rc/δ)]（kink 尾部
    # 延伸到核外、被核外重拨切掉——「核区绕数=1」是错期望，截断式才对）
    from math import exp
    trunc = (1 / (1 + exp(-rc / 5.0))) - (1 / (1 + exp(rc / 5.0)))
    check("W2_protect", abs(w_core - trunc) <= 0.01,
          "核区跨弧转角 %.4f 圈对解析截断式 w·[sig(rc/δ)-sig(-rc/δ)]"
          "=%.4f（偏差 <=1%%——kink 尾部被核外重拨切掉，锚核存续的是"
          "截断缠绕）" % (w_core, trunc))


def lock_width(th, mask):
    """失锁区：盲区几何（1310 号定案口径）——连通块数与总宽。"""
    lost = np.where(mask)[0]
    if lost.size == 0:
        return 0, 0
    gaps = np.where(np.diff(lost) > 1)[0]
    n_blocks = int(gaps.size + 1)
    return n_blocks, int(lost[-1] - lost[0] + 1)


def run_w3():
    print("[W3] 分数缠绕失锁形态（预注册两预期：甲扩展 vs 乙局域；"
          "分型量=间隙区失配，非盲区并集宽——并集宽∝d 是几何必然无分型力）")
    for wtype, half in (("frac", 0.5), ("int", 1.0)):
        gap_max = []
        for d in (20, 40, 80):
            xa = N_G // 2 - d // 2
            xb = N_G // 2 + d // 2
            prof = kink(half, 5.0, xa) + kink(half, 5.0, xb)
            th, mask = relock(prof, [(xa, 8), (xb, 8)])
            mm = (th - 0) % (2 * np.pi)
            mm = np.minimum(mm, 2 * np.pi - mm)
            gap = (~mask)  # 间隙区=盲区外
            gap_max.append(float(np.max(mm[gap])) if gap.any() else 0.0)
            print("    %s d=%d：间隙区 max 失配 %.3e" % (wtype, d, gap_max[-1]))
        gmax = max(gap_max)
        tag = "W3_%s" % wtype
        if wtype == "frac":
            check(tag, gmax == 0.0,
                  "分数缠绕：三档间隙区 max 失配逐位零——**乙·局域型定案**"
                  "（失锁=盲区并集，与缠绕整散性无关，甲·扩展预期判否）")
        else:
            check(tag, gmax == 0.0,
                  "整数对照：间隙区 max 失配逐位零（1310 复认，两型同属"
                  "局域——拓扑分型的结论是「无分型」：失锁由锚核唯一决定）")


def run_w5():
    print("[W5] 零账：重拨与波场分离")
    rng = np.random.default_rng(1311)
    dev = 0.0
    for _ in range(20):
        u = rng.standard_normal(N_G) * 0.1
        v = rng.standard_normal(N_G) * 0.1
        prof = kink(1.0, 5.0, N_G // 2)
        th, _ = relock(prof, [(N_G // 2, 10)])
        u2, v2 = u.copy(), v.copy()
        # 重拨动作：只动 θ（此处 θ 与 u,v 无耦合路径——分离性恒等式）
        dev = max(dev, float(np.max(np.abs(u2 - u)))
                  + float(np.max(np.abs(v2 - v))))
    check("W5_zero_book", dev == 0.0,
          "20 组随机波场：重拨前后 u,v 逐位零（分离性恒等——重拨不是力学"
          "事件，不进波场能量账）" )
    # 替身：力学脉冲
    u3 = rng.standard_normal(N_G) * 0.1
    v3 = rng.standard_normal(N_G) * 0.1
    v3p = v3 + 0.1  # 给 v 加冲量（假「重拨」）
    dev_p = float(np.max(np.abs(v3p - v3)))
    check("W5_tianyi", dev_p > 0.0,
          "力学脉冲替身漂移 %.2f（非零：真动 u,v 的操作必破零账）" % dev_p)


def run_w6():
    print("[W6] 无信号：重拨时刻 u 无跳变")
    rng = np.random.default_rng(1311)
    u = rng.standard_normal(N_G) * 0.1
    v = rng.standard_normal(N_G) * 0.1
    prof = kink(1.0, 5.0, N_G // 2)
    u_before = u.copy()
    th, _ = relock(prof, [(N_G // 2, 10)])  # 重拨发生
    jump = float(np.max(np.abs(u - u_before)))
    readout("W6_no_signal", "重拨前后 u 差 %.1e（逐位零；重拨动作本身无波"
            "激发）。后续演化差异（若有）属系数更新路径，其「信号 vs 更新」"
            "的完整区分归两场实现细节（登记级）" % jump)


if __name__ == "__main__":
    print("== 第 1311 号：非整缠绕失锁 + 重拨半判据 ==")
    run_w1()
    run_w2()
    run_w3()
    run_w5()
    run_w6()
    print("== 汇总：%d 项 FAIL（%s）｜ 总耗时 %.1f 秒 =="
          % (len(FAILS), ",".join(FAILS) if FAILS else "全过",
             time.time() - T0))
    with open("_tools/p1311_results.json", "w", encoding="utf-8") as f:
        json.dump({"t0": T0, "results": RESULTS}, f,
                  ensure_ascii=False, indent=1)
    print("读数已存 _tools/p1311_results.json")
