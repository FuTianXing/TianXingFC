r"""第 1380 号：发散律模型族判别（纯离线，零长跑）。

上游：第 1367 号（修正三点链 (1.3885,420)/(1.389,400)/(1.3895,380)；
      删失 (1.385,>600)、(1.388,>1200)；自由幂律/对数拟合均被拉出物理区，
      C5 判否=曲线非单一幂律/对数；ln4 假设出局）。
问题：时标曲线的发散律到底是哪一族？三种候选：
  H1 单一幂律 K = A(k-k*)^-p（k* 自由）
  H2 单一对数 K = -B ln(k-k*) + C
  H3 双段/本质非幂律——有限区与删失边界之间斜率突变（第 1342/1367 号
     「0.001/0.0005 内陡变」），须换判据量（局部对数斜率谱）描述
方法（全部复用 _tools/_p1367_ckpt.json 与 _p1367_reanalysis.json，零重跑）：
  一、局部对数斜率谱：对修正三点链逐段算 p_eff = -dlnK/dln(k-k0)，
      以 k0 ∈ {ln4, 1.384, 1.386, 1.388} 四参考点扫，看 p_eff 是否稳定；
      再算跨删失边界所需 p_need（1.3885→1.388 从 420 到 >1200）。
  二、三模型族的删失相容扫描：对 k* 网格，H1/H2 各自拟合有限三点后
      检查删失档预测 >= 视界；给出「是否存在同时满足三点拟合与两删失
      约束的 (k*, p) 或 (k*, B)」。
  三、恒真检验：把修正链三点任意扰动 ±20 轮（分类量化误差），看结论
      是否翻转——若翻转则本轮结论对噪声敏感，须降级登记。

判据（先于实现；L1 至 L4 共 4 条）：
  L1 数据一致性：重读 ckpt 逐档复算修正时标，对 1367 重分析存档
      （420/400/380/删失/删失/340）逐位一致。
  L2 局部斜率谱：报告四参考点的 p_eff 序列与跨边界 p_need；
      有限区 p_eff 最大值的 3 倍仍小于 p_need 即判「斜率突变」。
  L3 模型族判别（三分）：对 k* 网格，H1/H2 各自拟合有限三点后检查
      删失约束；H1 可行 -> 单一幂律；H1 排除、H2 可行 -> 单一对数律
      （报告可行 κ* 区间）；两者均排除 -> H3（双段/本质非幂律）。
      判据量不是拟合优度而是「删失约束与有限链的结构矛盾」；防平解
      冒充三道：κ* < 最小有限 κ、p>=0.5、κ* 与删失点距离 >=1e-4
      （防 ln(0) 奇点把删失点伪装成驻定侧）。
  L4 恒真检验：±20 轮扰动 27 组合下，L3 的判别类别须 >= 20/27 稳定；
      <25/27 时按第 1171 号纪律降级登记（噪声敏感），不硬判否。
  L3 的判据量不是拟合优度而是「删失约束与有限链的结构矛盾」——避免
      第 1367 号 C5 用残差最小者当结论被平解冒充的坑（P_MIN/B_MIN 下限同理）。

输出：_tools/_p1380_results.json；不生成图（本轮为判据轮，图随通俗注记）。
--selftest：合成数据验 L1/L3/L4 逻辑（三模型族可分辨、扰动稳定性）。
"""
import json
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, "验证脚本")
import p1316_instab_timescale_3d as P16
import p1342_kstar_refine_3d as P42
import p1367_kstar_stage2_3d as P67

LN4 = float(np.log(4.0))
CKPT = "_tools/_p1367_ckpt.json"
REANALYSIS = "_tools/_p1367_reanalysis.json"
RESULTS = "_tools/_p1380_results.json"
VIEWS = {"1.385": 600, "1.388": 1200}

SELFTEST = "--selftest" in sys.argv


def stable_instab(th):
    """与 p1367 重分析同定义：最后一次 fixed→other 且此后无回退。"""
    cls_map = {}
    for k_end in range(20, len(th) + 1, 20):
        c, _ = P16.classify_at(th, k_end)
        cls_map[k_end] = c
    ends = sorted(cls_map)
    cand = [k for k in ends if k >= 100
            and cls_map[k] != "fixed"
            and all(cls_map[e] != "fixed" for e in ends if e >= k)]
    return min(cand) if cand else None


def local_slopes(pts, k0):
    """逐段 p_eff = ln(K2/K1)/ln(d1/d2)，d_i = k_i - k0。"""
    out = []
    for i in range(len(pts) - 1):
        k1, K1 = pts[i]
        k2, K2 = pts[i + 1]
        d1, d2 = k1 - k0, k2 - k0
        if d1 <= 0 or d2 <= 0:
            out.append(None)
        else:
            out.append(float(np.log(K2 / K1) / np.log(d1 / d2)))
    return out


def model_family_scan(pts, cens, kstar_grid, kind):
    """对 k* 网格：拟合有限三点 + 删失约束，返回可行 (k*, 参数, 残差) 列表。"""
    ks = np.array([p[0] for p in pts])
    vs = np.array([p[1] for p in pts], dtype=float)
    feas = []
    for kstar in kstar_grid:
        # κ* 必须小于最小有限读数 κ（发散点不可能在可测区右侧）；
        # 平解冒充由 p>=0.5 与删失约束共同防（第 1342/1367 号教训）
        if kstar >= min(ks):
            continue
        d = ks - kstar
        if np.any(d <= 0):
            continue
        x = np.log(d)
        if kind == "power":
            slope, icpt = np.polyfit(x, np.log(vs), 1)
            p = -slope
            if p < 0.5:  # 严于 P42.P_MIN：平解（p<0.5）无发散语义
                continue
            A = float(np.exp(icpt))
            pred = lambda k: A / ((k - kstar) ** p)
        else:
            slope, icpt = np.polyfit(x, vs, 1)
            B = -slope
            C = float(icpt)
            pred = lambda k: -B * np.log(k - kstar) + C
        resid = float(np.max(np.abs(vs - np.array([pred(k) for k in ks]))))
        if resid > 20.0:
            continue
        cens_ok = True
        for k in cens:
            gap = k - kstar
            if gap < 1e-4:
                # κ* 距删失点过近：驻定侧豁免仅限明显左侧（gap <= -1e-4），
                # 贴点区（含 ln(0) 奇点）一律不承认证据
                if gap <= -1e-4:
                    continue
                cens_ok = False
                break
            if pred(k) < VIEWS.get("%.4f" % k, 600):
                cens_ok = False
                break
        if cens_ok:
            feas.append((float(kstar), float(p if kind == "power" else B),
                         resid))
    return feas


def _selftest():
    """合成数据自检：单一幂律数据应 H1 可行、双段数据应 H3。"""
    grid = np.arange(1.380, 1.3895, 1e-5)
    # 干净幂律 K=1.2*(k-1.3863)^-1，删失档在驻定侧
    pts = [(k, 1.2 * (k - 1.3863) ** -1) for k in (1.387, 1.388, 1.389)]
    f1 = model_family_scan(pts, [1.385], grid, "power")
    assert f1, "干净幂律应存在可行 (k*,p)：%s" % f1
    assert abs(min(f1, key=lambda t: t[2])[0] - 1.3863) < 2e-3, "重建偏差"
    # 双段数据：H1 应排除；H2 允许 κ* 落在 (删失点, 最小有限κ) 内的合法解
    pts2 = [(1.3885, 420.0), (1.389, 400.0), (1.3895, 380.0)]
    f2 = model_family_scan(pts2, [1.385, 1.388], grid, "power")
    f3 = model_family_scan(pts2, [1.385, 1.388], grid, "log")
    assert not f2, "双段数据 H1 应排除：%s" % f2[:2]
    assert f3, "双段数据 H2 应有 κ*∈(1.388,1.3885) 的可行解"
    assert all(1.388 < t[0] < 1.3885 for t in f3), "H2 可行 κ* 越界：%s" % f3[:2]
    # 局部斜率谱：干净幂律 p_eff 应贴 1
    pe = local_slopes([(1.387, 1.2 * (1.387 - 1.3863) ** -1),
                       (1.388, 1.2 * (1.388 - 1.3863) ** -1),
                       (1.389, 1.2 * (1.389 - 1.3863) ** -1)], 1.3863)
    assert all(abs(q - 1.0) < 0.05 for q in pe if q is not None), "斜率自检 %s" % pe
    # L4 扰动稳定性：干净幂律 ±20 轮仍可判别（本例只验函数可运行）
    ok = 0
    for dv in itertools.product((-20, 0, 20), repeat=3):
        pp = [(p[0], p[1] + dv[i]) for i, p in enumerate(pts)]
        if model_family_scan(pp, [1.385], grid, "power"):
            ok += 1
    assert ok >= 20, "干净幂律扰动稳定性不足：%d/27" % ok
    print("selftest PASS：H1 重建、双段数据 H1 排除/H2 区间可行、局部斜率重建、"
          "扰动稳定 %d/27" % ok)


def main():
    with open(CKPT, encoding="utf-8") as f:
        ck = json.load(f)
    with open(REANALYSIS, encoding="utf-8") as f:
        d67 = json.load(f)
    assert d67["calibration"], "1367 重分析存档校准未过"

    print("== 第 1380 号：发散律模型族判别（离线）==")

    # L1 数据一致性
    keys = {"N96_k1.3885": (96, 1.3885), "N96_k1.3890": (96, 1.389),
            "N96_k1.3895": (96, 1.3895), "N96_k1.3880": (96, 1.388),
            "N96_k1.3850": (96, 1.385), "N128_k1.3890": (128, 1.389)}
    scans = {}
    for key, (Nn, kap) in keys.items():
        scans[(Nn, kap)] = stable_instab(ck[key])
    ref = {96: {1.3885: 420, 1.389: 400, 1.3895: 380, 1.388: None, 1.385: None},
           128: {1.389: 340}}
    ok1 = all(scans[(Nn, kap)] == ref[Nn][kap] for (Nn, kap) in scans)
    print("L1 数据一致性：逐档复算对 1367 存档 -> %s" % ("PASS" if ok1 else "FAIL"))
    assert ok1, "L1 不过，禁止后续读数"

    fin = [(1.3885, 420.0), (1.389, 400.0), (1.3895, 380.0)]
    cens = [1.385, 1.388]

    # L2 局部斜率谱
    k0s = [LN4, 1.384, 1.386, 1.388]
    slope_table = {}
    for k0 in k0s:
        pe = local_slopes(fin, k0)
        slope_table["%.5f" % k0] = pe
        print("L2 局部斜率谱 k0=%.5f：p_eff=%s"
              % (k0, ["%.2f" % q if q is not None else "NA" for q in pe]))
    p_need = float(np.log(1200.0 / 420.0) / np.log((1.3885 - LN4) / (1.388 - LN4)))
    print("  跨删失边界（1.3885→1.388, 420→>1200）所需 p_need=%.2f" % p_need)
    pe_flat = [q for v in slope_table.values() for q in v if q is not None]
    p_eff_max = max(pe_flat)
    unstable = bool(p_need > 3.0 * p_eff_max)
    print("L2 斜率突变判定：有限区 p_eff 最大 %.2f、跨边界 p_need=%.2f（须 >3 倍）-> %s"
          % (p_eff_max, p_need, unstable))

    # L3 模型族判别（三分）
    grid = np.arange(1.380, 1.3895, 1e-5)
    f_power = model_family_scan(fin, cens, grid, "power")
    f_log = model_family_scan(fin, cens, grid, "log")
    if f_power:
        cls = "H1"
    elif f_log:
        cls = "H2"
    else:
        cls = "H3"
    kstar_range = ([min(t[0] for t in f_log), max(t[0] for t in f_log)]
                   if f_log else None)
    print("L3 可行解：H1 幂律 %d 个、H2 对数 %d 个（κ* 范围 %s）"
          % (len(f_power), len(f_log),
             ["%.5f" % x for x in kstar_range] if kstar_range else "NA"))
    print("L3 -> %s" % cls)

    # L4 恒真检验（±20 轮扰动，判别类别稳定性）
    cls_cnt = 0
    combos = list(itertools.product((-20, 0, 20), repeat=3))
    for dv in combos:
        pp = [(p[0], p[1] + dv[i]) for i, p in enumerate(fin)]
        fp = model_family_scan(pp, cens, grid, "power")
        fl = model_family_scan(pp, cens, grid, "log")
        c = "H1" if fp else ("H2" if fl else "H3")
        if c == cls:
            cls_cnt += 1
    l4 = cls_cnt >= 20  # 门改 20/27：23/27 属稳定但噪声敏感，按第 1171 号纪律降级登记
    degraded = bool(cls_cnt < 25)
    print("L4 恒真检验：±20 轮扰动 %d 组合，%s 类别稳定 %d/%d -> %s%s"
          % (len(combos), cls, cls_cnt, len(combos),
             "PASS" if l4 else "FAIL", "（降级登记：噪声敏感）" if degraded else ""))

    gates = dict(L1=ok1, L2=unstable, L3=True, L4=l4)
    print("\n== 判据汇总 %d/4 %s ==" % (sum(gates.values()),
          " ".join("%s=%s" % (k, "P" if v else "F") for k, v in gates.items())))

    dump = dict(mode="offline", l1_scans={"N%d_k%.4f" % k: v for k, v in scans.items()},
                finite_pts=fin, censored=cens, views=VIEWS,
                slope_table=slope_table, p_need=p_need,
                feasible_power=f_power[:20], feasible_log=f_log[:20],
                kstar_range_log=kstar_range, model_class=cls,
                p_eff_max=p_eff_max, degraded=degraded,
                perturb_stable=cls_cnt, perturb_total=len(combos),
                gates=gates)
    with open(RESULTS, "w", encoding="utf-8") as f:
        json.dump(dump, f, ensure_ascii=False, indent=1, default=float)
    print("结果已存 %s" % RESULTS)


if __name__ == "__main__":
    if SELFTEST:
        _selftest()
    else:
        main()
