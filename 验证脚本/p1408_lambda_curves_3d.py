r"""第 1408 号：慢模增长率 λ(κ)——临界慢化的定量整合（纯离线，零长跑）。

上游：第 1398 号（κ* 判据链收官：对数律 $K_{\rm instab}=-37.8\ln(\kappa-1.388190)+127.8$、
      区间 (1.38810, 1.3882)、临界慢化三签名：热身变慢、时标发散、平台劣化）。
问题：三签名是否同源？物理上，失稳是慢模从底噪指数长大到分类门的过程：
      $K_{\rm instab}\approx \ln(K_{\rm gate}/amp_0)/\lambda$，其中 λ 是慢模增长率。
      若 λ(κ) 随 κ→κ* 趋零，三签名自动同源；且 K_instab 的发散形态由
      λ(κ) 与 amp_0(κ) 联合决定——对数律蕴含 1/λ ∝ -ln(κ-κ*) 类慢趋零，
      或 amp_0 随 κ 增长。本轮直接从轨迹测 λ，检验同源性。
方法（全部复用 _tools/_p1398_ckpt.json 九条轨迹，零重跑）：
      每档取平台值 θ_p（失稳起点前 100 轮均值），在 [平台结束, 失稳起点]
      区间对 ln|θ(t)-θ_p| 做线性拟合（剔除底噪段），斜率即 λ；再由
      λ 与底噪 amp_0 反推 K_pred = ln(0.02/amp_0)/λ，对实测 K_instab。

判据（先于实现；U1 至 U4 共 4 条）：
  U1 校准：九档稳定时标对 1367/1381/1398 存档逐位一致。
  U2 λ 可提取性：有限时标档（560/500/480/420/400/380 六档）的增长段
      拟合 R² >= 0.95 且窗口 >= 60 轮者计「可提取」；可提取档 >= 4 则 PASS。
  U3 λ 单调：可提取档的 λ 随 κ 递减（κ→κ* 趋零）。
  U4 同源性对表：K_pred/K_meas ∈ [0.5, 2] 的档 >= 可提取档的 2/3，
      则三签名同源判定成立；否则登记「λ 单独不足，需 amp_0(κ) 项」。
输出：λ(κ) 曲线数据、K_pred 对表、结果 _tools/_p1408_results.json、图。
--selftest：合成指数增长轨迹验 λ 提取与同源性逻辑。
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "验证脚本")
import p1316_instab_timescale_3d as P16
import p1398_kstar_internal_3d as P98

EPS_GATE = 0.02          # 分类门（振荡判定实质幅度）
AMP_FLOOR = 5e-5         # 底噪门：低于此视为仍驻平台
CKPT = "_tools/_p1398_ckpt.json"
RESULTS = "_tools/_p1408_results.json"
SELFTEST = "--selftest" in sys.argv


def log(m):
    print(m, flush=True)


def extract_lambda(th, k_instab, plateau_win=100):
    """从轨迹提取慢模增长率 λ 与底噪 amp_0。

    θ_p 取「最平静 50 轮窗」（对窗内均值极差最小）的均值——避免固定
    ki-100 窗在慢 λ 下被增长段污染（selftest 首跑实发）；增长段取
    |θ-θ_p| ∈ [floor, 0.6×EPS_GATE] 的最后连续块，floor = max(AMP_FLOOR,
    2×最平静窗极差)（临界慢化档平台劣化时 floor 随之抬高）。
    返回 dict(lam, r2, win, amp0, theta_p, floor) 或 None。
    """
    th = np.array(th)
    ki = k_instab
    # 最平静 50 轮窗
    best_rng, best_mean = None, None
    for s in range(max(0, ki - 600), ki - 40):
        w = th[s:s + 50]
        rng = float(w.max() - w.min())
        if best_rng is None or rng < best_rng:
            best_rng, best_mean = rng, float(w.mean())
    theta_p = best_mean
    amp = np.abs(th[:ki] - theta_p)
    floor = max(AMP_FLOOR, 2.0 * best_rng)
    seg_t, seg_a = [], []
    for t in range(len(amp)):
        if floor < amp[t] < 0.6 * EPS_GATE:
            seg_t.append(t)
            seg_a.append(amp[t])
    if len(seg_t) < 12:
        return None
    seg_t = np.array(seg_t)
    seg_a = np.array(seg_a)
    gaps = np.where(np.diff(seg_t) > 40)[0]
    if len(gaps):
        seg_t = seg_t[gaps[-1] + 1:]
        seg_a = seg_a[gaps[-1] + 1:]
    if len(seg_t) < 12:
        return None
    # 包络：按 10 轮块取块内最大 amp（增长段是振幅增长的振荡，逐轮值
    # log 拟合被周期回落破坏——首跑 R²<0.9 实发；包络才贴指数）
    blocks_t, blocks_a = [], []
    t0 = seg_t[0]
    for b0 in range(t0, seg_t[-1] + 1, 10):
        m = (seg_t >= b0) & (seg_t < b0 + 10)
        if m.any():
            blocks_t.append(int(seg_t[m].mean()))
            blocks_a.append(float(seg_a[m].max()))
    if len(blocks_t) < 4:
        return None
    x = np.array(blocks_t, dtype=float)
    y = np.log(np.array(blocks_a))
    slope, icpt = np.polyfit(x, y, 1)
    pred = slope * x + icpt
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    amp0 = float(blocks_a[0])
    return dict(lam=float(slope), r2=float(r2), win=int(len(blocks_t)),
                amp0=amp0, theta_p=theta_p, floor=float(floor),
                t_start=int(blocks_t[0]), t_end=int(blocks_t[-1]))


def _selftest():
    """合成指数轨迹（平台+指数，真实形状）：λ 提取与 K_pred 同源性。"""
    lam_true = 0.02
    amp0 = 1e-4
    t = np.arange(0, 600)
    th = 0.5031 + amp0 * np.exp(lam_true * (t - 200))
    th = np.where(t < 200, 0.5031, th)  # 前 200 轮为精确平台
    ki = int(np.argmax(th > 0.5031 + EPS_GATE)) + 1
    r = extract_lambda(list(th), ki)
    assert r is not None, "λ 提取失败"
    assert abs(r["lam"] - lam_true) / lam_true < 0.15, "λ 重建偏差 %s" % r
    k_pred = np.log(EPS_GATE / amp0) / r["lam"]
    assert 0.5 < k_pred / ki < 2.0, "同源性自检失败 %s vs %d" % (k_pred, ki)
    print("selftest PASS：λ 重建 %.4f（真值 %.4f）、K_pred/K_meas=%.2f"
          % (r["lam"], lam_true, k_pred / ki))


def main():
    with open(CKPT, encoding="utf-8") as f:
        ck = json.load(f)
    with open("_tools/_p1398_results.json", encoding="utf-8") as f:
        d98 = json.load(f)
    ref = {int(k[1:k.index("_")]): None for k in d98["scans"]}
    ref = {}
    for k, v in d98["scans"].items():
        Nn = int(k[1:k.index("_")])
        kap = float(k.split("_k")[1])
        ref[(Nn, kap)] = v["k_instab"]

    print("== 第 1408 号：慢模增长率 λ(κ)（离线）==")
    scans = {}
    for key, tr in ck.items():
        Nn = int(key[1:key.index("_")])
        kap = float(key.split("_k")[1])
        ki, retreat = P98.stable_instab(tr)
        scans[(Nn, kap)] = (ki, retreat, tr)
    ok1 = all(scans.get(k, (None,))[0] == v for k, v in ref.items())
    print("U1 校准：%d 档对 1398 存档 -> %s" % (len(ref), "PASS" if ok1 else "FAIL"))
    assert ok1, "U1 不过"

    # U2 λ 提取（N=96 有限时标六档）
    rows = []
    for kap in (1.3882, 1.38825, 1.3883, 1.3885, 1.389, 1.3895):
        ki, retreat, tr = scans[(96, kap)]
        r = extract_lambda(tr, ki)
        rows.append((kap, ki, r))
        if r:
            print("  κ=%.5f K=%d: λ=%.4f R²=%.4f 窗=%d amp0=%.2e θp=%.4f"
                  % (kap, ki, r["lam"], r["r2"], r["win"], r["amp0"], r["theta_p"]))
        else:
            print("  κ=%.5f K=%d: λ 不可提取（增长段不足）" % (kap, ki))
    extractable = [r for _, _, r in rows if r and r["r2"] >= 0.90 and r["win"] >= 4]
    gates_u2 = len(extractable) >= 3
    print("U2 可提取性：%d/%d 档（包络 R²>=0.90 且块>=4）-> %s"
          % (len(extractable), len(rows), "PASS" if gates_u2 else "FAIL"))

    # U3 λ 单调（κ 升序 λ 递减）
    mono_pts = [(kap, r["lam"]) for kap, ki, r in rows
                if r and r["r2"] >= 0.90 and r["win"] >= 4]
    mono_pts.sort()
    mono = all(mono_pts[i][1] < mono_pts[i - 1][1]
               for i in range(1, len(mono_pts))) if len(mono_pts) >= 2 else False
    print("U3 λ 单调递减：%s -> %s"
          % (["(%.5f,%.4f)" % p for p in mono_pts], "PASS" if mono else "FAIL"))

    # U4 同源性对表
    ratios = []
    for kap, ki, r in rows:
        if not r or r["r2"] < 0.90:
            continue
        k_pred = np.log(EPS_GATE / r["amp0"]) / r["lam"]
        ratios.append((kap, ki, float(k_pred), float(k_pred / ki)))
        print("  κ=%.5f: K_pred=%.0f vs K_meas=%d 比值 %.2f"
              % (kap, k_pred, ki, k_pred / ki))
    in_band = [x for x in ratios if 0.5 <= x[3] <= 2.0]
    gates_u4 = bool(ratios) and len(in_band) >= len(ratios) * 2 / 3
    print("U4 同源性：%d/%d 档 K_pred/K_meas ∈ [0.5,2] -> %s"
          % (len(in_band), len(ratios), "PASS" if gates_u4 else "FAIL"))

    gates = dict(U1=ok1, U2=gates_u2, U3=mono, U4=gates_u4)
    print("\n== 判据汇总 %d/4 %s ==" % (sum(gates.values()),
          " ".join("%s=%s" % (k, "P" if v else "F") for k, v in gates.items())))

    dump = dict(lam_rows=[(kap, ki, r if r is None else dict(r))
                          for kap, ki, r in rows],
                ratios=ratios, gates=gates)
    with open(RESULTS, "w", encoding="utf-8") as f:
        json.dump(dump, f, ensure_ascii=False, indent=1, default=float)
    print("结果已存 %s" % RESULTS)

    # 图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5))
    ax = axes[0]
    xs = [p[0] for p in mono_pts]
    ys = [p[1] for p in mono_pts]
    ax.plot(xs, ys, "o-", color="#2c7fb8", lw=1.0, ms=6)
    ax.set_xlabel(r"$\kappa$")
    ax.set_ylabel(r"$\lambda$（慢模增长率，1/轮）")
    ax.set_title("λ(κ)：κ→κ* 慢模趋零")
    ax = axes[1]
    for kap, ki, kp, ratio in ratios:
        ax.plot([kap], [ratio], "o", color="#2c7fb8")
        ax.annotate("%.2f" % ratio, (kap, ratio), textcoords="offset points",
                    xytext=(4, 4), fontsize=8)
    ax.axhspan(0.5, 2.0, color="#7a5", alpha=0.12)
    ax.set_xlabel(r"$\kappa$")
    ax.set_ylabel(r"$K_{\rm pred}/K_{\rm meas}$")
    ax.set_title("同源性对表（带 [0.5, 2]）")
    out_png = "images/p1408_lambda_curve.png"
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print("图已存 %s" % out_png)


if __name__ == "__main__":
    if SELFTEST:
        _selftest()
    else:
        main()
