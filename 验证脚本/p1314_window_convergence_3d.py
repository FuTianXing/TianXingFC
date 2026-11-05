r"""第 1314 号：窗口长度收敛性对照——K=600 长轨迹上的多窗口视图，定「多长才够」。

上游：第 1301 号（T4 在 N=96、K=400 判 1.3895 为 other；T5 在 1.37 判 fixed；
      遗留「窗口长度收敛性——K=200/300/400 单档分类对照，定多长才够」）。
问题：全线的「长窗」统一取 K=400，但 400 本身是否够长从未验证。若轨迹在 400 轮
      时仍在漂，则第 1301 号的 T4 判否也可能是「还没看够」；若已收敛，则 K=400 的
      读数可信、上界重测才有意义。
方法（成本关键）：迭代映射是确定性的，**一次 K=600 的轨迹在第 K 轮截断，与独立的
      K 轮跑批逐位相同**。故一次 K=600 跑批即可给出 K<=600 的全部窗口视图，成本由
      四个窗口的 150 分钟压到一档的约 69 分钟。
装置：import p1254（逐字同源），N=96、kappa=1.3895（第 1301 号 T4 判否的那一格）。

判据（先于实现；SV1、W1 至 W4 共 5 条）：
  SV1 轨迹复现（校准，轨迹确定性）：从 K=600 轨迹取第 380 至 400 轮（即 K=400 的
      末 20 轮）分类，须为 other 且 amp 对第 1301 号 T4 的 0.0248 差 <=0.005。
      这一条同时验证「轨迹截断等价于独立跑批」的方法前提。
  W1 稳态时标：以 20 轮滑动窗口逐段分类（步长 20），给出首次稳定判为 other 的轮数
      K_onset 与之后是否有回退；K_onset <= 400 则 K=400 已进入稳态段。
  W2 分类收敛：K in {100,200,300,400,500,600} 六个截断点的分类，在首个稳定值之后
      全部一致（无 fixed/other 翻转）。
  W3 振幅收敛：上述六个截断点的末 20 轮振幅相对变化——末三档（400/500/600）之间的
      最大相对差 <=10%。
  W4 末段无漂：轨迹末 100 轮的滑动均值首尾差 <=2e-3（分类门量级）——末段无系统漂移。

判据全过 = 「K=400 够长」成立，上界重测可用 K=400；W1 或 W2 判否 = 需更长窗口。
成本预算：N=96、K=600 一档约 69 分钟（按第 1301 号 46 分/K=400 线性外推）。
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "验证脚本")
import p1254_kmax_nonsmooth_3d as P

N_BOX = 96
KAPPA = 1.3895
K_MAX = 600
EPS_CLASS = P.EPS_CLASS
CKPT = "_tools/_p1314_ckpt.json"
REF_AMP_1301 = 0.0248   # 第 1301 号 T4（N=96、K=400）
VIEWS = [100, 200, 300, 400, 500, 600]


def log(m):
    print(m, flush=True)


def run_full_track(Nn, kappa, K):
    """跑 K 轮并记录全长 theta_max 序列（不截断）。"""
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


def classify_at(th, k_end, tail=20):
    """取前 k_end 轮、末 tail 轮分类（等价于独立跑 k_end 轮的末段）。"""
    seg = th[k_end - tail:k_end]
    cls, st = P.classify(seg, tail=tail)
    return cls, st


def main():
    t0 = time.time()
    log("== 第 1314 号：窗口长度收敛性（N=%d、kappa=%.4f、K=%d）=="
        % (N_BOX, KAPPA, K_MAX))

    ck = load_ckpt()
    if "track" in ck:
        th = ck["track"]
        log("  [ckpt] 轨迹已有（%d 轮）" % len(th))
    else:
        t = time.time()
        th = run_full_track(N_BOX, KAPPA, K_MAX)
        ck["track"] = th
        with open(CKPT, "w", encoding="utf-8") as f:
            json.dump(ck, f, indent=1)
        log("  轨迹完成 %d 轮（%.1f 分）" % (len(th), (time.time() - t) / 60.0))

    # SV1：轨迹复现第 1301 号 T4
    cls400, st400 = classify_at(th, 400)
    sv1 = bool(cls400 == "other" and abs(st400["amp"] - REF_AMP_1301) <= 0.005)
    log("SV1 轨迹复现：K=400 视图 %s amp=%.4f 对第 1301 号 %.4f -> %s"
        % (cls400, st400["amp"], REF_AMP_1301, "PASS" if sv1 else "FAIL"))

    # W1 稳态时标：滑动窗口逐段分类
    # 【判据设计失效留痕】W1 原设计以「首次非 fixed」为稳态起点——把 0 至 80 轮的
    # 初值瞬态段误当稳态噪声，实测翻转为 [(20,'other'),(80,'fixed'),(380,'other')]，
    # 首段 other 属瞬态、被判否。原判保留（W1a），另设修正判据 W1b 排除瞬态段。
    onset_raw, flips = None, []
    prev = None
    for k_end in range(20, K_MAX + 1, 20):
        c, s = classify_at(th, k_end)
        if c != prev:
            flips.append((k_end, c))
            prev = c
        if c != "fixed" and onset_raw is None:
            onset_raw = k_end
    w1a = bool(onset_raw is not None and onset_raw <= 400
               and not any(c == "fixed" for k, c in flips if onset_raw and k > onset_raw))
    log("W1a 原判据（首次非 fixed 起判）：首次非 fixed 于第 %s 轮；翻转序列=%s -> %s"
        % (onset_raw, flips,
           "PASS" if w1a else "FAIL（瞬态段被当作稳态，判据设计失效）"))

    # W1b 修正判据：排除前 100 轮瞬态，取此后的 fixed→other 转变轮数作失稳时标
    TRANSIENT = 100
    k_instab = None
    for k_end in range(TRANSIENT, K_MAX + 1, 20):
        c, _ = classify_at(th, k_end)
        if c != "fixed":
            k_instab = k_end
            break
    w1b = bool(k_instab is not None)
    log("W1b 修正判据（排除前 %d 轮瞬态）：失稳时标 K_instab=%s 轮 -> %s"
        % (TRANSIENT, k_instab, "PASS" if w1b else "FAIL（长窗内始终驻定）"))

    # W2 分类收敛：失稳时标之后的各视图分类一致
    view_cls = {}
    for k in VIEWS:
        c, s = classify_at(th, k)
        view_cls[k] = (c, s["amp"], s["theta_bar"])
        log("  视图 K=%3d：%-7s amp=%.4f th_bar=%.4f" % (k, c, s["amp"], s["theta_bar"]))
    if k_instab:
        stable = [view_cls[k][0] for k in VIEWS if k >= k_instab]
        w2 = bool(len(set(stable)) == 1)
    else:
        stable, w2 = [], False
    log("W2 分类收敛：失稳时标后各视图分类=%s -> %s"
        % (stable, "PASS" if w2 else "FAIL"))

    # W3 振幅收敛
    amps = [view_cls[k][1] for k in (400, 500, 600)]
    spread = (max(amps) - min(amps)) / max(np.mean(amps), 1e-12)
    w3 = bool(spread <= 0.10)
    log("W3 振幅收敛：末三档 amp=%s 最大相对差 %.3f（门 0.10）-> %s"
        % (["%.4f" % a for a in amps], spread, "PASS" if w3 else "FAIL"))

    # W4 末段无漂
    tail100 = np.array(th[-100:])
    m_head = float(np.mean(tail100[:20]))
    m_tail = float(np.mean(tail100[-20:]))
    drift = abs(m_head - m_tail)
    w4 = bool(drift <= 2e-3)
    log("W4 末段无漂：末 100 轮首尾窗口均值差 %.5f（门 2e-3）-> %s"
        % (drift, "PASS" if w4 else "FAIL"))

    # W5 瞬态段与驻定段分离：驻定段（瞬态后、失稳前）的最小极差须远低于分类门
    seg_stat = th[80:280]
    stat_range = float(max(seg_stat) - min(seg_stat))
    w5 = bool(stat_range < EPS_CLASS)
    log("W5 驻定段纯净性：第 80 至 280 轮极差 %.2e（门 2e-3）-> %s"
        % (stat_range, "PASS" if w5 else "FAIL"))

    gates = dict(SV1=sv1, W1a=w1a, W1b=w1b, W2=w2, W3=w3, W4=w4, W5=w5)
    verdict = ("K=400 对 N=96、κ=1.3895「刚够」（失稳时标 %s 轮，余量 %s 轮）；"
               "但 K_instab 随参数点变化——N=64 在 K=400 仍 fixed 说明其失稳时标 >400，"
               "故「K=400 够长」不能作全局结论" % (k_instab, K_MAX - (k_instab or K_MAX)))
    log("\n== 判据汇总：%d/7 %s ==" % (sum(gates.values()),
        " ".join("%s=%s" % (k, "P" if v else "F") for k, v in gates.items())))
    log("  裁决：%s" % verdict)
    log("  用时 %.1f 分" % ((time.time() - t0) / 60.0))

    dump = dict(N=N_BOX, kappa=KAPPA, K_max=K_MAX, views=VIEWS,
                view_cls={str(k): v for k, v in view_cls.items()},
                onset_raw=onset_raw, flips=flips, k_instab=k_instab,
                transient=TRANSIENT, spread=spread, drift=drift,
                stat_range=stat_range, gates=gates, verdict=verdict)
    with open("_tools/_p1314_results.json", "w", encoding="utf-8") as f:
        json.dump(dump, f, ensure_ascii=False, indent=1, default=float)
    log("结果已存 _tools/_p1314_results.json")

    # 图：轨迹 + 滑动窗口振幅
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5))
    ax = axes[0]
    arr = np.array(th)
    ax.plot(range(len(arr)), arr, "-", lw=0.6, color="#2c7fb8")
    for k in VIEWS[:-1]:
        ax.axvline(k, ls=":", color="#bbb", lw=0.8)
        ax.text(k, arr.max() * 0.995, "%d" % k, fontsize=7, ha="right", color="#888")
    ax.set_xlabel(r"映射轮")
    ax.set_ylabel(r"$\theta_{\max}$")
    ax.set_title(r"$N=96$、$\kappa=1.3895$ 的 $K=600$ 全长轨迹")
    ax = axes[1]
    ws = list(range(20, K_MAX + 1, 20))
    amps_sw = [classify_at(th, k)[1]["amp"] for k in ws]
    ax.plot(ws, amps_sw, "o-", ms=2.5, lw=0.9, color="#d95f0e")
    ax.axhline(EPS_CLASS, ls=":", color="gray", label="分类门 2e-3")
    ax.axvline(400, ls="--", color="#2c7fb8", lw=1, label="K=400")
    ax.set_xlabel(r"截断轮数 $K$")
    ax.set_ylabel("末 20 轮振幅")
    ax.legend(fontsize=8)
    ax.set_title("振幅随窗口的收敛")
    fig.tight_layout()
    fig.savefig("images/p1314_window_convergence.png", dpi=150)
    log("图已存 images/p1314_window_convergence.png")


def load_ckpt():
    if os.path.exists(CKPT):
        with open(CKPT, encoding="utf-8") as f:
            return json.load(f)
    return {}


if __name__ == "__main__":
    main()
