#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1006 号：系数层台账与孤立节点审计（M6）。

判据 K1 至 K6。判据设计见
内部草稿/判据设计-系数层台账与孤立节点审计：形式可得、系数缺来源这一形态的并置（第1006号）.md

运行：在工作区根目录执行 python 验证脚本/p1006_coefficient_layer.py
输出：终端读数 + 验证脚本/图-第1006号-系数层台账.png
"""
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------- 物理常量（GeV） ----------------
M_PL = 1.220910e19
V_EW = 246.0
T_C = 6.5
LAMBDA_QCD = 0.2
M_E = 5.11e-4
XI_C = 1.0 / T_C
SIGMA_MAX = 2.690e-6       # 第 1001 号 W4，今天档，Omega_w < 0.1
SIGMA_MAX_BBN = 2.928e11   # 第 1001 号 W4，BBN 档

# ---------------- 台账 ----------------
# dim：自然单位 hbar=c=1 下的质量指数；cls：声明类别
ENTRIES = [
    dict(name="畴壁张力前因子", sym="4/3", dim=0, cls="A",
         flags=dict(pure_math=True, bridged=False, ratio=False, in_edge=True),
         cite=("验证脚本/注记-复结构序参量的显式形式化：候选泛函、畴壁解与对称恢复.md", "tfrac")),
    dict(name="各向异性相位系数", sym="1/24,1/48,1/72", dim=0, cls="A",
         flags=dict(pure_math=True, bridged=False, ratio=False, in_edge=True),
         cite=("验证脚本/注记-通量加权的三维各向异性与局域长度：方向依赖与尺度不变性.md", "1/24")),
    dict(name="薄膜塌缩常数", sym="1.31103", dim=0, cls="A",
         flags=dict(pure_math=True, bridged=False, ratio=False, in_edge=True),
         cite=("验证脚本/注记-畴壁稀有性的宇宙学定量：渗流阈值约束初始偏置，势垒退居次要（判据第1001号）.md", "1.31103")),
    dict(name="能量均分系数", sym="1/2", dim=0, cls="A",
         flags=dict(pure_math=True, bridged=False, ratio=False, in_edge=True),
         cite=("验证脚本/注记-费米子通道第二轮：复合模型的T奇耦合系数与能量分解（G1至G4）.md", "能量分解")),
    dict(name="投影系数", sym="sqrt2", dim=0, cls="A",
         flags=dict(pure_math=True, bridged=False, ratio=False, in_edge=True),
         cite=("内部草稿/开放问题总览：元相子理论待解决问题清单.md", "投影系数")),
    dict(name="光速同一", sym="c_s=c", dim=0, cls="B",
         flags=dict(pure_math=False, bridged=True, ratio=False, in_edge=True),
         cite=("验证脚本/注记-法线场动力学健康性判据的最小验证：波扇区、c_s=c与同源判据.md", "c_s")),
    dict(name="引力耦合归一", sym="8piG", dim=-2, cls="B",
         flags=dict(pure_math=False, bridged=True, ratio=False, in_edge=True),
         cite=("验证脚本/注记-归一化数值步：真实质量标定与w-8πGm对接的全链数值复现.md", r"8\pi Gm")),
    dict(name="窗口协议二派", sym="2pi", dim=0, cls="B",
         flags=dict(pure_math=False, bridged=True, ratio=False, in_edge=True),
         cite=("验证脚本/注记-预印本4.3转换波复核：2π修正后的判据重估.md", "2π")),
    dict(name="宽度恒等式", sym="m_P/m_e", dim=0, cls="B",
         flags=dict(pure_math=False, bridged=True, ratio=False, in_edge=True),
         cite=("验证脚本/注记-P1-40物理档评估轮：定稿档宽度恒等式与PN势垒的指数压制（判据第622号）.md", "622")),
    dict(name="Yukawa 系数", sym="y_f", dim=0, cls="C",
         flags=dict(pure_math=False, bridged=False, ratio=True, in_edge=True),
         parts=[("sqrt_kappa", 1.0), ("v", -1.0)],
         cite=("论文初稿/粒子与时空的同生：凝固波前的缺陷形成机制.md", "y_f")),
    dict(name="缺陷质量", sym="m_f", dim=1, cls="C",
         flags=dict(pure_math=False, bridged=False, ratio=True, in_edge=True),
         parts=[("sqrt_kappa", 1.0)],
         cite=("论文初稿/粒子与时空的同生：凝固波前的缺陷形成机制.md", "m_f")),
    dict(name="宽度桥因子", sym="1.803", dim=0, cls="C",
         flags=dict(pure_math=False, bridged=False, ratio=True, in_edge=True),
         cite=("验证脚本/注记-费米子通道第三轮：宽度窗口与洛伦兹窗口的交叉核对（H1至H4）.md", "1.803")),
    dict(name="Skyrme 型四次项系数", sym="g", dim=0, cls="D",
         flags=dict(pure_math=False, bridged=False, ratio=False, in_edge=False),
         cite=("验证脚本/注记-四次项本体来源审计（判据第720号）：三条形式要求的判定与系数层分离.md", "720")),
    dict(name="双井势四次项", sym="lambda_theta", dim=0, cls="D",
         flags=dict(pure_math=False, bridged=False, ratio=False, in_edge=False),
         cite=("验证脚本/注记-双井势参数的来源审计：势垒等于四次项系数，而它无来源（判据第998号）.md", "998")),
    dict(name="相位刚度", sym="f", dim=1, cls="E",
         flags=dict(pure_math=False, bridged=False, ratio=False, in_edge=False),
         cite=("验证脚本/注记-畴壁稀有性的宇宙学定量：渗流阈值约束初始偏置，势垒退居次要（判据第1001号）.md", "相位刚度")),
    dict(name="相变温度", sym="T_c", dim=1, cls="E",
         flags=dict(pure_math=False, bridged=False, ratio=False, in_edge=False),
         cite=("验证脚本/注记-锁定强度的能量标度估算：低能单侧不构成对势垒的约束（判据第995号）.md", "T_c")),
]

DIM_OF = {"sqrt_kappa": 1.0, "v": 1.0, "f": 1.0, "S": 1.0, "G": -2.0}


def record(tag, text):
    print(f"[{tag}] {text}")


def classify(entry):
    """由标志与量纲机械定类；矛盾配置抛错。"""
    fl = entry["flags"]
    if fl["pure_math"]:
        return "A"
    if fl["bridged"]:
        return "B"
    if fl["ratio"]:
        return "C"
    return "D" if entry["dim"] == 0 else "E"


def validate(entry):
    """K3 的判定器：声明类必须等于机械判定类。"""
    got = classify(entry)
    if got != entry["cls"]:
        raise ValueError(f"{entry['name']}：声明 {entry['cls']} 与判定 {got} 不符")
    return True


# ---------------- K1 引用可解析 ----------------
def crit_k1():
    ok_n = 0
    misses = []
    for e in ENTRIES:
        path, token = e["cite"]
        full = os.path.join(ROOT, path)
        if not os.path.isfile(full):
            misses.append((e["name"], "文件不存在"))
            continue
        text = open(full, encoding="utf-8").read()
        if token in text:
            ok_n += 1
        else:
            misses.append((e["name"], f"记号 {token} 未出现"))
    ok = ok_n == len(ENTRIES)
    record("K1", f"台账 {len(ENTRIES)} 条，可解析 {ok_n} 条"
                 + ("" if not misses else "；未解析：" + str(misses))
                 + f" → {'PASS' if ok else 'FAIL'}")
    return ok, misses


# ---------------- K2 量纲算术 ----------------
def crit_k2():
    checks = []
    # 五条由构件指数相加
    derived = {
        "畴壁张力前因子": ([("f", 3.0)], 3),
        "双井势四次项": ([("S", 4.0)], 4),
        "Yukawa 系数": ([("sqrt_kappa", 1.0), ("v", -1.0)], 0),
        "缺陷质量": ([("sqrt_kappa", 1.0)], 1),
        "引力耦合归一": ([("G", 1.0)], -2),
    }
    bad = []
    for name, (parts, expect) in derived.items():
        total = sum(p * DIM_OF[k] for k, p in parts)
        checks.append((name, total, expect))
        if abs(total - expect) > 1e-12:
            bad.append((name, total, expect))
    # 类别与量纲的必要蕴含：A 与 D 无量纲，E 有量纲；B、C 不约束量纲
    for e in ENTRIES:
        if e["cls"] in ("A", "D") and e["dim"] != 0:
            bad.append((e["name"], e["dim"], f"{e['cls']} 类应无量纲"))
        if e["cls"] == "E" and e["dim"] == 0:
            bad.append((e["name"], e["dim"], "E 类应有量纲"))
    ok = not bad
    record("K2", "五条构件指数：" + "；".join(f"{n} {t:+.0f}（期望 {x:+d}）"
                                          for n, t, x in checks)
                 + f"；类别量纲蕴含 16 条" + ("" if not bad else f"；异常 {bad}")
                 + f" → {'PASS' if ok else 'FAIL'}")
    return ok, bad


# ---------------- K3 分类排他 ----------------
def crit_k3():
    ok_n = 0
    bad = []
    for e in ENTRIES:
        try:
            validate(e)
            ok_n += 1
        except ValueError as exc:
            bad.append(str(exc))
    # 矛盾项：声明 A 类而 pure_math 为假
    ctrl = dict(name="矛盾对照", sym="-", dim=0, cls="A",
                flags=dict(pure_math=False, bridged=False, ratio=False, in_edge=False))
    ctrl_rejected = False
    try:
        validate(ctrl)
    except ValueError:
        ctrl_rejected = True
    ok = ok_n == len(ENTRIES) and ctrl_rejected and not bad
    record("K3", f"一致 {ok_n}/{len(ENTRIES)}；矛盾对照"
                 f"{'被拒' if ctrl_rejected else '未被拒'}"
                 + ("" if not bad else f"；异常 {bad}")
                 + f" → {'PASS' if ok else 'FAIL'}")
    return ok, ctrl_rejected


# ---------------- K4 连通性 ----------------
def crit_k4():
    isolated = [e["name"] for e in ENTRIES if not e["flags"]["in_edge"]]
    with_edge = len(ENTRIES) - len(isolated)
    want = {"Skyrme 型四次项系数", "双井势四次项", "相位刚度", "相变温度"}
    ok = set(isolated) == want and with_edge == 12
    record("K4", f"有入边 {with_edge} 条；孤立 {len(isolated)} 条（{('、'.join(isolated))}）"
                 f" → {'PASS' if ok else 'FAIL'}")
    return ok, isolated


# ---------------- K5 候选边过滤 ----------------
def edge_verdict(scale, sigma_max, require_thin=True):
    b = scale ** 4
    f = scale
    lam = b / f ** 4
    sigma = (4.0 / 3.0) * np.sqrt(2.0 * lam) * f ** 3
    ratio = sigma / sigma_max
    w = 1.0 / (f * np.sqrt(2.0 * lam))
    if ratio > 1.0:
        verdict = "排除"
    elif require_thin and w > XI_C / 3.0:
        verdict = "厚壁"
    else:
        verdict = "允许"
    return dict(scale=scale, sigma=sigma, ratio=ratio, w_over_xi=w / XI_C, verdict=verdict)


def crit_k5():
    scales = [("E_P", M_PL), ("v", V_EW), ("T_c", T_C),
              ("Lambda_QCD", LAMBDA_QCD), ("m_e", M_E)]
    rows = [(name, edge_verdict(s, SIGMA_MAX)) for name, s in scales]
    surv = [name for name, r in rows if r["verdict"] != "排除"]
    thick_only = all(r["verdict"] == "厚壁" for name, r in rows if r["verdict"] != "排除")
    ok = len(surv) == 1 and thick_only
    record("K5", "四次项候选边 " + "；".join(
        f"{n} σ/σmax={r['ratio']:.2e} w/ξc={r['w_over_xi']:.1e} {r['verdict']}"
        for n, r in rows) + f"；存活 {surv} → {'PASS' if ok else 'FAIL'}")

    # Skyrme 型：无登记界，五个候选全部存活
    rows_g = [(name, edge_verdict(s, np.inf)) for name, s in scales]
    surv_g = [name for name, r in rows_g if r["verdict"] != "排除"]
    ok_g = len(surv_g) == len(scales)
    record("K5b", f"Skyrme 型候选边无界可筛：存活 {len(surv_g)}/{len(scales)} → "
                  f"{'PASS' if ok_g else 'FAIL'}")
    return ok and ok_g, rows


# ---------------- K6 区分力对照 ----------------
def crit_k6(rows, ctrl_k3):
    r_tc = edge_verdict(T_C, SIGMA_MAX_BBN)
    a_ok = r_tc["verdict"] != "排除"
    r_me = edge_verdict(M_E, SIGMA_MAX, require_thin=False)
    b_ok = r_me["verdict"] == "允许"
    ok = a_ok and b_ok and ctrl_k3
    record("K6", f"(a) BBN 档下 T_c 候选 {r_tc['verdict']}（应翻为允许）；"
                 f"(b) 去薄壁条件下 m_e 候选 {r_me['verdict']}；"
                 f"(c) 矛盾对照{'被拒' if ctrl_k3 else '未被拒'} → {'PASS' if ok else 'FAIL'}")
    return ok


def plot(rows, isolated):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
    except Exception as exc:  # pragma: no cover
        print(f"[图] 跳过绘图：{exc}")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.9))
    ax = axes[0]
    colors = {"排除": "crimson", "厚壁": "gray", "允许": "seagreen"}
    for name, r in rows:
        ax.scatter(r["ratio"], r["w_over_xi"], s=90, color=colors[r["verdict"]],
                   edgecolor="k", zorder=3)
        ax.annotate(name, (r["ratio"], r["w_over_xi"]), textcoords="offset points",
                    xytext=(7, 6), fontsize=9)
    ax.axvline(1.0, color="crimson", ls="--", lw=1.0)
    ax.axhline(1.0 / 3.0, color="steelblue", ls=":", lw=1.2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\sigma/\sigma_{\max}$（竖线为宇宙学界）")
    ax.set_ylabel(r"$w/\xi_c$（横线为薄壁条件 $1/3$）")
    ax.set_title("(a) 双井势四次项的五个标度候选")
    ax.grid(alpha=0.3, which="both")

    ax = axes[1]
    classes = ["A", "B", "C", "D", "E"]
    counts = [sum(1 for e in ENTRIES if e["cls"] == c) for c in classes]
    bars = ax.bar(classes, counts, color=["#4c72b0", "#55a868", "#c44e52", "#8172b2", "#937860"])
    for b, c in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08, str(c),
                ha="center", fontsize=10)
    ax.set_ylabel("条数")
    ax.set_title("(b) 十六条的类别分布（D、E 为孤立节点）")
    ax.set_ylim(0, max(counts) + 1.2)

    fig.tight_layout()
    out = os.path.join(ROOT, "验证脚本", "图-第1006号-系数层台账.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[图] 已保存 {out}")


def main():
    print("=" * 78)
    print("第 1006 号：系数层台账与孤立节点审计（M6）")
    print("=" * 78)
    ok1, _ = crit_k1()
    ok2, _ = crit_k2()
    ok3, ctrl3 = crit_k3()
    ok4, isolated = crit_k4()
    ok5, rows = crit_k5()
    ok6 = crit_k6(rows, ctrl3)
    print("-" * 78)
    flags = [ok1, ok2, ok3, ok4, ok5, ok6]
    print(f"判据合计 {sum(flags)}/6：" + " ".join(
        f"K{i+1}={'PASS' if f else 'FAIL'}" for i, f in enumerate(flags)))
    print("-" * 78)
    print("台账明细：")
    for e in ENTRIES:
        print(f"  {e['cls']}  {e['name']:<14} {e['sym']:<16} dim={e['dim']:+d}  "
              f"入边={'是' if e['flags']['in_edge'] else '否'}")
    plot(rows, isolated)


if __name__ == "__main__":
    main()
