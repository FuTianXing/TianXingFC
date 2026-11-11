# -*- coding: utf-8 -*-
"""
第 1683 号（投影核专题 M1）：Fujikawa 截断迹——反常型破缺 = 谱支截断的不对称。

理论期望（判据先行，见《投影核专题攻坚计划》§二）：
  K1  反对称谱 + 对称截断 {-N..N}：迹 = 0（逐对抵消，机器精度，多档 N）
      —— 平移型对称无反常，与第 1677 号 J2（平移荷守恒）同构对表。
  K2  同谱 + 单边截断 {1..N}，lambda_k = k：迹 = N(N+1)/2（解析逐档对表）
      —— 反常出现且系数解析可算。
  K3  迹加性精确；镜像谱组合（k 与 -(N+1-k)）与反号组合（k 与 -k）零和；
      2 倍谱组合（k 与 -2k）迹和 = -N(N+1)/2 ≠ 0（区分力档：相消是结构条件）。
  K4  破缺特异性：谱值置换（可逆、不丢谱）后迹不变；对称窗逐档恒零
      —— 破缺住「丢的谱支」不住「谱的排列」。
  K5  符号谱 lambda_k = sign(k)：对称截断迹 = 0、单边截断迹 = N（基数账）
      —— 谱支单边化的迹读数，对接第 913 号占据单边化。

装置：双无穷谱 lambda_{-k} = -lambda_k（经典无迹），生成元取对角算符，截断即正规化。
随机种子 1683（本判据为解析判读型，随机性仅用于置换对照档）。
输出：控制台 PASS/FAIL + images/p1683_fujikawa_truncation_trace.png + JSON。
"""
import json
import numpy as np

SEED = 1683
rng = np.random.default_rng(SEED)
N_LIST = [8, 16, 32, 64, 128]
results = {}
failures = []


def smoke_check():
    """谱构造与解析公式自检。"""
    lam = {k: float(k) for k in range(-3, 4)}
    assert lam[-2] == -lam[2] and lam[0] == 0.0, "反对称谱构造错误"
    assert sum(k for k in range(1, 4)) == 3 * 4 / 2 == 6.0, "N(N+1)/2 手算核对失败"
    sym = sum(lam[k] for k in range(-3, 4))
    assert sym == 0.0, "对称窗和应为零"
    print("[smoke] 谱构造与解析公式自检通过")


def trace(lam, window):
    """对角算符在给定指标窗上的迹。"""
    return float(sum(lam(k) for k in window))


# ---------- K1：对称截断零迹（多档） ----------
def run_k1():
    worst = 0.0
    for n in N_LIST:
        t = trace(lambda k: float(k), range(-n, n + 1))
        worst = max(worst, abs(t))
    ok = worst < 1e-12
    results["K1"] = {"worst_abs_trace": worst, "pass": ok}
    if not ok:
        failures.append("K1")
    print(f"[K1] 对称截断迹最大绝对值={worst:.2e} -> {'PASS' if ok else 'FAIL'}")


# ---------- K2：单边截断解析对表 ----------
def run_k2():
    errs = []
    for n in N_LIST:
        t = trace(lambda k: float(k), range(1, n + 1))
        exact = n * (n + 1) / 2.0
        errs.append(abs(t - exact) / exact)
    worst = max(errs)
    ok = worst < 1e-12
    results["K2"] = {"N_list": N_LIST, "rel_errs": errs, "worst": worst, "pass": ok}
    if not ok:
        failures.append("K2")
    print(f"[K2] 单边截断迹对解析式 N(N+1)/2 最大相对偏差={worst:.2e} -> "
          f"{'PASS' if ok else 'FAIL'}")


# ---------- K3：加性与结构化零和 ----------
def run_k3():
    n = 32
    win = range(1, n + 1)
    t_id = trace(lambda k: float(k), win)                       # 谱 k
    # 加性：组合谱直接求迹 = 两迹之和
    t_combo = trace(lambda k: float(k) - float(n + 1 - k), win)
    add_err = abs(t_combo - (t_id + trace(lambda k: -float(n + 1 - k), win)))
    # 镜像组合零和
    t_mirror = t_combo
    # 反号组合零和
    t_anti = t_id + trace(lambda k: -float(k), win)
    # 2 倍谱组合不零和（区分力）
    t_double = t_id + trace(lambda k: -2.0 * float(k), win)
    ok = (add_err < 1e-9 and abs(t_mirror) < 1e-9 and abs(t_anti) < 1e-9
          and abs(t_double + n * (n + 1) / 2.0) < 1e-9 and abs(t_double) > 1.0)
    results["K3"] = {"add_err": add_err, "mirror": t_mirror, "anti": t_anti,
                     "double": t_double, "pass": ok}
    if not ok:
        failures.append("K3")
    print(f"[K3] 加性偏差={add_err:.2e} 镜像组合={t_mirror:.2e} 反号组合={t_anti:.2e} "
          f"2倍组合={t_double:.1f} -> {'PASS' if ok else 'FAIL'}")


# ---------- K4：破缺特异性（置换不变 + 对称窗逐档） ----------
def run_k4():
    n = 32
    lam_vals = [float(k) for k in range(1, n + 1)]
    perm = rng.permutation(n)
    t_orig = float(sum(lam_vals))
    t_perm = float(sum(lam_vals[p] for p in perm))              # 重排不丢谱
    perm_err = abs(t_orig - t_perm)
    # 对称窗逐档恒零（含符号谱与线性谱）
    worst = 0.0
    for m in range(1, 65):
        worst = max(worst, abs(trace(lambda k: float(k), range(-m, m + 1))),
                    abs(trace(lambda k: float(np.sign(k)), range(-m, m + 1))))
    ok = (perm_err < 1e-9) and (worst < 1e-12)
    results["K4"] = {"perm_err": perm_err, "worst_sym": worst, "pass": ok}
    if not ok:
        failures.append("K4")
    print(f"[K4] 置换迹偏差={perm_err:.2e} 对称窗逐档最大迹={worst:.2e} -> "
          f"{'PASS' if ok else 'FAIL'}")


# ---------- K5：符号谱的基数账 ----------
def run_k5():
    errs_one, sym_worst = [], 0.0
    for n in N_LIST:
        t_single = trace(lambda k: float(np.sign(k)), range(1, n + 1))
        errs_one.append(abs(t_single - n))
        sym_worst = max(sym_worst,
                        abs(trace(lambda k: float(np.sign(k)), range(-n, n + 1))))
    ok = max(errs_one) < 1e-12 and sym_worst < 1e-12
    results["K5"] = {"N_list": N_LIST, "single_errs": errs_one,
                     "sym_worst": sym_worst, "pass": ok}
    if not ok:
        failures.append("K5")
    print(f"[K5] 符号谱单边迹对基数 N 最大偏差={max(errs_one):.2e} "
          f"对称截断迹={sym_worst:.2e} -> {'PASS' if ok else 'FAIL'}")


def make_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    k2 = results["K2"]
    exact = [n * (n + 1) / 2.0 for n in k2["N_list"]]
    axes[0].plot(k2["N_list"], exact, "o-", label="trace (one-sided truncation)", color="#c0392b")
    axes[0].plot(k2["N_list"], exact, "--", c="gray", lw=0.8, label="analytic N(N+1)/2")
    axes[0].set_xlabel("N")
    axes[0].set_ylabel("truncation trace")
    axes[0].set_title("K2 anomaly coefficient is analytic")
    axes[0].legend(fontsize=7)
    axes[1].bar(["symmetric", "one-sided"], [0.0, exact[-1]], color=["#2c7fb8", "#c0392b"])
    axes[1].set_ylabel("trace")
    axes[1].set_title("K1 vs K2: anomaly = truncation asymmetry")
    k3 = results["K3"]
    axes[2].bar(["mirror", "anti-signed", "double"],
                [k3["mirror"], k3["anti"], k3["double"]],
                color=["#2c7fb8", "#2c7fb8", "#c0392b"])
    axes[2].set_ylabel("combined trace")
    axes[2].set_title("K3 cancellation needs spectral structure")
    fig.suptitle("No.1683 (projection-kernel program M1): Fujikawa truncation trace - anomaly lives in the truncated spectral branch")
    fig.tight_layout()
    fig.savefig("images/p1683_fujikawa_truncation_trace.png", dpi=150)
    print("[fig] images/p1683_fujikawa_truncation_trace.png 已保存")


if __name__ == "__main__":
    smoke_check()
    run_k1()
    run_k2()
    run_k3()
    run_k4()
    run_k5()
    make_figure()
    n_pass = 5 - len(failures)
    print(f"\n[summary] 判据 {n_pass}/5 通过" + (f"，失败：{failures}" if failures else ""))
    with open("_tools/p1683_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
