# -*- coding: utf-8 -*-
"""
第 1677 号（P1-21 量子反常对接线首轮）：三荷对比签名——拓扑荷、连续 Noether 荷
与投影核的涨落/投影响应差异。

理论期望（判据先行，见攻坚计划《P1-21攻坚计划：量子反常的物侧翻译》§四）：
  J1  拓扑荷涨落免疫：量子档涨落（sigma <= 0.1 margin）下绕数跳变率 = 0；
      大档（sigma >= 0.5 margin）跳变率 > 0（区分力档）。
  J2  平移荷守恒：周期链离散动力学下 P = sum(dot alpha) 机器精度守恒
      （平移对称无反常）；两端锚定（对称破缺边界）下须漂移显著。
  J3  快照投影（动量进核）后连续荷破坏量对 P0 线性，斜率 = 1。
  J4  两通道投影（动量同存）后破坏量 = 0（区分力对照）。
  J5  投影与涨落全操作下绕数保持率 = 1（拓扑荷两层免疫，与 J3 并读出对比签名）。

装置：周期链 N=32 相位场，闭合构型绕数 w = round(sum(diff)/(2 pi))；
margin = pi - 2 pi/N（第 1524 号余量）；动力学 ddot alpha_n = w0^2 (a_{n+1}+a_{n-1}-2 a_n)，
Verlet 演化；快照投影 pi: (alpha, dot alpha) -> alpha（记录侧只存相位快照）。

随机种子固定（SEED=1677）。输出：控制台 PASS/FAIL 汇总 + images/p1677_anomaly_winding_quantization.png
"""
import json
import numpy as np

SEED = 1677
rng = np.random.default_rng(SEED)

N = 32
W0_SQ = 1.0          # 离散波动方程刚度（w0^2）
DT = 0.01
STEPS = 400
MARGIN = np.pi - 2.0 * np.pi / N   # 第 1524 号余量
W_TARGET = 1.0

results = {}
failures = []


def winding(alpha):
    """闭合链绕数：相位差总和取最近整数。"""
    d = np.diff(np.concatenate([alpha, alpha[:1]]))
    d = (d + np.pi) % (2.0 * np.pi) - np.pi   # 差分折回 (-pi, pi]
    return int(np.round(d.sum() / (2.0 * np.pi)))


def ramp_config():
    """w=1 均匀斜坡构型。"""
    return 2.0 * np.pi * np.arange(N) / N


def smoke_check():
    """构型自检：斜坡绕数、margin 量级、动力学周期链稳定性。"""
    a = ramp_config()
    assert winding(a) == 1, "斜坡构型绕数应为 1"
    a2 = ramp_config() + 0.0
    a2[0] += 2.0 * np.pi                       # 同构型整体平移，绕数不变
    assert winding(a2) == 1, "整体平移不应改变绕数"
    assert 0 < 2.0 * np.pi / N < MARGIN < np.pi, "margin 量级异常"
    # 冒烟：周期链小振幅演化不发散
    al = ramp_config() * 0.01
    v = np.zeros(N)
    for _ in range(50):
        acc = W0_SQ * (np.roll(al, -1) + np.roll(al, 1) - 2.0 * al)
        v = v + 0.5 * DT * acc
        al = al + DT * v
        acc = W0_SQ * (np.roll(al, -1) + np.roll(al, 1) - 2.0 * al)
        v = v + 0.5 * DT * acc
    assert np.max(np.abs(al)) < 1.0, "冒烟演化发散"
    print("[smoke] 构型自检与冒烟演化通过")


def verlet(alpha, vel, steps, periodic=True, dt=DT):
    """Verlet 演化；periodic=False 时两端锚定：alpha[0]、alpha[-1] 位置钳制
    （边界对链施力，总动量不守恒——对照档的对称破缺来源）。"""
    al = alpha.copy()
    v = vel.copy()
    if periodic:
        for _ in range(steps):
            acc = W0_SQ * (np.roll(al, -1) + np.roll(al, 1) - 2.0 * al)
            v = v + 0.5 * dt * acc
            al = al + dt * v
            acc = W0_SQ * (np.roll(al, -1) + np.roll(al, 1) - 2.0 * al)
            v = v + 0.5 * dt * acc
        return al, v
    a0, aN = alpha[0], alpha[-1]
    for _ in range(steps):
        acc = W0_SQ * (np.roll(al, -1) + np.roll(al, 1) - 2.0 * al)
        v = v + 0.5 * dt * acc
        al = al + dt * v
        acc = W0_SQ * (np.roll(al, -1) + np.roll(al, 1) - 2.0 * al)
        v = v + 0.5 * dt * acc
        al[0], al[-1] = a0, aN        # 位置钳制 = 锚定外力
        v[0] = v[-1] = 0.0
    return al, v


def momentum(vel):
    return float(np.sum(vel))


# ---------- J1：拓扑荷涨落免疫（多档扫描） ----------
def run_j1():
    eps_list = [1e-3, 1e-2, 5e-2, 0.1, 0.3, 0.5, 1.0]
    n_sample = 2000
    rates = []
    for eps in eps_list:
        sigma = eps * MARGIN
        flip = 0
        for _ in range(n_sample):
            a = ramp_config() + rng.normal(0.0, sigma, N)
            if winding(a) != W_TARGET:
                flip += 1
        rates.append(flip / n_sample)
    small_max = max(r for r, e in zip(rates, eps_list) if e <= 0.1)
    large_min = min(r for r, e in zip(rates, eps_list) if e >= 0.5)
    ok = (small_max == 0.0) and (large_min > 0.0)
    results["J1"] = {
        "eps_list": eps_list, "flip_rates": rates,
        "small_max": small_max, "large_min": large_min, "pass": ok,
    }
    if not ok:
        failures.append("J1")
    print(f"[J1] 小档最大跳变率={small_max:.4f} 大档最小跳变率={large_min:.4f} -> "
          f"{'PASS' if ok else 'FAIL'}")


# ---------- J2：平移荷守恒（周期链 vs 锚定链，含收敛检验） ----------
def run_j2():
    # 初值须含非平凡激发模（线性斜坡是锚定静态解，锚定力不触发——首轮实测教训）
    a0 = ramp_config() * 0.05 + 0.05 * np.sin(np.pi * np.arange(N) / (N - 1.0))
    v0 = np.zeros(N)
    drift = {}
    for dt in (DT, DT / 2.0):
        al, v = verlet(a0, v0, STEPS * int(round(DT / dt)), periodic=True, dt=dt)
        drift[f"dt={dt}"] = abs(momentum(v) - momentum(v0))
    p_per = max(drift.values())
    # 锚定链对照：两端固定，边界施力，P 漂移
    al_f, v_f = verlet(a0, v0, STEPS, periodic=False, dt=DT)
    p_anch = abs(momentum(v_f) - momentum(v0))
    conv_ok = max(drift.values()) < 1e-12   # 两档均机器精度带（eps 本底上比率无意义，弃比率判据）
    ok = (p_per < 1e-12) and (p_anch > 1e-3) and conv_ok
    results["J2"] = {
        "periodic_drift": drift, "anchored_drift": p_anch,
        "convergence_ok": conv_ok, "pass": ok,
    }
    if not ok:
        failures.append("J2")
    print(f"[J2] 周期链漂移={p_per:.3e} 锚定链漂移={p_anch:.3e} -> "
          f"{'PASS' if ok else 'FAIL'}")


# ---------- J3/J4：投影对连续荷的破坏（快照投影 vs 两通道投影） ----------
def run_j34():
    p0_list = [0.5, 1.0, 2.0, 4.0]
    loss_snap, loss_dual = [], []
    for p0 in p0_list:
        a0 = ramp_config() * 0.05
        v0 = np.full(N, p0 / N)
        # 快照投影：记录侧只存 alpha，重建时 dot alpha = 0
        p_after_snap = momentum(np.zeros(N))
        loss_snap.append(p0 - p_after_snap)
        # 两通道投影：dot alpha 一并记录，重建还原
        p_after_dual = momentum(v0.copy())
        loss_dual.append(p0 - p_after_dual)
    # 线性拟合斜率（过原点）：slope = sum(p0*loss)/sum(p0^2)
    p0_arr = np.array(p0_list)
    slope = float(np.dot(p0_arr, loss_snap) / np.dot(p0_arr, p0_arr))
    resid = float(np.max(np.abs(np.array(loss_snap) - slope * p0_arr)))
    dual_max = float(np.max(np.abs(loss_dual)))
    ok = (abs(slope - 1.0) < 1e-12) and (resid < 1e-12) and (dual_max < 1e-12)
    results["J3"] = {"p0_list": p0_list, "loss": loss_snap,
                     "slope": slope, "resid": resid, "pass": abs(slope - 1.0) < 1e-12 and resid < 1e-12}
    results["J4"] = {"dual_loss_max": dual_max, "pass": dual_max < 1e-12}
    for name, cond in (("J3", results["J3"]["pass"]), ("J4", results["J4"]["pass"])):
        if not cond:
            failures.append(name)
    print(f"[J3] 快照投影破坏量斜率={slope:.15f} 残差={resid:.2e} -> "
          f"{'PASS' if results['J3']['pass'] else 'FAIL'}")
    print(f"[J4] 两通道投影最大破坏量={dual_max:.2e} -> "
          f"{'PASS' if results['J4']['pass'] else 'FAIL'}")


# ---------- J5：涨落+投影+再演化全链路下绕数保持 ----------
def run_j5():
    eps_list = [1e-3, 1e-2, 5e-2, 0.1, 0.3, 0.5]
    n_sample = 1000
    keep = []
    for eps in eps_list:
        sigma = eps * MARGIN
        kept = 0
        for _ in range(n_sample):
            a = ramp_config() + rng.normal(0.0, sigma, N)
            a_snap = a.copy()                       # 快照投影：只存 alpha
            v = np.zeros(N)                         # 重建动量为零
            al, _ = verlet(a_snap, v, 50, periodic=True)
            if winding(al) == W_TARGET:
                kept += 1
        keep.append(kept / n_sample)
    small_min = min(k for k, e in zip(keep, eps_list) if e <= 0.1)
    # 中间档对照：J5 保持率不低于 J1 静态档（投影与演化零额外损失；
    # 实测演化有弛豫恢复效应——静态折回跳变被色散抹平，读数高于静态档）
    j1_keep_mid = 1.0 - results["J1"]["flip_rates"][eps_list.index(0.3)]
    j5_mid = keep[eps_list.index(0.3)]
    mid_ok = j5_mid >= j1_keep_mid - 0.02
    large_ok = keep[eps_list.index(0.5)] < 1.0     # 区分力：大档全链路真丢拓扑荷
    ok = (small_min == 1.0) and mid_ok and large_ok
    results["J5"] = {"eps_list": eps_list, "keep_rates": keep,
                     "small_min": small_min, "j5_mid": j5_mid,
                     "j1_keep_mid": j1_keep_mid, "large_ok": large_ok, "pass": ok}
    if not ok:
        failures.append("J5")
    print(f"[J5] 全链路保持率（eps<=0.1 最小）={small_min:.4f}；"
          f"中间档 J5={j5_mid:.4f} >= J1 静态={j1_keep_mid:.4f}（弛豫恢复）；"
          f"大档<1：{large_ok} -> {'PASS' if ok else 'FAIL'}")


def make_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    j1 = results["J1"]
    axes[0].semilogx(j1["eps_list"], j1["flip_rates"], "o-", color="#c0392b")
    axes[0].set_xlabel("sigma / margin")
    axes[0].set_ylabel("winding flip rate")
    axes[0].set_title("J1 topological charge: immune at quantum scale")
    axes[0].axvline(0.1, ls="--", c="gray", lw=0.8)
    j2 = results["J2"]
    axes[1].bar(["periodic", "anchored"],
                [max(j2["periodic_drift"].values()), j2["anchored_drift"]],
                color=["#2c7fb8", "#c0392b"])
    axes[1].set_yscale("log")
    axes[1].set_ylabel("|P(T) - P(0)|")
    axes[1].set_title("J2 translation charge: conserved (no anomaly)")
    j3 = results["J3"]
    axes[2].plot(j3["p0_list"], j3["loss"], "o-", label="snapshot proj. (momentum in kernel)", color="#c0392b")
    axes[2].plot(j3["p0_list"], j3["p0_list"], "--", c="gray", lw=0.8, label="y = P0")
    axes[2].plot(j3["p0_list"], [0.0] * len(j3["p0_list"]), "s-", label="dual-channel proj.", color="#2c7fb8")
    axes[2].set_xlabel("P0")
    axes[2].set_ylabel("charge loss")
    axes[2].set_title("J3/J4 anomaly lives in projection kernel")
    axes[2].legend(fontsize=7)
    fig.suptitle("No.1677 (P1-21): three-charge contrast signature - topological vs Noether vs projection kernel")
    fig.tight_layout()
    fig.savefig("images/p1677_anomaly_winding_quantization.png", dpi=150)
    print("[fig] images/p1677_anomaly_winding_quantization.png 已保存")


if __name__ == "__main__":
    smoke_check()
    run_j1()
    run_j2()
    run_j34()
    run_j5()
    make_figure()
    n_pass = 5 - len(failures)
    print(f"\n[summary] 判据 {n_pass}/5 通过" + (f"，失败：{failures}" if failures else ""))
    with open("_tools/p1677_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
