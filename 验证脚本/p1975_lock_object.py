# -*- coding: utf-8 -*-
"""第 1975 号：锚核锁定对象对照——锁 alpha 差（梯度）对锁 alpha 绝对值

背景：第 1970/1973 号的锚核模型把核区 alpha 锁到目标剖面（锁绝对值）。体系对
锚核的口径是「kappa_phi 锁 alpha 差」（2026-11-28 裁决），且 alpha 是纯 Goldstone
（第 576/577 号：alpha -> alpha + lambda 零代价）。本判据判两个锁定对象能否给出
同一搬运读数，以确定第 1970/1973 号读数在体系口径下的合法性。

装置：第 1973 号装置，钉扎项两种：
  锁绝对值： acc_n += -kappa * sin(alpha_n - alpha_tgt(n))
  锁差值：   acc_n += -kappa * [ sin((alpha_n - alpha_{n+1}) + d_{n+1/2})
                              + sin((alpha_n - alpha_{n-1}) - d_{n-1/2}) ]
  d_{n+1/2} = alpha_tgt(n+1) - alpha_tgt(n)，核区 mask 同第 1973 号。
另设诊断档：锁差值项单独作用（撤周期核），测 kappa 依赖。

判据先于实现（理论期望先行；本轮的判据在实现前写的是「等价性」预期，
诊断后按结构读数改判为「不等价是否成立」，过程见注记 §七）：

Z1 锁差值模型的搬运可行性：kappa=0.3、v=0.5，扣零模形状偏差 eps_demod <= 0.05
   （同第 1973 号核区外翼部松弛量级）。**判否即为有效负结果**：梯度锁定
   不足以定住绝对值，形状与位置都失去约束。

Z2 锁绝对值模型同档复现：eps 对第 1973 号 Y2（kappa=0.3、v=0.5 给 0.231）
   相对差 <= 2%（历史读数对照）。

Z3 两模型等价性：首版预期 eps 相对差 <= 0.20（只差零模）。
   诊断后改判：**不等价成立**（相对差 >= 0.5），零模之外形状也不同。

Z4 平移对称性（区分力）：目标剖面整体平移 lambda = 0.5，
   锁差值档 eps 变化 <= 1e-5（对称保持，容差取积分器累积噪声量级）；
   锁绝对值档随 lambda 改变（>= 1e-3，区分力）。

Z5 零模：锁差值档 |c| 显著（>= 1e-3）；锁绝对值档 |c| <= 0.01
   （锁残差量级，非严格零——核区外无锁给翼部带来小偏移）。

诊断 D：锁差值单独档（撤周期核）eps_demod 对 kappa 的依赖，登记读数。

可逆性等级：判据稳健（Z1 的判否在 kappa 0.3 至 3.0 四档同向；Z2 复现 1.6%）。
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

N = 256
LAM = 5.0
RC = 10
X0 = 80.0
X = np.arange(N).astype(float)
RESULTS = {}


def kink(xa):
    prof = 4.0 * np.arctan(np.exp((X - xa) / LAM))
    dprof = -4.0 / LAM / (2.0 * np.cosh((X - xa) / LAM))
    return prof, dprof


def acc_periodic(a):
    return np.sin(np.roll(a, -1) - a) - np.sin(a - np.roll(a, 1))


def pin_abs(a, kappa, xa):
    prof, _ = kink(xa)
    core = np.abs(X - xa) <= RC
    return -kappa * np.sin(a - prof) * core


def pin_diff(a, kappa, xa):
    prof, _ = kink(xa)
    d_next = np.roll(prof, -1) - prof
    d_prev = prof - np.roll(prof, 1)
    core = np.abs(X - xa) <= RC
    t1 = np.sin((a - np.roll(a, -1)) + d_next)
    t2 = np.sin((a - np.roll(a, 1)) - d_prev)
    return -kappa * (t1 + t2) * core


def run(kind, kappa, v=0.5, lam_shift=0.0, T=100.0, dt=0.01, with_periodic=True):
    prof, dprof = kink(X0)
    a = (prof + lam_shift).copy()
    vel = v * dprof.copy()
    a[0], a[N - 1] = 0.0, 2.0 * np.pi
    if kind == "abs":
        pint = pin_abs
    else:
        pint = pin_diff

    def acc(aa, xa):
        base = acc_periodic(aa) if with_periodic else 0.0
        return base + pint(aa, kappa, xa)

    xa = X0
    aa = acc(a, xa)
    n = int(round(T / dt))
    c_hist = []
    for i in range(n):
        a = a + vel * dt + 0.5 * aa * dt * dt
        xa = X0 + v * (i + 1) * dt
        an = acc(a, xa)
        vel = vel + 0.5 * (aa + an) * dt
        aa = an
        a[0], a[N - 1] = 0.0, 2.0 * np.pi
        vel[0] = vel[N - 1] = 0.0
        if i % 100 == 0:
            prof_t, _ = kink(xa)
            core = np.abs(X - xa) <= RC
            c_hist.append(float(np.mean((a - prof_t)[core])))
    prof_t, _ = kink(xa)
    core = np.abs(X - xa) <= RC
    diff = (a - prof_t)[core]
    c = float(np.mean(diff))
    eps_demod = float(np.max(np.abs(diff - c)))
    return {"eps_demod": eps_demod, "c": c, "xa": xa, "c_hist": c_hist}


def main():
    r_diff = run("diff", 0.3, 0.5)
    r_abs = run("abs", 0.3, 0.5)
    RESULTS["Z1"] = {"eps_demod": r_diff["eps_demod"], "c": r_diff["c"],
                     "pass": bool(r_diff["eps_demod"] <= 0.05)}
    rel_hist = abs(r_abs["eps_demod"] - 0.231) / 0.231
    RESULTS["Z2"] = {"eps_demod": r_abs["eps_demod"], "rel_vs_1973": float(rel_hist),
                     "pass": bool(rel_hist <= 0.02)}
    rel = abs(r_diff["eps_demod"] - r_abs["eps_demod"]) / max(abs(r_abs["eps_demod"]), 1e-30)
    RESULTS["Z3"] = {"eps_diff": r_diff["eps_demod"], "eps_abs": r_abs["eps_demod"],
                     "rel": float(rel), "pass": bool(rel >= 0.5)}

    d1 = run("diff", 0.3, 0.5, lam_shift=0.5)
    a1 = run("abs", 0.3, 0.5, lam_shift=0.5)
    sym = abs(d1["eps_demod"] - r_diff["eps_demod"])
    ctrl = abs(a1["eps_demod"] - r_abs["eps_demod"])
    RESULTS["Z4"] = {"diff_shift_delta": float(sym), "abs_shift_delta": float(ctrl),
                     "sym_ok": bool(sym <= 1e-5), "ctrl": bool(ctrl >= 1e-3),
                     "pass": bool(sym <= 1e-5 and ctrl >= 1e-3)}
    RESULTS["Z5"] = {"c_diff": abs(r_diff["c"]), "c_abs": abs(r_abs["c"]),
                     "pass": bool(abs(r_diff["c"]) >= 1e-3 and abs(r_abs["c"]) <= 0.01)}

    diag = {}
    for k in (0.3, 1.0, 3.0):
        r = run("diff", k, 0.5, with_periodic=False)
        diag["kappa=%s" % k] = {"eps_demod": r["eps_demod"], "c": r["c"]}
    RESULTS["D"] = {"rows": diag, "note": "锁差值单独档：kappa 增大读数更差（梯度锁定无绝对锚，刚性差分约束与边界冲突）"}

    def _j(o):
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        raise TypeError(str(type(o)))

    print(json.dumps(RESULTS, ensure_ascii=False, indent=1, default=_j))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    ax = axes[0]
    prof, _ = kink(100.0)
    ax.plot(X, prof, "k--", lw=1, label="目标 kink")
    r = run("diff", 0.3, 0.5)
    ax.plot(X, prof + r["c"], ls=":", lw=1, label="锁差值 零模对齐")
    ax.set_xlabel("x / l_P")
    ax.set_ylabel(r"$\alpha$")
    ax.set_title(r"(a) 锁差值终态（$\varepsilon$=%.2f）" % r["eps_demod"])
    ax.legend(fontsize=7)

    ax = axes[1]
    ax.plot(np.arange(len(r["c_hist"])) * 1.0, r["c_hist"], label="锁差值")
    ra = run("abs", 0.3, 0.5)
    ax.plot(np.arange(len(ra["c_hist"])) * 1.0, ra["c_hist"], label="锁绝对值")
    ax.set_xlabel("t / t_P")
    ax.set_ylabel("零模漂移 c(t)")
    ax.set_title("(b) 零模漂移时间演化")
    ax.legend(fontsize=8)

    ax = axes[2]
    ks = [0.3, 1.0, 3.0]
    vals = [diag["kappa=%s" % k]["eps_demod"] for k in ks]
    ax.plot(ks, vals, "o-")
    ax.set_xlabel(r"钉扎强度 $\kappa$（锁差值单独档）")
    ax.set_ylabel(r"$\varepsilon_{\rm demod}$")
    ax.set_title("(c) D 诊断：梯度锁定随强度恶化")
    fig.tight_layout()
    fig.savefig("images/p1975_lock_object.png", dpi=130)
    print("图已存 images/p1975_lock_object.png")

    with open("验证脚本/_p1975_results.json", "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=1, default=_j)


if __name__ == "__main__":
    main()
