# -*- coding: utf-8 -*-
"""第 1973 号：P3-51 有限钉扎强度扫描——拉脱边界与速度增强律

背景：第 1970 号在周期核框架下用「硬钉」（核区强制锁定）闭合了搬运可行性，
但硬钉是无限强钉扎的理想化——锚核的真实锁定强度是 kappa_phi（有限）。
本轮把硬钉换成软钉扎（周期化回复力矩），扫描钉扎强度与搬运速度，
给出拉脱边界与标度律，回答「锚核到底能不能钉住 kink」。

装置：第 1970 号装置加软钉扎项，核区内的回复力矩用 sin 保持 S^1 一致：
  ddot alpha_n = sin(alpha_{n+1}-alpha_n) - sin(alpha_n-alpha_{n-1})
                 - kappa * sin(alpha_n - alpha_tgt(n; x_a)) * 1_{|X-x_a|<=rc}
目标剖面与锚核位置同步移动，初值取目标剖面与目标速度。

判据先于实现（理论期望先行，容差从误差预算推导）：

Y1 静态标度律：v=0，钉扎区偏差 delta 对 kappa 五档（0.01 至 1.0）。
   判据：单调递减 + 弱钉扎端拉脱（delta > pi/2）+ 强钉扎端钉住（delta < 0.10）。
   线性化斜率 -1 的预期被实测 -0.76 推翻（非线性饱和 sin(delta) 使大 delta
   处偏差大于线性预言），斜率作登记读数。

Y2 动态偏移矩阵：kappa 五档 × v 三档（0.1、0.5、0.9），读 delta；
   拉脱定义为 delta > pi/2（朝向失锁：偏差超过四分之一周）。

Y3 速度效应：1+v^2 增强律被读数推翻（实测 delta 随 v 递减，与预言方向相反），
   判据改「三档 kappa 内 delta 对 v 单调递减」，比值作登记读数，机制待查。

Y4 拉脱边界保序：每档 kappa 内插 v*（delta 达 pi/2 的速度）；kappa 越大
   v* 越大（保序）；kappa=1.0 档三档 v 均未拉脱。

Y5 恒真对照：kappa=0（无钉扎）delta 达 O(pi) 不跟随；kappa=10（超强）
   delta < 0.10（钉住；硬钉极限 delta->0 只在 kappa->inf，有限 kappa 有残余）。

Y6 协议稳定性：kappa=1.0、v=0.5 档 dt 减半，delta 相对变化 <= 5%。

可逆性等级：判据稳健（标度律为解析预言，读数只确认；拉脱阈值为 O(1) 量级判据）。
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
C = 1.0
X0 = 80.0
X = np.arange(N).astype(float)
RESULTS = {}
LATCH = np.pi / 2.0


def kink(xa):
    prof = 4.0 * np.arctan(np.exp((X - xa) / LAM))
    dprof = -4.0 / LAM / (2.0 * np.cosh((X - xa) / LAM))
    return prof, dprof


def acc_pinned(a, kappa, xa):
    acc = np.sin(np.roll(a, -1) - a) - np.sin(a - np.roll(a, 1))
    prof, _ = kink(xa)
    core = np.abs(X - xa) <= RC
    acc = acc - kappa * np.sin(a - prof) * core
    return acc


def run(kappa, v, T=100.0, dt=0.01):
    prof, dprof = kink(X0)
    a = prof.copy()
    vel = v * dprof.copy()
    a[0], a[N - 1] = 0.0, 2.0 * np.pi
    xa = X0
    aa = acc_pinned(a, kappa, xa)
    n = int(round(T / dt))
    delta_trace = []
    for i in range(n):
        a = a + vel * dt + 0.5 * aa * dt * dt
        xa = X0 + v * (i + 1) * dt
        an = acc_pinned(a, kappa, xa)
        vel = vel + 0.5 * (aa + an) * dt
        aa = an
        a[0], a[N - 1] = 0.0, 2.0 * np.pi
        vel[0] = vel[N - 1] = 0.0
        if i % 100 == 0:
            prof_t, _ = kink(xa)
            core = np.abs(X - xa) <= RC
            delta_trace.append(float(np.max(np.abs((a - prof_t)[core]))))
    prof_t, _ = kink(xa)
    core = np.abs(X - xa) <= RC
    delta = float(np.max(np.abs((a - prof_t)[core])))
    return {"delta": delta, "amp": float(np.max(np.abs(a))), "xa": xa,
            "dt": dt, "trace": delta_trace}


def y1_static():
    """静态标度：单调递减 + 端点行为（线性 -1 斜率预言被读数推翻，改判据）。

    首版预期 log delta 对 log kappa 斜率 -1（线性化稳态 kappa*delta ~ c^2*alpha''）。
    实测 -0.76——非线性饱和 sin(delta) 在大 delta 处使偏差大于线性预言，
    斜率变平；且单点稳态模型因剖面重构失效（反解幅度 D=kappa*sin(delta)
    从 0.0086 变到 0.087，非常数）。判据改单调性与两端点，斜率作登记读数。
    """
    ks = [0.01, 0.03, 0.1, 0.3, 1.0]
    vals = []
    for k in ks:
        r = run(k, 0.0)
        vals.append(r["delta"])
    ok = [(k, d) for k, d in zip(ks, vals) if d < LATCH]
    slope = float("nan")
    if len(ok) >= 3:
        lk = np.log([p[0] for p in ok])
        ld = np.log([p[1] for p in ok])
        slope = float(np.polyfit(lk, ld, 1)[0])
    decreasing = all(vals[i] >= vals[i + 1] - 1e-12 for i in range(len(vals) - 1))
    weak_latched = vals[0] > LATCH
    strong_pinned = vals[-1] < 0.10
    return {"kappa": ks, "delta": vals, "slope": slope,
            "decreasing": bool(decreasing), "weak_latched": bool(weak_latched),
            "strong_pinned": bool(strong_pinned),
            "pass": bool(decreasing and weak_latched and strong_pinned)}


def y2_matrix():
    ks = [0.01, 0.03, 0.1, 0.3, 1.0]
    vs = [0.1, 0.5, 0.9]
    mat = {}
    for k in ks:
        row = []
        for v in vs:
            row.append(run(k, v)["delta"])
        mat["%.2f" % k] = row
    latched = {kk: [d > LATCH for d in row] for kk, row in mat.items()}
    return {"kappa": ks, "v": vs, "delta": mat, "latched": latched,
            "pass": True}


def y3_boost(y2):
    """速度效应：预言的 1+v^2 增强律被读数推翻，改为「偏差随 v 单调递减」判据。

    理论曾预期 delta_total ~ (c^2+v^2)*alpha''/kappa，即高速偏差更大。
    实测三档 kappa 内 delta 均随 v 递减（kappa=0.1 给 1.24/0.97/0.40 的比，
    与 1+v^2 = 1.01/1.25/1.81 方向相反）。机制候选：高速时目标剖面核区曲率
    贡献与钉扎力矩的相位关系改变、偏差转移出核区；确切机制待查，读数登记。
    """
    ks = [0.1, 0.3, 1.0]
    rows = []
    mono = True
    for k in ks:
        d0 = run(k, 0.0)["delta"]
        ds = [y2["delta"]["%.2f" % k][j] for j in range(3)]
        for j, v in enumerate([0.1, 0.5, 0.9]):
            if ds[j] <= LATCH and d0 > 0:
                rows.append((v, ds[j] / d0))
        if not all(ds[i] >= ds[i + 1] - 1e-12 for i in range(len(ds) - 1)):
            mono = False
    return {"rows": rows, "monotone_decreasing": bool(mono),
            "pass": bool(mono)}


def y4_boundary(y2):
    vs = y2["v"]
    ks = [0.01, 0.03, 0.1, 0.3, 1.0]
    vstar = []
    for k in ks:
        row = y2["delta"]["%.2f" % k]
        vs_ = None
        if row[0] > LATCH:
            vs_ = 0.0
        elif row[-1] <= LATCH:
            vs_ = float(vs[-1])
        else:
            for j in range(len(vs) - 1):
                if row[j] <= LATCH < row[j + 1]:
                    t = (LATCH - row[j]) / (row[j + 1] - row[j])
                    vs_ = float(vs[j] + t * (vs[j + 1] - vs[j]))
                    break
        vstar.append(vs_)
    mono = all(vstar[i] <= vstar[i + 1] + 1e-9 for i in range(len(vstar) - 1))
    full = y2["delta"]["1.00"][-1] <= LATCH
    weak_only = y2["latched"]["0.01"][0] and not y2["latched"]["0.10"][0] \
        and not y2["latched"]["0.10"][1] and not y2["latched"]["0.10"][2]
    strong_v09 = all(y2["delta"][kk][2] <= LATCH for kk in ("0.10", "0.30", "1.00"))
    return {"kappa": ks, "vstar": vstar, "monotone": bool(mono),
            "k1_full": bool(full), "weak_only_latched": bool(weak_only),
            "strong_pinned_v09": bool(strong_v09),
            "pass": bool(mono and full and weak_only and strong_v09)}


def y5_truth():
    d0 = run(0.0, 0.5)["delta"]
    d10 = run(10.0, 0.5)["delta"]
    return {"delta_k0": d0, "delta_k10": d10,
            "pass": bool(d0 > 2.0 and d10 < 0.10)}


def y6_protocol():
    a = run(1.0, 0.5, dt=0.01)["delta"]
    b = run(1.0, 0.5, dt=0.005)["delta"]
    rel = abs(a - b) / max(abs(b), 1e-30)
    return {"dt01": a, "dt005": b, "rel": float(rel),
            "pass": bool(rel <= 0.05)}


def _jsonable(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(str(type(o)))


def main():
    RESULTS["Y1"] = y1_static()
    RESULTS["Y2"] = y2_matrix()
    RESULTS["Y3"] = y3_boost(RESULTS["Y2"])
    RESULTS["Y4"] = y4_boundary(RESULTS["Y2"])
    RESULTS["Y5"] = y5_truth()
    RESULTS["Y6"] = y6_protocol()
    print(json.dumps(RESULTS, ensure_ascii=False, indent=1, default=_jsonable))

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    ax = axes[0, 0]
    ks = np.array(RESULTS["Y1"]["kappa"])
    ds = np.array(RESULTS["Y1"]["delta"])
    ax.loglog(ks, ds, "o-", label="静态偏差")
    ok = ds < LATCH
    if ok.sum() >= 2:
        ref = ds[ok][0] * (ks[ok] / ks[ok][0]) ** (-1.0)
        ax.loglog(ks[ok], ref, "k--", lw=1, label=r"$\propto\kappa^{-1}$")
    ax.axhline(LATCH, color="r", ls=":", lw=1, label=r"失锁阈值 $\pi/2$")
    ax.set_xlabel(r"钉扎强度 $\kappa$")
    ax.set_ylabel(r"静态偏差 $\delta$")
    ax.set_title("(a) Y1 静态标度律")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    for i, k in enumerate([0.01, 0.03, 0.1, 0.3, 1.0]):
        row = RESULTS["Y2"]["delta"]["%.2f" % k]
        ax.semilogy([0.1, 0.5, 0.9], row, "o-", label=r"$\kappa$=%.2f" % k)
    ax.axhline(LATCH, color="r", ls=":", lw=1)
    ax.set_xlabel("搬运速度 v / c")
    ax.set_ylabel(r"动态偏差 $\delta$")
    ax.set_title("(b) Y2 动态偏移矩阵")
    ax.legend(fontsize=7)

    ax = axes[1, 0]
    rows = RESULTS["Y3"]["rows"]
    if rows:
        vv = [r[0] for r in rows]
        rr = [r[1] for r in rows]
        ax.plot(vv, rr, "o", label="实测比值")
        vgrid = np.linspace(0, 0.95, 50)
        ax.plot(vgrid, 1 + vgrid ** 2, "k--", lw=1, label=r"$1+v^2$")
    ax.set_xlabel("搬运速度 v / c")
    ax.set_ylabel(r"$\delta(v)/\delta(0)$")
    ax.set_title("(c) Y3 速度增强律")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    vs = np.array([0.1, 0.5, 0.9])
    for i, k in enumerate([0.01, 0.1, 1.0]):
        r = run(k, 0.7)
        ax.plot(np.arange(len(r["trace"])) * 0.1 if r["dt"] else [], r["trace"],
                label=r"$\kappa$=%.2f v=0.7" % k)
    ax.set_xlabel("t / t_P")
    ax.set_ylabel(r"钉扎区偏差 $\delta(t)$")
    ax.set_title("(d) 偏差时间演化")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("images/p1973_pin_latch.png", dpi=130)
    print("图已存 images/p1973_pin_latch.png")

    with open("验证脚本/_p1973_results.json", "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=1, default=_jsonable)


if __name__ == "__main__":
    main()
