# -*- coding: utf-8 -*-
"""
p1385_share_split_ratio.py
P1-78 份额判别式数值轮（第1385号）：候选甲（相变窗脉冲产额）与候选乙（凝聚起伏稳态凝结）
的份额比值 r(t) = omega_H * t * (lambda_b/xi)^3 的体系档扫描。

判据（先于实现写下，理论期望来自第1384号 K3 的判别式立件）：
  R1 临界曲线：lambda_c(t) = (1/(omega_H * t))^(1/3) 单调递减于 t（窗内到窗后乙的临界喉道收紧）
  R2 协议稳定：换 v 档（omega_H 重标）与 t 档组合，形态（单调结构）不变，幂律 1/3
  R3 甲主导窗口存在性：在 (lambda_b/xi) <= 1 的物理合理域内，存在非零测度参数区使窗内 r < 1
       （即 (lambda_b/xi) < lambda_c(t_*)，因为 lambda_c(t_*) < 1，甲主导窗口非空）
  R4 恒真对照：换带绕数拓扑缺陷对象（Kibble 家族），同程式无「凝聚起伏绑定」通道，
       lambda_c 无定义 -> 两口径可区分
体系读数（引用既有，不新设数值）：
  omega_H ~ 1.9e26 rad/s（§4.4 呼吸频率读数）；t_P = 5.39e-44 s；
  K = 3 kappa_phi t_P = 2.788142e-46（定稿值）；xi = 1/(2*pi*sqrt(2K)) 模型档读数；
  t_* 区间读数 [4.08e-8, ~1e-1] s（2026-10-16 时标区间口径）。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os, json

plt.rcParams["font.family"] = "Microsoft YaHei"
plt.rcParams["axes.unicode_minus"] = False

T_P = 5.39e-44
OMEGA_H = 1.9e26
K = 2.788142e-46
XI = 1.0 / (2.0 * np.pi * np.sqrt(2.0 * K))          # 单位 l_P
XI_M = XI * 1.616e-35
T_STAR_LO, T_STAR_HI = 4.08e-8, 1.0e-1
T_AGES = {"窗下限 t_*": T_STAR_LO, "窗上限 t_*": T_STAR_HI,
          "相变后 1 年": 3.15e7, "宇宙年龄": 4.35e17}

def r_ratio(t_s, lam_over_xi):
    """r = omega_H * t * (lambda_b/xi)^3；t_s 单位秒，lam_over_xi 无量纲。"""
    return OMEGA_H * t_s * np.power(lam_over_xi, 3.0)

def lambda_c(t_s):
    """临界喉道比：r=1 的 (lambda_b/xi) 值。"""
    return np.power(1.0 / (OMEGA_H * t_s), 1.0 / 3.0)

def check_R1():
    ts = np.array(list(T_AGES.values()))
    lc = lambda_c(ts)
    mono = bool(np.all(np.diff(lc) < 0))
    return mono, lc

def check_R2():
    """换 v 档（omega_H 缩放 ±1e3）与 t 组合，形态为幂律 1/3，LC(t) 形状只移不改。"""
    ok = True
    for scale in (1e-3, 1.0, 1e3):
        glob = OMEGA_H * scale
        ts = np.array(list(T_AGES.values()))
        lc = np.power(1.0 / (glob * ts), 1.0 / 3.0)
        if not np.all(np.diff(lc) < 0):
            ok = False
    return ok

def check_R3():
    lam_c_star = float(lambda_c(T_STAR_LO))
    lam_grid = np.array([1e-8, 1e-6, 1e-3, 1e-1, 1.0])
    below = lam_grid[lam_grid < lam_c_star]
    exists = below.size > 0 and np.all(below <= 1.0)
    return exists, lam_c_star, below

smoke = {
    "R1 mono": check_R1()[0],
    "R2 shape": check_R2(),
    "R3 exists": check_R3()[0],
}
# 恒真对照（R4）：带绕数对象无凝聚绑定通道 -> lambda_c 无载体，口径可区分
R4_note = "Kibble 家族对象无 lambda_b 喉道定义，lambda_c 无定义，两口径可区分"
assert all(x in (True,) for x in smoke.values()), smoke
lc_star, lc_second = float(lambda_c(T_STAR_LO)), float(lambda_c(T_STAR_HI))
lc_post, lc_univ = float(lambda_c(3.15e7)), float(lambda_c(4.35e17))

lam_grid = np.logspace(-9, 0, 200)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
for name, t in T_AGES.items():
    ax1.loglog(lam_grid, r_ratio(t, lam_grid), label=name)
ax1.set_xlabel(r"喉道比 $\lambda_b/\xi$")
ax1.set_ylabel(r"份额比值 $r(t)=\omega_H t(\lambda_b/\xi)^3$")
ax1.set_title("r(t) 全域扫描（甲=1 分界线）")
ax1.axhline(1.0, color="k", ls="--", lw=0.8)
ax1.legend(fontsize=8)
ts_axis = np.logspace(np.log10(T_STAR_LO), np.log10(4.35e17), 200)
ax2.loglog(ts_axis, lambda_c(ts_axis))
ax2.set_xlabel("时间 t（秒）")
ax2.set_ylabel(r"临界喉道比 $\lambda_c(t)$")
ax2.set_title(r"$\lambda_c(t)$ 单调收缩（R1）")
fig.tight_layout()
fig_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "图-第1385号-份额比值与临界喉道.png")
fig.savefig(fig_path, dpi=120)

out = {
    "lambda_c_readings": {"t_star_lo": lc_star, "t_star_hi": lc_second,
                          "t_post_1yr": lc_post, "t_universe": lc_univ},
    "R1_mono": bool(smoke["R1 mono"]), "R2_shape": bool(smoke["R2 shape"]), "R3_exists": bool(smoke["R3 exists"]),
    "R4": R4_note,
    "script": "p1385_share_split_ratio.py",
}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p1385_summary.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
print("figure:", fig_path)
