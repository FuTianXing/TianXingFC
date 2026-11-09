"""第1479号：代单态质量-份额参数空间的可视化

理论期望（先立后算）：
1. f_neu = rho_DM * xi^3 / (m_bound * N_refresh)（第1393号反解式）
2. m_bound = y_DM * v / sqrt2（主式，v=246 GeV）
3. 双对数平面 f_neu(m) 为斜率 -1 的直线（两档 N 平行）
4. 微扰界 y=1 -> m_bound = 174.1 GeV；y_e 参照 -> m_bound = m_e = 0.511 MeV
5. 六格表（第1468号）三点须复现：y=1e-6/1e-3/1 -> f=3.87e-50..1.58e-62
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- 常数（第1393、1468号登记值）----
RHO_DM = 1.042e-27      # kg/m^3
XI = 1.089e-13          # m
V = 246.0               # GeV
GEV_KG = 1.7827e-27     # kg per GeV
ME = 0.510999e-3        # GeV
N_LO = 1.12e14
N_HI = 2.75e20

def m_bound(y):
    return y * V / np.sqrt(2.0)

def f_neu(m_gev, N):
    return RHO_DM * XI**3 / (m_gev * GEV_KG * N)

# ---- V1: 斜率 -1 ----
ys = np.logspace(-8, 0, 400)
m = m_bound(ys)
f_lo = f_neu(m, N_LO)
f_hi = f_neu(m, N_HI)
s_lo = float(np.polyfit(np.log10(m), np.log10(f_lo), 1)[0])
s_hi = float(np.polyfit(np.log10(m), np.log10(f_hi), 1)[0])
assert abs(s_lo + 1) < 1e-9, s_lo
assert abs(s_hi + 1) < 1e-9, s_hi

# ---- V2: 六格表复现 ----
grid = {}
for y in (1e-6, 1e-3, 1.0):
    grid[f"{y:.0e}"] = {
        "m_GeV": float(m_bound(y)),
        "f_lo": float(f_neu(m_bound(y), N_LO)),
        "f_hi": float(f_neu(m_bound(y), N_HI)),
    }
ref = {"1e-06": 3.87e-50, "1e-03": 3.87e-53, "1e+00": 3.87e-56}
for k, v in ref.items():
    assert abs(grid[k]["f_lo"] / v - 1) < 0.02, (k, grid[k]["f_lo"], v)

# ---- V3: 边界位置 ----
m_pl = float(m_bound(1.0))
m_e = float(m_bound(2.938e-6))
assert abs(m_pl - 174.1) / 174.1 < 1e-3
assert abs(m_e - ME) / ME < 1e-2

# ---- 出图 ----
plt.rcParams["font.family"] = "Microsoft YaHei"
plt.rcParams["axes.unicode_minus"] = False
fig, ax = plt.subplots(figsize=(9.2, 6.4))
ax.loglog(m, f_lo, lw=2.2, color="#1f4e79", label=f"$N_{{\\rm refresh}}=1.12\\times10^{{14}}$（窗下限档）")
ax.loglog(m, f_hi, lw=2.2, color="#c0504d", label=f"$N_{{\\rm refresh}}=2.75\\times10^{{20}}$（窗上限档）")

# 六格点
for y in (1e-6, 1e-3, 1.0):
    ax.plot(m_bound(y), f_neu(m_bound(y), N_LO), "o", ms=5, color="#1f4e79")
    ax.plot(m_bound(y), f_neu(m_bound(y), N_HI), "o", ms=5, color="#c0504d")

# 边界与参照
ax.axvline(ME, ls="--", lw=1.0, color="gray")
ax.text(ME * 1.25, 1e-40, "参照：$y=y_e$\n$m=0.511$ MeV", fontsize=9, color="gray", va="top")
ax.axvspan(m_pl, 1e3, color="0.93", alpha=0.6)
ax.text(m_pl * 1.5, 1e-20, "非微扰区 $y>1$", fontsize=9, color="0.4")
ax.axvline(m_pl, ls="--", lw=1.0, color="#7f6000")
ax.text(m_pl * 0.75, 1e-40, "微扰界 $y=1$\n$m=174$ GeV", fontsize=9, color="#7f6000", ha="right", va="top")

# 物理失效区 f>1
ax.axhspan(1.0, 1e10, color="0.85", alpha=0.6)
ax.text(1e-8, 3.0, "$f_{\\rm neu}>1$：份额物理失效", fontsize=9, color="0.35")

ax.set_xlim(1e-9, 1e3)
ax.set_ylim(1e-66, 1e2)
ax.set_xlabel("$m_{\\rm bound}=y_{\\rm DM}v/\\sqrt{2}$（GeV）")
ax.set_ylabel("$f_{\\rm neu}=\\rho_{DM}\\xi^3/(m_{\\rm bound}N_{\\rm refresh})$")
ax.set_title("代单态质量-份额参数空间（第1479号）：丰度线、微扰界与六格点")
ax.grid(True, which="both", ls=":", lw=0.5, alpha=0.5)
ax.legend(loc="upper right", fontsize=9)
fig.tight_layout()
out_png = "验证脚本/图-第1479号-代单态质量份额参数空间.png"
fig.savefig(out_png, dpi=160)
print("saved", out_png)

summary = {
    "slope_N_lo": s_lo,
    "slope_N_hi": s_hi,
    "m_perturbative_GeV": m_pl,
    "m_at_ye_GeV": m_e,
    "grid": grid,
    "note": "f_neu(m) 双对数斜率 -1；两档 N 平行；f>1 区物理失效",
}
json.dump(summary, open("验证脚本/_p1479_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(summary, ensure_ascii=False, indent=1))
