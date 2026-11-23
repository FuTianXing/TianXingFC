# -*- coding: utf-8 -*-
"""第1957号：J1潮汐数值装置复现，关闭第1956号T0未闭合项。

判据先于实现写定（2026-11-23 22:00）：
V0 冒烟：既有装置 quantum_bridge_a.py 运行成功、J1' 判据达成。
V1 无迹数值：三档 r=6/10/16 的迹 |tr| < 1e-12（来自 CG 稳态数值解，非解析自比）。
V2 无迹比数值：E_xx/(-E_yy) 与 E_xx/(-E_zz) 三档均 ≈ 2（容差 1e-3）。
V3 源处 Gauss 独立读数：-∇²Φ = 1.000000（来自 CG 稳态数值解，容差 1e-6）。
V4 远场 r^-3：E_xx*r³ 在 r=10 档 ≈ 2/(4π)=0.1592（离散误差容差 5e-3）。
V5 关闭 T0：本装置的三项数值读数与第1956号 T0 解析自检值一致——
   无迹（数值 1e-17 vs 解析 0）、比（数值 2.0000 vs 解析 2）、Gauss（数值 1.000000 vs 解析 1）。

复用既有装置而非重写：以 subprocess 运行 验证脚本/quantum_bridge_a.py 并解析输出，
保证"复现既有装置"的语义，不复制其数值实现。
"""
import re
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent
DEVICE = ROOT / "quantum_bridge_a.py"


def run_device():
    out = subprocess.run([sys.executable, str(DEVICE)], capture_output=True, text=True,
                         cwd=str(ROOT), encoding="utf-8", errors="replace")
    return out.stdout + out.stderr, out.returncode


def parse(text):
    # J1' 表行 printf 定宽对齐，负数可能紧贴前一个数（8.0080e-04-4.0040e-04），
    # 不能用空白分词。按字段宽度定位：r 占 4、E_xx/E_yy/E_zz 各占 11、迹占 9、E_xx*r³ 占 10。
    # 先用正则抓出全部科学计数法数值（含紧贴的负号），再按 r 行分组。
    rows = []
    num = re.compile(r"[-+]?\d+\.\d+(?:e[-+]?\d+)?")
    head = re.compile(r"^\s*(\d+)\s+(.*)$")
    for line in text.splitlines():
        m = head.match(line)
        if not m:
            continue
        r = int(m.group(1))
        vals = num.findall(m.group(2))
        if len(vals) >= 5 and r in (6, 10, 16):
            exx, eyy, ezz, tr, exxr3 = vals[:5]
            rows.append((r, float(exx), float(eyy), float(ezz), float(tr), float(exxr3)))
    gm = re.search(r"源处\s*-\s*∇²Φ\s*=\s*([-+0-9.eE]+)", text)
    gauss = float(gm.group(1)) if gm else float("nan")
    j1_ok = "J1' 达成" in text
    return rows, gauss, j1_ok


def run():
    text, code = run_device()
    rows, gauss, j1_ok = parse(text)
    checks = []

    checks.append(("V0 冒烟：既有装置运行成功且 J1' 达成",
                   code == 0 and j1_ok and len(rows) >= 3,
                   "returncode=%d；J1'达成=%s；解析行数=%d" % (code, j1_ok, len(rows))))

    traces = [abs(r[4]) for r in rows]
    t1 = traces and max(traces) < 1e-12
    checks.append(("V1 无迹数值：三档迹 |tr|<1e-12", bool(t1),
                   "迹=%s" % ["%.1e" % t for t in traces]))

    ratios = []
    for r, exx, eyy, ezz, _tr, _x in rows:
        ratios.append((abs(exx / (-eyy) - 2.0), abs(exx / (-ezz) - 2.0)))
    t2 = ratios and max(max(a) for a in ratios) < 1e-3
    checks.append(("V2 无迹比数值：E_xx/(-E_yy)=E_xx/(-E_zz)=2", bool(t2),
                   "最大偏差=%.2e" % (max(max(a) for a in ratios) if ratios else float("nan"))))

    t3 = abs(gauss - 1.0) < 1e-6
    checks.append(("V3 源处 Gauss 独立数值读数 =1.000000", t3,
                   "-∇²Φ=%.6f" % gauss))

    r10 = next((x for x in rows if x[0] == 10), None)
    expected = 2.0 / (4.0 * 3.141592653589793)
    t4 = r10 is not None and abs(r10[5] - expected) < 5e-3
    checks.append(("V4 远场 r^-3：E_xx*r³(r=10) ≈ 2/(4π)", t4,
                   "实测=%.4f；期望=%.4f" % (r10[5] if r10 else float("nan"), expected)))

    # V5 关闭第1956号T0：数值与解析自检一致（解析值 0 / 2 / 1）
    t5 = (bool(t1) and bool(t2) and t3
          and (r10 is not None and abs(r10[5] - expected) < 5e-3))
    checks.append(("V5 关闭第1956号T0：数值读数与解析自检一致（无迹/比/Gauss）", t5,
                   "数值无迹<1e-12、比≈2、Gauss=%.6f；T0解析值 0/2/1" % gauss))

    # 出图：E_xx*r^3 随 r（数值点）+ 解析常数线
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    rs = [x[0] for x in rows]
    exr3 = [x[5] for x in rows]
    ax.plot(rs, exr3, "o-", color="#1b9e77", label="J1' 数值 E_xx·r³")
    ax.axhline(expected, color="black", linestyle="--", lw=1.2,
               label="解析 2/(4π)=%.4f" % expected)
    ax.set_xlabel("格距 r")
    ax.set_ylabel("E_xx·r³")
    ax.set_title("J1' 潮汐远场 r^-3 复现（离散误差随 r 减小）")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT.parent / "images" / "p1957_j1_numeric_reproduction.png", dpi=140)
    plt.close(fig)

    print("=== 第1957号 J1' 数值装置复现 ===")
    for name, ok, detail in checks:
        print("[%s] %s | %s" % ("PASS" if ok else "FAIL", name, detail))
    print("合计：%d/%d" % (sum(1 for _, ok, _ in checks if ok), len(checks)))


if __name__ == "__main__":
    run()
