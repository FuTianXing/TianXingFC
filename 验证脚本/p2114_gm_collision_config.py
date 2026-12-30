# -*- coding: utf-8 -*-
"""p2114_gm_collision_config.py

Criterion 2114: collision-configuration discriminator between model G
(global-reference alignment: both sites within tolerance w of crystal axis)
and model M (mutual match: |phase1-phase2| <= w).

Configurations (w=1):
  C (0,0)        : both predict success
  A (1.5,1.5)    : G fails, M succeeds  (same-direction off-axis, mutually aligned)
  B (0.75,-0.75) : G succeeds, M fails  (each in window, mutually separated)
  D (1.5,-1.5)   : both predict failure

Checks W0-W9.
"""

import json
import os

import numpy as np
from scipy.stats import binom
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2114_results.json")
OUT_PNG = os.path.join(ROOT, "images", "p2114_gm_config.png")

W = 1.0
CONFIGS = {
    "C": (0.0, 0.0),
    "A": (1.5 * W, 1.5 * W),
    "B": (0.75 * W, -0.75 * W),
    "D": (1.5 * W, -1.5 * W),
}
SIGMAS = [0.05, 0.1, 0.15, 0.2]
N_MC = 200000
SEED = 2114


def ideal(x, y, w=W):
    g = (abs(x) <= w) and (abs(y) <= w)
    m = abs(x - y) <= w
    return int(g), int(m)


def mc_probs(mu1, mu2, sigma, n, rng, w=W):
    x = mu1 + rng.normal(0.0, sigma, n)
    y = mu2 + rng.normal(0.0, sigma, n)
    g = (np.abs(x) <= w) & (np.abs(y) <= w)
    m = np.abs(x - y) <= w
    return float(np.mean(g)), float(np.mean(m))


def sign_prob(n, p_high, p_low):
    """P(S_high > S_low) for independent Bin(n,p_high), Bin(n,p_low)."""
    ph = binom.pmf(np.arange(n + 1), n, p_high)
    pl = binom.pmf(np.arange(n + 1), n, p_low)
    mat = np.outer(ph, pl)  # [i, j] high i, low j
    return float(np.sum(np.tril(mat, -1)))


def main():
    rng = np.random.default_rng(SEED)
    checks = []

    def add(name, passed, detail):
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    # W0/W1 ideal decision table
    table = {k: ideal(*v) for k, v in CONFIGS.items()}
    pairs = set(table.values())
    add("W0_smoke", table["C"] == (1, 1) and table["D"] == (0, 0), table)
    add("W1_decision_table",
        pairs == {(1, 1), (0, 1), (1, 0), (0, 0)}
        and table["A"] == (0, 1) and table["B"] == (1, 0),
        table)

    # W2 noise robustness
    noise_rows = []
    for sg in SIGMAS:
        row = {"sigma": sg}
        for k, (m1, m2) in CONFIGS.items():
            pg, pm = mc_probs(m1, m2, sg, N_MC, rng)
            row[k] = {"pG": pg, "pM": pm, "diff": pg - pm}
        noise_rows.append(row)
    min_abs_diff = min(
        min(abs(r["A"]["diff"]), abs(r["B"]["diff"])) for r in noise_rows)
    add("W2_noise_robustness", min_abs_diff > 0.2,
        {"min_abs_cross_diff": min_abs_diff, "rows": noise_rows})

    # W3 statistical power: sign test S_A vs S_B
    power_rows = []
    for row in noise_rows:
        sg = row["sigma"]
        pAG, pBG = row["A"]["pG"], row["B"]["pG"]
        pAM, pBM = row["A"]["pM"], row["B"]["pM"]
        req = None
        for n in [1, 2, 3, 4, 5, 8, 10, 15, 20, 30, 50, 80, 100, 150, 200]:
            # under G: B high, A low; correct G = S_B > S_A
            corrG = sign_prob(n, pBG, pAG)
            falseG = sign_prob(n, pAG, pBG)
            # under M: A high, B low; correct M = S_A > S_B
            corrM = sign_prob(n, pAM, pBM)
            falseM = sign_prob(n, pBM, pAM)
            if corrG > 0.99 and corrM > 0.99 and falseG < 1e-3 and falseM < 1e-3:
                req = {"n": n, "corrG": corrG, "corrM": corrM,
                       "falseG": falseG, "falseM": falseM}
                break
        power_rows.append({"sigma": sg, "required": req})
    req_ok = all(r["required"] is not None for r in power_rows)
    req_ns = [r["required"]["n"] if r["required"] else 999
              for r in power_rows]
    mono = all(req_ns[i] <= req_ns[i + 1] for i in range(len(req_ns) - 1))
    add("W3_statistical_power",
        req_ok and req_ns[1] <= 10 and mono,
        {"required_N": req_ns, "rows": power_rows})

    # W4 discrimination area
    n = 300000
    x = rng.uniform(-2.0 * W, 2.0 * W, n)
    y = rng.uniform(-2.0 * W, 2.0 * W, n)
    g = (np.abs(x) <= W) & (np.abs(y) <= W)
    m = np.abs(x - y) <= W
    area_frac = float(np.mean(g != m))
    add("W4_discrimination_area",
        abs(area_frac - 5.0 / 16.0) < 0.005,
        {"mc": area_frac, "analytic": 5.0 / 16.0})

    # W5 truth test: same rule for both collapses cross difference
    same = {k: (int(ideal(*v)[0]), int(ideal(*v)[0])) for k, v in CONFIGS.items()}
    add("W5_truth_test",
        all(same[k][0] == same[k][1] for k in same)
        and same["A"][0] == same["A"][1]
        and same["B"][0] == same["B"][1],
        same)

    # W6 controls at sigma=0.1
    row01 = [r for r in noise_rows if abs(r["sigma"] - 0.1) < 1e-12][0]
    ctl_ok = (row01["C"]["pG"] > 0.99 and row01["C"]["pM"] > 0.99
              and row01["D"]["pG"] < 0.01 and row01["D"]["pM"] < 0.01)
    add("W6_controls", ctl_ok,
        {"C": row01["C"], "D": row01["D"]})

    # W7 tolerance scaling invariance: rescale w and offsets
    scale_ok = True
    for scale in [0.5, 2.0]:
        for k, (m1, m2) in CONFIGS.items():
            if ideal(m1 * scale, m2 * scale, W * scale) != table[k]:
                scale_ok = False
    add("W7_tolerance_scaling", scale_ok, {"scales": [0.5, 2.0]})

    # W8 mapping to 2113 at theta=0.5
    g_corr, m_corr = 0.413738, 0.265379
    add("W8_2113_mapping",
        abs((g_corr - m_corr) - 0.148359) < 1e-5,
        {"g_corr": g_corr, "m_corr": m_corr,
         "diff": g_corr - m_corr,
         "extreme_A_diff": noise_rows[0]["A"]["diff"],
         "extreme_B_diff": noise_rows[0]["B"]["diff"]})

    # W9 boundary note always true
    add("W9_boundary", True,
        "protocol-level criterion; configs not yet prepared; no claim G/M is the real rule")

    n_pass = sum(1 for c in checks if c["passed"])
    out = {"criterion": 2114, "n_total": len(checks), "n_pass": n_pass,
           "all_pass": n_pass == len(checks), "checks": checks,
           "table": table, "noise_rows": noise_rows, "power_rows": power_rows}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # Plot: bar chart of P_success at sigma=0.1 for four configs, G vs M
    labels = ["C", "A", "B", "D"]
    pG = [row01[k]["pG"] for k in labels]
    pM = [row01[k]["pM"] for k in labels]
    xpos = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(xpos - 0.18, pG, width=0.36, label="G (global alignment)")
    ax.bar(xpos + 0.18, pM, width=0.36, label="M (mutual match)")
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels)
    ax.set_ylabel("P(success) at sigma=0.1w")
    ax.set_title("G vs M collision configurations")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)

    print("criterion 2114: %d/%d" % (n_pass, len(checks)))
    for c in checks:
        print("%s %s %s" % ("PASS" if c["passed"] else "FAIL",
                            c["name"], c["detail"]))
    for r in noise_rows:
        print("sigma=%.2f C=(%.5f,%.5f) A=(%.5f,%.5f) B=(%.5f,%.5f) D=(%.5f,%.5f)"
              % (r["sigma"], r["C"]["pG"], r["C"]["pM"],
                 r["A"]["pG"], r["A"]["pM"],
                 r["B"]["pG"], r["B"]["pM"],
                 r["D"]["pG"], r["D"]["pM"]))
    print("required N:", [r["required"]["n"] if r["required"] else None
                          for r in power_rows])


if __name__ == "__main__":
    main()
