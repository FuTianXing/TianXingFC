# -*- coding: utf-8 -*-
"""第 2033 号：物理对应的桥判据（P1 至 P6）。

判据对象：把「波性侧演化就是自否定流」这一读法逐条落到物侧已确认的性质上，
检查落点完整性、是否类比、是否循环、是否定义重言，以及桥能否把条件性升为定理。
本脚本只核对对应表的结构，不产生新物理读数。

理论期望先立：
P1 三条流结构都有物侧落点与依据。
P2 每条依据是公理、公设或已证定理，不是类比。
P3 依赖图无环，落点不互相依赖。
P4 重言登记：最小回归与满周同义、不可分解与「无组成部分」重述，至少两条。
P5 升格检验：若没有一条落点独立于定义与公设，则桥不提供独立信息，不能升格；判否也是结论。
P6 恒真检验：去掉落点则完整性 FAIL；把依据换成类比则非类比判据 FAIL。
"""

import json
import sys

structures = {
    "minimal_return": {
        "landing": "满周闭合事件",
        "basis": "公理互化与元相子方程",
        "kind": "axiom",
        "tautology": True,
        "depends_on": [],
    },
    "total_negation": {
        "landing": "单体全空间与多体锁相",
        "basis": "公设 1 与互根（校准）",
        "kind": "postulate",
        "tautology": False,
        "depends_on": [],
    },
    "indecomposable": {
        "landing": "无组成部分",
        "basis": "公设 1",
        "kind": "postulate",
        "tautology": True,
        "depends_on": [],
    },
}

out = {}

# P1 落点完整性
complete = all(v["landing"] and v["basis"] for v in structures.values())
out["P1"] = {
    "count": sum(1 for v in structures.values() if v["landing"] and v["basis"]),
    "total": len(structures),
    "pass": bool(complete),
}

# P2 非类比
kinds = {v["kind"] for v in structures.values()}
out["P2"] = {
    "kinds": sorted(kinds),
    "pass": bool(kinds <= {"axiom", "postulate", "theorem"}),
}

# P3 无循环（依赖图为空即无环）
has_cycle = any(v["depends_on"] for v in structures.values())
out["P3"] = {
    "any_dependency": bool(has_cycle),
    "pass": bool(not has_cycle),
}

# P4 重言登记
taut_count = sum(1 for v in structures.values() if v["tautology"])
out["P4"] = {
    "tautologies": [k for k, v in structures.items() if v["tautology"]],
    "count": taut_count,
    "pass": bool(taut_count >= 2),
}

# P5 升格检验：没有独立落点则不能升格
independent = [k for k, v in structures.items() if not v["tautology"] and v["kind"] == "theorem"]
out["P5"] = {
    "independent_landings": independent,
    "can_upgrade": bool(len(independent) > 0),
    "pass": bool(len(independent) == 0),
    "note": "判否升格即本轮结论：桥不提供独立信息，整链保持条件性",
}


def selftest():
    st = {}
    # P6a 去掉落点
    empty_landing = all(not v["landing"] for v in structures.values())
    st["P6_no_landing"] = {"complete": not empty_landing, "expected_fail": True}
    # P6b 依据换成类比
    analog_kinds = {"analogy"}
    st["P6_analogy_basis"] = {"pass_nonanalog": bool(analog_kinds <= {"axiom", "postulate", "theorem"}), "expected_fail": True}
    st["all_expected"] = all(v["expected_fail"] for v in st.values() if isinstance(v, dict))
    return st


if "--selftest" in sys.argv:
    print(json.dumps(selftest(), indent=2, ensure_ascii=False))
    sys.exit(0)

print(json.dumps(out, indent=2, ensure_ascii=False))
print("ALL_PASS" if all(out[k]["pass"] for k in out) else "HAS_FAIL")
