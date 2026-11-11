# -*- coding: utf-8 -*-
r"""第 1643 号判据脚本：五重法则同层判别表与三例回测。

判据表（先于实现，详见判据设计文件）：
  T1 结构对应：判定表输出集合与公理体系 §2 五行一一对应。
  T2 案例一（P4-55）：连续/离散判「性质→互补」；类型标为存在者时必须给「主从」。
  T3 案例二（第 859 号）：同通道双描述触发拦截；去掉通道检查必须误判为互补。
  T4 案例三（AB 相位）：跨通道判互补；压进同一通道必须被拦截。
  T5 规则完备性：全部输入不落入「未判定」。

判定表两步：对象类型（性质/存在者/同通道双描述）→ 按类型走五法则或两条拦截。
"""
import io
import json
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

RULES = ["互斥", "互补", "主从", "互根", "互化"]
BLOCK = "拦截:同通道双描述"
UNDECIDED = "未判定"
OUT_JSON = os.path.join("_tools", "_p1643_results.json")
OUT_FIG = os.path.join("images", "p1643_sixfold_judge.png")
os.makedirs("_tools", exist_ok=True)
os.makedirs("images", exist_ok=True)


def judge(obj, layer, channel, relation, channel_check=True):
    """两步判定。obj/layer/channel/relation 为人工标注的属性。"""
    if obj == "同通道双描述":
        if channel_check:
            return BLOCK
        return "互补"
    if obj == "性质":
        if relation == "不可同取":
            return "互斥"
        if relation == "并立缺一":
            if channel_check and channel == "同一":
                return BLOCK
            return "互补"
    elif obj == "存在者":
        if relation == "主导从属":
            if layer == "整体":
                return "主从"
            if layer == "局域":
                return "主从（局域粒主波从）"
        if relation == "互为条件":
            return "互根"
        if relation == "条件转化":
            return "互化"
    return UNDECIDED


def report(tag, detail, ok):
    print(f"[{'PASS' if ok else 'FAIL'}] {tag} {detail}")
    return ok


results = {}
ok_all = True

# T1 结构对应：五个法则各给一个规范输入
canon = [
    ("互斥", dict(obj="性质", layer="整体", channel="跨通道", relation="不可同取")),
    ("互补", dict(obj="性质", layer="整体", channel="跨通道", relation="并立缺一")),
    ("主从", dict(obj="存在者", layer="整体", channel="跨通道", relation="主导从属")),
    ("互根", dict(obj="存在者", layer="整体", channel="跨通道", relation="互为条件")),
    ("互化", dict(obj="存在者", layer="整体", channel="跨通道", relation="条件转化")),
]
t1_out = {name: judge(**kw) for name, kw in canon}
T1 = set(t1_out.values()) == set(RULES) and len(t1_out) == 5
results["canonical"] = t1_out
ok_all &= report("T1", f"输出集合={sorted(set(t1_out.values()))}", T1)

# T2 案例一（P4-55）
case1_right = dict(obj="性质", layer="整体", channel="跨通道", relation="并立缺一")
case1_wrong = dict(obj="存在者", layer="整体", channel="跨通道", relation="主导从属")
r1_right = judge(**case1_right)
r1_wrong = judge(**case1_wrong)
T2 = r1_right == "互补" and r1_wrong == "主从"
results["case1"] = {"right": r1_right, "wrong": r1_wrong}
ok_all &= report("T2", f"正确读法={r1_right}（期望互补）；错标存在者={r1_wrong}（期望主从）", T2)

# T3 案例二（第 859 号）
case2 = dict(obj="同通道双描述", layer="整体", channel="同一", relation="并立缺一")
r2_with = judge(**case2, channel_check=True)
r2_without = judge(**case2, channel_check=False)
r2_cross = judge(obj="性质", layer="整体", channel="跨通道", relation="并立缺一")
T3 = r2_with == BLOCK and r2_without == "互补" and r2_cross == "互补"
results["case2"] = {"with_check": r2_with, "without_check": r2_without, "cross_channel": r2_cross}
ok_all &= report("T3", f"带检查={r2_with}（期望拦截）；删检查={r2_without}（期望误判互补）；跨通对照={r2_cross}", T3)

# T4 案例三（AB 相位）
case3 = dict(obj="性质", layer="整体", channel="跨通道", relation="并立缺一")
case3_same = dict(obj="性质", layer="整体", channel="同一", relation="并立缺一")
r3 = judge(**case3)
r3_same = judge(**case3_same)
T4 = r3 == "互补" and r3_same == BLOCK
results["case3"] = {"cross_channel": r3, "same_channel": r3_same}
ok_all &= report("T4", f"跨通道={r3}（期望互补）；压同一通道={r3_same}（期望拦截）", T4)

# T5 规则完备性
all_inputs = [dict(obj="性质", layer="整体", channel="跨通道", relation="不可同取"),
              dict(obj="性质", layer="整体", channel="跨通道", relation="并立缺一"),
              dict(obj="存在者", layer="整体", channel="跨通道", relation="主导从属"),
              dict(obj="存在者", layer="局域", channel="跨通道", relation="主导从属"),
              dict(obj="存在者", layer="整体", channel="跨通道", relation="互为条件"),
              dict(obj="存在者", layer="整体", channel="跨通道", relation="条件转化"),
              case1_right, case1_wrong, case2, case3, case3_same]
outs = [judge(**kw) for kw in all_inputs]
T5 = all(o != UNDECIDED for o in outs)
results["all_outputs"] = outs
ok_all &= report("T5", f"未判定计数={outs.count(UNDECIDED)}", T5)

results["T"] = {"T1": bool(T1), "T2": bool(T2), "T3": bool(T3), "T4": bool(T4), "T5": bool(T5)}
results["n_pass"] = int(sum(results["T"].values()))
results["n_total"] = 5
print(f"判据 {results['n_pass']}/{results['n_total']}")

# 判定表示意图
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
fig, ax = plt.subplots(figsize=(12.5, 6.2))
ax.set_xlim(0, 12.5)
ax.set_ylim(0, 6.2)
ax.axis("off")


def box(x, y, w, h, text, color="#eef2f7", edge="#4a6fa5", fs=10):
    ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=color, edgecolor=edge, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


box(4.4, 5.25, 3.7, 0.65, "两侧陈述（人工标注四属性）", "#dbe7f5", fs=11)
box(4.4, 4.0, 3.7, 0.65, "第一步：对象是性质还是存在者？", "#dbe7f5", fs=11)
box(0.4, 2.55, 2.6, 0.65, "性质（波性/粒性本身）", "#f4e7c8", fs=10)
box(5.0, 2.55, 2.6, 0.65, "存在者（主导形态可切换）", "#f4e7c8", fs=10)
box(9.3, 2.55, 2.7, 0.65, "同一通道内两种描述", "#f0d6d6", fs=10)
box(0.4, 1.15, 2.6, 0.65, "不可同取 → 互斥", "#e8f3e8", fs=10)
box(0.4, 0.3, 2.6, 0.65, "并立缺一 → 互补", "#e8f3e8", fs=10)
box(5.0, 1.6, 2.6, 0.65, "主导从属 → 主从\n（整体层；局域为粒主波从）", "#e8f3e8", fs=9)
box(5.0, 0.8, 2.6, 0.6, "互为条件 → 互根", "#e8f3e8", fs=10)
box(5.0, 0.1, 2.6, 0.5, "条件转化 → 互化", "#e8f3e8", fs=10)
box(9.3, 1.45, 2.7, 0.9, "拦截：同通道双描述\n不判互补、不构成两条独立信息", "#fbeded", fs=9)
box(9.3, 0.2, 2.7, 0.75, "拦截：层面错位\n主从未标层或局域当整体", "#fbeded", fs=9)
for (x1, y1, x2, y2) in [
    (6.25, 5.25, 6.25, 4.65), (6.25, 4.0, 1.7, 3.2), (6.25, 4.0, 6.3, 3.2),
    (6.25, 4.0, 10.65, 3.2), (1.7, 2.55, 1.7, 1.8), (6.3, 2.55, 6.3, 2.25),
    (10.65, 2.55, 10.65, 2.35), (7.6, 2.55, 10.4, 1.95),
]:
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color="#555555", lw=1.2))
ax.text(0.15, 5.9, "五重法则两步判定表（第 1643 号）", fontsize=13, weight="bold")
fig.tight_layout()
fig.savefig(OUT_FIG, dpi=160)
print(f"图已保存：{OUT_FIG}")

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2, default=str)
