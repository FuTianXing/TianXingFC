# -*- coding: utf-8 -*-
"""判据号引用体检：核对 wiki 词条里的「第 N 号」是否指得实。

死链检查管的是 [[ ]]，纯文本的「第 N 号」它看不见——写错一位、指到占位行、
指到一个不存在的号，都能一路过关。本脚本补这一层。

判定口径三条：
1. 号必须在账本最大号以内，且能在 `验证脚本/README.md` 的正式行或某个文档
   文件名（验证脚本/内部草稿/归档/理论攻坚/冲突诊断/评审报告）里找到落点；
2. 落点不得是占位行（`- **N.** 占位：…`），占位行没有判据交付；
3. 带字母后缀的正式行（`**1247b.**`）是撞号后的另一个号，不占本位。

用法：`python .githooks/check_cite_numbers.py`（默认扫 wiki/*.md，不含 README）
      `python .githooks/check_cite_numbers.py --files a.md b.md`
      `python .githooks/check_cite_numbers.py --all`（全库，跳过 .git、_tools、归档）
      `python .githooks/check_cite_numbers.py --superseded [--all]`
          （查谁还在引用被后续轮次更正的旧号；默认扫 wiki）
退出码 0 无问题，1 有问题。本脚本不挂 pre-commit：判据号到处在写，跨文档核对
不适合阻断提交，做人工巡检用。
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "验证脚本" / "README.md"
LEDGER = ROOT / ".githooks" / "number_ledger.txt"
SCOPE = ["验证脚本", "内部草稿", "归档", "理论攻坚", "冲突诊断", "评审报告"]
PAT = re.compile(r"第\s*(\d+)([a-z]?)\s*号")
# 记账句的判据词：这些行在叙述编号本身（空号、误占、改占、占号、缺号），
# 不是拿某个号当依据引用，静态核对一律跳过。
BOOKKEEP = re.compile(r"未实占|改占|空号|误占|缺第|占号|占位|台账")


def _plain_segments(line):
    """按反引号切分，只返回代码段之外的片段：代码块里的号是示例，不是引用。"""
    parts = line.split("`")
    return parts[0::2]


def build_index():
    limit = int(LEDGER.read_text(encoding="utf-8").strip().splitlines()[-1])
    formal, holder = set(), set()
    if README.exists():
        for line in README.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^- \*\*(\d+)([a-z]?)[\.。]?\*\*\s*(.*)$", line)
            if not m:
                continue
            n, suffix, body = int(m.group(1)), m.group(2), m.group(3)
            key = "%d%s" % (n, suffix)
            if suffix:
                formal.add(key)
                continue
            if re.match(r"占位\s*[:：]", body):
                holder.add(n)
            else:
                formal.add(key)
    named = set()
    for d in SCOPE:
        base = ROOT / d
        if not base.is_dir():
            continue
        for p in base.rglob("*.md"):
            for m in PAT.finditer(p.name):
                named.add("%d%s" % (int(m.group(1)), m.group(2)))
    return limit, formal | named, holder


ROW = re.compile(r"^- \*\*(\d+)([a-z]?)[\.。]?\*\*\s*(.*)$")
FIX = re.compile(r"经第\s*(\d+)\s*号更正")
BACK = re.compile(r"第\s*(\d+)\s*号撤回")


def build_superseded():
    """被更正的号 → 更正它的号。

    方向规则（2026-11-10 从 README 实例读出）：行 M 写「经第 N 号更正」，
    N > M 表示 M 被后来的 N 号更正；N < M 表示 M 是更正者、被更正的是 N；
    N == M 是本行自述补判/自我修订，不算被取代。「读数作废」不进本表——
    它多数只作废该轮的某一项判据（如第 679 号的 C2），整轮读数仍可引用。
    """
    dead = {}
    for line in README.read_text(encoding="utf-8").splitlines():
        m = ROW.match(line)
        if not m:
            continue
        n, suffix, body = int(m.group(1)), m.group(2), m.group(3)
        if suffix:
            continue
        f = FIX.search(body)
        if f:
            k = int(f.group(1))
            if k > n:
                dead[n] = k
            elif k < n:
                dead.setdefault(k, n)
        b = BACK.search(body)
        if b and int(b.group(1)) != n:
            dead[n] = int(b.group(1))
    return dead


def superseded_scan(argv):
    dead = build_superseded()
    scope = "--all" in argv
    files = sorted((ROOT / "wiki").glob("*.md")) if not scope else [
        p for p in sorted(ROOT.rglob("*.md"))
        if not {".git", "_tools", "归档", "images", "外部理论参考"} & set(p.relative_to(ROOT).parts)]
    print("已失效号 %d 个：%s" % (len(dead), "、".join("%d←%d" % (a, b) for a, b in sorted(dead.items()))))
    rows = []
    for p in files:
        if p == README:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except Exception:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            for seg in _plain_segments(line):
                for m in PAT.finditer(seg):
                    n = int(m.group(1))
                    if n not in dead:
                        continue
                    cor = dead[n]
                    if re.search(r"第\s*%d\s*号" % cor, text):
                        continue          # 全文里提到过更正者，视为已跟改
                    rows.append((str(p.relative_to(ROOT)), i, n, cor))
    print("未跟改的引用 %d 处" % len(rows))
    for r in rows:
        print("   %s:%d 引第%d号（已由第%d号更正）" % r)
    return 1 if rows else 0


def main(argv):
    if "--superseded" in argv:
        return superseded_scan(argv)
    limit, exist, holder = build_index()
    targets = []
    if "--files" in argv:
        names = [a for a in argv[argv.index("--files") + 1:] if not a.startswith("-")]
        for a in names:
            p = Path(a)
            targets.append(p if p.is_absolute() else ROOT / p)
    elif "--all" in argv:
        skip = {".git", "_tools", "归档", "images", "外部理论参考"}
        targets = sorted(p for p in ROOT.rglob("*.md")
                         if not skip & set(p.relative_to(ROOT).parts))
    else:
        targets = sorted((ROOT / "wiki").glob("*.md"))
    bad_missing, bad_holder = [], []
    total, nums = 0, set()
    for p in targets:
        if p.name == "README.md" and p.parent.name == "wiki":
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            for seg in _plain_segments(line):
                for m in PAT.finditer(seg):
                    n, suffix = int(m.group(1)), m.group(2)
                    key = "%d%s" % (n, suffix)
                    if n == 0:
                        continue
                    ctx = seg[max(0, m.start() - 40): m.start() + 26].strip()
                    if BOOKKEEP.search(line):
                        continue          # 记账句：空号、误占、改占的叙述，不是引用
                    total += 1
                    nums.add(key)
                    if n > limit or key not in exist:
                        bad_missing.append((p.name, i, key, ctx))
                    elif not suffix and n in holder:
                        bad_holder.append((p.name, i, key, ctx))
    print("账本最大号 %d｜引用 %d 处｜去重 %d 个号" % (limit, total, len(nums)))
    print("A 号不存在 %d 处" % len(bad_missing))
    for r in bad_missing:
        print("   %s:%d 第%s号 | %s" % r)
    print("B 落到占位行 %d 处" % len(bad_holder))
    for r in bad_holder:
        print("   %s:%d 第%s号 | %s" % r)
    return 1 if (bad_missing or bad_holder) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
