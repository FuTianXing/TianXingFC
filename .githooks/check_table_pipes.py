#!/usr/bin/env python
"""表格行内裸竖线检查与确定性修复。

规范依据：AGENTS.md 写作铁律第 5 条——表格单元格内的竖线一律转义，行内数学写
\\vert（范数双线写 \\Vert），否则裸 | 被当作单元格分隔符，渲染必断列。

判定：表格行（strip 后以 | 开头）内从左向右跟踪 $ 的奇偶，处于数学段内时遇到的
孤立 | 即为违规（它既不是分隔符也不该出现在数学里）。转义写法 \\| 与 \\$ 跳过。

用法：
  python .githooks/check_table_pipes.py --all              全库巡检，只报不改
  python .githooks/check_table_pipes.py --all --fix        全库修复
  python .githooks/check_table_pipes.py --files a.md b.md  只查指定文件
  python .githooks/check_table_pipes.py --dirty            只查工作区改动的 .md

修复规则：数学段内的 | 换成 \\vert；后接 ASCII 字母或数字时补一个空格，避免
\\vertx 这类命令粘连（转义七判据第二条）。修复后仍为奇数 $ 的行属撕裂形态，
不自动改，单独报出待人工并回。
"""

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_DIRS = {".git", "_tools", "归档", "images", "tools", "外部理论参考"}


def load(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read()
    except (OSError, UnicodeDecodeError):
        return None


def scan_text(text):
    """返回 [(行号, 列号, 片段)]。"""
    hits = []
    fenced = False
    for no, line in enumerate(text.split("\n"), 1):
        if line.lstrip().startswith("```"):
            fenced = not fenced
            continue
        if fenced or "`" in line:
            continue
        if not line.lstrip().startswith("|"):
            continue
        in_math = False
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == "\\" and i + 1 < len(line) and line[i + 1] in "|$":
                i += 2
                continue
            if ch == "$":
                in_math = not in_math
                i += 1
                continue
            if ch == "|" and in_math:
                hits.append((no, i + 1, line.strip()[:70]))
                break
            i += 1
    return hits


def fix_text(text):
    """返回 (新文本, 修正处数, 残留行号列表)。"""
    out, fixed, residue = [], 0, []
    fenced = False
    for no, line in enumerate(text.split("\n"), 1):
        if line.lstrip().startswith("```"):
            fenced = not fenced
            out.append(line)
            continue
        if fenced or "`" in line or not line.lstrip().startswith("|"):
            out.append(line)
            continue
        new, in_math, i = [], False, 0
        while i < len(line):
            ch = line[i]
            if ch == "\\" and i + 1 < len(line) and line[i + 1] in "|$":
                new.append(line[i : i + 2])
                i += 2
                continue
            if ch == "$":
                in_math = not in_math
                new.append(ch)
                i += 1
                continue
            if ch == "|" and in_math:
                nxt = line[i + 1] if i + 1 < len(line) else ""
                new.append("\\vert" + (" " if nxt.isalnum() else ""))
                fixed += 1
                i += 1
                continue
            new.append(ch)
            i += 1
        reshaped = "".join(new)
        if reshaped.count("$") % 2:
            residue.append(no)
        out.append(reshaped)
    return "\n".join(out), fixed, residue


def md_files_all():
    for base, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        for name in files:
            if name.endswith(".md"):
                yield os.path.join(base, name)


def md_files_dirty():
    try:
        raw = subprocess.run(
            ["git", "-C", ROOT, "-c", "core.quotepath=false", "status", "--porcelain", "-z"],
            capture_output=True,
        ).stdout
    except OSError:
        return []
    out = []
    for item in raw.split(b"\0"):
        s = item.decode("utf-8", "replace")
        if len(s) < 4:
            continue
        path = s[3:]
        if path.endswith(".md"):
            full = os.path.join(ROOT, path.replace("/", os.sep))
            if os.path.exists(full):
                out.append(full)
    return out


def main(argv):
    fix = "--fix" in argv
    if "--all" in argv:
        files = list(md_files_all())
    elif "--dirty" in argv:
        files = md_files_dirty()
    elif "--files" in argv:
        idx = argv.index("--files") + 1
        files = [os.path.join(ROOT, a) if not os.path.isabs(a) else a for a in argv[idx:]]
    else:
        print(__doc__)
        return 2

    total_hits, total_fixed, residue_all = 0, 0, []
    for path in files:
        text = load(path)
        if text is None:
            continue
        rel = os.path.relpath(path, ROOT)
        hits = scan_text(text)
        if not hits:
            continue
        total_hits += len(hits)
        if not fix:
            for no, col, frag in hits:
                print(f"{rel}:{no}:{col}  {frag}")
            continue
        new, fixed, residue = fix_text(text)
        if fixed:
            with open(path, "w", encoding="utf-8", newline="") as fh:
                fh.write(new)
            total_fixed += fixed
            print(f"{rel}: 修正 {fixed} 处")
        for no in residue:
            residue_all.append(f"{rel}:{no}")

    if fix:
        print(f"合计修正 {total_fixed} 处（命中行 {total_hits}）")
    else:
        print(f"合计 {total_hits} 处")
    if residue_all:
        print("残留（$ 仍为奇数，须人工并回）：")
        for r in residue_all:
            print("  " + r)
        return 1
    return 1 if total_hits else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
