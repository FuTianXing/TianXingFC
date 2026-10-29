#!/usr/bin/env python
"""表格行内裸竖线检查与确定性修复。

规范依据：AGENTS.md 写作铁律第 5 条——表格单元格内的竖线一律转义，行内数学写
\\vert（范数双线写 \\Vert），否则裸 | 被当作单元格分隔符，渲染必断列。

判定：表格行（strip 后以 | 开头）内从左向右跟踪 $ 的奇偶，处于数学段内时遇到的
孤立 | 即为违规（它既不是分隔符也不该出现在数学里）。转义写法 \\| 与 \\$ 跳过。

用法：
  python .githooks/check_table_pipes.py                   只查暂存的新增行（pre-commit）
  python .githooks/check_table_pipes.py --fix              同上，并就地修复
  python .githooks/check_table_pipes.py --files a.md b.md  查这些文件相对 HEAD 的新增行
  python .githooks/check_table_pipes.py --dirty            查工作区全部改动的 .md（全文）
  python .githooks/check_table_pipes.py --all              全库巡检（全文，只报不改时用）

新增行口径：与 check_deadlinks.py 同型——钩子跑暂存 diff，safe_commit 跑工作区
相对 HEAD 的 diff，未跟踪文件视为全文新增。存量不动，只拦本次写进来的。

修复规则：数学段内的 | 换成 \\vert；后接 ASCII 字母或数字时补一个空格，避免
\\vertx 这类命令粘连（转义七判据第二条）。修复后仍为奇数 $ 的行属撕裂形态，
不自动改，单独报出待人工并回。
"""

import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_DIRS = {".git", "_tools", "归档", "images", "tools", "外部理论参考"}
HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def is_tracked(path):
    rc = subprocess.run(
        ["git", "-C", ROOT, "ls-files", "--error-unmatch", "--", path],
        capture_output=True,
    )
    return rc.returncode == 0


def _hunk_lines(diff_text):
    """从 unified=0 的 diff 里取出 {相对路径: 新增行号集合}。"""
    result, cur = {}, None
    for ln in diff_text.split("\n"):
        if ln.startswith("+++ b/"):
            cur = ln[6:].strip()
            if cur.startswith('"') and cur.endswith('"'):
                cur = cur[1:-1]
            continue
        if ln.startswith("+++ ") or ln.startswith("--- "):
            continue
        m = HUNK_RE.match(ln)
        if m and cur and cur.endswith(".md"):
            start, count = int(m.group(1)), int(m.group(2) or 1)
            bucket = result.setdefault(cur, set())
            for k in range(count):
                bucket.add(start + k)
    return result


def staged_lines():
    """返回 {磁盘路径: 新增行号集合}，只含暂存区的 .md 新增行。"""
    out = subprocess.run(
        ["git", "-C", ROOT, "-c", "core.quotepath=false", "diff", "--cached",
         "--unified=0", "--no-color"],
        capture_output=True,
    ).stdout.decode("utf-8", "replace")
    return {
        os.path.join(ROOT, rel.replace("/", os.sep)): lines
        for rel, lines in _hunk_lines(out).items()
    }


def changed_lines(path):
    """返回该文件相对 HEAD 的新增行号集合；未跟踪文件返回 None（全文算新增）。"""
    if not is_tracked(path):
        return None
    out = subprocess.run(
        ["git", "-C", ROOT, "-c", "core.quotepath=false", "diff", "HEAD",
         "--unified=0", "--no-color", "--", path],
        capture_output=True,
    ).stdout.decode("utf-8", "replace")
    rels = _hunk_lines(out)
    lines = set()
    for bucket in rels.values():
        lines |= bucket
    return lines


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


def fix_text(text, allowed=None):
    """返回 (新文本, 修正处数, 残留行号列表)。

    allowed 为 None 时全文修复，否则只修集合内的行（新增行口径）。
    """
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
        if allowed is not None and no not in allowed:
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
        mode, files = "all", list(md_files_all())
    elif "--dirty" in argv:
        mode, files = "all", md_files_dirty()
    elif "--files" in argv:
        idx = argv.index("--files") + 1
        mode = "files"
        files = [os.path.join(ROOT, a) if not os.path.isabs(a) else a for a in argv[idx:]]
    else:
        staged = staged_lines()
        mode, files = "staged", sorted(staged)

    total_hits, total_fixed, residue_all = 0, 0, []
    for path in files:
        text = load(path)
        if text is None:
            continue
        if mode == "all":
            allowed = None
        elif mode == "staged":
            allowed = staged.get(path, set())
        else:
            allowed = changed_lines(path)
        hits = [
            h for h in scan_text(text) if allowed is None or h[0] in allowed
        ]
        if not hits:
            continue
        rel = os.path.relpath(path, ROOT)
        total_hits += len(hits)
        if not fix:
            for no, col, frag in hits:
                print(f"{rel}:{no}:{col}  {frag}")
            continue
        new, fixed, residue = fix_text(text, allowed)
        if fixed:
            with open(path, "w", encoding="utf-8", newline="") as fh:
                fh.write(new)
            total_fixed += fixed
            print(f"{rel}: 修正 {fixed} 处")
        for no in residue:
            residue_all.append(f"{rel}:{no}")

    if fix:
        print(f"[table-pipes] 合计修正 {total_fixed} 处（命中行 {total_hits}）")
        if residue_all:
            print("[table-pipes] 残留（$ 仍为奇数，须人工并回）：")
            for r in residue_all:
                print("  " + r)
            return 1
        return 0
    if total_hits:
        print(f"[table-pipes] 命中 {total_hits} 处")
    if residue_all:
        print("[table-pipes] 残留（$ 仍为奇数，须人工并回）：")
        for r in residue_all:
            print("  " + r)
        return 1
    if total_hits:
        print("处置：表格单元内的 | 改写为 \\vert（后接字母补空格），范数双线用 \\Vert；")
        print("      含 LaTeX 的落盘走 Write/Edit 或 safe_patch，不走命令通道。")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
