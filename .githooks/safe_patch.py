# -*- coding: utf-8 -*-
"""safe_patch：JSON 指令驱动的批量文档替换（防转义事故标准工具）。

背景：Bash 通道的参数经 JSON 解码，反斜杠字面量在到达 shell/Python 前已塌一层，
`python - <<'EOF'` 内联含 LaTeX 的内容两轮翻车（\\times → TAB 共 9 处，
2026-10-26/27）。本工具把「锚点/替换文本」与「执行」分离：指令 JSON 用 Write
工具落盘（工具通道，转义安全），本脚本只做机械替换 + 断言 + 自检。

用法：python .githooks/safe_patch.py <指令.json> [--dry-run]
      python .githooks/safe_patch.py --pairs <old.txt> <new.txt> <目标文件> [--all] [--dry-run]

--pairs 模式：old/new 从两个纯文本文件整篇读入（Write 工具落盘，无 JSON 转义层，
LaTeX 反斜杠单写即可），对目标文件做一次整段替换；--all 全部替换，缺省恰一次。
含 LaTeX 锚点的单文件替换建议用本模式（JSON 指令文件里反斜杠须双写，易错）。

指令结构（UTF-8 JSON）：
{
  "files": [
    {"path": "路径（相对当前目录或绝对）",
     "edits": [{"old": "...", "new": "...", "count": 1 或 "*"}]}
  ]
}

行为：
- count 缺省 1：old 必须恰好出现 count 次；"*"：至少一次，全部替换
- 幂等：old 不在而 new 在 → 该条跳过（视为已完成），重放安全
- 全部断言通过后才写盘（全或无）；LF 写回
- 内置自检：控制字符（除换行）、每个 new 文本的 $ 配对、U+FFFD；任一失败拒绝写盘并打印位置
- 退出码：0 全部成功（含幂等跳过）；1 有失败（未写盘）；2 用法错误
"""
import io
import json
import sys

CONTROL_NOTE = "控制字符（含 TAB/CR 等，换行除外）"


def check_text(text, label):
    """落盘自检：控制字符、$ 配对、U+FFFD。返回问题列表。"""
    problems = []
    for i, ln in enumerate(text.split("\n"), 1):
        for j, ch in enumerate(ln):
            if ord(ch) < 32:
                problems.append("%s 行 %d 列 %d 出现 %s（U+%04X）: %r"
                                % (label, i, j + 1, CONTROL_NOTE, ord(ch), ln[max(0, j - 14):j + 14]))
            if ch == "\ufffd":
                problems.append("%s 行 %d 出现 U+FFFD 损坏字符: %r"
                                % (label, i, ln[max(0, j - 14):j + 14]))
    for i, ln in enumerate(text.split("\n"), 1):
        if ln.count("$") % 2 == 1:
            problems.append("%s 行 %d 的 $ 计数为奇（%d）: %r"
                            % (label, i, ln.count("$"), ln[:60]))
    return problems


def main():
    argv = sys.argv[1:]
    dry = "--dry-run" in argv
    argv = [a for a in argv if a != "--dry-run"]

    if argv and argv[0] == "--pairs":
        # --pairs 模式：old/new 从纯文本文件整篇读入（无 JSON 转义层）
        rest = [a for a in argv[1:] if a != "--all"]
        all_mode = "--all" in argv[1:]
        if len(rest) != 3:
            print("用法：python .githooks/safe_patch.py --pairs <old.txt> <new.txt> <目标文件> [--all] [--dry-run]")
            return 2
        old_f, new_f, target = rest
        with io.open(old_f, encoding="utf-8") as f:
            old = f.read()
        with io.open(new_f, encoding="utf-8") as f:
            new = f.read()
        with io.open(target, encoding="utf-8") as f:
            text = f.read()
        n_old, n_new = text.count(old), text.count(new)
        if n_old == 0 and n_new > 0:
            print("[safe_patch] 幂等：new 已在，old 不在，跳过")
            return 0
        want = "*" if all_mode else 1
        if (n_old < 1) if all_mode else (n_old != 1):
            print("[safe_patch] 失败：锚点计数 %d 不符期望 %s，未写盘" % (n_old, want))
            return 1
        text2 = text.replace(old, new)
        probs = check_text(text2, target)
        if probs:
            print("[safe_patch] 自检失败，未写盘：")
            for pr in probs:
                print("  " + pr)
            return 1
        if dry:
            print("[safe_patch] --dry-run：校验通过，未写盘")
            return 0
        with io.open(target, "w", encoding="utf-8", newline="\n") as f:
            f.write(text2)
        print("[safe_patch] --pairs 写盘成功（LF），替换 %d 处" % n_old)
        return 0

    args = argv
    if len(args) != 1:
        print("用法：python .githooks/safe_patch.py <指令.json> [--dry-run]")
        return 2
    with io.open(args[0], encoding="utf-8") as f:
        spec = json.load(f)

    results = []
    failures = []
    for fi, file_spec in enumerate(spec.get("files", [])):
        path = file_spec["path"]
        with io.open(path, encoding="utf-8") as f:
            text = f.read()
        orig = text
        for ei, edit in enumerate(file_spec.get("edits", [])):
            old, new = edit["old"], edit["new"]
            cnt = edit.get("count", 1)
            n_old = text.count(old)
            n_new = text.count(new)
            if n_old == 0 and n_new > 0:
                results.append("跳过 %s#%d（幂等：new 已在，old 不在）" % (path, ei))
                continue
            if cnt == "*":
                if n_old < 1:
                    failures.append("%s#%d 锚点未命中（期望至少 1 次）: %r"
                                    % (path, ei, old[:40]))
                    continue
                text = text.replace(old, new)
                results.append("替换 %s#%d：全部 %d 处" % (path, ei, n_old))
            else:
                if n_old != cnt:
                    failures.append("%s#%d 锚点计数 %d ≠ 期望 %d: %r"
                                    % (path, ei, n_old, cnt, old[:40]))
                    continue
                text = text.replace(old, new)
                results.append("替换 %s#%d：%d 处" % (path, ei, n_old))
            # new 自身的 $ 配对自检（只查新增内容）
            for k, ln in enumerate(new.split("\n"), 1):
                if ln.count("$") % 2 == 1:
                    failures.append("%s#%d 的 new 第 %d 行 $ 计数为奇: %r"
                                    % (path, ei, k, ln[:50]))
        # 全文自检（含既有内容的控制字符——既有 TAB 会被一并暴露，属预期防线）
        for prob in check_text(text, path):
            failures.append(prob)
        if text != orig:
            for prob in check_text(orig, path + "（原文）"):
                # 原文已有的问题不算本次失败，但提示
                results.append("提示：原文已有问题 %s" % prob)
        tag = "校验完成" if not failures else "校验完成（有失败，未写盘）"
        results.append("%s %s（%d → %d 字符）" % (tag, path, len(orig), len(text)))
        file_spec["_result_text"] = text

    for r in results:
        print(r)
    if failures:
        print("\n[safe_patch] %d 项失败，未写盘：" % len(failures))
        for fl in failures:
            print("  " + fl)
        return 1
    if dry:
        print("\n[safe_patch] --dry-run：校验通过，未写盘")
        return 0
    for file_spec in spec.get("files", []):
        with io.open(file_spec["path"], "w", encoding="utf-8", newline="\n") as f:
            f.write(file_spec["_result_text"])
    print("\n[safe_patch] 全部写盘成功（LF）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
