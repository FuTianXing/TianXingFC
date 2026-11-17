# -*- coding: utf-8 -*-
"""判据测试：check_overview_cards 优化后仍能拦住档案页违规（隔离子仓库）。

背景：2026-10-28 为缩短 pre-commit 持锁窗口，check_archives 改为先用
`git diff --cached --name-only` 取本次改动清单、只对命中文件逐页校验。
风险是「清单取空 → 全部跳过」造成漏检，故必须验证两侧：

  T1 档案页加大于 600 字符的行 → 提交被拒（防线仍在）
  T2 档案页内容合规 → 提交通过（不误杀）
  T3 改动非档案页文件、档案页含存量巨行 → 提交通过（存量不追溯，
  T4 后缀条目（2b.）独立计体量：各自合规、合计超线 → 提交通过
     （2026-11-18 增，随 ENTRY 正则补 [a-z]* 后缀支持；旧钩子把后缀条目
      并入前一数字条目，实测 P4-72 与 P4-73b 合计 811 误报超线）
     且未被逐页扫描拖慢）

在系统临时目录建独立仓库，不触碰工作区。
"""
import os
import shutil
import subprocess
import sys
import tempfile

REPO = r"D:\software\TianXingFC"
CHECKER = os.path.join(REPO, ".githooks", "check_overview_cards.py")
ARCHIVE = "内部草稿/开放问题档案"


def sh(args, cwd, check=False):
    r = subprocess.run(args, cwd=cwd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if check and r.returncode != 0:
        print("命令失败:", args, r.stdout, r.stderr)
        raise SystemExit(1)
    return r


def setup(root):
    sh(["git", "init", "-q"], root, check=True)
    sh(["git", "config", "user.email", "t@t"], root, check=True)
    sh(["git", "config", "user.name", "t"], root, check=True)
    sh(["git", "config", "core.autocrlf", "false"], root, check=True)
    os.makedirs(os.path.join(root, ".githooks"), exist_ok=True)
    shutil.copy(CHECKER, os.path.join(root, ".githooks", "check_overview_cards.py"))
    hook = os.path.join(root, ".githooks", "pre-commit")
    with open(hook, "w", encoding="utf-8", newline="\n") as f:
        f.write("#!/bin/sh\npython .githooks/check_overview_cards.py\n")
    sh(["git", "config", "core.hooksPath", ".githooks"], root, check=True)
    os.makedirs(os.path.join(root, ARCHIVE), exist_ok=True)
    # 初始档案页：含一条存量巨行（700 字符），用于 T3 验证「存量不追溯」
    page = os.path.join(root, ARCHIVE, "测试页.md")
    with open(page, "w", encoding="utf-8", newline="\n") as f:
        f.write("# 测试页\n\n- 正常行\n")
    sh(["git", "add", "-A"], root, check=True)
    sh(["git", "commit", "-q", "--no-verify", "-m", "init"], root, check=True)
    # 提交后再塞入存量巨行（入库但不检查），模拟历史遗留
    with open(page, "a", encoding="utf-8", newline="\n") as f:
        f.write("- " + "存" * 700 + "\n")
    sh(["git", "add", "-A"], root, check=True)
    sh(["git", "commit", "-q", "--no-verify", "-m", "legacy"], root, check=True)
    return page


def main():
    ok = True
    with tempfile.TemporaryDirectory() as root:
        page = setup(root)

        # T1：新增超长行 → 应被拒
        with open(page, "a", encoding="utf-8", newline="\n") as f:
            f.write("- " + "新" * 700 + "\n")
        sh(["git", "add", "-A"], root, check=True)
        r = sh(["git", "commit", "-m", "violate"], root)
        t1 = r.returncode != 0
        print("T1 档案页新增 700 字符行 → %s（返回码 %d）%s"
              % ("拒绝" if t1 else "通过", r.returncode, " OK" if t1 else " FAIL"))
        ok = ok and t1

        # T2：去掉违规行并新增一行合规内容 → 应通过
        with open(page, encoding="utf-8") as f:
            lines = f.readlines()
        with open(page, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(lines[:-1])
            f.write("- 合规新增行\n")
        sh(["git", "add", "-A"], root, check=True)
        r = sh(["git", "commit", "-m", "fixed"], root)
        t2 = r.returncode == 0
        print("T2 违规行移除并加合规行 → %s%s" % ("通过" if t2 else "拒绝",
                                                  " OK" if t2 else " FAIL"))
        if not t2:
            print("    ", (r.stdout + r.stderr).strip()[:300])
        ok = ok and t2

        # T3：只改非档案页文件，档案页仍含存量巨行 → 应通过且不逐页扫描
        other = os.path.join(root, "其他.md")
        with open(other, "w", encoding="utf-8", newline="\n") as f:
            f.write("# 其他\n")
        sh(["git", "add", "-A"], root, check=True)
        r = sh(["git", "commit", "-m", "other"], root)
        t3 = r.returncode == 0
        print("T3 只改非档案页（档案页存量巨行）→ %s%s"
              % ("通过" if t3 else "拒绝", " OK" if t3 else " FAIL"))
        ok = ok and t3

        # T4：后缀条目（2b.）应被识别为独立条目、体量单独计。
        # 构造：条目 1 与条目 2b 各自体量约 520（合规），合计约 1040（超 800）——
        # 旧钩子不识别「2b.」为条目开始，两者并成一条误报超线；修复后应通过。
        board = os.path.join(root, "内部草稿")
        os.makedirs(board, exist_ok=True)
        bfile = os.path.join(board, "开放问题总览：元相子理论待解决问题清单.md")
        card1 = ("1. **测试条目甲**（2026-11-18 立项）\n"
                 "   - 状态：**开放**｜层级：判据级｜档案：[[开放问题档案/测试页|档案页]]\n"
                 "   - 要点（摘）：" + "占" * 400 + "\n")
        card2 = ("2b. **测试条目乙后缀号**（2026-11-18 立项）\n"
                 "   - 状态：**开放**｜层级：判据级｜档案：[[开放问题档案/测试页|档案页]]\n"
                 "   - 要点（摘）：" + "乙" * 400 + "\n")
        with open(bfile, "w", encoding="utf-8", newline="\n") as f:
            f.write("# 开放问题总览\n\n## P1\n\n" + card1 + card2)
        sh(["git", "add", "-A"], root, check=True)
        r = sh(["git", "commit", "-m", "suffix-entry"], root)
        t4 = r.returncode == 0
        print("T4 后缀条目独立计体量（各自合规合计超线）→ %s%s"
              % ("通过" if t4 else "拒绝", " OK" if t4 else " FAIL"))
        if not t4:
            print("    ", (r.stdout + r.stderr).strip()[:300])
        ok = ok and t4

    print("判据结果：" + ("4/4 全部通过" if ok else "有失败项"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
