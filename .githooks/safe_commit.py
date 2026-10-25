#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""safe_commit.py：pathspec 提交的两段式安全流程（check → commit）。

背景（2026-10-24 两起实测）：pathspec 提交直接取整份工作区文件内容，
防不住「同文件工作区混有他人未提交改动」的卷入；「哪几行是本会话改的」
这一归属信息只存在于各会话的记忆里，git 无法自动区分，故把 AGENTS.md
「同文件基线核对」条款固化为机器强制的两步——

  check   打印当前 HEAD（提交号与主题）与每个待提交文件的行级 diff
          （--ignore-cr-at-eol），供归属审读；审读同时把基线（HEAD 提交
          号与各文件内容 SHA256）登记到 .git/safe_commit_pending.json。
  commit  校验四项后执行 pathspec 提交：a) 存在 pending 基线；b) 待提交文件
          内容未变；c) 文件列表与 check 时一致；d) HEAD 前移时须证明待提交
          文件在该区间未被改动（否则视为本会话改动已随并行提交入库，拒绝）。
          提交后打印提交号与 numstat，并对每个文件复核 status：仍呈 modified
          即提示存在未入库行（按规范还原他人行后属预期；完全卷入时不会出现此
          提示，故此提示不能作为未卷入的证明，卷入防线在 check 的 diff 审读）。

HEAD 判据的沿革（2026-10-25 改）：原形态为「HEAD 与 check 时不一致即拒绝」。
实测代价过高——并行会话每批提交约八份他人文档即把 HEAD 推前，本会话即便一个
字节未变也要全批重 check。改为按文件判归属：HEAD 前移时取
`git diff --name-only <base.head> <head_now> -- <files>`，区间内无待提交文件
即放行（并行提交与本会话改动无关），区间内含待提交文件即拒绝并要求审读——后者
正是「他人把我正在写的文件一并提交，改动落进别人提交号」的场景。撤回误抽防线
不在此处：commit 本身不会后退 HEAD，撤回场景的核对靠 check 打印的 HEAD 主题行
与 AGENTS.md「撤回前核对 HEAD」条款。

用法：
  python .githooks/safe_commit.py check -- <文件>...
  python .githooks/safe_commit.py commit -m '消息' -- <文件>...

说明：
- untracked 新文件 pathspec 提交不了，脚本检测到后自动 git add 该文件
  本身再提交（add 进暂存的内容即 check 审读过的内容）。
- pending 是单槽文件：两会话交叉 check 会互相挤掉，commit 侧校验失败
  即拒绝并要求重新 check，失败方向安全。
- 下游管道提前关闭（如 `| head` 截断输出）会触发 BrokenPipeError，脚本
  按正常退出处理：check 中断则基线可能未登记、commit 中断则 pending
  可能残留，两种残留都收敛到「重新 check」，重跑即可。
- 本脚本不替代 pre-commit 钩子，提交仍过 .githooks 三道检查。
"""

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime

PENDING_NAME = 'safe_commit_pending.json'


def die(msg):
    print('[safe_commit] 拒绝：' + msg)
    sys.exit(1)


def run(args):
    r = subprocess.run(['git'] + list(args), capture_output=True)
    out = r.stdout.decode('utf-8', errors='replace')
    err = r.stderr.decode('utf-8', errors='replace')
    return r.returncode, out, err


def file_sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def parse_argv(argv):
    if len(argv) < 2:
        die('用法：safe_commit.py <check|commit> [-m 消息] -- <文件>...')
    cmd = argv[1]
    if cmd not in ('check', 'commit'):
        die('子命令须为 check 或 commit：' + cmd)
    rest = argv[2:]
    msg = None
    if '-m' in rest:
        i = rest.index('-m')
        if i + 1 >= len(rest):
            die('-m 后缺消息')
        msg = rest[i + 1]
        rest = rest[:i] + rest[i + 2:]
    if '--' not in rest:
        die('文件列表前须有 -- 分隔符')
    files = [f for f in rest[rest.index('--') + 1:] if f.strip()]
    if not files:
        die('文件列表为空')
    if cmd == 'commit' and not msg:
        die('commit 需要 -m 消息')
    return cmd, msg, files


def status_porcelain(files):
    return run(['-c', 'core.quotepath=false', 'status', '--porcelain', '--'] + files)[1]


def untracked_of(files):
    return [line[3:] for line in status_porcelain(files).splitlines()
            if line.startswith('?? ')]


def main():
    for stream in (sys.stdout, sys.stderr):
        if stream.encoding and stream.encoding.lower() not in ('utf-8', 'utf8'):
            stream.reconfigure(encoding='utf-8')
    if not os.path.isdir('.git'):
        die('须在仓库根目录执行（未找到 .git）')
    cmd, msg, files = parse_argv(sys.argv)
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        die('文件不存在：' + ', '.join(missing))
    pending_path = os.path.join('.git', PENDING_NAME)

    if cmd == 'check':
        rc, head_line, _ = run(['-c', 'core.quotepath=false', 'log', '-1', '--format=%h %s'])
        if rc != 0:
            die('git log 失败（空仓库？）')
        print('[safe_commit] 当前 HEAD：' + head_line.strip())
        print('[safe_commit] （撤回场景：任何 reset 前先核对上行是否为本会话提交，不是则禁止 reset）')
        rc, diff, _ = run(['-c', 'core.quotepath=false', 'diff', '--ignore-cr-at-eol', '--'] + files)
        new_files = untracked_of(files)
        if new_files:
            print('[safe_commit] 以下为 untracked 新文件，无 HEAD 基线，整份为新增内容：'
                  + ', '.join(new_files))
        if diff.strip():
            print('[safe_commit] 待提交行级 diff（工作区 vs HEAD），请逐块审读归属：')
            print(diff)
        else:
            print('[safe_commit] 与 HEAD 无内容差异（仅 untracked 新文件或无改动）。')
        rc, head_sha, _ = run(['rev-parse', 'HEAD'])
        baseline = {
            'head': head_sha.strip(),
            'files': {f: file_sha256(f) for f in files},
            'time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        }
        with open(pending_path, 'w', encoding='utf-8') as f:
            json.dump(baseline, f, ensure_ascii=False, indent=1)
        print('[safe_commit] 基线已登记（' + baseline['time'] + '）。审读上面 diff：'
              '含外来行则先把外来行还原为 HEAD 版本再重新 check；干净则执行 commit。')
        return

    if not os.path.exists(pending_path):
        die('未找到 check 基线，先跑：python .githooks/safe_commit.py check -- <文件>')
    with open(pending_path, encoding='utf-8') as f:
        base = json.load(f)
    rc, head_now, _ = run(['rev-parse', 'HEAD'])
    head_now = head_now.strip()
    if set(files) != set(base.get('files', {})):
        die('文件列表与 check 时不一致（check: ' +
            ', '.join(sorted(base.get('files', {}))) + '），重新 check')
    changed = [f for f in files if file_sha256(f) != base['files'][f]]
    if changed:
        die('以下文件在 check 后被改动（自己或他人），须重新审读后重新 check：'
            + ', '.join(changed))
    if head_now != base.get('head'):
        # HEAD 前移本身不构成风险：待提交文件内容已逐字节核对未变，再证明这
        # 些文件在 base.head..HEAD 区间内没被他人改动，pathspec 提交即安全。
        base_head = base.get('head', '')
        rc, names, err = run(['-c', 'core.quotepath=false', 'diff', '--name-only',
                              base_head, head_now, '--'] + files)
        if rc != 0:
            die('HEAD 已变化（check 时 ' + base_head[:12] + '，现在 ' + head_now[:12]
                + '）且无法核对区间差异：' + err.strip() + '，须重新 check。')
        touched = [n for n in names.splitlines() if n.strip()]
        if touched:
            die('HEAD 已变化（check 时 ' + base_head[:12] + '，现在 ' + head_now[:12]
                + '），且并行提交动过待提交文件：' + ', '.join(touched)
                + ' —— 本会话改动可能已随他人提交入库，须重新 check 审读归属。')
        print('[safe_commit] HEAD 已从 ' + base_head[:12] + ' 前移到 ' + head_now[:12]
              + '；待提交文件在该区间无他人改动、内容与 check 时逐字节一致，放行。')
    to_add = untracked_of(files)
    if to_add:
        if subprocess.run(['git', 'add', '--'] + to_add).returncode != 0:
            die('git add 失败')
        print('[safe_commit] untracked 文件已 add：' + ', '.join(to_add))
    if subprocess.run(['git', 'commit', '-m', msg, '--'] + files).returncode != 0:
        die('git commit 失败（pre-commit 钩子拒绝或其他），pending 保留，排查后重新 commit')
    rc, shown, _ = run(['-c', 'core.quotepath=false', 'show', '--numstat', '--format=%h %s', 'HEAD'])
    print('[safe_commit] 已提交：')
    print(shown.strip())
    leftover = status_porcelain(files).strip()
    if leftover:
        print('[safe_commit] 注意：以下文件提交后工作区仍有改动（按规范还原他人行后属预期；'
              '若非预期则本会话有行未提交全）：')
        print(leftover)
    else:
        print('[safe_commit] 提交后 status 复核：干净。')
    os.remove(pending_path)


if __name__ == '__main__':
    try:
        main()
    except BrokenPipeError:
        try:
            sys.stdout.close()
        except Exception:
            pass
        sys.exit(0)
