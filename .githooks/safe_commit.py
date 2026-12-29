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
  python .githooks/safe_commit.py recover     # 复核 index.lock 状态，判僵尸才删
  python .githooks/safe_commit.py selftest    # 判据自检（临时目录造锁，四断言）

说明：
- untracked 新文件 pathspec 提交不了，脚本检测到后自动 git add 该文件
  本身再提交（add 进暂存的内容即 check 审读过的内容）。
- pending 槽位文件按「待提交文件列表哈希」命名（.git/safe_commit_pending.<key>.json），
  并行会话各占各槽互不挤占；check 时顺带清理 mtime 超 PENDING_TTL 的残留槽，
  旧版单槽 safe_commit_pending.json 作 legacy 槽兜底读取并在成功提交后删除。
  同一文件列表被两会话交叉 check 仍是覆盖同一槽（内容哈希校验兜底，失败
  方向安全）；槽内不含文件内容，过期删除无信息损失，重 check 即可。
- 下游管道提前关闭（如 `| head` 截断输出）会触发 BrokenPipeError，脚本
  按正常退出处理：check 中断则基线可能未登记、commit 中断则 pending
  可能残留，两种残留都收敛到「重新 check」，重跑即可。
- 本脚本不替代 pre-commit 钩子，提交仍过 .githooks 三道检查。
"""

import glob
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime

PENDING_PREFIX = 'safe_commit_pending.'
PENDING_LEGACY = os.path.join('.git', 'safe_commit_pending.json')
PENDING_TTL_SECONDS = 24 * 3600


def pending_key(files):
    payload = '\n'.join(sorted(os.path.normpath(f) for f in files))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]


def pending_path_of(files):
    return os.path.join('.git', PENDING_PREFIX + pending_key(files) + '.json')


def write_pending(path, baseline):
    tmp = path + '.' + str(os.getpid()) + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(baseline, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def sweep_expired_pending():
    now = time.time()
    for p in glob.glob(os.path.join('.git', PENDING_PREFIX + '*.json')):
        try:
            if now - os.path.getmtime(p) > PENDING_TTL_SECONDS:
                os.remove(p)
        except OSError:
            pass


def read_base(files):
    """本槽基线；旧版单槽若文件列表匹配可作兜底，过渡期不丢已审读的基线。"""
    path = pending_path_of(files)
    if not os.path.exists(path) and os.path.exists(PENDING_LEGACY):
        try:
            with open(PENDING_LEGACY, encoding='utf-8') as f:
                legacy = json.load(f)
        except (json.JSONDecodeError, OSError):
            return None
        if set(files) == set(legacy.get('files', {})):
            return legacy
        return None
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def die(msg):
    print('[safe_commit] 拒绝：' + msg)
    sys.exit(1)


def run(args):
    r = subprocess.run(['git'] + list(args), capture_output=True)
    out = r.stdout.decode('utf-8', errors='replace')
    err = r.stderr.decode('utf-8', errors='replace')
    return r.returncode, out, err


LOCK_MIN_AGE = 60.0


def _git_dir():
    rc, out, _ = run(['rev-parse', '--git-dir'])
    return out.strip() if rc == 0 and out.strip() else '.git'


def _live_git_count():
    """活跃 git 进程数；探测失败返回 -1（调用方按保守处理，判活不判死）。"""
    try:
        if os.name == 'nt':
            r = subprocess.run(['tasklist', '/FI', 'IMAGENAME eq git.exe', '/NH'],
                               capture_output=True, text=True, timeout=20)
            if r.returncode != 0:
                return -1
            return sum(1 for ln in r.stdout.splitlines() if 'git.exe' in ln.lower())
        r = subprocess.run(['pgrep', '-c', '-x', 'git'],
                           capture_output=True, text=True)
        if r.returncode not in (0, 1):
            return -1
        return int((r.stdout or '0').strip() or 0)
    except Exception:
        return -1


def probe_index_lock(lock_path=None, min_age=LOCK_MIN_AGE, probe_seconds=1.0):
    """判定 index.lock 的状态，返回 (status, detail)。

    status 取值：
      absent   无锁
      live     有活跃 git 进程，或进程探测失败（保守判活）——绝不可删
      young    锁龄低于阈值——可能刚创建，不可删
      unstable 探测期间 mtime 在变——正在被写入，不可删
      zombie   无进程 + 锁龄超阈值 + mtime 静止——持有者已死亡，可删

    僵尸锁必须三条件同时成立，缺一不删。单看锁龄会误删长耗时提交（五道
    pre-commit 检查实测 4.4 秒，大提交可更长）；单看进程会被「别的会话
    在 tasklist 里看不见」坑到；只看 mtime 静止只能证明这一秒没人写。
    2026-10-28 实测背景：一把持有进程已退出的锁（锁文件与 index 同为
    692027 字节、mtime 停摆 13 分钟、无任何 git/python 进程）让整个仓库
    对所有会话锁死，纯等待 90 秒无果——等待策略对僵尸锁必然失败。
    """
    lock = lock_path or os.path.join(_git_dir(), 'index.lock')
    if not os.path.exists(lock):
        return 'absent', '无 index.lock'
    n = _live_git_count()
    if n != 0:
        if n > 0:
            return 'live', '检测到 %d 个 git 进程' % n
        return 'live', '进程探测失败，保守判活'
    try:
        m1 = os.path.getmtime(lock)
    except OSError:
        return 'absent', '锁在探测期间消失'
    age = time.time() - m1
    if age < min_age:
        return 'young', '锁龄 %.0f 秒，低于 %.0f 秒阈值' % (age, min_age)
    time.sleep(probe_seconds)
    if not os.path.exists(lock):
        return 'absent', '锁在探测期间消失'
    if os.path.getmtime(lock) != m1:
        return 'unstable', '锁仍在被写入'
    return 'zombie', '锁龄 %.0f 秒、无 git 进程、mtime %.1f 秒内不变' % (age, probe_seconds)


def git_with_lock_retry(args, tries=40, wait=0.25, zombie_recovery=True):
    """执行 git 子命令，遇 index.lock 争用自动重试，超时后按三条件判僵尸锁。

    2026-10-27 立。背景：`git add` 与 `git commit -- <pathspec>` 都要写共享
    索引，因而都要抢 `.git/index.lock`（实测：带 pathspec 的 commit 同样报
    "Unable to create index.lock"，故 AGENTS.md 的「走临时 index、无竞态窗口」
    只对「不卷入他人暂存内容」成立，对「不抢锁」不成立）。多会话并行时提交
    间隔实测可低至 7 秒，争用窗口真实存在。

    争用分两类，处置相反。活跃争用由持锁进程自己释放，等待即可（一次 add
    或 commit 远小于 1 秒，40 × 0.25 秒 = 10 秒足够）。僵尸锁是持锁进程
    被强杀后留下的，永远不会释放——纯等待必然失败，且会让整个仓库对所有
    会话不可写（2026-10-28 实测：两会话各卡一轮，等待 90 秒无果）。

    故等待期满后调 probe_index_lock 分类：判 zombie 才删除并重试一轮，
    其余状态一律不动并报错交人工。删除动作有留痕（打印三条件证据），
    且判据可复核——「禁止删锁」防的是删掉他人正在写的锁，僵尸锁不存在
    持有者，不在该禁令射程内。
    """
    last = None
    for _ in range(tries):
        r = subprocess.run(['git'] + list(args), capture_output=True)
        err = r.stderr.decode('utf-8', errors='replace')
        if r.returncode == 0 or 'index.lock' not in err:
            return r
        last = err
        time.sleep(wait)

    if zombie_recovery:
        st, detail = probe_index_lock()
        if st == 'zombie':
            print('[safe_commit] 检测到僵尸锁：' + detail)
            print('[safe_commit] 三条件同时成立，判定持有者已死亡，移除后重试一轮。')
            try:
                os.remove(os.path.join(_git_dir(), 'index.lock'))
            except OSError as e:
                die('僵尸锁移除失败：' + str(e))
            for _ in range(tries):
                r = subprocess.run(['git'] + list(args), capture_output=True)
                err = r.stderr.decode('utf-8', errors='replace')
                if r.returncode == 0 or 'index.lock' not in err:
                    print('[safe_commit] 断锁成功，已继续。')
                    return r
                last = err
                time.sleep(wait)
            print('[safe_commit] 移除僵尸锁后仍争用，交人工。')
        else:
            print('[safe_commit] 锁状态：' + st + '（' + detail + '）——不删除。')

    print('[safe_commit] 拒绝：索引锁争用超过 ' + str(int(tries * wait)) + ' 秒未释放。')
    print('[safe_commit] 已按三条件探测僵尸锁，结论为锁仍在使用。请稍后重试；'
          '确认为死锁可用 python .githooks/safe_commit.py recover 复核。')
    if last:
        print('[safe_commit] 最后一次 git 输出：' + last.strip().splitlines()[0])
    sys.exit(1)


def cmd_recover():
    """人工/脚本通用的锁状态复核入口：只判三条件，判僵尸才删。"""
    st, detail = probe_index_lock()
    print('[recover] index.lock 状态：' + st + '（' + detail + '）')
    if st == 'absent':
        print('[recover] 无锁，无需处置。')
        return 0
    if st != 'zombie':
        print('[recover] 不满足僵尸锁三条件，不删除。')
        return 2
    try:
        os.remove(os.path.join(_git_dir(), 'index.lock'))
    except OSError as e:
        print('[recover] 移除失败：' + str(e))
        return 1
    print('[recover] 已移除僵尸锁。')
    return 0


def cmd_selftest():
    """判据自检：在临时目录造锁，验证删与不删两侧（不触碰真实 index.lock）。"""
    import tempfile
    ok = True
    with tempfile.TemporaryDirectory() as td:
        lock = os.path.join(td, 'index.lock')
        st, _ = probe_index_lock(lock_path=lock, probe_seconds=0.1)
        print('[selftest] 无锁 -> ' + st + (' OK' if st == 'absent' else ' FAIL'))
        ok = ok and st == 'absent'
        with open(lock, 'w') as f:
            f.write('x')
        st, _ = probe_index_lock(lock_path=lock, probe_seconds=0.1)
        print('[selftest] 新锁（锁龄 0）-> ' + st + (' OK' if st == 'young' else ' FAIL'))
        ok = ok and st == 'young'
        old = time.time() - 300
        os.utime(lock, (old, old))
        st, detail = probe_index_lock(lock_path=lock, probe_seconds=0.1)
        if st == 'live':
            print('[selftest] 旧锁 300 秒 -> live（环境有 git 进程，判活为正确行为）')
        else:
            print('[selftest] 旧锁 300 秒 -> ' + st + '（' + detail + '）' +
                  (' OK' if st == 'zombie' else ' FAIL'))
            ok = ok and st == 'zombie'
        # 探测后锁应原样保留（判定函数不删，删除只发生在判定之后）
        keep = os.path.exists(lock)
        print('[selftest] 探测不删锁 -> ' + ('OK' if keep else 'FAIL'))
        ok = ok and keep
    print('[selftest] ' + ('全部通过' if ok else '有失败项'))
    return 0 if ok else 1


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
    out = []
    for line in status_porcelain(files).splitlines():
        if not line.startswith('?? '):
            continue
        p = line[3:]
        if p.startswith('"') and p.endswith('"'):
            # porcelain 对含空格等字符的路径加 C-引号（独立于 core.quotepath），
            # 去引号并反转义后才是可传给 git add 的真实路径
            inner = p[1:-1]
            inner = inner.replace(BACKSLASH_QUOTE, '"').replace(DOUBLE_BACKSLASH, BACKSLASH)
            p = inner
        out.append(p)
    return out


# C-引号反转义用的字面量（避开源码内反斜杠转义的可读性陷阱）
BACKSLASH_QUOTE = chr(92) + '"'
DOUBLE_BACKSLASH = chr(92) + chr(92)
BACKSLASH = chr(92)


def main():
    for stream in (sys.stdout, sys.stderr):
        if stream.encoding and stream.encoding.lower() not in ('utf-8', 'utf8'):
            stream.reconfigure(encoding='utf-8')
    if not os.path.isdir('.git'):
        die('须在仓库根目录执行（未找到 .git）')
    if len(sys.argv) > 1 and sys.argv[1] == 'recover':
        sys.exit(cmd_recover())
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest':
        sys.exit(cmd_selftest())
    cmd, msg, files = parse_argv(sys.argv)
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        die('文件不存在：' + ', '.join(missing))
    # 基线路径与清理逻辑见 pending_* 与 read_base 函数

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
        write_pending(pending_path_of(files), baseline)
        sweep_expired_pending()
        print('[safe_commit] 基线已登记（' + baseline['time'] + '），槽位键 '
              + pending_key(files) + '。审读上面 diff：'
              '含外来行则先把外来行还原为 HEAD 版本再重新 check；干净则执行 commit。')
        return

    base = read_base(files)
    if base is None:
        die('未找到本文件列表的 check 基线（或基线已过期被清理），先跑：'
            'python .githooks/safe_commit.py check -- <文件>')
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
        if git_with_lock_retry(['add', '--'] + to_add).returncode != 0:
            die('git add 失败')
        print('[safe_commit] untracked 文件已 add：' + ', '.join(to_add))
    md = [f for f in files if f.endswith('.md')]
    if md:
        # 与 pre-commit 同一扫描器，但在流程内部执行：--no-verify 跳得过 git 钩子，
        # 跳不过这里。2026-10-26 之前钩子因 git 路径加引号对中文名文件整批失效。
        rc = subprocess.run([sys.executable, os.path.join('.githooks', 'check_md_control.py'),
                             '--files'] + md).returncode
        if rc != 0:
            die('待提交 .md 含控制字符或 LaTeX 撕裂残部，拒绝提交；按上面的行号修复后重新 check')
        # 第五道：wikilink 死链，与 pre-commit 同一扫描器，跳得过 git 钩子跳不过这里
        rc = subprocess.run([sys.executable, os.path.join('.githooks', 'check_deadlinks.py'),
                             '--files'] + md).returncode
        if rc != 0:
            die('待提交 .md 含失效内链（死链或脚本误用 wikilink），拒绝提交；'
                '按上面的提示修复后重新 check')
        # 第六道：表格单元内裸竖线，与 pre-commit 同一扫描器，跳得过 git 钩子跳不过这里
        rc = subprocess.run([sys.executable, os.path.join('.githooks', 'check_table_pipes.py'),
                             '--files'] + md).returncode
        if rc != 0:
            die('待提交 .md 的表格单元内含裸竖线（渲染会断列），拒绝提交；'
                '按上面的行号与处置提示修复后重新 check')
        # 第七道：场角色分工 E8（实轴方向场曲率/扭转裸形态），与 pre-commit 同一扫描器
        rc = subprocess.run([sys.executable, os.path.join('.githooks', 'check_field_role.py'),
                             '--files'] + md).returncode
        if rc != 0:
            die('待提交 .md 含场角色禁用写法（把曲率/扭转载体写成实轴方向场的引号外裸形态），'
                '拒绝提交；按上面的行号修复后重新 check，引号内规则引用已被豁免')
        # 第八道：格点词形（住户计数句、地址—事件混用、体积义误用），与 pre-commit 同一扫描器
        rc = subprocess.run([sys.executable, os.path.join('.githooks', 'check_gedian_usage.py'),
                             '--files'] + md).returncode
        if rc != 0:
            die('待提交 .md 含格点词形混用（住户计数写格胞、地址与碰撞点分开写，见辨析 §十），'
                '拒绝提交；按上面的行号修复后重新 check')
        # 第九道：术语表纪律（条目 ≤500 字符、禁沿革回流与头部日志），与 pre-commit 同一扫描器
        rc = subprocess.run([sys.executable, os.path.join('.githooks', 'check_glossary_discipline.py'),
                             '--files'] + md).returncode
        if rc != 0:
            die('待提交 术语表违反纪律（条目超 500 字符、历史沿革回流或头部新增更新流水），'
                '拒绝提交；正文留现行口径摘要，沿革入 [[术语表-修订记录]]')
    if git_with_lock_retry(['commit', '-m', msg, '--'] + files).returncode != 0:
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
    for p in (pending_path_of(files), PENDING_LEGACY):
        if os.path.exists(p):
            os.remove(p)


if __name__ == '__main__':
    try:
        main()
    except BrokenPipeError:
        try:
            sys.stdout.close()
        except Exception:
            pass
        sys.exit(0)
