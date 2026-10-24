#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""占号串行化工具（2026-10-24 改造：编号账本与 README 解耦）。

编号正本是 `.githooks/number_ledger.txt`（单行整数，当前最大已占号）。
占号 = 锁内读账本最大号、加一、写回账本并提交账本。
与 `验证脚本/README.md` 的占用状态完全解耦：其他会话在途改动不再阻塞
占号；README 占位行可写可不写（空闲时随手补，完工改写正式行）。

锁的实现：`O_CREAT | O_EXCL` 建锁文件（Windows/POSIX 通用），锁内写进程号
与时间戳，超过 TTL 视为陈旧锁回收。

用法：
    python .githooks/claim_number.py <本线名> [--dry-run]

退出码：0 成功；1 参数或前置条件不满足；2 锁等待超时。
"""
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEDGER = os.path.join(REPO, ".githooks", "number_ledger.txt")
LOCK = os.path.join(REPO, ".githooks", ".claim.lock")
TIMEOUT = 120.0
STALE = 300.0


def acquire(deadline):
    while True:
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, ("%d %f" % (os.getpid(), time.time())).encode("ascii"))
            os.close(fd)
            return True
        except FileExistsError:
            try:
                age = time.time() - os.path.getmtime(LOCK)
            except OSError:
                age = 0.0
            if age > STALE:
                try:
                    os.unlink(LOCK)
                    continue
                except OSError:
                    pass
            if time.time() > deadline:
                return False
            time.sleep(0.3)
        except OSError:
            return False


def release():
    try:
        os.unlink(LOCK)
    except OSError:
        pass


def main(argv):
    dry = "--dry-run" in argv
    args = [a for a in argv if not a.startswith("--")]
    if not args:
        print("用法：python .githooks/claim_number.py <本线名> [--dry-run]")
        return 1
    line_name = args[0]

    if not os.path.exists(LEDGER):
        print("找不到编号账本 " + LEDGER)
        return 1

    if not acquire(time.time() + TIMEOUT):
        print("锁等待超时（%.0f 秒）：另一会话正在占号，稍后重试。" % TIMEOUT)
        return 2

    try:
        cur = int(open(LEDGER, encoding="utf-8").read().strip() or "0")
        target = cur + 1
        if dry:
            print("账本当前最大号 %d，将占 %d" % (cur, target))
            return 0

        with open(LEDGER, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("%d\n" % target)
        subprocess.run(["git", "add", "--", ".githooks/number_ledger.txt"],
                       cwd=REPO, capture_output=True, text=True, encoding="utf-8")
        r = subprocess.run(
            ["git", "commit", "-q", "-m", "占号：第 %d 号（%s）" % (target, line_name),
             "--", ".githooks/number_ledger.txt"],
            cwd=REPO, capture_output=True, text=True, encoding="utf-8")
        if r.returncode != 0:
            print("提交失败：" + (r.stderr or r.stdout or "")[:400])
            return 1

        print("已占号：第 %d 号（%s）" % (target, line_name))
        print("下一步：把 %d 写进脚本名与注记名；README 占位行空闲时随手补，"
              "交付时写正式行。" % target)
        return 0
    finally:
        release()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
