"""Short project-local write lease shared by all worktrees. No daemon or account data."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import secrets
import subprocess
from tempfile import NamedTemporaryFile
import time

DURATION = 600
NAME = "first-robots-autonomy.lock"


def location():
    root = subprocess.check_output(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                   text=True).strip()
    return Path(root) / NAME


def inspect(path):
    try:
        text = path.read_text(encoding="utf8")
    except FileNotFoundError:
        return None
    try:
        record = json.loads(text)
    except json.JSONDecodeError:
        # Older sessions used a plain owner line and a 75-minute window.
        record = dict(owner=text.strip(), id="legacy", expires=path.stat().st_mtime + 4500,
                      step="旧版锁，核对运行、工作树和产物后再恢复")
    return record


def describe(record):
    if record is None:
        return "未占用"
    left = int(record["expires"] - time.time())
    status = f"剩余 {max(1, left)} 秒" if record["expires"] > time.time() else "已过期，需核对后恢复"
    return f"{record['owner']} · {record['id']} · {status} · {record['step']}"


@contextmanager
def serialized(path):
    # OS unlocks this short critical section even if the process dies.
    with path.with_suffix(".guard").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def change(path, action, owner="", step="", ticket=None):
    with serialized(path):
        old = inspect(path)
        now = time.time()
        if action in ("claim", "recover"):
            if action == "claim" and old:
                raise ValueError(describe(old))
            if action == "recover":
                if not old or old["id"] != ticket or old["expires"] > now:
                    raise ValueError("锁仍有效或已经更换，不能接管")
                archive = path.with_name(NAME + "." + secrets.token_hex(8))
                archive.write_bytes(path.read_bytes())
            token = secrets.token_hex(12)
            record = dict(owner=owner, id=token[:10], key=token, version=1)
        else:
            if not old or not ticket or ticket != old.get("key"):
                raise ValueError("不是本轮写入者")
            if action == "release":
                path.unlink()
                return None
            if action != "renew" or old["expires"] <= now:
                raise ValueError("已过期，请先复核现场")
            record = old
        if not step.strip() or not record["owner"].strip():
            raise ValueError("必须说明代理名与可恢复步骤")
        record.update(step=step, expires=now + DURATION, updated=datetime.fromtimestamp(now, timezone.utc).isoformat())
        with NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False) as out:
            json.dump(record, out, ensure_ascii=False)
        os.replace(out.name, path)
        return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["status", "claim", "renew", "release", "recover"])
    parser.add_argument("--owner", default="")
    parser.add_argument("--step", default="")
    parser.add_argument("--ticket", help="Own key for renew/release, expired short ID for recover")
    args = parser.parse_args()
    path = location()
    try:
        record = (inspect(path) if args.action == "status" else
                  change(path, args.action, args.owner, args.step, args.ticket))
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    print(describe(record))
    if args.action in ("claim", "recover"):
        print("ticket", record["key"])
