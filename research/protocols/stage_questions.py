"""Questions every finished stage must answer in its autonomy.log entry. Run by check_handoff, so before every commit.

Written 31 December 2026 after four slips that no check had stopped: learning notes not written, a pass mark the owner was never
asked about, a cause claimed without ruling out others, and refining a number that did not matter. The fifth, `limit`, was added that
evening: "the arm can only take a handle within 70 degrees" was true of the one way it had been taught, not of the arm. Its second half
came with the first real photo after that: a pull was refused for touching anything at all, while the owner's limits are about the end and
about pressing. The sixth, `manner`, came the same night: hundreds of runs had passed with a finger inside the mug, because only the end
was judged and nobody had asked what a person minds on the way there. On 2 January 2027 `limit` got a second half. "Out of reach beyond 395 mm, the arm is
that long" had passed this check: nothing farther had been tried, and 435 mm works. Nor had the lift from the right side been tried in the way that works, nor a push from
less than 22 mm beside the tray. A limit now names the last value that worked and the first that failed, or says that the end was not tried. It can see that an answer is there and that notes and decisions exist. It cannot see whether an answer is true. Standard
library only.
"""
import json
import subprocess

NOTES = "docs/技术知识库/"
QUESTIONS = {
    "worth": "要改进的数，先放大看结果变不变。不变就不做",
    "bar": "合格线是谁定的：填所有者决定的编号；还没答复写“暂用 PD-…”；没用到写“无：原因”",
    "cause": "说了原因，就写排除了什么；没有排除写“未验证”；没说原因写“无：原因”",
    "learning": "学习笔记的路径；没有可学的写“无：原因”",
}


LIMIT = "说了做不到，或者要人配合，就写试过哪些别的办法，拒绝用的条件和合格线一不一致；没有写“无：原因”"
LIMIT_SINCE = "2026-12-31T19:00"
EDGE = "每条做不到、够不着，都写两头：试到多少还行，多少才失败；没有试出失败的，写“还没试到头”。左右两边都试"
EDGE_SINCE = "2027-01-02T12:00"
MANNER = "动了手，就写过程里人会嫌弃什么（碰了哪里、洒没洒、多快放下），量了哪些；没有动作写“无：原因”"
MANNER_SINCE = "2026-12-31T22:00"


def none_with_reason(text):
    return isinstance(text, str) and text.startswith("无：") and len(text) >= 6


def check_entry(entry, decisions, root):
    """Raise with a plain message when a stage left a question open."""
    where = f"{entry['local_time'][:16]} {entry['item']}"
    for key, question in [*QUESTIONS.items(), *([("limit", LIMIT)] if entry["local_time"] >= LIMIT_SINCE else []), *([("manner", MANNER)] if entry["local_time"] >= MANNER_SINCE else [])]:
        if not entry.get(key):
            raise ValueError(f"收尾六问没答（{where}）：{key}　{question}")
    limit = entry.get("limit", "")
    if entry["local_time"] >= EDGE_SINCE and not none_with_reason(limit) and "还没试到头" not in limit and not ("试到" in limit and "失败" in limit):
        raise ValueError(f"说了界限，但没写试到哪里才失败（{where}）：{EDGE}")
    bar = entry["bar"]
    if not none_with_reason(bar):
        known = {d["id"]: d.get("decision") for d in decisions}
        key = bar.removeprefix("暂用 ").split("，")[0].strip()
        if key not in known:
            raise ValueError(f"合格线没有对应的决定（{where}）：{bar}。先把问题写进 pending_decisions")
        if not known[key] and not bar.startswith("暂用 "):
            raise ValueError(f"合格线还没得到所有者确认（{where}）：{bar}。只能写“暂用 {key}”，结论也要写明是暂用")
    if not none_with_reason(entry["cause"]) and not any(w in entry["cause"] for w in ("排除", "未验证")):
        raise ValueError(f"说了原因，但没写排除了什么（{where}）")
    if not none_with_reason(entry["learning"]):
        paths = entry["learning"] if isinstance(entry["learning"], list) else [entry["learning"]]
        for path in paths:
            if not path.startswith(NOTES) or not (root / path).is_file():
                raise ValueError(f"学习笔记不存在（{where}）：{path}")
            if path.removeprefix(NOTES) not in (root / NOTES / "README.md").read_text(encoding="utf-8"):
                raise ValueError(f"学习笔记没有加进目录（{where}）：{path}")


def git(root, *args):
    return subprocess.run(["git", "-c", "core.quotepath=off", *args], cwd=root, capture_output=True, text=True, encoding="utf-8").stdout


def changed_reports(root):
    """Reports that differ from the last commit. A running report that only grows counts too: that is how notes were missed."""
    rows = [r[3:].strip('"') for r in git(root, "status", "--porcelain", "-uall", "--", "research/reports").splitlines()]
    return [r for r in rows if r.endswith(".md")]


def check_stages(state, root):
    log, since = state["autonomy"]["log"], state["stage_questions_since"]
    for entry in log:
        if entry["local_time"] >= since:
            check_entry(entry, state["autonomy"]["pending_decisions"], root)
    changed = changed_reports(root)
    if changed:
        old = git(root, "show", "HEAD:research/handoff.json")
        if old and len(log) <= len(json.loads(old)["autonomy"]["log"]):
            raise ValueError(f"报告改了，但没有新的 autonomy.log 记录，收尾六问没答：{changed}")


def reminder():
    return "收尾六问　" + "；".join(f"{k}：{v}" for k, v in [*QUESTIONS.items(), ("limit", LIMIT + "。" + EDGE), ("manner", MANNER)])
