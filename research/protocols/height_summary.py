"""Build the paired report table and chart from the hash-checked 008/009 results."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median

RESEARCH = Path(__file__).resolve().parents[1]
EVALUATION = "EXP-20261214-008-height-paired-evaluation"
REPEAT = "EXP-20261214-009-height-paired-repeat"


def load_rows(rid):
    manifest = json.loads((RESEARCH / "runs" / f"{rid}.json").read_text("utf-8"))
    path = RESEARCH / "reports" / f"{rid}.result.json"
    digest = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    if not manifest["results"]["passed"] or not any(
            a["path"] == f"research/reports/{path.name}" and a["sha256"] == digest for a in manifest["artifacts"]):
        raise ValueError(f"Unverified report {rid}")
    data = json.loads(path.read_text("utf-8"))["observations"]
    rows = {r["condition_id"]: r for r in data["conditions"]}
    expected = [f"X{c['x_mm']}-{p}" for c in manifest["execution"]["parameters"]["experiment"]["cases"]
                for p in c["strategies"]]
    if (data["skipped_condition_ids"] or list(rows) != expected or len(data["conditions"]) != 36
            or not all(r["passed"] for r in rows.values())):
        raise ValueError("Incomplete or inconsistent comparison")
    return rows


def matched_rows():
    main, repeat = load_rows(EVALUATION), load_rows(REPEAT)
    result = {}
    for key, row in main.items():
        rerun = repeat[key]
        if not rerun["checks"]["repeat_decision"] or any(row.get(k) != rerun.get(k) for k in
                ("task", "feedback", "attempts", "height_mm", "snapshot_sha256", "trajectory", "paired_with")):
            raise ValueError(f"Replication conflict at {key}")
        x, policy = row["x_mm"], key[-1]
        task = main[row.get("paired_with", key)].get("task")
        distance = lift = None
        if row["feedback"]["completed"]:
            distance = task["evaluation_only_radial_error_to_b_m"] * 1000
            lift = next(p["cylinder_bottom_z_m"] for p in task["phase_checkpoints"] if p["phase"] == "lift") * 1000
        elif (row["feedback"]["status"] != "blocked" or row["task_steps"]
              or (task and task["preflight"]["blocking_phase"] != "descend")
              or (not task and not all(a["blocking_phase"] == "descend" for a in row["attempts"]))):
            raise ValueError(f"Unexpected outcome for plot at {key}")
        result[x, policy] = dict(x_mm=x, strategy=policy, height_mm=row["height_mm"], outcome=row["feedback"]["status"],
                                 calls=row["controller_calls"], steps=row["task_steps"], radial_mm=distance, lift_mm=lift,
                                 choice_queries=row["selection_queries"], skill_queries=row["controller_queries"],
                                 choice_ms=row["selection_ns"] / 1e6, repeat_choice_ms=rerun["selection_ns"] / 1e6)
    return result


def render(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    family = next(name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC")
                  if name in font_manager.get_font_names())
    plt.rcParams.update({"font.family": family, "axes.unicode_minus": False})
    dark, muted, grid = "#142E40", "#4A6578", "#DFE9ED"
    colors = {70: "#176AA1", 75: "#0A7869", None: "#F6E5DE"}
    xs = sorted({x for x, _ in rows})
    fig = plt.figure(figsize=(13, 6.5), facecolor="white")
    b, c = [{x for x in xs if rows[x, k]["outcome"] == "completed"} for k in "BC"]
    if b != c:
        raise ValueError("Different success sets require a new report")
    fig.text(.04, .925, f"固定 75 mm 和自主选择在同样的 {len(c)} 个位置完成搬运", fontsize=20, weight="bold", color=dark)
    fig.text(.04, .865, "SO-101  /  MuJoCo     每列为一个初始位置，数字为成功执行的抓取高度（mm），停表示下探预检受阻。", fontsize=11, color=muted)
    ax = fig.add_axes([.04, .52, .92, .31])
    ax.set(xlim=(-2.35, 13.2), ylim=(-.55, 3.1))
    ax.axis("off")
    label = dict(va="center", color=dark, fontsize=12)
    ax.text(-2.3, 2.82, "初始 X (mm)", **label)
    ax.text(12.45, 2.82, "完成数", ha="center", **label)
    for j, x in enumerate(xs):
        ax.text(j, 2.82, str(x), ha="center", **label)
    for i, (p, title) in enumerate(zip("ABC", ["固定 70", "固定 75", "自主选择"])):
        y = 2 - i
        ax.text(-2.3, y, title, weight="bold", **label)
        done = 0
        for j, x in enumerate(xs):
            item = rows[x, p]
            val = item["height_mm"] if item["outcome"] == "completed" else None
            done += int(val is not None)
            ax.add_patch(FancyBboxPatch((j - .465, y - .425), .93, .85, boxstyle="round,pad=0,rounding_size=.07",
                                        facecolor=colors[val], edgecolor="none"))
            ax.text(j, y, str(val or "停"), color="white" if val else "#993D25", ha="center", va="center", fontsize=12)
        ax.text(12.45, y, f"{done} / {len(xs)}", weight="bold", ha="center", **label)
    different = [x for x in xs if rows[x, "C"]["height_mm"] == 70 and rows[x, "B"]["outcome"] == "completed"]
    fig.text(.04, .45, f"选择器使用 70 mm 的 {len(different)} 个位置", fontsize=14, weight="bold", color=dark)
    fig.text(.66, .45, "●  固定 75 mm", color=colors[75], fontsize=11)
    fig.text(.81, .45, "●  自主选择 70 mm", color=colors[70], fontsize=11)
    for pos, metric, name in [(.07, "radial_mm", "终态中心到 B 区中心的距离"), (.56, "lift_mm", "抬升时圆柱底部离地高度")]:
        ax = fig.add_axes([pos, .147, .39, .21])
        fixed, chosen = [[rows[x, key][metric] for x in different] for key in "BC"]
        delta = mean(b - a for a, b in zip(fixed, chosen))
        ax.set_title(f"{name}    均差 {delta:+.2f} mm", color=dark, loc="left", fontsize=11, pad=10)
        idx = range(len(different))
        ax.vlines(idx, fixed, chosen, color="#B4C9D3", linewidth=2)
        for values, height in [(fixed, 75), (chosen, 70)]:
            ax.scatter(idx, values, color=colors[height], s=50, zorder=3)
        ax.set_xticks(list(idx), [f"X{x}" for x in different])
        ax.margins(x=.08, y=.18)
        ax.tick_params(labelsize=9, colors=muted, length=0, pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=grid)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.04, .035, "来源  EXP-20261214-008 / 009     均差按自主选择减固定 75 mm 计算。横轴为分类，复现不增加样本数。", color=muted, fontsize=10)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def publish():
    rows = matched_rows()
    out = RESEARCH / "reports" / "20261214-height-comparison"
    with out.with_suffix(".csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=next(iter(rows.values())).keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows.values())
    selection = [r for r in rows.values() if r["strategy"] == "C"]
    print("Median selection ms", [median(r[k] for r in selection) for k in ("choice_ms", "repeat_choice_ms")])
    render(rows, out.with_suffix(".png"))


if __name__ == "__main__":
    publish()
