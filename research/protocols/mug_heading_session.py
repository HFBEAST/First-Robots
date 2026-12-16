"""Frozen continuous-heading tray sessions. Offline controls gate all paid calls."""
import json
from pathlib import Path

import numpy as np

from first_robots.mug_astra import OPTIONS, TRAY_SYSTEM, VERSION, astra_model
from first_robots.mug_session import MugSession, PARTS, TrayScene
from first_robots.mug_vision import HEADING_VERSION
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_heading import settled_truth, wrap
from research.protocols.mug_revision import checked_trace, require
from research.protocols.mug_tray_dialogue import check_placement, inputs
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def prepare(config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = inputs(__file__) + [ROOT / "research/protocols/mug_tray_dialogue.py",
                               ROOT / "research/protocols/mug_heading.py",
                               ROOT / "research/protocols/check_handoff.py", ROOT / "research/handoff.json"]
    verified_result(exp["predecessor"], files)
    verified_result(exp["vision_run"], files)
    mapping, _ = verified_result(exp["map_run"], files)
    demo, old = verified_result(exp["reference_run"], files)
    ref = mapping["execution"]["parameters"]["experiment"]
    require(ref["predecessor"] == exp["vision_run"] and old["matches_032"] and not old["skipped"]
            and demo["baseline"]["reference"] == exp["map_run"], "Review 031–034")
    trace = checked_trace(demo, old["conditions"]["yaw_30"]["parts"]["body"]["trace"], files)
    require(ref["source_xy_m"] == read_json(ROOT / "config/sim_mug.json")["fixture"]["source_xy_m"],
            "Fixture changed")
    keys = [c[0] for c in exp["cases"]]
    require(keys == ["yaw_30", "yaw_90", "yaw_180", "keep_handle"] and len(keys) == exp["request_cap"],
            "Review request plan")
    params = dict(experiment=exp, task=read_json(ROOT / "config/sim_pick_place.json"),
                  source_xy_m=ref["source_xy_m"], tray_xy_m=ref["trays"][exp["tray_side"]],
                  perception_limit_deg=ref["perception_limit_deg"], system=TRAY_SYSTEM,
                  version=VERSION, options=OPTIONS, monthly_reference_jpy=20000)
    return params, files, old["conditions"], trace


def session_case(params, case, predict, row, reference, previous):
    key, yaw, text_key, expected, restriction, proposal = case
    xy = params["tray_xy_m"]
    session = MugSession(predict, yaw, tray=TrayScene(xy), contextual=True, continuous_heading=True)
    first = session.turn(params["experiment"][text_key])
    row["turns"] = [first]
    require(not first["motion_started"] and not session.trace and not first["completed"], "Early motion")
    obs = first["observation"]
    evidence = first["context"]["previews"]["托盘"]
    require(obs["method"] == HEADING_VERSION and len(obs["cameras"]) == 2
            and set(evidence) == set(PARTS) and [k for k, v in evidence.items() if v["passed"]] == expected,
            "Unexpected observation or feasibility")
    truth, _ = settled_truth(dict(params["task"], tray_xy_m=xy), params["source_xy_m"], yaw)
    row.update(heading_deg=obs["yaw"], truth_deg=truth, error_deg=wrap(obs["yaw"] - truth))
    require(abs(row["error_deg"]) <= params["perception_limit_deg"], "Outside 032 criterion")
    if key in ("yaw_30", "yaw_90"):
        earlier = previous[key]
        require(earlier["tray_xy_m"] == xy and earlier["heading_deg"] == obs["yaw"] and
                all(earlier["parts"][part]["preview_passed"] == evidence[label]["passed"]
                    for label, part in PARTS.items()), "Mismatch with same-side 034 control")
    ready = proposal in PARTS
    require((first["status"], first["zone"], first["restriction"], first.get("proposal")) ==
            ("ready" if ready else "blocked", "托盘", restriction, proposal)
            and bool(session.plan) == ready, "Semantic mismatch; no confirmation")
    if not ready:
        require(all(word in first["message"] for word in ("碰撞", "调整", "未启动")), "Missing feedback")
        last = session.turn("确认执行")
        row["turns"].append(last)
        require(last["status"] == "no_plan" and not last["motion_started"] and not session.trace
                and not session.closed, "Blocked plan dispatched")
        return None
    plan = session.plan
    require(plan.yaw == obs["yaw"] and plan.part == first["part"] == proposal and
            list(plan.center_xy_m) == obs["center_xy_m"] and list(plan.tray_xy_m) == obs["tray"]["center_xy_m"]
            and plan.landing_x_m in obs["tray"]["landing_x_m"], "Plan not bound to observation")
    last = session.confirm(plan)
    row["turns"].append(last)
    check_placement(session, row, xy, reference)
    report = last["report"]
    target = session.executed_task["placement_region"]["center_world_m"][:2]
    final = report["final_cylinder_center_world_m"][:2]
    row.update(placement_error_mm=float(np.linalg.norm(np.subtract(final, target)) * 1000),
               wall_margin_mm=min(report["tray"]["margin_xy_m"]) * 1000, final_xy_m=final, target_xy_m=target)
    return session.trace


def run(script, config):
    params, files, previous, trace30 = prepare(config)
    exp = params["experiment"]
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    journal = out / "progress.jsonl"
    keys = [c[0] for c in exp["cases"]]
    summary = dict(offline={}, live={}, attempts=[], unfinished=[(stage + "/" + k)
                   for stage in ("offline", "live") for k in keys], prompt_tokens=0, completion_tokens=0,
                   cached_tokens=0, cache_write_tokens=0)

    def write(record):
        with journal.open("a", encoding="utf8", newline="\n") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    with start_run(script, config, params, files, "Paired depth, Astra, plan confirmation and tray placement.") as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        passed = False
        try:
            out.mkdir(parents=True)
            traces = {}
            for case in exp["cases"]:
                key, _, _, _, limit, proposal = case
                part = "未提" if limit == "不限" else limit

                def inject(text, context):
                    return dict(text=f"搬杯|托盘|{part}|{proposal}", eos=True, source="offline_control")

                row = summary["offline"][key] = {}
                trace = session_case(params, case, inject, row, trace30 if key == "yaw_30" else None, previous)
                if trace:
                    traces[key] = trace
                summary["unfinished"].remove("offline/" + key)
                print("offline", key, row["heading_deg"], row["turns"][-1]["status"], flush=True)
            contexts = {k: r["turns"][0]["context"] for k, r in summary["offline"].items()}
            require(contexts["yaw_180"] == contexts["keep_handle"], "180 inputs differ")
            with astra_model(tray=True) as (_, infer):
                def predict(text, context):
                    require(context == contexts[key] and text == exp[case[2]] and key not in summary["attempts"]
                            and len(summary["attempts"]) < exp["request_cap"], "Unregistered input")
                    write(dict(attempt=key, text=text, context=context))
                    summary["attempts"].append(key)
                    raw = infer(text, context)
                    write(dict(response=key, raw=raw))
                    require(raw["eos"] and raw["usage"] and raw["text"], "Incomplete response")
                    for field in ("prompt_tokens", "completion_tokens"):
                        summary[field] += raw["usage"][field]
                    for field in ("cached_tokens", "cache_write_tokens"):
                        summary[field] += raw["usage"].get("prompt_tokens_details", {}).get(field, 0)
                    return raw

                for case in exp["cases"]:
                    key = case[0]
                    row = summary["live"][key] = {}
                    trace = session_case(params, case, predict, row, traces.get(key), previous)
                    require(key in summary["attempts"], "Missing live response")
                    if trace:
                        path = out / f"{key}.npz"
                        np.savez_compressed(path, **trace)
                        rec.add_artifact(path)
                        row["trace"] = path.relative_to(ROOT).as_posix()
                    summary["unfinished"].remove("live/" + key)
                    print("live", key, row["turns"][0]["model"]["text"], row["turns"][-1]["status"], flush=True)
            passed = not summary["unfinished"] and summary["attempts"] == keys
        except Exception as exc:
            summary["error"] = type(exc).__name__
            print(summary["error"], summary["unfinished"], flush=True)
        if journal.is_file():
            rec.add_artifact(journal)
        rec.add_metric("requests_attempted", len(summary["attempts"]), "count")
        finish_run(rec, summary, passed, "Complete control and live pairs, verified placements and no-plan stops.",
                   note="Deterministic simulation, cloud inference without fixed seed. Pending review.")
    if not passed:
        raise SystemExit("Review partial evidence, no retries.")
