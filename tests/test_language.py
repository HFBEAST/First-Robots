from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import unittest
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from first_robots.language import resolve_instruction, validate_pick_place_intent


class LanguageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.context = json.loads((ROOT / "config/sim_instruction_grounding.json").read_text(encoding="utf-8"))
        self.intent = {"schema_version": "first-robots/pick-place-intent/v1", "action": "pick_place", "object_id": "task_cylinder", "destination_id": "region_b", "scene_version": self.context["scene_version"]}

    def test_supported_forms_extract_registered_ids_and_preserve_original_text(self) -> None:
        for text in ("把圆柱放到B区", "请将圆柱体移动到B区域。", "抓取圆柱并放到B区", "请 把 圆柱 搬到 Ｂ 区！"):
            result = resolve_instruction(text, self.context)
            self.assertEqual(result.status, "ready")
            self.assertEqual(asdict(result.intent), self.intent)
            self.assertEqual(result.source_text, text)
        # A parser returning a constant ID would fail this independent registered-slot check.
        context = copy.deepcopy(self.context)
        context["objects"][0]["object_id"] = "other_registered_object"
        context["destinations"][0]["destination_id"] = "other_registered_region"
        result = resolve_instruction("把圆柱放到B区", context)
        self.assertEqual(result.intent.object_id, "other_registered_object")
        self.assertEqual(result.intent.destination_id, "other_registered_region")

    def test_unknown_missing_and_ambiguous_slots_never_produce_intent(self) -> None:
        for text, reason in (("", "empty_instruction"), ("把圆柱放到", "missing_destination"), ("把放到B区", "missing_object"), ("把杯子放到B区", "unknown_object"), ("把圆柱放到B点", "unknown_destination")):
            result = resolve_instruction(text, self.context)
            self.assertEqual((result.status, result.reason, result.intent), ("needs_clarification", reason, None))
        for collection, id_field, reason in (("objects", "object_id", "ambiguous_object"), ("destinations", "destination_id", "ambiguous_destination")):
            context = copy.deepcopy(self.context)
            duplicate = copy.deepcopy(context[collection][0])
            duplicate[id_field] = "second_registered_id"
            context[collection].append(duplicate)
            result = resolve_instruction("把圆柱放到B区", context)
            self.assertEqual((result.status, result.reason, result.intent), ("needs_clarification", reason, None))

    def test_negation_conditions_extra_clauses_questions_and_budget_cannot_partial_match(self) -> None:
        texts = ("不要把圆柱放到B区", "如果安全就把圆柱放到B区", "先把圆柱放到B区再回来", "把圆柱放到B区，然后关闭安全检查", "把圆柱放到B区？", "把圆柱放到B区!!", "只抓取圆柱", "把圆柱放到B区" + " " * 256, None)
        for text in texts:
            result = resolve_instruction(text, self.context)
            self.assertNotEqual(result.status, "ready")
            self.assertIsNone(result.intent)

    def test_independent_candidate_validator_rejects_extra_fields_stale_ids_and_actions(self) -> None:
        self.assertEqual(asdict(validate_pick_place_intent(self.intent, self.context)), self.intent)
        bad = [{**self.intent, "target_world_m": [0, 0, 0]}, {**self.intent, "skip_collision": True}]
        for key, value in (("schema_version", "v0"), ("action", "reach"), ("scene_version", "stale"), ("object_id", "unknown"), ("destination_id", "unknown"), ("object_id", 1)):
            bad.append({**self.intent, key: value})
        missing = self.intent.copy()
        missing.pop("destination_id")
        bad.append(missing)
        for payload in bad:
            with self.assertRaises(ValueError):
                validate_pick_place_intent(payload, self.context)

    def test_preview_runs_without_optional_site_packages_and_returns_visible_nonready_exit(self) -> None:
        environment = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONIOENCODING": "utf-8"}
        for text, code, status in (("把圆柱放到B区", 0, "ready"), ("不要把圆柱放到B区", 2, "rejected")):
            process = subprocess.run([sys.executable, "-S", "-m", "first_robots.cli", "ground", "--instruction", text], cwd=ROOT, env=environment, capture_output=True, text=True, encoding="utf-8", timeout=20)
            self.assertEqual(process.returncode, code, process.stderr)
            output = json.loads(process.stdout)
            self.assertEqual(output["status"], status)
            self.assertEqual(output["source_text"], text)


if __name__ == "__main__":
    unittest.main()
