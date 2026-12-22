import unittest
from copy import deepcopy

from research.protocols.mug_retreat_replay_cost import replay


def log():
    def example(x):
        path = dict(entry=[0, 1, 2], via=None, destination=[x, 0])
        probes = [dict(camera="cam", axis=i, sign=1, center=[i, 0], delta_m=[i, 0], landed=True)
                  for i in range(8)]
        return dict(path=path, delivery=probes, **{"return": [dict(placed=False, reason="blocked")]})
    checks = [example(1), example(2)]
    return dict(part="body", center=False, direct=dict(landed=False),
                observation=dict(heading_deg=98, tray=dict(center_xy_m=[0, 0])),
                calls=dict(default=1, nominal=2, delivery=16, **{"return": 2}), hits={"return": 1},
                checks=checks, attempts=[dict(path=c["path"], reason="pick_place_completed") for c in checks],
                decision="refused", feedback="有路线通过搬运检查，但放回桌面仍有受阻风险。未启动搬运。请调整杯把朝向后重新观察。")


class FailedReturn(unittest.TestCase):
    def test_first_failure_is_retained_and_hits_are_not_savings(self):
        result = replay({}, log(), lambda *args: "identical")
        self.assertEqual([(s["source"], s["index"]) for s in result["skipped"]], [(1, 2)])
        self.assertEqual(result["before"]["computed"]["delivery"], 16)
        self.assertEqual(result["after"]["computed"]["delivery"], 8)
        self.assertEqual(result["after"]["computed"]["return"], 1)
        self.assertEqual(result["before"]["computed"]["return"], 1)

    def test_changed_via_is_not_pruned(self):
        row = log()
        row["checks"][1]["path"]["via"] = [0, 0, 1]
        row["hits"] = {}
        self.assertFalse(replay({}, row, lambda *args: "same")["skipped"])

    def test_later_failure_cannot_remove_earlier_checks(self):
        row = log()
        check = row["checks"][0]
        check["delivery"] = [dict(check["delivery"][0], landed=False, reason="collision")]
        check["return"] = []
        row["calls"].update(delivery=9, **{"return": 1})
        row["hits"] = {}
        self.assertFalse(replay({}, row, lambda *args: "same")["skipped"])

    def test_conflicting_cache_or_corrupted_total_blocks_replay(self):
        row = log()
        damaged = deepcopy(row)
        damaged["checks"][1]["return"][0]["reason"] = "other"
        with self.assertRaisesRegex(ValueError, "Conflicting retreat"):
            replay({}, damaged, lambda *args: "same")
        row["hits"] = {}
        with self.assertRaisesRegex(ValueError, "Cache totals"):
            replay({}, row, lambda *args: "same")

    def test_guarded_prefix_uses_only_previous_offset(self):
        row = log()
        success = dict(placed=True, reason="ok")
        for check in row["checks"]:
            check["return"][:0] = [success, success]
        row["calls"]["return"] = 6
        row["hits"]["return"] = 3
        result = replay({}, row, lambda *args: "same", preserve=True)
        self.assertEqual(result["after"]["computed"]["delivery"], 10)
        self.assertEqual(result["skipped"][0]["diagnosis"], ["return", 2, "blocked"])
        second = row["checks"][1]
        second["return"] = []
        row["calls"]["return"] = 3
        row["hits"] = {}
        second["delivery"] = second["delivery"][:3]
        second["delivery"][-1].update(landed=False, reason="blocked")
        row["calls"]["delivery"] = 11
        with self.assertRaisesRegex(ValueError, "Earliest failure changed"):
            replay({}, row, lambda *args: "same", preserve=True)
        second["delivery"].pop()
        second["delivery"][-1].update(landed=False, reason="blocked")
        row["calls"]["delivery"] = 10
        item = replay({}, row, lambda *args: "same", preserve=True)["skipped"][0]
        self.assertEqual(item["diagnosis"], ["delivery", 2, "blocked"])
