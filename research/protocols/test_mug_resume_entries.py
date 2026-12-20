import unittest

from research.protocols.mug_resume_entries import remaining


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.planner = dict(budget=3, axis_radii=[0, .125, .25])
        self.nodes = [dict(site=[1]), dict(site=[2])]
        row = dict(part="body", screen=dict(entries=self.nodes),
                   attempts=[dict(reason="forbidden_actual_penetration:withdraw",
                                  reached=["release"], blocking=[["handle_grip", "tray_y1", -.001]])])
        self.control = dict(decision="refused", reverse=dict(base_exit=dict(decision="refused")),
                            before=dict(decision="refused", strategy="choose_distance", adaptive=row,
                                        selection=dict(selected=dict(sites=[[1], [2], [3]]))))

    def test_consumed_prefix_is_never_repeated(self):
        self.assertEqual(remaining(self.control, self.planner), [2])
        self.nodes.append(dict(site=[3]))
        self.assertEqual(remaining(self.control, self.planner), [])

    def test_no_extra_search_on_conflict_or_execution(self):
        for status in ("clarify", "landed"):
            self.assertEqual(remaining(dict(self.control, decision=status), self.planner), [])
        self.control["reverse"]["base_exit"]["execution"] = {}
        self.assertEqual(remaining(self.control, self.planner), [])

    def test_wrong_order_or_expanded_budget_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "prefix"):
            remaining(self.control, dict(self.planner, budget=2))
        self.nodes.reverse()
        with self.assertRaisesRegex(ValueError, "prefix"):
            remaining(self.control, self.planner)
