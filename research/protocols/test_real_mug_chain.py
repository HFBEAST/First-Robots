import json
import math
from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock

import mujoco
import numpy as np

from first_robots import mug
from research.protocols import among_page
from research.protocols import cup_types as ct
from research.protocols import gentle
from research.protocols import mug_moves as mm
from research.protocols import mug_plan
from research.protocols import pick_a_way as pw
from research.protocols import real_mug_chain as chain
from research.protocols import real_mug_console as console
from research.protocols import pull_closer as pc
from research.protocols import rim_grasp as rg
from research.protocols import steel
from research.protocols import suit

SCENE, SUIT = mug.scene, dict(jaw_nm=1.2, free=3, jaws=3, hot=False)
COLOUR = dict(turn=[[1, 0, 0], [0, -1, 0], [0, 0, -1]], shift=[0, 200, 600], lens=[1000, 0])      # straight down, 600 mm above (0, 200)
SMALL = dict(photo="a", empty="empty1", turned_deg=0., raised_mm=0., mug=True, colour=COLOUR, cup="small", x=10., y=304., handle_deg=120., other=False, other_points=0)


class ChainTests(unittest.TestCase):
    def tearDown(self):
        ct.use(ct.REFERENCE)
        mug.scene = SCENE

    def test_photo_and_arm_directions(self):
        np.testing.assert_allclose(chain.to_table(*chain.to_arm(30, 300, 140)), (30, 300, 140))
        x, y, yaw = chain.to_arm(30, 300, 90)
        self.assertGreater(y, chain.to_arm(40, 300, 90)[1])        # further right in the photo is further to the arm's right
        self.assertLess(x, chain.to_arm(30, 310, 90)[0])           # further up in the photo is further from the arm
        self.assertEqual(yaw, 0)                                   # a handle pointing up points away from the arm

    def test_advice_in_the_words_of_the_photo(self):
        self.assertEqual(chain.advice((289.5, -94.7, 87), (335, 25, 45)), "把杯子往左挪约 12 厘米、往上挪约 5 厘米，把手顺时针转约 42°")
        self.assertEqual(chain.advice((380, 30, 350), (380, 30, 15)), "把手逆时针转约 25°")

    def test_a_passing_preview_at_the_edge_is_not_enough(self):
        yes = lambda pose: ("plan", "")
        self.assertTrue(chain.judge((370, 80, 30), yes)["go"])
        for pose, why in (((290, 80, 30), "near"), ((440, 80, 30), "far"), ((370, 170, 30), "side"), ((370, 80, 80), "handle"), ((370, 80, 276), "handle")):
            got = chain.judge(pose, yes)
            self.assertEqual((got["go"], got["why"]), (False, why))
            self.assertIsNone(chain.edge(got["target"]))
        self.assertEqual(chain.judge((370, 80, 30), lambda pose: (None, "tray"))["why"], "tray")
        self.assertIsNone(chain.judge((370, 80, 30), lambda pose: (None, "x"))["target"])       # never advise what does not pass

    def test_advice_leaves_room_for_a_careless_hand(self):
        for (a, b), (lo, hi), off in zip(chain.EASY, chain.SAFE, (chain.HAND[0], chain.HAND[0], chain.HAND[1])):
            self.assertGreaterEqual(a - lo, off)
            self.assertGreaterEqual(hi - b, off)

    def test_the_simulator_agrees(self):
        self.assertTrue(chain.preview(chain.MIDDLE)[0])
        self.assertIsNone(chain.preview((370, 80, 180))[0])
        self.assertEqual(chain.preview((355, -100, 30)), (None, "tray"))


class PlanTests(unittest.TestCase):
    """What the arm says it will do, without running the simulator."""

    def plan(self, pose, way=None, pull=None, good=lambda pose: True):
        def choose(p, each=map):
            return way if p == pose else gentle.WAYS[0] if good(p) else None
        with mock.patch.object(gentle, "choose", choose), mock.patch.object(suit, "choose", lambda p, told, each=map: way and (way, SUIT)), mock.patch.object(gentle, "choose_drag", lambda p, each=map: pull), mock.patch.object(ct, "gap_mm", lambda cup, x, y, yaw: 0 if y < -30 else 9):
            return mug_plan.plan(pose)

    def test_take_pull_or_ask(self):
        near, far = (350., 80., 180.), (450., 80., 180.)
        self.assertEqual(self.plan(near, way=gentle.WAYS[1])["kind"], "take")
        self.assertEqual(self.plan(far, pull=gentle.DRAGS[1])["kind"], "pull")
        got = self.plan(far)
        self.assertEqual((got["go"], got["kind"], got["why"]), (False, "ask", "far"))
        self.assertLess(pc.away(got["target"]), pc.REACHED)
        self.assertEqual(got["target"][2], far[2])                                     # only moved, the handle stays as it is
        self.assertIn("把手保持现在的方向", mug_plan.words(far, got))
        got = self.plan((350., -90., 40.))
        self.assertEqual((got["why"], got["target"][2]), ("tray", 40.))
        self.assertGreaterEqual(got["target"][1], mug_plan.FREE)
        got = self.plan(near, good=lambda p: p[2] != near[2])
        self.assertEqual((got["why"], abs(got["target"][2] - near[2])), ("handle", 60))
        self.assertIsNone(self.plan(near, good=lambda p: False)["target"])

    def test_the_grip_in_the_words_of_the_photo(self):
        pose = 350., 0., 0.
        level, over, handle = gentle.WAYS[0], gentle.WAYS[1], gentle.DRAGS[1]
        for x, y, z in mug_plan.pinch(pose, level):                            # both sides of the mug, on its outside
            self.assertAlmostEqual(math.dist((x, y), pose[:2]), 39, delta=.1)
            self.assertAlmostEqual(x, 350, delta=5)
        (x, y, z), = mug_plan.pinch(pose, handle)
        self.assertEqual((round(x), round(y)), (424, 0))
        self.assertIn("平着伸过去", mug_plan.words(pose, dict(kind="take", way=level, suit=SUIT)))
        self.assertIn("越过把手", mug_plan.words(pose, dict(kind="take", way=over, suit=SUIT)))
        self.assertIn("夹住把手", mug_plan.words((450., 60., 185.), dict(kind="pull", way=handle)))

    def test_a_pull_by_the_rim_goes_before_one_by_the_handle(self):
        pose, asked = (450., 60., 185.), []

        def chosen(good, each=map):
            asked.clear()
            with mock.patch.object(pc, "stands", lambda way, *a: asked.append(way["kind"]) or good(way, *a)):
                return pc.choose(pose, each)
        whole = lambda f, *a: list(map(f, *a))                                         # like a process pool: everything is run
        self.assertEqual(chosen(lambda *a: True)[0]["kind"], "rim")
        self.assertNotIn("bar", asked)
        only_bar = lambda way, *a: way["kind"] == "bar"
        self.assertEqual(chosen(only_bar)[0]["kind"], "bar")
        self.assertEqual(chosen(only_bar), chosen(only_bar, whole))
        beside = lambda way, pose, turn, *copy: not copy                               # works only exactly where it was seen
        self.assertIsNone(chosen(beside))
        self.assertIsNone(chosen(beside, whole))
        self.assertEqual(pc.by_the_handle((450., 60., 5.)), [])                        # the handle is behind the mug

    def test_a_handle_that_brushes_the_table_is_measured(self):
        """A mug held askew: its handle rubs. The force is what counts, not that it touches."""
        way = pc.by_the_handle((441.9, 29.5, 174.7))[0]
        got = pc.pull(way, (441.9, 29.5, 174.7), (441.9, 29.5, 174.7))
        self.assertTrue(got["ok"], got)
        self.assertLess(pc.away(got["pose"]), pc.REACHED)
        self.assertLessEqual(got["peak_n"], 10)

    def test_the_fixed_jaw_comes_down_beside_the_rim(self):
        """At every way's planned place the fixed jaw is `gap` away from the wall it will touch, 15 mm below the rim, at the slant asked for."""
        source = np.array([.33, .08])
        for way in pw.WAYS[:4]:
            s = pw.session(way, 30.)
            task = mug.configure(dict(s.task, tray_xy_m=chain.TRAY), 30., "body", dict(s.config["fixture"], source_xy_m=source.tolist(), destination_xy_m=list(chain.TRAY)))
            robot = mujoco.MjModel.from_xml_path(str(task["model"]))
            got = rg.solve(robot, task["grasp_site_world_m"], task["initial_qpos_rad"], task["side_pose_ik"])
            self.assertTrue(got["converged"])
            self.assertAlmostEqual(-math.degrees(math.asin(got["approach_world_axis"][2])), way["pitch"], delta=.5)
            data = mujoco.MjData(robot)
            data.qpos[:6] = got["qpos_rad"]
            mujoco.mj_forward(robot, data)
            jaw = data.site("gripperframe").xpos + data.site("gripperframe").xmat.reshape(3, 3) @ [0, 0, rg.FIXED]
            self.assertAlmostEqual(jaw[2], .072, delta=.012)                                       # the gap runs along the slanted jaws
            wall = math.dist(jaw[:2], source) - .037                                               # from the middle of the wall
            self.assertTrue(.003 < abs(wall) < .016, (way, wall))


class ConsoleTests(unittest.TestCase):
    def setUp(self):
        """The page's log goes to an empty folder, not beside the real photos."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.log = Path(folder.name) / "page-log.jsonl"
        away = mock.patch.object(console, "REAL", Path(folder.name))
        away.start()
        self.addCleanup(away.stop)

    def look(self, seen, passes=True):
        table, out = console.Table(random.Random(1)), []
        with mock.patch.object(console, "photos", lambda: [dict(name="a", at="")]), mock.patch.object(console, "see", lambda name: seen), \
                mock.patch.object(console, "marked", lambda *a, **k: "jpg"), mock.patch.object(console, "simulated", lambda *a: "jpg"), \
                mock.patch.object(mug_plan, "plan", lambda pose, each, told="", cup="small", left=None, heavy=False: dict(go=passes, kind="take" if passes else "ask", way=gentle.WAYS[0] if passes else None, suit=SUIT, tried=1,
                                                                            why="" if passes else "far", target=None if passes else chain.MIDDLE)):
            table.handle(dict(action="look", photo="a"), out.append)
        return table, out

    def test_what_it_refuses(self):
        for change, word in ((dict(mug=False), "没有认出"), (dict(other=True), "别的东西"), (dict(handle_deg=None), "把手"),
                             (dict(turned_deg=3.5), "拍空桌面"), (dict(raised_mm=-6.), "拍空桌面"), (dict(mug=False, raised_mm=9.), "拍空桌面")):
            table, out = self.look({**SMALL, **change})
            self.assertEqual(out[-1]["status"], "refused")
            self.assertIn(word, out[-1]["message"])
            with self.assertRaisesRegex(ValueError, "不能动手"):
                table.handle(dict(action="confirm", token=table.token), out.append)

    def test_other_things_are_gone_round_pushed_or_named_one_by_one(self):
        roll = dict(kind="can", x=-150., y=300., a=50., b=50., turn=0., high=115.)
        bottle = dict(kind="box", x=150., y=220., a=30., b=20., turn=0., high=None)
        told = dict(ok=True, others=[dict(name="卷纸", x=-145, y=310), dict(name="小瓶子", x=152, y=215)])
        rows, names, kept, lost = among_page.from_photo(dict(SMALL, things=[roll, bottle]), told)
        self.assertEqual((names, kept, lost), (["卷纸", "小瓶子"], {1}, []))
        self.assertAlmostEqual(2 * rows[0][6], .115)
        self.assertGreater(2 * rows[1][6], .2)                                              # no height: never over it
        np.testing.assert_allclose(rows[0][1:3], (.366, .24))
        self.assertEqual(among_page.from_photo(dict(SMALL, things=[roll, bottle]), dict(ok=True, others=[dict(name="手机", x=152, y=215)]))[2], set())
        self.assertEqual(among_page.from_photo(SMALL, told)[3], ["卷纸", "小瓶子"])           # named, but its size is not known
        everywhere, nowhere = (lambda x, y: True), (lambda x, y: False)
        other = dict(told, others=told["others"][:1])                                       # the model saw the place and names nothing there
        self.assertEqual([len(among_page.believed(dict(SMALL, things=[roll, bottle]), t, s)) for t, s in ((told, everywhere), (other, everywhere), (other, nowhere), (dict(other, ok=False), everywhere), (None, everywhere))], [2, 1, 2, 2, 2])
        self.assertTrue(among_page.changed(SMALL, [("box", .37, .08, .1, .03, .03, .1, 0.)]))
        says = {}
        for move, way in (("lift", dict(gentle.WAYS[1], up=90, round=40)), ("shove", dict(thing=0, turn=40., far=60, path=[np.zeros(5)])), ("ask", [0]), (None, "")):
            with mock.patch.object(among_page.among, "decide", lambda *a, **k: (move, way, SUIT)), mock.patch.object(among_page.among, "free_place", lambda *a: None):
                table, out = self.look(dict(SMALL, things=[roll]))
            says[move] = out[-1]
            self.assertEqual(len(table.real), 1)
        self.assertEqual([says[m]["status"] for m in ("lift", "shove", "ask", None)], ["take", "shove", "change", "change"])
        self.assertIn("绕开 4 厘米", says["lift"]["message"])
        self.assertIn("推开约 6 厘米", says["shove"]["message"])
        self.assertIn("请只拿走", says["ask"]["message"])
        self.assertEqual((says["ask"]["can_follow"], says[None]["can_follow"]), (True, False))

    def test_nothing_may_stand_where_the_tray_belongs(self):
        with mock.patch.object(among_page.among, "decide", lambda *a, **k: ("lift", gentle.WAYS[1], SUIT)):
            table, out = self.look(dict(SMALL, things=[dict(kind="can", x=170., y=300., a=40., b=40., turn=0., high=60.)]))
        self.assertEqual((out[-1]["status"], out[-1]["can_follow"]), ("change", True))
        self.assertIn("站在要放托盘的地方", out[-1]["message"])

    def test_what_was_asked_for_is_taken_away_and_the_rest_stays(self):
        things = [dict(kind="can", x=x, y=y, a=40., b=40., turn=0., high=h) for x, y, h in ((-160., 300., 100.), (170., 120., 60.))]
        with mock.patch.object(among_page.among, "decide", lambda *a, **k: ("ask", [0], None)):
            table, out = self.look(dict(SMALL, things=things))
            here = table.true
            with mock.patch.object(console, "simulated", lambda *a: "jpg"), mock.patch.object(among_page.among, "decide", lambda *a, **k: ("lift", gentle.WAYS[1], SUIT)):
                table.handle(dict(action="follow", token=table.token), out.append)
        self.assertEqual((len(table.real), table.names, table.true), (1, ["一样 6 厘米高的东西"], here))
        row = dict(peak_n=0., rise_mm=1., tilt=.5, touch_mm_s=0., inside=False, end_tilt=.1, off_mm=3., good=True, why="", kg=.5, wet=True, harder=0., pace=1.5, strain=.7, took_s=14., pose=here, thing_n=0., knocked_mm=0., thing_lean=0., things=[(.3, .1, .03, 0.)])
        for more, status in (({}, "completed"), (dict(thing_lean=80.), "failed"), (dict(knocked_mm=40.), "failed")):
            with mock.patch.object(among_page.among, "decide", lambda *a, **k: ("lift", gentle.WAYS[1], SUIT)), mock.patch.object(console, "simulated", lambda *a: "jpg"):
                table.handle(dict(action="say", say=""), out.append)
                with mock.patch.object(suit, "go", lambda *a, **k: dict(row, **more)):
                    table.handle(dict(action="confirm", token=table.token, inside="empty"), out.append)
            self.assertEqual(out[-1]["status"], status)
        with mock.patch.object(among_page.among, "decide", lambda *a, **k: ("lift", gentle.WAYS[1], SUIT)), mock.patch.object(console, "simulated", lambda *a: "jpg"):
            table.handle(dict(action="say", say=""), out.append)
            with mock.patch.object(suit, "go", lambda *a, **k: dict(row, hand_n=12.)):
                table.handle(dict(action="confirm", token=table.token, inside="empty"), out.append)
        self.assertEqual((out[-1]["peak_n"], out[-1]["hard"]), (12., True))                 # the open hand pressed on the mug: said as well

    def test_no_motion_without_a_fresh_go_ahead(self):
        table, out = self.look(SMALL, passes=False)
        with self.assertRaisesRegex(ValueError, "不能动手"):
            table.handle(dict(action="confirm", token=table.token), out.append)
        table, out = self.look(SMALL)
        self.assertEqual(out[-1]["status"], "take")
        for request in (dict(action="confirm", token="old"), dict(action="look", photo="../secret"), dict(action="open")):
            with self.assertRaises(ValueError):
                table.handle(request, out.append)

    def test_jaws_that_closed_on_nothing_are_told_and_the_arm_looks_again(self):
        row = dict(peak_n=0., rise_mm=1.4, tilt=.5, touch_mm_s=0., inside=False, end_tilt=.1, off_mm=99., good=False, why="missed", kg=.5, wet=True, harder=0., pace=1.5, strain=.7, took_s=14.)
        for rows, status, goes in (([row, dict(row, why="", good=True, touch_mm_s=20., off_mm=4.)], "completed", 2), ([row] * 4, "failed", 4), ([dict(row, end_tilt=60.)], "failed", 1),
                                   ([dict(row, why="", good=True, rise_mm=20.)], "failed", 1)):
            table, out = self.look(SMALL)
            left = [dict(r, pose=table.true) for r in rows]
            with mock.patch.object(suit, "go", lambda *a, **k: left.pop(0)), \
                    mock.patch.object(mug_plan, "plan", lambda pose, each, told="", cup="small", left=None, heavy=False: dict(go=True, kind="take", way=gentle.WAYS[0], suit=SUIT, tried=1, why="", target=None)):
                table.handle(dict(action="confirm", token=table.token, inside="full"), out.append)
            self.assertEqual((out[-1]["status"], out[-1]["goes"], left), (status, goes, []))
            self.assertEqual([e["missed"] for e in out if e.get("step") == "again"], [True] * (goes - 1))

    def test_the_big_mug_is_brought_round_first_and_put_back_when_it_is_too_heavy(self):
        row = dict(peak_n=0., rise_mm=4., tilt=.5, touch_mm_s=0., inside=False, end_tilt=.1, off_mm=99., good=True, why="", kg=None)
        heavy = dict(row, good=False, why="heavy", kg=.844, wet=True, harder=0., pace=1., strain=1.08, took_s=5.)
        push = dict(go=True, kind="push", way=dict(mm.pushes()[0]["way"], route=()), suit=None, tried=9, why="", target=None)
        haul = dict(push, kind="haul", way=dict(steel.HOOKS[0], ease=1.5))
        lift, ask = dict(push, kind="take", way=steel.HOOKS[0], suit=SUIT), dict(go=False, kind="ask", way=None, tried=9, why="long", target=(320., 90., 100.))
        self.assertIn("把手跟着转约", mug_plan.words((330., 90., 20.), push))
        self.assertIn("拖近约", mug_plan.words((400., 90., 110.), haul))
        for plans, kg, status, goes in (([push, lift], .844, "put_back", 2), ([haul, lift], .844, "put_back", 2), ([push, ask], .844, "change", 1),
                                        ([lift, haul, lift], .5, "put_back", 3), ([lift, ask], .5, "put_back", 1)):       # .5 kg is too heavy only as long as it stands far away
            told, plans = [], list(plans)
            with mock.patch.object(mug_plan, "plan", lambda pose, each, told_="", cup="small", left=None, heavy=False: told.append(heavy) or plans.pop(0)), mock.patch.object(console, "simulated", lambda *a: "jpg"):
                table, out = self.look(dict(SMALL, cup="steel"))
                table.verdict = plans.pop(0)
                done = lambda way, seen, true, *a: dict(row, pose=true)
                with mock.patch.object(steel, "rolled", done), mock.patch.object(steel, "hauled", done), mock.patch.object(steel, "polar", lambda pose: (400., 20., 105.)), \
                        mock.patch.object(suit, "go", lambda *a, **k: dict(heavy, kg=kg, pose=table.true)):
                    table.handle(dict(action="confirm", token=table.token, inside="full"), out.append)
            self.assertEqual((out[-1]["status"], out[-1].get("goes"), plans), (status, goes, []), out[-1])
            self.assertEqual(told, [kg == .5] * len(told))
        self.assertTrue(any(e.get("heavy") for e in out if e.get("step") == "again"))

    def test_one_sentence_changes_the_judgement_and_a_stop_is_a_stop(self):
        table, out = self.look(SMALL)
        asked = []

        def plan(pose, each, told="", cup="small", left=None, heavy=False):
            asked.append(told)
            return dict(go=True, kind="take", way=gentle.WAYS[0], suit=SUIT, tried=1, why="", target=None)
        with mock.patch.object(mug_plan, "plan", plan), mock.patch.object(console, "simulated", lambda *a: "jpg"):
            for text, told in (("这是客人的热咖啡", "hot"), ("空的，要拿去洗", "empty"), ("", "")):
                table.handle(dict(action="say", say=text), out.append)
                self.assertEqual((asked[-1], out[-1]["status"]), (told, "take"))
            self.assertEqual((table.fill("as_said") >= 1, table.fill("empty"), table.fill("full")), (True, 1., gentle.FULL))
            table.cup = "steel"                                                         # the big mug four fifths full weighs about 885 g, not 540
            self.assertEqual(table.fill("full"), steel.FULL)
            table.cup = "small"
            table.handle(dict(action="say", say="先别动"), out.append)
            self.assertEqual((out[-1]["status"], len(asked)), ("refused", 3))
            with self.assertRaisesRegex(ValueError, "不能动手"):
                table.handle(dict(action="confirm", token=table.token), out.append)
            stood, table.pose, table.true, table.verdict = table.stood, None, (0., 0., 0.), None       # as after a motion: the photo counts again
            table.handle(dict(action="say", say="里面是空的"), out.append)                 # and it may be taken back
            self.assertEqual(table.standing(), stood)
            self.assertEqual((out[-1]["status"], table.fill("as_said")), ("take", 1.))

    def test_the_large_model_listens_when_it_can(self):
        table, out = self.look(SMALL)
        answers = ['{"inside": "hot", "quote": "刚泡的", "move": true, "cannot": []}', '{"inside": "empty", "quote": "没有说过的话", "move": true, "cannot": []}', "？"]
        table.astra = lambda content: dict(text=answers.pop(0), usage=dict(prompt_tokens=300, completion_tokens=20), model="m")
        for told, by_model in (("hot", True), ("", True), ("", False)):
            table.listen(dict(say="刚泡的"), out.append)
            self.assertEqual((table.told_of_mug() if by_model else "", table.heard["by_model"]), (told, by_model))
        self.assertIn("没有用大模型", out[-1]["heard"])

    def picture(self, name, at, **note):
        folder = console.REAL / name
        folder.mkdir()
        for k in ("ir.npy", "depth.npy", "colour.png"):
            (folder / f"{name}-{k}").write_bytes(b"x")
        (folder / f"{name}.json").write_text(json.dumps(dict(note, at=at)), encoding="utf-8")

    def test_every_photo_keeps_its_own_empty_table(self):
        self.picture("early", "2026-12-30T08:00:00")
        with self.assertRaisesRegex(ValueError, "拍空桌面"):
            console.empty_for("early")
        self.picture("empty1", "2026-12-30T09:00:00")
        self.picture("old", "2026-12-30T10:00:00")
        self.picture("empty-2", "2026-12-31T09:00:00")
        self.picture("empty-3", "2026-12-31T09:05:00", refused="something stands there")
        self.picture("new", "2026-12-31T10:00:00")
        self.assertEqual([console.empty_for(n) for n in ("early", "old", "new")], ["empty1", "empty1", "empty-2"])

    def test_an_empty_table_that_is_not_empty_is_never_used(self):
        good, thing, edge = dict(bare=1., off=0.), dict(bare=.6, off=.02), dict(bare=.8, off=.2)
        for n, (areas, word) in enumerate((((good, good), ""), ((thing, good), "放杯子的地方好像还有东西"), ((good, edge), "托盘的地方有一部分在桌子外面"))):
            self.picture(f"empty{n}", f"2026-12-31T09:0{n}:00")
            with mock.patch.object(console, "run", lambda *a, **k: json.dumps(dict(areas=areas))):
                why = console.check_empty(f"empty{n}")[1]
            self.assertTrue(why.startswith(word) if word else why == "", why)
        self.assertEqual([n for _, n in console.taken(True)], ["empty0"])

    def test_a_complete_photo_counts_even_if_the_program_ends_badly(self):
        def camera(parts, **note):
            def start(program, folder, name, limit):
                folder.mkdir()
                for k in parts:
                    (folder / f"{name}-{k}").write_bytes(b"x")
                (folder / f"{name}.json").write_text(json.dumps(dict(dict(at="2026-12-31T13:45:50", depth={}, ir={}, colour={}), **note)), encoding="utf-8")
                return mock.Mock(returncode=0xC0000005, stderr="", stdout="")
            return mock.patch.object(console, "start", start)
        with camera(("ir.npy", "depth.npy", "colour.png")):
            name = console.shoot("empty")
        self.assertEqual(json.loads((console.REAL / name / f"{name}.json").read_text(encoding="utf-8"))["exit_code"], "0xc0000005")
        self.assertEqual([n for _, n in console.taken(True)], [name])
        with camera(("ir.npy", "depth.npy"), colour=dict(error="camera busy")), self.assertRaisesRegex(ValueError, "camera busy"):
            console.shoot("table")

    def test_the_boxes_are_the_same_in_both_frames(self):
        x0, x1, y0, y1 = console.table_box(*console.tray_box())
        self.assertAlmostEqual(x1 - x0, 2 * console.TRAY_HALF[1])
        self.assertAlmostEqual(y1 - y0, 2 * console.TRAY_HALF[0])
        middle = chain.to_arm((x0 + x1) / 2, (y0 + y1) / 2, 0)
        np.testing.assert_allclose(middle[:2], [1000 * v for v in chain.TRAY[:2]], atol=1e-9)

    def test_every_answer_is_kept_without_pictures_or_tokens(self):
        table, out = self.look(SMALL, passes=False)
        with self.assertRaises(ValueError):
            table.handle(dict(action="confirm", token=table.token), out.append)
        rows = [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(r["action"], r["photo"], r["status"]) for r in rows], [("look", "a", "change"), ("confirm", "a", "error")])
        self.assertEqual(tuple(rows[0]["target"]), chain.MIDDLE)
        self.assertEqual(tuple(rows[0]["pose"]), table.pose)
        self.assertFalse({"token", "simulation"} & set(rows[0]))

    def test_the_simulated_mug_is_not_exactly_where_it_was_seen(self):
        table, _ = self.look(SMALL)
        self.assertGreater(math.dist(table.true[:2], table.pose[:2]), .1)
        self.assertLess(math.dist(table.true[:2], table.pose[:2]), 20)

    def test_same_viewpoint(self):
        lens = console.Lens(COLOUR)
        np.testing.assert_allclose(lens([[0, 200, 0], [60, 200, 0], [0, 260, 0]]), [[639.5, 359.5], [739.5, 359.5], [639.5, 259.5]])
        tilted = dict(COLOUR, turn=[[1, 0, 0], [0, -.6, -.8], [0, .8, -.6]], shift=[0, 480, 360])          # over the origin, 600 mm up, looking ahead
        cam, fovy = console.Lens(tilted).viewpoint()
        np.testing.assert_allclose(cam.lookat, [(800 - chain.BASE[1]) / 1000, chain.BASE[0] / 1000, 0], atol=1e-9)
        self.assertAlmostEqual(cam.distance, 1.)
        self.assertAlmostEqual(cam.azimuth, 0)
        self.assertAlmostEqual(cam.elevation, -math.degrees(math.asin(.6)))
        self.assertAlmostEqual(fovy, 2 * math.degrees(math.atan(.3595)))

    def test_only_complete_photos_are_listed(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(console, "REAL", Path(folder)):
            for name, kinds in (("b", ("ir.npy", "depth.npy", "colour.png")), ("c", ("ir.npy",)), ("empty1", ("ir.npy", "depth.npy", "colour.png"))):
                (Path(folder) / name).mkdir()
                for k in kinds:
                    (Path(folder) / name / f"{name}-{k}").write_bytes(b"x")
            (Path(folder) / "b/b.json").write_text(json.dumps(dict(at="2026-12-31T11:16:34")), encoding="utf-8")
            self.assertEqual(console.photos(), [dict(name="b", at="12-31 11:16")])


if __name__ == "__main__":
    unittest.main()
