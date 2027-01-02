import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock

import numpy as np

from research.protocols import ask_astra as aa
from research.protocols import gentle
from research.protocols import mug_plan
from research.protocols import real_mug_console as console

COLOUR = dict(turn=[[1, 0, 0], [0, -.6, -.8], [0, .8, -.6]], shift=[0, 480, 360], lens=[1000, .17])       # 600 mm up, looking ahead at a slant
SEEN = dict(photo="a", empty="empty1", turned_deg=0., raised_mm=0., mug=True, colour=COLOUR, cup="small", x=30., y=760., handle_deg=None, other=False, other_points=0)
CUT = dict(left=200, top=60, scale=1.5, width=1000, height=700)


def pixel(x, y, z):
    (u, v), = console.Lens(COLOUR)([(x, y, z)])
    return [float((u - CUT["left"]) * CUT["scale"]), float((v - CUT["top"]) * CUT["scale"])]


def said(deg=140., mouth=(0, 0), **more):
    a = np.radians(deg)
    return dict(dict(mouth=pixel(30 + mouth[0], 760 + mouth[1], 87), handle=pixel(30 + 75 * np.cos(a), 760 + 75 * np.sin(a), .55 * 87), others=[]), **more)


class CheckTests(unittest.TestCase):
    def test_a_point_in_the_picture_gives_the_direction(self):
        for deg in (0, 77, 140, 300):
            got = aa.check(said(deg), CUT, SEEN)
            self.assertTrue(got["ok"])
            self.assertLess(aa.apart(got["handle_deg"], deg), .2)
            self.assertAlmostEqual(got["reach_mm"], 75, delta=.2)

    def test_an_answer_about_another_picture_is_not_believed(self):
        self.assertEqual(aa.check(said(mouth=(12, 0)), CUT, SEEN)["why"], "mouth")
        self.assertIsNone(aa.check(said(mouth=(12, 0)), CUT, SEEN)["handle_deg"])
        far = said()
        far["handle"] = pixel(30, 900, 48)
        self.assertFalse(aa.check(far, CUT, SEEN)["ok"])
        self.assertFalse(aa.check(None, CUT, SEEN)["ok"])

    def test_only_the_agreed_form_counts(self):
        good = json.dumps(said())
        self.assertIsNotNone(aa.parse(good, CUT))
        self.assertIsNotNone(aa.parse(f"```json\n{good}\n```", CUT))
        for bad in ("", "The handle is on the left.", good + " Move the arm.", json.dumps(dict(said(), mouth=[5000, 3])), json.dumps(dict(said(), handle="left")), '{"mouth": [1, 2]}'):
            self.assertIsNone(aa.parse(bad, CUT), bad)

    def test_other_things_are_placed_on_the_table_and_the_mug_is_not_one(self):
        got = aa.check(said(others=[dict(name="尺子", at=pixel(150, 700, 0)), dict(name="杯子", at=pixel(32, 758, 0))]), CUT, SEEN)
        self.assertEqual([(o["name"], o["x"], o["y"]) for o in got["others"]], [("尺子", 150, 700)])

    def test_who_is_believed(self):
        told = lambda deg, ok=True: dict(ok=ok, handle_deg=deg)
        self.assertEqual(aa.together(10., told(350.)), (10., "both"))
        self.assertEqual(aa.together(None, told(97.)), (97., "model"))
        self.assertEqual(aa.together(10., told(120.)), (None, "contradiction"))
        self.assertEqual(aa.together(10., told(120., ok=False)), (10., "depth"))
        self.assertEqual(aa.together(10., None), (10., "depth"))
        self.assertEqual(aa.together(None, told(None)), (None, "nobody"))

    def test_one_wrong_handle_fails_the_trial(self):
        row = lambda deg, truth=100.: dict(truth=truth, ok=True, handle_deg=deg, prompt_tokens=1, completion_tokens=1, jpy=1.)
        self.assertTrue(aa.score([row(105.)] * 18)["met"])
        self.assertFalse(aa.score([row(105.)] * 17 + [row(125.)])["met"])
        self.assertFalse(aa.score([row(105.)] * 14 + [dict(row(None), ok=False)] * 4)["met"])
        self.assertEqual(aa.score([row(105.)] * 18 + [row(None, None)])["judged"], 18)


class PageTests(unittest.TestCase):
    """What the page does with the answer. Nothing is sent: the deployment is a stand-in."""

    def look(self, answer, depth=None, change=None, **req):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        real = Path(folder.name)
        (real / "a").mkdir()
        self.sent = []

        def astra(content):
            self.sent.append(content)
            if isinstance(answer, Exception):
                raise answer
            return dict(text=json.dumps(answer), model="m", usage=dict(prompt_tokens=1000, completion_tokens=100))
        astra.sign_in = req.pop("sign_in", bool)
        from io import BytesIO
        from PIL import Image
        png = BytesIO()
        Image.new("RGB", (4, 4)).save(png, "PNG")
        table, out, self.cuts = console.Table(random.Random(1), astra=astra), [], 0

        def cut_out(name, seen):
            self.cuts += 1
            (real / name / f"{name}-sent.png").write_bytes(png.getvalue())
            return png.getvalue(), CUT
        with mock.patch.object(console, "REAL", real), mock.patch.object(console, "photos", lambda: [dict(name="a", at="")]), mock.patch.object(console, "marked", lambda *a, **k: "jpg"), \
                mock.patch.object(console, "see", lambda name: dict(SEEN, handle_deg=depth, **(change or {}))), mock.patch.object(console, "cut_out", cut_out), \
                mock.patch.object(console, "simulated", lambda *a: "jpg"), mock.patch.object(mug_plan, "plan", lambda pose, each, told="", cup="small", left=None, heavy=False: dict(go=True, kind="take", way=gentle.WAYS[0], suit=dict(jaw_nm=1.2), tried=1, why="", target=None)):
            for _ in range(req.pop("times", 1)):
                table.handle(dict(action="look", photo="a", **req), out.append)
            self.log = [json.loads(line) for line in (real / "page-log.jsonl").read_text(encoding="utf-8").splitlines()]
        return table, out

    def test_it_fills_in_what_depth_cannot_see(self):
        table, out = self.look(said(140.))
        self.assertEqual(out[-1]["status"], "take")
        self.assertLess(aa.apart(table.pose[2], 140 - 90), .5)
        self.assertTrue(any("大模型从彩色照片" in o.get("model", "") for o in out))
        self.assertEqual(self.log[-1]["astra"]["prompt_tokens"], 1000)                 # what it cost stays on record

    def test_no_motion_on_contradiction_or_other_things(self):
        for answer, depth, word in ((said(140.), 20., "不一样"), (said(others=[dict(name="尺子", at=pixel(150, 700, 0))]), 140., "尺子"), (said(140., mouth=(20, 0)), None, "看不出把手")):
            table, out = self.look(answer, depth)
            self.assertEqual(out[-1]["status"], "refused")
            self.assertIn(word, out[-1]["message"])

    def test_it_names_what_depth_only_notices(self):
        steel = dict(cup="steel", other=True)
        _, out = self.look(dict(mouth=pixel(30, 760, 135), handle=None, others=[dict(name="卷纸", at=pixel(150, 700, 0))]), 6., change=steel)
        self.assertIn("桌上还有卷纸", out[-1]["message"])
        self.assertNotIn("正在看", out[-1]["model"])
        _, out = self.look(RuntimeError("login"), 6., change=steel)
        self.assertIn("没有认出是什么", out[-1]["message"])
        self.look(said(), 6., change=dict(cup="steel"))
        self.assertEqual(len(self.sent), 1)                                            # the big mug is moved too, so its handle is asked for as well

    def test_without_an_answer_the_depth_camera_goes_on_alone(self):
        for error in (RuntimeError("请检查 Azure CLI 登录状态"), ValueError("no paper found"), OSError("no network")):
            _, out = self.look(error, 140.)
            self.assertEqual(out[-1]["status"], "take")
            self.assertTrue(any("只靠深度相机" in o.get("model", "") for o in out))

    def test_without_a_login_no_picture_is_shown_as_sent(self):
        def no_login():
            raise RuntimeError("Azure AI login required")
        _, out = self.look(said(140.), 140., sign_in=no_login)
        self.assertEqual((self.sent, self.cuts, out[-1]["status"]), ([], 0, "take"))
        self.assertFalse(any("sent" in o for o in out))
        self.assertTrue(any("只靠深度相机" in o.get("model", "") for o in out))

    def test_an_ended_sign_in_is_told_apart_and_can_be_renewed_from_the_page(self):
        flags = lambda out: [o["signed_out"] for o in out if "signed_out" in o]
        for error, ended in ((RuntimeError("Azure AI login required"), True), (OSError("no network"), False)):
            table, out = self.look(error, 140.)
            self.assertEqual(set(flags(out)), {ended})
        token, verdict, out = table.token, table.verdict, []
        with mock.patch.object(console.azure_sign_in, "sign_in", lambda say: say("browser") or True):
            table.handle(dict(action="sign_in"), out.append)
        self.assertEqual(([o["step"] for o in out], out[-1]["signed_in"]), (["sign_in", "done"], True))
        self.assertEqual((table.token, table.verdict), (token, verdict))               # the photo and the go-ahead stay

    def test_sent_once_and_only_when_wanted(self):
        self.look(said(140.), times=3)
        self.assertEqual((len(self.sent), self.cuts), (1, 1))                          # nor is the picture that was sent made anew
        self.look(said(140.), 140., model=False)
        self.assertEqual(self.sent, [])


if __name__ == "__main__":
    unittest.main()
