"""Signing in: only when needed, never waiting for ever, nothing of the account told. No test reaches Azure."""
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

from research.protocols import azure_sign_in as a


class SignIn(unittest.TestCase):
    def go(self, missing, logins=()):
        """What is said and what is run, when `missing` are the answers to the looks and `logins` those of the browser."""
        looks, answers, ran, said = list(missing), list(logins), [], []
        with mock.patch.object(a, "missing", lambda: looks.pop(0)), mock.patch.object(a, "az", lambda *args, limit: (ran.append(args), answers.pop(0))[1]):
            good = a.sign_in(said.append)
        self.assertEqual((looks, answers), ([], []))
        return good, ran, " ".join(said)

    def test_no_browser_while_the_sign_in_holds(self):
        good, ran, said = self.go([[]])
        self.assertEqual((good, ran), (True, []))

    def test_one_sign_in_and_a_second_proof_only_when_asked_for(self):
        both = [a.LOOK_UP, a.ASK]
        self.assertEqual(self.go([both, []], [(True, "")])[:2], (True, [("login",)]))
        good, ran, _ = self.go([both, [a.ASK], []], [(True, ""), (True, "")])
        self.assertEqual((good, ran), (True, [("login",), ("login", "--scope", a.ASK + "/.default")]))

    def test_a_failure_says_why(self):
        for code, word in (("timeout", "4 分钟"), ("AADSTS53003", "管理员"), ("AADSTS1", "原因不明")):
            good, _, said = self.go([[a.ASK]], [(False, code)])
            self.assertFalse(good)
            self.assertIn(word, said)

    @unittest.skipUnless(os.name == "nt", "az.cmd")
    def test_az_that_never_returns_is_stopped_and_names_stay_inside(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, PATH=folder + os.pathsep + os.environ["PATH"]):
            az = Path(folder) / "az.cmd"
            az.write_text("@echo off\nif not \"%AZURE_CORE_ENABLE_BROKER_ON_WINDOWS%\"==\"false\" exit /b 0\necho someone@example.invalid AADSTS70043: expired 1>&2\nexit /b 1\n")
            self.assertEqual(a.az("account"), (False, "AADSTS70043"))                  # fetching a token goes the same way as signing in
            az.write_text("@echo off\nping -n 30 127.0.0.1\n")
            begin = time.monotonic()
            self.assertEqual(a.az("login", limit=1), (False, "timeout"))
            self.assertLess(time.monotonic() - begin, 8)


if __name__ == "__main__":
    unittest.main()
