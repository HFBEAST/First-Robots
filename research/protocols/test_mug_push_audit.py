"""103 repeat removal. No simulator steps."""
import unittest

from research.protocols import mug_push_audit as audit


class RepeatTests(unittest.TestCase):
    def test_only_exact_repeats_are_dropped(self):
        a, b = dict(path=dict(entry=[1]), reason="x"), dict(path=dict(entry=[2]), reason="x")
        self.assertEqual(audit.without_repeats(dict(attempts=[a, b, dict(a)]))["attempts"], [a, b])
        with self.assertRaisesRegex(ValueError, "two outcomes"):
            audit.without_repeats(dict(attempts=[a, dict(a, reason="y")]))


if __name__ == "__main__":
    unittest.main()
