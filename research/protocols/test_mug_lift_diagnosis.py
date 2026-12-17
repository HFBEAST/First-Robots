"""Control isolation checks for the 285 degree diagnosis. No simulator steps."""
import unittest

from research.protocols.mug_lift_diagnosis import swap, targets


class DiagnosisTests(unittest.TestCase):
    def test_one_field_replacement_and_no_aliasing(self):
        e = ([.33, .01], 283., [.35, .12])
        t = ([.34, .02], 285., [.36, .13])
        for index, code in enumerate(("TEE", "ETE", "EET")):
            mixed = swap(code, e, t)
            self.assertEqual([k for k in range(3) if mixed[k] != e[k]], [index])
            self.assertEqual(mixed[index], t[index])
            mixed[0][0] = 0.
        self.assertEqual((e[0][0], t[0][0]), (.33, .34))

    def test_input_center_and_destination_are_distinct(self):
        exp = dict(part="body", dy_mm=-2)
        styles = dict(body=dict(xy_offset_m=[0, .015]))
        result = targets(styles, ([.33, .01], 285., [.35, .12]), exp)
        self.assertEqual(result["source_xy_m"], [.33, .01])
        self.assertEqual(result["destination_xy_m"], [.35, .12])
        self.assertAlmostEqual(result["body"]["xy_offset_m"][1], .013)
        self.assertEqual(styles["body"]["xy_offset_m"][1], .015)
