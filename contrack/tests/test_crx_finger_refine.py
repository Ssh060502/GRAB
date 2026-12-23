"""Optional integration test. Set CRX_RIGHT_URDF to the mesh-backed ConTrack URDF."""
import os
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crx_sharpa_geometry import CrxSharpaKinematics


@unittest.skipUnless(os.environ.get("CRX_RIGHT_URDF"), "requires CRX_RIGHT_URDF with collision meshes")
class FingerRefinementTest(unittest.TestCase):
    def test_hammer_reset_and_speed(self):
        from crx_finger_refine import refine, validate
        model = CrxSharpaKinematics(os.environ["CRX_RIGHT_URDF"], "right")
        reset = [.358091, -.3491, 1.3963, .068259, .189103,
                 .196877, -.027751, 1.554174, 0, .432254, .045867, 1.387919, 0,
                 .452934, -.212325, 1.44636, 0, 0, .248826, -.317134, 1.7453, .056515]
        raw = np.tile(reset, (5, 1))
        with self.assertRaisesRegex(ValueError, "clearance"):
            validate(model, raw, 40)
        raw[2, 7] -= .7
        original = raw.copy()
        new = refine(model, raw, 40)
        np.testing.assert_array_equal(raw, original)
        self.assertTrue((np.abs(np.diff(new, axis=0))*40 <= model.velocity_limits(model.hand_names)).all())
        validate(model, new, 40)
        raw[0, 0] = np.nan
        with self.assertRaises(ValueError):
            refine(model, raw, 40)


if __name__ == "__main__":
    unittest.main()
