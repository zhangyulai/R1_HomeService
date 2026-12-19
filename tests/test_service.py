"""Fast sanity and negative tests on actual models, no mocked physics."""

import unittest
from pathlib import Path
import numpy as np
import mujoco as mj
from scripts.safety import inside
from scripts.scenes import shapes
from tasks.mission import Mission
from environments.scene import model, START, PICK, DEST, handle
from planning.grid import route
from planning.velocity import command_goal


class Service(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = model()

    def test_export(self):
        train = mj.MjModel.from_xml_path(str(inside("assets/scenes/train.xml")))
        home = mj.MjModel.from_xml_path(str(inside("assets/scenes/home.xml")))
        for m in (self.m, train, home):
            np.testing.assert_allclose(shapes(m), shapes(self.m), atol=1e-9)
            self.assertEqual((m.nq, m.nv, m.nu, m.neq, m.nmocap), (45, 43, 30, 0, 0))
            self.assertEqual(m.joint("can_free").type[0], mj.mjtJoint.mjJNT_FREE)
            self.assertEqual(m.joint("fridge_hinge").type[0], mj.mjtJoint.mjJNT_HINGE)
            self.assertAlmostEqual(m.body("can").mass[0], 0.35)
            self.assertEqual(m.joint("fridge_hinge").axis.tolist(), [0, -1, 0])
            self.assertNotIn(m.joint("fridge_hinge").id, m.actuator_trnid[:, 0])
            self.assertNotIn(m.joint("can_free").id, m.actuator_trnid[:, 0])

    def test_nominal_and_blocked_route(self):
        path = route(START, PICK, True)
        np.testing.assert_allclose(path, [START[:2], PICK[:2]])
        with self.assertRaises(ValueError):
            route(START, np.array([2.68, 0.0, 0.0]), True)

    def test_velocity_envelope(self):
        np.testing.assert_allclose(command_goal(DEST, 0.2, 0.1, 0, 2), [-2.4, -0.2, np.pi])
        with self.assertRaises(ValueError):
            command_goal(START, 1, 0, 0, 2)

    def test_safe_paths(self):
        for name in ("/tmp/no_file", "../old", "outputs/../../../other"):
            with self.assertRaises(ValueError):
                inside(name)

    def test_too_far_to_grasp(self):
        r = Mission(self.m, "fridge").r
        with self.assertRaises(ValueError):
            r.arm.solve(r.q, r.tcp + [2, 0, 0])

    def test_timeout_recovery(self):
        mission = Mission(self.m, "fridge")
        r = mission.r
        mission.execute = lambda: mission.stage(
            "IDLE", lambda: True, 0.12, lambda: r.wait(0.5), lambda: True
        )
        result = mission.run()
        self.assertFalse(result["passed"])
        self.assertIn("timeout", result["failure"])
        self.assertEqual([e["state"] for e in result["stages"]], ["IDLE", "RECOVERY", "FAILED"])

    def test_initial_free_body(self):
        r = Mission(self.m, "fridge").r
        np.testing.assert_allclose(handle(0), r.knob, atol=1e-6)
        self.assertTrue(np.all(r.d.qvel == 0))
        r.wait(0.5)
        self.assertTrue(r.contact[0] and r.stable())
        self.assertFalse(r.d.qfrc_applied.any() or r.d.xfrc_applied.any())


if __name__ == "__main__":
    unittest.main()
