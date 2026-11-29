"""Directional-load and support-reaction equilibrium regressions."""
import os
import sys
import types
import unittest

import numpy as np

CORE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python_core"))
sys.path.insert(0, CORE_PATH)
core_package = types.ModuleType("core")
core_package.__path__ = [CORE_PATH]
sys.modules.setdefault("core", core_package)

from core.domain import Domain3D
from core.solvers import TopologyOptimiser3DCompliance


class DirectionalLoadAndReactionTests(unittest.TestCase):
    def _run_case(self, force):
        Lx, Ly, Lz = 400.0, 100.0, 100.0
        domain = Domain3D(
            Lx=Lx, Ly=Ly, Lz=Lz,
            nx=4, ny=2, nz=2,
            E=210000.0, nu=0.30, f_k=355.0, f_d=355.0,
            material_type="steel", material_name="Steel S355",
            gamma_kn_m3=0.0,
        )
        domain.add_support_box([0.0, 0.0], [0.0, Ly], [0.0, Lz], dofs="xyz")
        domain.add_point_load([Lx, Ly / 2.0, Lz / 2.0], force)

        opt = TopologyOptimiser3DCompliance(
            domain, volfrac=1.0, penal_k=1.0, rmin_mm=80.0
        )
        density = np.ones((domain.nx, domain.ny, domain.nz))
        U, K, _ = opt.assemble_and_solve_static(density, include_self_weight=False)
        reactions = opt.compute_reactions(
            U, K, x=density, include_self_weight=False
        )
        return domain, U, reactions

    def test_each_global_load_axis_has_finite_displacement_and_balanced_reaction(self):
        cases = (
            (1000.0, 0.0, 0.0),
            (0.0, 1000.0, 0.0),
            (0.0, 0.0, -1000.0),
        )
        for force in cases:
            with self.subTest(force=force):
                domain, U, reactions = self._run_case(force)
                self.assertTrue(np.all(np.isfinite(U)))
                axis = int(np.flatnonzero(np.asarray(force))[0])
                self.assertGreater(float(np.max(np.abs(U.reshape(-1, 3)[:, axis]))), 0.0)

                applied = np.array(reactions["global_applied_N"])
                reaction = np.array(reactions["global_reaction_N"])
                expected = np.asarray(force)
                np.testing.assert_allclose(applied, expected, rtol=1e-10, atol=1e-8)
                np.testing.assert_allclose(
                    applied + reaction, np.zeros(3), rtol=1e-5, atol=1e-3
                )

                self.assertEqual(len(reactions["groups"]), 1)
                np.testing.assert_allclose(
                    reactions["groups"][0]["resultant_N"],
                    reaction,
                    rtol=1e-5,
                    atol=1e-3,
                )

    def test_transverse_reaction_moment_balances_applied_tip_moment(self):
        Lx, Ly, Lz = 400.0, 100.0, 100.0
        for force in ((0.0, 1000.0, 0.0), (0.0, 0.0, -1000.0)):
            with self.subTest(force=force):
                _, _, reactions = self._run_case(force)
                applied_moment = np.cross(
                    np.array([Lx, 0.0, 0.0]), np.asarray(force, dtype=float)
                )
                support_moment = np.asarray(reactions["groups"][0]["moment_Nmm"])
                np.testing.assert_allclose(
                    support_moment, -applied_moment, rtol=1e-5, atol=1e-2
                )


if __name__ == "__main__":
    unittest.main()
