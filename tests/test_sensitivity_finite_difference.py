"""Finite-difference checks for SIMP compliance sensitivities.

These tests compare the analytical derivative returned by the optimiser
against the derivative of the actual discrete objective C = F(x)^T U(x).
They cover both fixed external loads and density-dependent self-weight.
"""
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


class ComplianceSensitivityFiniteDifferenceTests(unittest.TestCase):
    def setUp(self):
        self.domain = Domain3D(
            Lx=400.0, Ly=100.0, Lz=100.0,
            nx=4, ny=2, nz=2,
            E=210000.0, nu=0.30, f_k=355.0, f_d=355.0,
            material_type="steel", material_name="Steel S355",
            gamma_kn_m3=78.5,
        )
        self.domain.add_support_box(
            [0.0, 0.0], [0.0, 100.0], [0.0, 100.0], dofs="xyz"
        )
        self.domain.add_point_load(
            [400.0, 50.0, 50.0], [0.0, 0.0, -1000.0]
        )
        self.opt = TopologyOptimiser3DCompliance(
            self.domain, volfrac=0.8, penal_k=3.0, rmin_mm=80.0
        )
        self.x = np.full((4, 2, 2), 0.7)
        self.x[self.domain.passive_mask == 1.0] = 1.0
        # An interior designable element, away from the fixed support face.
        self.element = (2, 1, 1)

    def _objective(self, density, include_self_weight):
        U, _, _ = self.opt.assemble_and_solve_static(
            density, include_self_weight=include_self_weight
        )
        F = self.domain.F.copy()
        if include_self_weight:
            F += self.opt.compute_self_weight_vector(density)
        return float(F @ U)

    def test_analytical_sensitivity_matches_finite_difference_with_and_without_self_weight(self):
        step = 1.0e-4
        for include_self_weight in (False, True):
            with self.subTest(include_self_weight=include_self_weight):
                U, _, _ = self.opt.assemble_and_solve_static(
                    self.x, include_self_weight=include_self_weight
                )
                analytical = float(
                    self.opt.compute_compliance_sensitivity(
                        U, self.x, include_self_weight=include_self_weight
                    )[self.element]
                )

                x_plus = self.x.copy()
                x_minus = self.x.copy()
                x_plus[self.element] += step
                x_minus[self.element] -= step
                c_plus = self._objective(x_plus, include_self_weight)
                c_minus = self._objective(x_minus, include_self_weight)
                finite_difference = (c_plus - c_minus) / (2.0 * step)

                self.assertTrue(np.isfinite(analytical))
                self.assertTrue(np.isfinite(finite_difference))
                self.assertNotAlmostEqual(finite_difference, 0.0, delta=1.0e-10)
                np.testing.assert_allclose(
                    analytical, finite_difference, rtol=2.0e-2, atol=1.0e-7
                )


if __name__ == "__main__":
    unittest.main()
