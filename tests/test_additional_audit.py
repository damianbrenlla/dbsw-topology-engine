"""Additional support, stress-recovery and solver-stability regressions."""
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


def make_domain():
    return Domain3D(
        Lx=600.0, Ly=200.0, Lz=200.0,
        nx=6, ny=4, nz=4,
        E=210000.0, nu=0.30, f_k=355.0, f_d=355.0,
        material_type="steel", material_name="Steel S355",
        gamma_kn_m3=78.5,
    )


class AdditionalAuditRegressionTests(unittest.TestCase):
    def test_overlapping_supports_do_not_double_count_reactions(self):
        domain = make_domain()
        domain.add_support_box([0.0, 0.0], [0.0, 200.0], [0.0, 200.0], dofs="xyz")
        domain.add_support_box([0.0, 0.0], [0.0, 200.0], [0.0, 200.0], dofs="xyz")
        domain.add_point_load([600.0, 100.0, 100.0], [1000.0, -500.0, -250.0])
        opt = TopologyOptimiser3DCompliance(domain, volfrac=1.0, penal_k=1.0, rmin_mm=200.0)
        density = np.ones((domain.nx, domain.ny, domain.nz))
        U, K, _ = opt.assemble_and_solve_static(density)
        result = opt.compute_reactions(U, K, x=density)
        self.assertEqual(len(result["groups"]), 1)
        group_reaction = np.asarray(result["groups"][0]["resultant_N"])
        global_reaction = np.asarray(result["global_reaction_N"])
        np.testing.assert_allclose(group_reaction, global_reaction, rtol=1e-7, atol=1e-5)
        np.testing.assert_allclose(
            np.asarray(result["global_applied_N"]) + global_reaction,
            np.zeros(3), rtol=1e-5, atol=1e-3
        )

    def test_overlapping_supports_with_different_dofs_allocate_each_component_once(self):
        domain = make_domain()
        domain.add_support_box([0.0, 0.0], [0.0, 200.0], [0.0, 200.0], dofs="x")
        domain.add_support_box([0.0, 0.0], [0.0, 200.0], [0.0, 200.0], dofs="yz")
        domain.add_point_load([600.0, 100.0, 100.0], [1000.0, -500.0, -250.0])
        opt = TopologyOptimiser3DCompliance(domain, volfrac=1.0, penal_k=1.0, rmin_mm=200.0)
        density = np.ones((domain.nx, domain.ny, domain.nz))
        U, K, _ = opt.assemble_and_solve_static(density)
        result = opt.compute_reactions(U, K, x=density)
        self.assertEqual(len(result["groups"]), 2)
        summed = np.sum([g["resultant_N"] for g in result["groups"]], axis=0)
        np.testing.assert_allclose(summed, result["global_reaction_N"], rtol=1e-7, atol=1e-5)

    def test_anisotropic_line_support_captures_nodes_and_registers_group(self):
        domain = Domain3D(
            Lx=6000.0, Ly=300.0, Lz=600.0,
            nx=36, ny=9, nz=12,
        )
        domain.add_line_support([0.0, 16.0, 24.0], [6000.0, 16.0, 24.0], dofs="xyz")
        self.assertEqual(len(domain.support_groups), 1)
        group = domain.support_groups[0]
        self.assertGreaterEqual(len(group["nodes"]), 36)
        self.assertEqual(len(domain.fixed_dofs), 3 * len(group["nodes"]))
        self.assertTrue(all(0 <= n < domain.n_nodes for n in group["nodes"]))

    def test_line_support_rejects_out_of_domain_endpoint(self):
        domain = make_domain()
        with self.assertRaisesRegex(ValueError, "inside the domain"):
            domain.add_line_support([-1.0, 0.0, 0.0], [600.0, 0.0, 0.0])

    def test_stress_recovery_uses_simp_effective_constitutive_factor(self):
        domain = make_domain()
        opt = TopologyOptimiser3DCompliance(domain, volfrac=0.5, penal_k=3.0, rmin_mm=200.0)
        rng = np.random.default_rng(42)
        U = rng.normal(0.0, 1.0e-4, domain.ndof)
        opt.x[:] = 1.0
        full_density_stress = opt.recover_element_stress_field(U)
        opt.x[:] = 0.5
        effective_stress = opt.recover_element_stress_field(U)
        factor = (opt.Emin / opt.Emax) + 0.5**opt.penal_k * (1.0 - opt.Emin / opt.Emax)
        np.testing.assert_allclose(
            effective_stress, full_density_stress * factor,
            rtol=1e-10, atol=1e-10
        )

    def test_no_tension_heuristic_preserves_negative_oc_sensitivity(self):
        domain = make_domain()
        opt = TopologyOptimiser3DCompliance(
            domain, volfrac=0.9, penal_k=3.0, rmin_mm=200.0,
            notension_weight=3.0,
        )
        base = -np.ones((domain.nx, domain.ny, domain.nz))
        penalty = np.full_like(base, 1.0e9)
        combined = opt.combine_notension_sensitivity(base, penalty, np.full_like(base, 0.9))
        self.assertTrue(np.all(np.isfinite(combined)))
        self.assertTrue(np.all(combined < 0.0))
        self.assertTrue(np.all(combined > -1.0e-5))

    def test_unrestrained_rigid_body_model_fails_cleanly(self):
        domain = make_domain()
        domain.add_point_load([600.0, 100.0, 100.0], [1000.0, 0.0, 0.0])
        opt = TopologyOptimiser3DCompliance(domain, volfrac=1.0, penal_k=1.0, rmin_mm=200.0)
        with self.assertRaisesRegex(RuntimeError, "no restrained|failed|non-positive|equilibrium"):
            opt.assemble_and_solve_static(np.ones((domain.nx, domain.ny, domain.nz)))


if __name__ == "__main__":
    unittest.main()
