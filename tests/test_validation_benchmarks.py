"""Additional structural validation benchmarks for the DBSW 3D SIMP engine.

These are numerical regression/qualitative topology tests, not design-code
verification. They deliberately exercise the existing Domain3D and
TopologyOptimiser3DCompliance APIs without changing the solver.
"""
import os
import sys
import types
import unittest

import numpy as np

CORE_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "python_core")
)
sys.path.insert(0, CORE_PATH)
core_package = types.ModuleType("core")
core_package.__path__ = [CORE_PATH]
sys.modules.setdefault("core", core_package)

from core.domain import Domain3D
from core.solvers import TopologyOptimiser3DCompliance
from core.isosurface import display_iso_level

try:
    from scipy.ndimage import label
    HAVE_SCIPY_NDIMAGE = True
except ImportError:
    HAVE_SCIPY_NDIMAGE = False


@unittest.skipUnless(HAVE_SCIPY_NDIMAGE, "scipy.ndimage not installed")
class SimplySupportedBeamBenchmarkTests(unittest.TestCase):
    """Qualitative 3D simply-supported beam benchmark.

    2400 x 300 x 600 mm steel beam, 10 kN downward midspan load,
    35% volume fraction, 24 x 6 x 8 mesh. The supports intentionally mirror
    the application's simply_supported preset: left end xyz, right end yz,
    along the bottom z=0 edge.
    """

    @classmethod
    def setUpClass(cls):
        d = Domain3D(
            Lx=2400.0, Ly=300.0, Lz=600.0,
            nx=24, ny=6, nz=8, E=210000.0, nu=0.3,
        )
        d.add_support_box([0.0, 0.0], [0.0, 300.0], [0.0, 0.0], dofs="xyz")
        d.add_support_box([2400.0, 2400.0], [0.0, 300.0], [0.0, 0.0], dofs="yz")
        d.add_point_load([1200.0, 150.0, 600.0], [0.0, 0.0, -10000.0])

        volfrac = 0.35
        opt = TopologyOptimiser3DCompliance(
            d, volfrac=volfrac, penal_k=1.0, rmin_mm=150.0
        )
        passive_solid = d.passive_mask == 1.0
        passive_void = d.passive_mask == 0.0
        free = ~(passive_solid | passive_void)
        fixed_volume = (
            float(np.count_nonzero(passive_solid))
            + 0.001 * float(np.count_nonzero(passive_void))
        )
        free_density = (volfrac * d.n_elems - fixed_volume) / max(
            int(np.count_nonzero(free)), 1
        )
        x0 = np.full((d.nx, d.ny, d.nz), np.clip(free_density, 0.001, 1.0))
        x0[passive_solid] = 1.0
        x0[passive_void] = 0.001
        opt.initialise_design(x0)

        iterations = 80
        for i in range(iterations):
            opt.optimisation_step(
                i, iterations, 1.0, 3.0, 0.5, move_limit=0.2
            )

        iso = display_iso_level(opt.x, volfrac)
        solid = opt.x >= iso
        labels, n_components = label(
            solid, structure=np.ones((3, 3, 3), dtype=int)
        )
        thresholded_compliance, thresholded_volume = (
            opt.thresholded_compliance(iso)
        )

        # Reference compliance for the same supported, fully solid domain.
        solid_opt = TopologyOptimiser3DCompliance(
            d, volfrac=1.0, penal_k=1.0
        )
        U_solid, _, _ = solid_opt.assemble_and_solve_static(
            np.ones((d.nx, d.ny, d.nz))
        )
        solid_compliance = float(d.F @ U_solid)

        cls.domain = d
        cls.optimiser = opt
        cls.solid = solid
        cls.labels = labels
        cls.n_components = n_components
        cls.thresholded_compliance = thresholded_compliance
        cls.thresholded_volume = thresholded_volume
        cls.solid_compliance = solid_compliance

    def test_physical_and_thresholded_volume_are_held(self):
        self.assertAlmostEqual(float(np.mean(self.optimiser.x)), 0.35, delta=1e-3)
        self.assertAlmostEqual(self.thresholded_volume, 0.35, delta=0.03)

    def test_main_load_path_connects_both_supports(self):
        counts = np.bincount(self.labels.ravel())[1:]
        self.assertGreater(counts.size, 0)
        main_label = 1 + int(np.argmax(counts))
        main_fraction = float(counts.max()) / float(np.count_nonzero(self.solid))
        self.assertGreater(main_fraction, 0.85)

        # The left and right end support regions must both meet the dominant
        # material component.
        self.assertTrue(np.any(self.labels[0, :, :] == main_label))
        self.assertTrue(np.any(self.labels[-1, :, :] == main_label))

        # Point load is applied at node (12, 3, 8); its adjacent element
        # neighbourhood is x=11..12, y=2..3, z=7.
        load_neighbourhood = self.labels[11:13, 2:4, 7:8]
        self.assertTrue(np.any(load_neighbourhood == main_label))

    def test_thresholded_design_has_finite_compliance(self):
        self.assertIsNotNone(self.thresholded_compliance)
        self.assertTrue(np.isfinite(self.thresholded_compliance))
        self.assertGreater(self.thresholded_compliance, 0.0)
        graded_compliance = float(self.optimiser.history["compliance"][-1])
        self.assertTrue(np.isfinite(graded_compliance))
        self.assertGreater(graded_compliance, 0.0)
        # A deliberately broad qualitative bound: the 35% design should not
        # be orders of magnitude more compliant than the full-solid reference.
        self.assertLess(graded_compliance / self.solid_compliance, 10.0)
        self.assertLess(self.thresholded_compliance / graded_compliance, 5.0)


class AnisotropicLineSupportBenchmarkTests(unittest.TestCase):
    """Check that an off-grid line support captures the intended DOFs.

    The mesh spacings are dx=166.67, dy=33.33, dz=50 mm. The support line is
    deliberately offset from both the y and z node planes; nearest-node
    snapping must still capture a continuous row of nodes.
    """

    def test_off_grid_line_support_captures_expected_nodes_and_dofs(self):
        d = Domain3D(
            Lx=6000.0, Ly=300.0, Lz=600.0,
            nx=36, ny=9, nz=12,
        )
        self.assertNotAlmostEqual(d.dx, d.dy)
        self.assertNotAlmostEqual(d.dx, d.dz)
        self.assertNotAlmostEqual(d.dy, d.dz)

        y_requested = 17.0
        z_requested = 25.0
        d.add_line_support(
            [0.0, y_requested, z_requested],
            [d.Lx, y_requested, z_requested],
            dofs="yz",
        )

        group = d.support_groups[-1]
        self.assertEqual(group["type"], "line")
        self.assertEqual(group["dofs"], "yz")
        self.assertEqual(len(group["nodes"]), d.nx + 1)

        node_grid = d._get_node_grid()
        expected_y = int(round(y_requested / d.dy))
        expected_z = int(round(z_requested / d.dz))
        expected_nodes = {
            int(node_grid[ix, expected_y, expected_z])
            for ix in range(d.nx + 1)
        }
        self.assertEqual(set(group["nodes"]), expected_nodes)

        expected_fixed = {
            dof
            for node in expected_nodes
            for dof in (3 * node + 1, 3 * node + 2)
        }
        self.assertEqual(set(d.fixed_dofs), expected_fixed)
        self.assertFalse(any(dof % 3 == 0 for dof in d.fixed_dofs))


class SelfWeightDisplacementBenchmarkTests(unittest.TestCase):
    """Compare the static response with self-weight disabled and enabled."""

    def test_self_weight_adds_correct_mass_and_increases_downward_deflection(self):
        gamma_kn_m3 = 25.0
        d = Domain3D(
            Lx=600.0, Ly=100.0, Lz=200.0,
            nx=6, ny=2, nz=4,
            E=210000.0, nu=0.3,
            gamma_kn_m3=gamma_kn_m3,
        )
        d.add_support_box([0.0, 0.0], [0.0, 100.0], [0.0, 200.0], dofs="xyz")
        d.add_point_load([600.0, 50.0, 100.0], [0.0, 0.0, -1000.0])

        opt = TopologyOptimiser3DCompliance(d, volfrac=1.0, penal_k=1.0)
        x = np.ones((d.nx, d.ny, d.nz), dtype=float)

        self_weight = opt.compute_self_weight_vector(x)
        expected_weight = (
            gamma_kn_m3 * 1e-6 * d.Lx * d.Ly * d.Lz
        )
        self.assertAlmostEqual(
            float(np.sum(self_weight[2::3])),
            -expected_weight,
            delta=1e-9 * max(expected_weight, 1.0),
        )
        self.assertAlmostEqual(float(np.sum(self_weight[0::3])), 0.0, places=10)
        self.assertAlmostEqual(float(np.sum(self_weight[1::3])), 0.0, places=10)

        U_without, _, _ = opt.assemble_and_solve_static(
            x, include_self_weight=False
        )
        U_with, _, _ = opt.assemble_and_solve_static(
            x, include_self_weight=True
        )

        self.assertTrue(np.all(np.isfinite(U_without)))
        self.assertTrue(np.all(np.isfinite(U_with)))
        max_uz_without = float(np.max(np.abs(U_without[2::3])))
        max_uz_with = float(np.max(np.abs(U_with[2::3])))
        self.assertGreater(max_uz_without, 0.0)
        self.assertGreater(max_uz_with, max_uz_without)

        # The gravity contribution must act downwards, not counteract the
        # applied downward point load.
        self.assertLess(float(np.min(U_with[2::3])), float(np.min(U_without[2::3])))


if __name__ == "__main__":
    unittest.main()
