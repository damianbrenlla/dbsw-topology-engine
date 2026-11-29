import importlib, os, sys, types, unittest
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
if "core" not in sys.modules:
    pkg = types.ModuleType("core"); pkg.__path__ = [os.path.join(ROOT, "python_core")]
    sys.modules["core"] = pkg
from core import isosurface  # noqa: E402
from core.domain import Domain3D  # noqa: E402
from core.solvers import TopologyOptimiser3DCompliance as Opt  # noqa: E402


class SolidNodeMaskTests(unittest.TestCase):
    def test_mask_covers_only_nodes_touching_material(self):
        x = np.full((4, 3, 2), 0.001)
        x[1, 1, 0] = 1.0
        m = isosurface.solid_node_mask(x, 0.5)
        self.assertEqual(m.shape, (5, 4, 3))
        self.assertEqual(int(m.sum()), 8)           # exactly the 8 corners of one element
        self.assertTrue(m[1:3, 1:3, 0:2].all())

    def test_sampling_ignores_void_nodes(self):
        nx, ny, nz = 4, 3, 2
        grid = np.zeros((nx + 1, ny + 1, nz + 1))
        mask = np.zeros_like(grid, dtype=bool)
        mask[:3] = True                               # material nodes carry u = 1
        grid[:3] = 1.0
        grid[3:] = 500.0                              # void nodes with a huge spurious sag
        # vertex between node planes 2 and 3 in nodal coords -> padded coords + OFFSET
        v = np.array([[2.5 + isosurface.OFFSET, 1.0 + isosurface.OFFSET, 1.0 + isosurface.OFFSET]])
        out = isosurface.sample_nodal_solid_weighted(grid, mask, v)
        self.assertAlmostEqual(float(out[0]), 1.0, places=9)

    def test_sampling_matches_trilinear_when_all_nodes_are_material(self):
        rng = np.random.default_rng(0)
        grid = rng.normal(size=(5, 4, 3))
        mask = np.ones_like(grid, dtype=bool)
        q = np.array([[1.3, 2.2, 0.7], [3.9, 0.1, 1.9]])
        v = q + isosurface.OFFSET
        got = isosurface.sample_nodal_solid_weighted(grid, mask, v)
        want = [isosurface.trilinear_nodal(grid, qi, 4, 3, 2) for qi in q]
        np.testing.assert_allclose(got, want, rtol=1e-10)


class VoidBayLegendTests(unittest.TestCase):
    def test_void_nodes_can_exceed_material_maximum_under_self_weight(self):
        """Regression for the washed-out displacement legend."""
        nx, ny, nz = 20, 10, 3
        d = Domain3D(6000, 3000, 300, nx, ny, nz, E=33000, nu=0.2, f_k=30, f_d=17,
                     material_type="concrete", gamma_kn_m3=25.0)
        d.add_support_box([0, 0], [0, 3000], [0, 300], dofs="xyz")
        d.add_point_load([6000, 0, 300], [0, 0, -30e3])
        d.add_point_load([6000, 3000, 300], [0, 0, -30e3])
        o = Opt(d, volfrac=0.5, penal_k=3.0, rmin_mm=150)
        x = np.ones((nx, ny, nz)); x[5:, 2:8, :] = 0.001
        x[d.passive_mask == 1] = 1.0
        o.penal_k = 3.0
        U, _, _ = o.assemble_and_solve_static(x, include_self_weight=True)
        uz = np.abs(U.reshape(-1, 3)[:, 2])
        mask = isosurface.solid_node_mask(x, 0.5).reshape(-1)
        self.assertGreater(uz.max(), 1.2 * uz[mask].max())   # the old legend maximum
        self.assertFalse(mask[int(np.argmax(uz))])           # and it sits on a void node


class ConvergenceTests(unittest.TestCase):
    def _opt(self):
        d = Domain3D(600, 100, 100, 6, 2, 2)
        d.add_support_box([0, 0], [0, 100], [0, 100]); d.add_point_load([600, 50, 100], [0, 0, -1e3])
        return Opt(d, volfrac=0.5)

    def test_settled_final_stage_is_reported_converged_despite_max_change_floor(self):
        o = self._opt()
        n = 30
        o.history["compliance"] = [1.0 + 0.5 / (i + 1) for i in range(n - 8)] + [1.0] * 8
        o.history["beta"] = [0.0] * 10 + [8.0] * (n - 10)
        o.history["change"] = [0.04] * n                      # stuck at the tightened move limit
        o.history["mean_change"] = [0.05] * (n - 8) + [0.0005] * 8
        self.assertTrue(o.has_converged())

    def test_not_converged_while_beta_still_changing_or_compliance_moving(self):
        o = self._opt()
        n = 30
        o.history["compliance"] = [1.0] * n
        o.history["mean_change"] = [0.0001] * n
        o.history["beta"] = [0.0] * 20 + [4.0] * 7 + [8.0] * 3
        self.assertFalse(o.has_converged())                   # beta changed within the window
        o.history["beta"] = [0.0] * 10 + [8.0] * 20
        o.history["compliance"] = [1.0 + 0.2 * (i % 2) for i in range(n)]
        self.assertFalse(o.has_converged())                   # compliance still oscillating


if __name__ == "__main__":
    unittest.main()
