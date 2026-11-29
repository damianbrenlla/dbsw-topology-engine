"""Regression tests for the accuracy audit fixes.

Covers: isosurface half-element offset (volume fraction 1 geometry), exact
filter/projection chain rule, physical filter radius, smooth self-weight mass,
symmetric passive protection, full optimiser convergence/binarisation.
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
from core import isosurface

try:
    import skimage  # noqa: F401
    HAVE_SKIMAGE = True
except ImportError:  # CI without scikit-image
    HAVE_SKIMAGE = False


def mesh_volume(verts, faces):
    tri = verts[faces]
    return abs(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0)


@unittest.skipUnless(HAVE_SKIMAGE, "scikit-image not installed")
class IsosurfaceGeometryTests(unittest.TestCase):
    def test_full_density_beam_has_original_dimensions_and_volume(self):
        L = (6000.0, 300.0, 600.0)
        n = (36, 9, 12)
        d = [l / k for l, k in zip(L, n)]
        x = np.ones(n)
        _, v, f = isosurface.extract_isosurface_mesh(x, None, *d, *L, target_volfrac=1.0)
        np.testing.assert_allclose(v.min(axis=0), 0.0, atol=1e-6)
        np.testing.assert_allclose(v.max(axis=0), L, atol=1e-6)
        # Marching cubes chamfers the 12 box edges slightly (<1% of volume);
        # before the fix the surface lost ~11%.
        self.assertGreater(mesh_volume(v, f) / np.prod(L), 0.985)

    def test_partial_block_is_placed_at_element_edges(self):
        L = (1000.0, 100.0, 100.0)
        n = (10, 2, 2)
        d = [l / k for l, k in zip(L, n)]
        x = np.full(n, 0.001)
        x[3:6, :, :] = 1.0  # elements 3,4,5 -> physical x in [300, 600]
        _, v, f = isosurface.extract_isosurface_mesh(x, None, *d, *L, target_volfrac=0.3)
        self.assertGreater(v[:, 0].min(), 250.0)
        self.assertLess(v[:, 0].max(), 650.0)
        # block volume is 300*100*100 up to the interpolated side faces (< one cell)
        vol = mesh_volume(v, f)
        self.assertAlmostEqual(vol / (300.0 * 100.0 * 100.0), 1.0, delta=0.2)

    def test_displacement_sampling_uses_nodal_coordinates(self):
        # linear nodal field u = x must be reproduced at the surface vertices
        nx, ny, nz = 4, 2, 2
        grid = np.arange(nx + 1, dtype=float)[:, None, None] * np.ones((1, ny + 1, nz + 1))
        for p in (0.5, 2.5, nx + 0.5):  # padded coordinates
            q = np.array([p - isosurface.OFFSET, 1.0, 1.0])
            self.assertAlmostEqual(isosurface.trilinear_nodal(grid, q, nx, ny, nz), p - 0.5)


class StressColourSamplingTests(unittest.TestCase):
    def test_surface_vertices_ignore_void_neighbours(self):
        # solid block with constant stress 100 MPa surrounded by void (stress 0)
        n = (8, 4, 4)
        stress = np.zeros(n)
        dens = np.full(n, 0.001)
        stress[2:6] = 100.0
        dens[2:6] = 1.0
        rng = np.random.default_rng(0)
        # vertices on the block surface (padded coords, between solid and void cells)
        verts = np.column_stack([rng.uniform(2.5, 6.5, 200), rng.uniform(1.0, 4.0, 200), rng.uniform(1.0, 4.0, 200)])
        verts[:, 0] = np.where(rng.random(200) < 0.5, 2.5, 6.5)  # exactly on the faces
        s = isosurface.sample_solid_weighted(stress, dens, verts)
        np.testing.assert_allclose(s, 100.0, rtol=1e-3)


class FilterAndProjectionTests(unittest.TestCase):
    def setUp(self):
        self.domain = Domain3D(Lx=600.0, Ly=100.0, Lz=200.0, nx=6, ny=2, nz=4)
        self.domain.add_support_box([0, 0], [0, 100], [0, 200])
        self.domain.add_point_load([600, 50, 100], [0, 0, -1e4])

    def test_filter_radius_is_physical_and_mesh_independent_where_resolved(self):
        radii = []
        for k in (1, 2):
            d = Domain3D(Lx=6000.0, Ly=300.0, Lz=600.0, nx=36 * k, ny=9 * k, nz=12 * k)
            o = TopologyOptimiser3DCompliance(d, volfrac=0.5, rmin_mm=300.0)
            radii.append(o.filter_radii_mm.copy())
            # kernel support in mm never exceeds the requested radius by more than one cell
            half = (np.array(o.filter_kernel.shape) - 1) // 2
            spans = half * np.array([d.dx, d.dy, d.dz])
            self.assertTrue(np.all(spans <= o.filter_radii_mm + np.array([d.dx, d.dy, d.dz])))
        np.testing.assert_allclose(radii[0], radii[1])

    def test_projection_chain_rule_matches_finite_difference(self):
        o = TopologyOptimiser3DCompliance(self.domain, volfrac=0.5, rmin_mm=120.0)
        rng = np.random.default_rng(1)
        xd = rng.uniform(0.2, 0.8, (6, 2, 4))
        w = rng.normal(size=xd.shape)
        for beta in (0.0, 2.0, 8.0):
            f = lambda z: float(np.sum(w * o.project(o.filter_density(z), beta)))
            g = o.density_chain_rule(w, xd, beta)
            for idx in [(0, 0, 0), (3, 1, 2), (5, 1, 3)]:
                h = 1e-6
                zp, zm = xd.copy(), xd.copy()
                zp[idx] += h
                zm[idx] -= h
                self.assertAlmostEqual((f(zp) - f(zm)) / (2 * h), g[idx], delta=1e-5 * max(1.0, abs(g[idx])))

    def test_oc_with_projection_meets_physical_volume(self):
        o = TopologyOptimiser3DCompliance(self.domain, volfrac=0.4, rmin_mm=120.0)
        o.initialise_design(np.full((6, 2, 4), 0.4))
        for beta in (0.0, 4.0):
            xd = o.x_design
            dc = -np.random.default_rng(2).uniform(0.5, 1.5, xd.shape)
            dv = o.density_chain_rule(np.ones_like(xd), xd, beta)
            new = o.optimality_criteria_update(
                o.density_chain_rule(dc, xd, beta), x=xd,
                physical=lambda z: o.physical_density(z, beta), dv=dv)
            self.assertLessEqual(float(np.mean(o.physical_density(new, beta))), 0.4 + 1e-6)


class SelfWeightAndPassiveTests(unittest.TestCase):
    def test_mass_factor_is_continuous_and_c1_at_cutoff(self):
        f = TopologyOptimiser3DCompliance._mass_factor
        g = TopologyOptimiser3DCompliance._mass_factor_derivative
        a = TopologyOptimiser3DCompliance._MASS_CUT
        self.assertAlmostEqual(float(f(a - 1e-9)), float(f(a + 1e-9)), places=7)
        self.assertAlmostEqual(float(g(a - 1e-9)), float(g(a + 1e-9)), places=6)
        self.assertEqual(float(f(0.0)), 0.0)
        xs = np.linspace(0, 1, 101)
        self.assertTrue(np.all(np.diff(f(xs)) >= 0.0))

    def test_support_and_load_protect_all_adjacent_elements(self):
        d = Domain3D(Lx=400.0, Ly=400.0, Lz=400.0, nx=4, ny=4, nz=4)
        d.add_point_load([200.0, 200.0, 200.0], [0, 0, -1.0])
        self.assertEqual(int(np.count_nonzero(d.passive_mask == 1.0)), 8)
        sub = d.passive_mask[1:3, 1:3, 1:3]
        self.assertTrue(np.all(sub == 1.0))

    def test_general_hex_mapping_uses_inverse_jacobian_transpose(self):
        # Rigid-body modes carry zero strain energy on any element.
        d = Domain3D(Lx=300.0, Ly=100.0, Lz=50.0, nx=1, ny=1, nz=1)
        o = TopologyOptimiser3DCompliance(d, volfrac=1.0)
        coords = np.array([[0, 0, 0], [300, 0, 0], [300, 100, 0], [0, 100, 0],
                           [0, 0, 50], [300, 0, 50], [300, 100, 50], [0, 100, 50]], float)
        for axis in range(3):
            u = np.zeros(24)
            u[axis::3] = 1.0
            self.assertAlmostEqual(float(u @ o.KE @ u), 0.0, delta=1e-6 * np.abs(o.KE).max())
        # uniform axial strain energy = 0.5 * E * eps^2 * V (nu=0 limit excluded: use patch value)
        u = np.zeros(24)
        u[0::3] = coords[:, 0] * 1e-3
        e = o.D_mat[0, 0] * 1e-6 * 300 * 100 * 50
        self.assertAlmostEqual(float(u @ o.KE @ u), e, delta=1e-6 * e)


class OptimiserConvergenceTests(unittest.TestCase):
    def test_projected_optimiser_gets_nearly_binary_and_keeps_volume(self):
        d = Domain3D(Lx=800.0, Ly=100.0, Lz=200.0, nx=16, ny=2, nz=4,
                     E=210000.0, nu=0.3)
        d.add_support_box([0, 0], [0, 100], [0, 200])
        d.add_point_load([800, 50, 100], [0, 0, -1.0e4])
        o = TopologyOptimiser3DCompliance(d, volfrac=0.4, penal_k=1.0, rmin_mm=100.0)
        o.initialise_design(np.full((16, 2, 4), 0.4))
        total = 40
        for i in range(total):
            o.optimisation_step(i, total, 1.0, 3.0, 0.5, move_limit=0.2)
        self.assertAlmostEqual(float(np.mean(o.x)), 0.4, delta=2e-3)
        self.assertLess(o.history["grey_fraction"][-1], o.history["grey_fraction"][0])
        comp, vol = o.thresholded_compliance(0.5)
        # tiny 128-element mesh: the thresholded design may legitimately be
        # disconnected (None); it must never raise or return a non-finite value.
        self.assertTrue(comp is None or (np.isfinite(comp) and comp > 0.0))
        self.assertGreater(vol, 0.0)
        self.assertEqual(len(o.history["compliance"]), total)


if __name__ == "__main__":
    unittest.main()
