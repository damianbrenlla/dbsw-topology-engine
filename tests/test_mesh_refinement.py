"""Mesh-refinement verification against an analytical 3D axial bar case."""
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


class MeshRefinementBenchmarkTests(unittest.TestCase):
    def test_axial_bar_extension_matches_closed_form_across_mesh_refinement(self):
        length = 600.0
        width = 200.0
        depth = 200.0
        modulus = 210000.0
        force = 1000.0
        expected_extension = force * length / (modulus * width * depth)

        recovered = []
        for nx, ny, nz in ((2, 2, 2), (4, 4, 4), (8, 4, 4)):
            with self.subTest(mesh=(nx, ny, nz)):
                domain = Domain3D(
                    Lx=length, Ly=width, Lz=depth,
                    nx=nx, ny=ny, nz=nz,
                    E=modulus, nu=0.30, f_k=355.0, f_d=355.0,
                    material_type="steel", material_name="Steel S355",
                    gamma_kn_m3=0.0,
                )
                domain.add_support_box(
                    [0.0, 0.0], [0.0, width], [0.0, depth], dofs="xyz"
                )
                domain.add_patch_load(
                    [length, length], [0.0, width], [0.0, depth],
                    [force, 0.0, 0.0]
                )
                opt = TopologyOptimiser3DCompliance(
                    domain, volfrac=1.0, penal_k=1.0, rmin_mm=200.0
                )
                density = np.ones((nx, ny, nz))
                U, _, free = opt.assemble_and_solve_static(density)
                self.assertTrue(np.all(np.isfinite(U)))
                self.assertGreater(len(free), 0)
                ux = U.reshape((-1, 3))[:, 0]
                extension = float(np.max(ux))
                recovered.append(extension)
                np.testing.assert_allclose(
                    extension, expected_extension, rtol=2.0e-3, atol=1.0e-7
                )

        # Refinement should not introduce a material drift in this constant-
        # strain patch-test benchmark.
        self.assertLess(max(recovered) - min(recovered), expected_extension * 2.0e-3)


if __name__ == "__main__":
    unittest.main()
