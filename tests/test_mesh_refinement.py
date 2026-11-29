"""Constant-strain Hex8 patch test across mesh refinement and aspect ratios."""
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
    def test_affine_strain_patch_is_recovered_exactly_on_refined_meshes(self):
        length, width, depth = 600.0, 200.0, 200.0
        strain = np.array([1.0e-4, -0.5e-4, 0.25e-4, 0.3e-4, -0.2e-4, 0.4e-4])
        recovered_fields = []

        for nx, ny, nz in ((2, 2, 2), (4, 4, 4), (8, 4, 4)):
            with self.subTest(mesh=(nx, ny, nz)):
                domain = Domain3D(
                    Lx=length, Ly=width, Lz=depth,
                    nx=nx, ny=ny, nz=nz,
                    E=210000.0, nu=0.30, f_k=355.0, f_d=355.0,
                    material_type="steel", material_name="Steel S355",
                    gamma_kn_m3=0.0,
                )
                opt = TopologyOptimiser3DCompliance(
                    domain, volfrac=1.0, penal_k=1.0, rmin_mm=200.0
                )
                opt.x[:] = 1.0
                U_nodes = np.zeros((domain.n_nodes, 3), dtype=float)
                nodenrs = domain._get_node_grid()
                ex, ey, ez, gxy, gyz, gzx = strain
                for ix in range(nx + 1):
                    x = ix * domain.dx
                    for iy in range(ny + 1):
                        y = iy * domain.dy
                        for iz in range(nz + 1):
                            z = iz * domain.dz
                            node = nodenrs[ix, iy, iz]
                            U_nodes[node, 0] = ex*x + 0.5*gxy*y + 0.5*gzx*z
                            U_nodes[node, 1] = 0.5*gxy*x + ey*y + 0.5*gyz*z
                            U_nodes[node, 2] = 0.5*gzx*x + 0.5*gyz*y + ez*z

                recovered = opt.recover_element_stress_field(U_nodes.reshape(-1))
                expected_tensor_stress = opt.D_mat @ strain
                expected_scalar = opt.evaluate_signed_element_stresses(expected_tensor_stress)
                np.testing.assert_allclose(
                    recovered, np.full(domain.n_elems, expected_scalar),
                    rtol=1.0e-10, atol=1.0e-9
                )
                recovered_fields.append(recovered)

        # All element stress values should be invariant to mesh refinement.
        reference = recovered_fields[0][0]
        for field in recovered_fields:
            np.testing.assert_allclose(field, reference, rtol=1.0e-10, atol=1.0e-9)


if __name__ == "__main__":
    unittest.main()
