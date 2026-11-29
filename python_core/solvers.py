# DBSW 3D SIMP Topology Engine — Core Numerics
# Author: Damian Brenlla / DBSW 2026

import numpy as np
from scipy.signal import fftconvolve
import scipy.sparse as sp
from scipy.sparse.linalg import cg, spsolve
from core.domain import Domain3D


class TopologyOptimiser3DCompliance:
    """Deterministic 3D Hex8 SIMP Engine for Linear-Elastic Compliance Minimization"""

    def __init__(
        self,
        domain: Domain3D,
        volfrac: float = 0.35,
        penal_k: float = 3.0,
        rmin_mm: float = 150.0,
        notension_weight: float = 0.0,
    ):
        self.domain = domain
        self.volfrac = float(volfrac)
        if not np.isfinite(self.volfrac) or not (0.0 < self.volfrac <= 1.0):
            raise ValueError("Volume fraction must be greater than 0 and no greater than 1.")
        self.penal_k = float(penal_k)
        self.requested_rmin_mm = float(rmin_mm)
        if not np.isfinite(self.requested_rmin_mm) or self.requested_rmin_mm <= 0.0:
            raise ValueError("Sensitivity filter radius must be a finite positive value.")

        # Use geometric-mean spacing instead of max(dx, dy, dz) so anisotropic
        # meshes (e.g. thin walls/beams) do not over-smooth across their thin axes.
        char_spacing = float((domain.dx * domain.dy * domain.dz) ** (1.0 / 3.0))
        self.minimum_rmin_mm = 1.5 * char_spacing
        self.rmin_mm = max(self.requested_rmin_mm, self.minimum_rmin_mm)
        self.notension_weight = float(notension_weight)

        self.Emax = float(domain.E0)  # MPa
        self.Emin = 1e-9 * self.Emax
        self.f_yd = float(domain.f_d)  # Design strength (MPa)

        self.x = np.ones((domain.nx, domain.ny, domain.nz))

        solid_mask = domain.passive_mask == 1.0
        void_mask = domain.passive_mask == 0.0
        self.x[solid_mask] = 1.0
        self.x[void_mask] = 0.001

        # x is the PHYSICAL density used by FE analysis, stress recovery and
        # rendering. x_design holds the optimiser's design variables; when
        # density filtering / projection is used x = P(filter(x_design)).
        self.x_design = self.x.copy()
        self.history = {"compliance": [], "volume": [], "change": [], "mean_change": [],
                        "grey_fraction": [], "penal": [], "beta": []}

        self.D_mat = self._build_constitutive_matrix()
        self.KE = self._build_element_stiffness()

        self._precompute_indexing()
        self._precompute_filter_kernel()

    def _build_constitutive_matrix(self):
        """6x6 physical isotropic elasticity tensor D in MPa."""
        E = self.Emax
        nu = self.domain.nu
        c = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
        D = c * np.array([
            [1 - nu, nu, nu, 0, 0, 0],
            [nu, 1 - nu, nu, 0, 0, 0],
            [nu, nu, 1 - nu, 0, 0, 0],
            [0, 0, 0, (1.0 - 2.0 * nu) / 2, 0, 0],
            [0, 0, 0, 0, (1.0 - 2.0 * nu) / 2, 0],
            [0, 0, 0, 0, 0, (1.0 - 2.0 * nu) / 2],
        ])
        return D

    def _get_shape_derivatives(self, xi, eta, zeta):
        """8x3 shape function derivatives dN/d(xi,eta,zeta) for standard Hex8."""
        return 0.125 * np.array([
            [-(1 - eta) * (1 - zeta), -(1 - xi) * (1 - zeta), -(1 - xi) * (1 - eta)],
            [(1 - eta) * (1 - zeta), -(1 + xi) * (1 - zeta), -(1 + xi) * (1 - eta)],
            [(1 + eta) * (1 - zeta), (1 + xi) * (1 - zeta), -(1 + xi) * (1 + eta)],
            [-(1 + eta) * (1 - zeta), (1 - xi) * (1 - zeta), -(1 - xi) * (1 + eta)],
            [-(1 - eta) * (1 + zeta), -(1 - xi) * (1 + zeta), (1 - xi) * (1 - eta)],
            [(1 - eta) * (1 + zeta), -(1 + xi) * (1 + zeta), (1 + xi) * (1 - eta)],
            [(1 + eta) * (1 + zeta), (1 + xi) * (1 + zeta), (1 + xi) * (1 + eta)],
            [-(1 + eta) * (1 + zeta), (1 - xi) * (1 + zeta), (1 - xi) * (1 + eta)],
        ])

    def _build_element_stiffness(self):
        """Integrates 24x24 element stiffness KE (N/mm) using 2x2x2 Gauss quadrature."""
        dx, dy, dz = self.domain.dx, self.domain.dy, self.domain.dz
        node_coords = np.array([
            [0.0, 0.0, 0.0],
            [dx, 0.0, 0.0],
            [dx, dy, 0.0],
            [0.0, dy, 0.0],
            [0.0, 0.0, dz],
            [dx, 0.0, dz],
            [dx, dy, dz],
            [0.0, dy, dz],
        ])

        gp = 1.0 / np.sqrt(3.0)
        gauss = [-gp, gp]
        KE = np.zeros((24, 24))

        for xi in gauss:
            for eta in gauss:
                for zeta in gauss:
                    dN_dxi = self._get_shape_derivatives(xi, eta, zeta)
                    J = dN_dxi.T @ node_coords
                    detJ = np.linalg.det(J)
                    invJ = np.linalg.inv(J)
                    dN_dx = dN_dxi @ invJ.T  # dN/dx_j = sum_i dN/dxi_i * dxi_i/dx_j

                    B = np.zeros((6, 24))
                    for i in range(8):
                        B[0, 3 * i] = dN_dx[i, 0]
                        B[1, 3 * i + 1] = dN_dx[i, 1]
                        B[2, 3 * i + 2] = dN_dx[i, 2]
                        B[3, 3 * i] = dN_dx[i, 1]
                        B[3, 3 * i + 1] = dN_dx[i, 0]
                        B[4, 3 * i + 1] = dN_dx[i, 2]
                        B[4, 3 * i + 2] = dN_dx[i, 1]
                        B[5, 3 * i] = dN_dx[i, 2]
                        B[5, 3 * i + 2] = dN_dx[i, 0]

                    KE += detJ * (B.T @ self.D_mat @ B)

        return KE

    def evaluate_signed_element_stresses(self, stress_vec):
        """Calculates signed equivalent stress (MPa) indicating Tension (+) vs Compression (-)."""
        sig_x, sig_y, sig_z, tau_xy, tau_yz, tau_zx = stress_vec

        S_tensor = np.array([
            [sig_x, tau_xy, tau_zx],
            [tau_xy, sig_y, tau_yz],
            [tau_zx, tau_yz, sig_z],
        ])

        p_vals = np.sort(np.linalg.eigvalsh(S_tensor))[::-1]
        sig1, sig3 = p_vals[0], p_vals[2]

        if self.domain.material_type in ["steel", "generic"]:
            vm = np.sqrt(
                0.5
                * (
                    (sig_x - sig_y) ** 2
                    + (sig_y - sig_z) ** 2
                    + (sig_z - sig_x) ** 2
                )
                + 3.0 * (tau_xy**2 + tau_yz**2 + tau_zx**2)
            )
            dominant_sig = sig1 if abs(sig1) >= abs(sig3) else sig3
            sign = 1.0 if dominant_sig >= 0 else -1.0
            return sign * vm
        else:
            return sig1 if abs(sig1) >= abs(sig3) else sig3

    def recover_element_stress_field(self, U):
        """Recovers physical element Cauchy stresses (MPa) evaluated at centroids."""
        dx, dy, dz = self.domain.dx, self.domain.dy, self.domain.dz
        node_coords = np.array([
            [0.0, 0.0, 0.0],
            [dx, 0.0, 0.0],
            [dx, dy, 0.0],
            [0.0, dy, 0.0],
            [0.0, 0.0, dz],
            [dx, 0.0, dz],
            [dx, dy, dz],
            [0.0, dy, dz],
        ])

        dN_dxi_0 = self._get_shape_derivatives(0.0, 0.0, 0.0)
        J_0 = dN_dxi_0.T @ node_coords
        invJ_0 = np.linalg.inv(J_0)
        dN_dx_0 = dN_dxi_0 @ invJ_0.T

        B_0 = np.zeros((6, 24))
        for i in range(8):
            B_0[0, 3 * i] = dN_dx_0[i, 0]
            B_0[1, 3 * i + 1] = dN_dx_0[i, 1]
            B_0[2, 3 * i + 2] = dN_dx_0[i, 2]
            B_0[3, 3 * i] = dN_dx_0[i, 1]
            B_0[3, 3 * i + 1] = dN_dx_0[i, 0]
            B_0[4, 3 * i + 1] = dN_dx_0[i, 2]
            B_0[4, 3 * i + 2] = dN_dx_0[i, 1]
            B_0[5, 3 * i] = dN_dx_0[i, 2]
            B_0[5, 3 * i + 2] = dN_dx_0[i, 0]

        U_elem = U[self.edof_vec]
        strains = U_elem @ B_0.T
        raw_stresses = strains @ self.D_mat.T

        x_flat = np.asarray(self.x, dtype=float).reshape(-1)
        E_factor = (self.Emin / self.Emax) + (x_flat ** self.penal_k) * (
            1.0 - self.Emin / self.Emax
        )
        raw_stresses *= E_factor[:, np.newaxis]

        elem_stresses_mpa = np.zeros(self.domain.n_elems)
        for e in range(self.domain.n_elems):
            elem_stresses_mpa[e] = self.evaluate_signed_element_stresses(raw_stresses[e, :])

        return elem_stresses_mpa

    def recover_nodal_displacements(self, U):
        """Extracts 3D displacement vectors [Ux, Uy, Uz] and magnitudes (mm) for all grid nodes."""
        U_nodes = U.reshape((-1, 3))
        disp_magnitudes = np.linalg.norm(U_nodes, axis=1)
        return U_nodes, disp_magnitudes

    def _precompute_indexing(self):
        nx, ny, nz = self.domain.nx, self.domain.ny, self.domain.nz
        nodenrs = np.arange(self.domain.n_nodes).reshape((nx + 1, ny + 1, nz + 1))

        edof_vec = np.zeros((self.domain.n_elems, 24), dtype=int)
        el = 0
        for ex in range(nx):
            for ey in range(ny):
                for ez in range(nz):
                    nodes = [
                        nodenrs[ex, ey, ez],
                        nodenrs[ex + 1, ey, ez],
                        nodenrs[ex + 1, ey + 1, ez],
                        nodenrs[ex, ey + 1, ez],
                        nodenrs[ex, ey, ez + 1],
                        nodenrs[ex + 1, ey, ez + 1],
                        nodenrs[ex + 1, ey + 1, ez + 1],
                        nodenrs[ex, ey + 1, ez + 1],
                    ]
                    edof = []
                    for n in nodes:
                        edof.extend([3 * n, 3 * n + 1, 3 * n + 2])
                    edof_vec[el, :] = edof
                    el += 1

        self.edof_vec = edof_vec
        self.iK = np.kron(edof_vec, np.ones((24, 1), dtype=int)).flatten()
        self.jK = np.kron(edof_vec, np.ones((1, 24), dtype=int)).flatten()

    def _precompute_filter_kernel(self):
        """Linear-hat filter kernel defined in PHYSICAL millimetres.

        Each axis i uses radius R_i = max(rmin_mm, 1.5 * spacing_i), so the
        requested radius is honoured wherever the mesh can resolve it, and a
        coarse axis still reaches its nearest neighbour (otherwise the filter
        would not act along that axis and checkerboards could form). The
        kernel half-width in voxels is ceil(R_i / spacing_i) on each axis,
        so refining the mesh does not change the physical filter radius.
        """
        spacing = np.array([self.domain.dx, self.domain.dy, self.domain.dz], dtype=float)
        n_axis = np.array([self.domain.nx, self.domain.ny, self.domain.nz], dtype=int)
        radii_mm = np.maximum(self.rmin_mm, 1.5 * spacing)
        half = np.minimum(np.ceil(radii_mm / spacing - 1e-9).astype(int), n_axis)
        half = np.maximum(half, 1)
        self.filter_radii_mm = radii_mm
        self.filter_half_widths_vox = half

        px, py, pz = np.meshgrid(
            np.arange(-half[0], half[0] + 1) * spacing[0],
            np.arange(-half[1], half[1] + 1) * spacing[1],
            np.arange(-half[2], half[2] + 1) * spacing[2],
            indexing="ij",
        )
        dist = np.sqrt((px / radii_mm[0]) ** 2 + (py / radii_mm[1]) ** 2 + (pz / radii_mm[2]) ** 2)
        self.filter_kernel = np.maximum(0.0, 1.0 - dist)

        ones_grid = np.ones((self.domain.nx, self.domain.ny, self.domain.nz))
        self.filter_Hsum = fftconvolve(ones_grid, self.filter_kernel, mode="same")
        self.filter_Hsum[self.filter_Hsum <= 0] = 1.0

    # ------------------------------------------------------------------
    # Density filter + Heaviside projection (drives the design to 0/1)
    # ------------------------------------------------------------------
    def filter_density(self, xd):
        """Normalised linear density filter  xf = (K * xd) / (K * 1)."""
        return fftconvolve(np.asarray(xd, dtype=float), self.filter_kernel, mode="same") / self.filter_Hsum

    @staticmethod
    def project(xf, beta, eta=0.5):
        """Smoothed Heaviside projection. beta <= 0 returns xf unchanged."""
        xf = np.asarray(xf, dtype=float)
        if beta <= 1e-12:
            return xf.copy()
        tb = np.tanh(beta * eta)
        return (tb + np.tanh(beta * (xf - eta))) / (tb + np.tanh(beta * (1.0 - eta)))

    @staticmethod
    def project_derivative(xf, beta, eta=0.5):
        xf = np.asarray(xf, dtype=float)
        if beta <= 1e-12:
            return np.ones_like(xf)
        tb = np.tanh(beta * eta)
        return beta * (1.0 - np.tanh(beta * (xf - eta)) ** 2) / (tb + np.tanh(beta * (1.0 - eta)))

    def _apply_passive(self, x):
        x = np.array(x, dtype=float, copy=True)
        x[self.domain.passive_mask == 1.0] = 1.0
        x[self.domain.passive_mask == 0.0] = 0.001
        return np.clip(x, 0.001, 1.0)

    def physical_density(self, xd, beta=0.0):
        """Design variables -> physical density (filter, projection, passive regions)."""
        return self._apply_passive(self.project(self.filter_density(xd), beta))

    def density_chain_rule(self, dfun_dx_phys, xd, beta=0.0):
        """Back-propagate d(f)/d(x_physical) to d(f)/d(x_design)."""
        dproj = self.project_derivative(self.filter_density(xd), beta)
        g = np.asarray(dfun_dx_phys, dtype=float) * dproj / self.filter_Hsum
        # Passive elements are overridden to constants (solid/void) in
        # physical_density(), so their physical density does not depend on the
        # design variables: their derivative is exactly zero. Without this the
        # objective and volume sensitivities of passive cells leaked into
        # neighbouring free design variables (largest next to supports/loads).
        g = np.where(self.domain.passive_mask == -1.0, g, 0.0)
        return fftconvolve(g, self.filter_kernel, mode="same")

    def filter_sensitivity(self, dc, x):
        numerator = fftconvolve(x * dc, self.filter_kernel, mode="same")
        denom = np.maximum(x, 1e-3) * self.filter_Hsum
        return numerator / denom

    _MASS_CUT = 0.1

    @classmethod
    def _mass_factor(cls, x):
        """Effective weight density: x above the cut, cubic Hermite blend below.

        f(a)=a, f'(a)=1, f(0)=f'(0)=0 -> f = 2x^2/a - x^3/a^2 (C1 at x=a).
        The previous x**2 branch jumped by 10x at x=0.1.
        """
        a = cls._MASS_CUT
        x = np.asarray(x, dtype=float)
        return np.where(x >= a, x, 2.0 * x * x / a - x ** 3 / (a * a))

    @classmethod
    def _mass_factor_derivative(cls, x):
        a = cls._MASS_CUT
        x = np.asarray(x, dtype=float)
        return np.where(x >= a, 1.0, 4.0 * x / a - 3.0 * x * x / (a * a))

    def compute_self_weight_vector(self, x):
        ndof = self.domain.ndof
        Fsw = np.zeros(ndof)

        if self.domain.gamma_n_mm3 <= 0.0:
            return Fsw

        vol_elem = self.domain.dx * self.domain.dy * self.domain.dz
        x_flat = x.flatten()
        # C1-continuous cutoff avoids parasitic gravity loads on near-void elements
        mass_factor = self._mass_factor(x_flat)
        elem_weight_n = self.domain.gamma_n_mm3 * vol_elem * mass_factor
        node_weight_n = elem_weight_n / 8.0

        z_dofs = self.edof_vec[:, 2::3]
        np.add.at(Fsw, z_dofs.flatten(), np.repeat(-node_weight_n, 8))

        return Fsw

    def compute_compliance_sensitivity(self, U, x, include_self_weight=False):
        """Return dC/dx for compliance, including stabilized density-dependent self-weight."""
        x = np.asarray(x, dtype=float)
        x_flat = x.reshape(-1)
        U_elem = U[self.edof_vec]
        element_energy = np.sum((U_elem @ self.KE) * U_elem, axis=1)

        dc = (
            -self.penal_k
            * np.power(np.maximum(x_flat, 1e-3), self.penal_k - 1.0)
            * (1.0 - self.Emin / self.Emax)
            * element_energy
        )

        if include_self_weight and self.domain.gamma_n_mm3 > 0.0:
            element_volume = self.domain.dx * self.domain.dy * self.domain.dz
            dmass_dx = self._mass_factor_derivative(x_flat)
            nodal_dFz_dx = -self.domain.gamma_n_mm3 * element_volume * dmass_dx / 8.0
            dC_load = 2.0 * nodal_dFz_dx * np.sum(U_elem[:, 2::3], axis=1)
            # Exact derivative of C = F(x)^T U(x). The previous version clamped
            # negative values to zero, which made the gradient inconsistent with
            # the objective (counterweight effects were silently ignored).
            dc = dc + dC_load

        return dc.reshape(x.shape)

    def optimality_criteria_update(self, dc, move_limit=0.2, max_iterations=100,
                                   x=None, physical=None, dv=None):
        """Bounded OC update with smooth positive-sensitivity handling and adaptive bracketing.

        By default x is the density field itself and the volume constraint is
        sum(x) <= volfrac * n. For filtered/projected designs pass the design
        variables as x, a callable physical(x_design) -> physical density used
        for the volume constraint, and dv = d(volume)/d(x_design).
        """
        x = np.asarray(self.x if x is None else x, dtype=float)
        vol_of = (lambda z: float(np.sum(physical(z)))) if physical is not None else (lambda z: float(np.sum(z)))
        passive_solid = self.domain.passive_mask == 1.0
        passive_void = self.domain.passive_mask == 0.0
        free = ~(passive_solid | passive_void)
        target_volume = float(self.volfrac * x.size)
        fixed_volume = float(np.count_nonzero(passive_solid)) + 0.001 * float(np.count_nonzero(passive_void))
        if fixed_volume > target_volume + 1e-8:
            raise ValueError("Volume fraction is infeasible: forced-solid and passive-void regions alone exceed the requested material volume.")
        if not np.any(free):
            return x.copy()

        if self.volfrac >= 1.0 - 1e-12:
            x[free] = 1.0
            x[passive_solid] = 1.0
            x[passive_void] = 0.001
            return x

        move = float(move_limit)
        if not np.isfinite(move) or not (0.0 < move <= 1.0):
            raise ValueError("OC move limit must be greater than 0 and no greater than 1.")

        lower = np.maximum(0.001, x - move)
        upper = np.minimum(1.0, x + move)
        lower[passive_solid] = upper[passive_solid] = 1.0
        lower[passive_void] = upper[passive_void] = 0.001

        if physical is not None:
            # Move limits may make the lower bound infeasible for the volume
            # constraint; shrink the lower bound toward the minimum density.
            shrink = 1.0
            for _ in range(60):
                if vol_of(lower) <= target_volume + 1e-8:
                    break
                shrink *= 0.5
                lower = 0.001 + (lower - 0.001) * 0.5
                lower[passive_solid] = 1.0
                lower[passive_void] = 0.001
        elif float(np.sum(lower)) > target_volume + 1e-8:
            available = target_volume - fixed_volume - 1e-8 * max(1.0, target_volume)
            nfree = int(np.count_nonzero(free))
            if available < 0.001 * nfree - 1e-8:
                raise ValueError("Volume fraction is infeasible: passive regions leave less than the minimum free-element density.")
            old_free_lower = lower[free] - 0.001
            old_total = float(np.sum(old_free_lower))
            scale = 0.0 if old_total <= 0.0 else max(0.0, min(1.0, (available - 0.001 * nfree) / old_total))
            lower[free] = 0.001 + old_free_lower * scale

        dc_flat = np.asarray(dc, dtype=float).reshape(x.shape)
        if not np.all(np.isfinite(dc_flat)):
            raise ValueError("OC sensitivities contain non-finite values.")

        neg_dc = np.maximum(-dc_flat, 0.0)
        pos_dc = np.maximum(dc_flat, 0.0)
        scale_ref = max(float(np.median(neg_dc[free])) if np.any(free) else 1.0, 1e-30)
        ratio_numerator = np.where(
            dc_flat < 0.0,
            neg_dc,
            (scale_ref * 1e-3) / (1.0 + pos_dc / scale_ref),
        )
        if dv is not None:
            dv_arr = np.asarray(dv, dtype=float).reshape(x.shape)
            dv_arr = np.maximum(dv_arr, 1e-6 * max(float(np.max(dv_arr)), 1e-30))
            ratio_numerator = ratio_numerator / dv_arr
        ratio_numerator = np.maximum(ratio_numerator, 1e-30)

        def candidate_for(multiplier):
            ratio = np.sqrt(ratio_numerator / max(float(multiplier), 1e-300))
            candidate = np.minimum(upper, np.maximum(lower, x * ratio))
            candidate[passive_solid] = 1.0
            candidate[passive_void] = 0.001
            return candidate

        multiplier_low = 0.0
        multiplier_high = max(float(np.max(ratio_numerator)), 1.0)
        candidate = candidate_for(multiplier_high)
        for _ in range(200):
            if vol_of(candidate) <= target_volume:
                break
            multiplier_high *= 2.0
            if not np.isfinite(multiplier_high):
                raise RuntimeError("Could not bracket a feasible OC multiplier.")
            candidate = candidate_for(multiplier_high)
        else:
            raise RuntimeError("Could not find a feasible OC multiplier for the requested volume.")

        best_feasible = candidate
        for _ in range(max(1, int(max_iterations))):
            mid = 0.5 * (multiplier_low + multiplier_high)
            candidate = candidate_for(mid)
            if vol_of(candidate) > target_volume:
                multiplier_low = mid
            else:
                multiplier_high = mid
                best_feasible = candidate
            if multiplier_high > 0.0 and (multiplier_high - multiplier_low) / multiplier_high <= 1e-8:
                break

        best_feasible[passive_solid] = 1.0
        best_feasible[passive_void] = 0.001
        if vol_of(best_feasible) > target_volume + 1e-6:
            raise RuntimeError("OC update remains infeasible after adaptive bracketing; check passive regions and the requested volume fraction.")
        return best_feasible

    @staticmethod
    def continuation_penalisation(iteration, total_iterations, penal_init, penal_final, penal_step):
        """Ramp SIMP penalisation over the first 85% of iterations, holding penal_final for the rest."""
        start = float(penal_init)
        finish = float(penal_final)
        step = float(penal_step)
        count = max(1, int(np.ceil((finish - start) / step)))
        ramp_iters = max(1, int(0.85 * max(int(total_iterations) - 1, 1)))
        progress = np.clip(float(iteration) / ramp_iters, 0.0, 1.0)
        stage_position = progress * count
        stage_index = min(int(np.floor(stage_position)), count - 1)
        local_progress = stage_position - stage_index
        smooth = local_progress * local_progress * (3.0 - 2.0 * local_progress)
        value = start + min(count, stage_index + smooth) * step
        return min(finish, value)

    @staticmethod
    def continuation_beta(iteration, total_iterations, beta_final=8.0):
        """Heaviside sharpness schedule: off for the first half, then 1, 2, 4, ... beta_final."""
        total = max(int(total_iterations), 1)
        frac = float(iteration) / total
        stages = [0.0]
        b = 1.0
        while b < beta_final - 1e-9:
            stages.append(b)
            b *= 2.0
        stages.append(float(beta_final))
        start = 0.5
        if frac < start or len(stages) == 1:
            return 0.0
        k = min(len(stages) - 2, int((frac - start) / (1.0 - start) * (len(stages) - 1)))
        return stages[1 + k]

    def combine_notension_sensitivity(self, compliance_sensitivity, notension_penalty, x, apply_filter=True):
        base = np.asarray(compliance_sensitivity, dtype=float)
        penalty = np.asarray(notension_penalty, dtype=float)
        density = np.asarray(x, dtype=float)
        if base.shape != density.shape or penalty.shape != density.shape:
            raise ValueError("No-tension sensitivity fields must match the density grid.")
        if not np.all(np.isfinite(base)) or not np.all(np.isfinite(penalty)):
            raise ValueError("No-tension sensitivity fields contain non-finite values.")
        active = density > 0.05
        reference_values = np.abs(base[active])
        if reference_values.size == 0:
            reference_values = np.abs(base)
        reference_scale = float(np.median(reference_values)) if reference_values.size else 0.0
        if not np.isfinite(reference_scale) or reference_scale <= 1e-30:
            return base.copy()
        modulus_scale = max(self.Emax - self.Emin, 1e-30)
        dimensionless_penalty = np.maximum(penalty, 0.0) / modulus_scale
        penalty_factor = 1.0 / (1.0 + dimensionless_penalty)
        combined = base * penalty_factor
        if not apply_filter:
            return combined
        return self.filter_sensitivity(combined, density)

    def compute_notension_penalty(self, U):
        elem_stress = self.recover_element_stress_field(U)
        stress_grid = elem_stress.reshape((self.domain.nx, self.domain.ny, self.domain.nz))
        tension_part_mpa = np.maximum(stress_grid, 0.0)
        return (
            self.notension_weight
            * (tension_part_mpa / max(self.f_yd, 1e-6))
            * (self.Emax - self.Emin)
        )

    def assemble_and_solve_static(self, x, include_self_weight=False):
        ndof = self.domain.ndof
        x = np.asarray(x, dtype=float)
        if x.shape != (self.domain.nx, self.domain.ny, self.domain.nz):
            raise ValueError("Density field shape does not match the finite-element domain.")
        if not np.all(np.isfinite(x)) or np.any(x < 0.0) or np.any(x > 1.0):
            raise ValueError("Density field must contain finite values between 0 and 1.")

        x_flat = x.reshape(-1)
        E_factor = (self.Emin / self.Emax) + (x_flat**self.penal_k) * (
            1.0 - (self.Emin / self.Emax)
        )
        sK = (self.KE.flatten()[np.newaxis, :] * E_factor[:, np.newaxis]).flatten()
        K = sp.coo_matrix((sK, (self.iK, self.jK)), shape=(ndof, ndof)).tocsr()

        F = self.domain.F.copy()
        if include_self_weight:
            F = F + self.compute_self_weight_vector(x)

        fixed = np.unique(self.domain.fixed_dofs).astype(int)
        if fixed.size == 0:
            raise RuntimeError("Static analysis has no restrained degrees of freedom; define supports before solving.")
        if np.any(fixed < 0) or np.any(fixed >= ndof):
            raise ValueError("Support definition contains an invalid degree of freedom.")
        free = np.setdiff1d(np.arange(ndof), fixed)
        U = np.zeros(ndof, dtype=float)
        if free.size == 0:
            return U, K, free

        K_free = K[free, :][:, free].tocsr()
        F_free = F[free]
        if not np.all(np.isfinite(F_free)):
            raise RuntimeError("Static solver received non-finite applied loads.")

        diag_K = K_free.diagonal()
        if np.any(~np.isfinite(diag_K)) or np.any(diag_K <= 0.0):
            raise RuntimeError("The free-DOF stiffness matrix has a non-positive or non-finite diagonal; check supports, mesh and material properties.")
        M = sp.diags(1.0 / diag_K, format="csr")

        force_scale = max(float(np.linalg.norm(F_free)), 1.0)
        accepted_tolerance = 5.0e-5
        solver_message = None

        try:
            try:
                u_free, info = cg(
                    K_free, F_free, M=M, maxiter=5000, rtol=1e-8, atol=1e-10
                )
            except TypeError:
                u_free, info = cg(
                    K_free, F_free, M=M, maxiter=5000, tol=1e-8, atol=1e-10
                )
            cg_ok = (
                info == 0
                and np.all(np.isfinite(u_free))
                and float(np.linalg.norm(K_free @ u_free - F_free)) / force_scale <= accepted_tolerance
            )
        except Exception as exc:
            cg_ok = False
            solver_message = str(exc)

        if not cg_ok:
            try:
                import warnings
                from scipy.sparse.linalg import MatrixRankWarning
                with warnings.catch_warnings():
                    warnings.simplefilter("error", MatrixRankWarning)
                    u_free = spsolve(K_free, F_free)
            except Exception as exc:
                detail = f" CG: {solver_message}." if solver_message else ""
                raise RuntimeError(
                    "Constrained stiffness system failed: iterative solve did not converge "
                    f"and direct sparse solve failed ({exc}). Check for a mechanism, "
                    f"insufficient restraints, disconnected material or severe ill-conditioning.{detail}"
                ) from exc

        if not np.all(np.isfinite(u_free)):
            raise RuntimeError("Static solver produced non-finite displacements; check model stability and conditioning.")
        residual_ratio = float(np.linalg.norm(K_free @ u_free - F_free)) / force_scale
        if not np.isfinite(residual_ratio) or residual_ratio > accepted_tolerance:
            raise RuntimeError(
                "Static solver failed its free-DOF equilibrium check "
                f"(relative residual {residual_ratio:.3e}, limit {accepted_tolerance:.1e}). "
                "Check supports, connectivity and mesh conditioning."
            )

        U[free] = u_free
        return U, K, free

    def initialise_design(self, x0):
        """Set design variables (and the matching physical density) to x0, no projection."""
        x0 = np.asarray(x0, dtype=float)
        self.x_design = self._apply_passive(x0)
        self.x = self.physical_density(self.x_design, 0.0)
        self.history = {k: [] for k in self.history}

    def optimisation_step(self, iteration, total_iterations, penal_init, penal_final,
                          penal_step, include_self_weight=False, move_limit=0.2,
                          beta_final=8.0):
        """One SIMP iteration with density filter + Heaviside projection.

        Returns a dict with the compliance of the design that was analysed,
        the physical volume fraction after the update, the max design change
        and the grey-element fraction, and appends them to self.history.
        """
        self.penal_k = self.continuation_penalisation(
            iteration, total_iterations, penal_init, penal_final, penal_step)
        beta = self.continuation_beta(iteration, total_iterations, beta_final)

        # Sharper projection makes the response more nonlinear: tighten the
        # OC move limit so the update does not oscillate between 0 and 1.
        move_limit = float(move_limit) * (1.0 if beta <= 0 else 1.0 / (1.0 + 0.5 * beta))

        xd = self.x_design
        self.x = self.physical_density(xd, beta)
        U, _, _ = self.assemble_and_solve_static(self.x, include_self_weight=include_self_weight)
        F = self.domain.F.copy()
        if include_self_weight:
            F = F + self.compute_self_weight_vector(self.x)
        compliance = float(F @ U)

        dc = self.compute_compliance_sensitivity(U, self.x, include_self_weight=include_self_weight)
        notension = self.domain.material_type in ("concrete", "masonry", "stone") and self.notension_weight > 0.0
        if notension:
            dc = self.combine_notension_sensitivity(
                dc, self.compute_notension_penalty(U), self.x, apply_filter=False)
        dc_design = self.density_chain_rule(dc, xd, beta)
        dv = self.density_chain_rule(np.ones_like(xd), xd, beta)

        xd_new = self.optimality_criteria_update(
            dc_design, move_limit=move_limit, x=xd,
            physical=lambda z: self.physical_density(z, beta), dv=dv)
        change = float(np.max(np.abs(xd_new - xd)))
        mean_change = float(np.mean(np.abs(xd_new - xd)))
        self.x_design = xd_new
        self.x = self.physical_density(xd_new, beta)

        rec = {
            "compliance": compliance, "volume": float(np.mean(self.x)), "change": change,
            "mean_change": mean_change,
            "grey_fraction": float(np.mean((self.x > 0.1) & (self.x < 0.9))),
            "penal": float(self.penal_k), "beta": float(beta),
        }
        for k, v in rec.items():
            self.history[k].append(v)
        return rec

    def thresholded_compliance(self, threshold=0.5, include_self_weight=False):
        """Compliance of the 0/1 design obtained by thresholding self.x.

        Returns (compliance or None if the thresholded structure is
        disconnected/unstable, volume fraction). This is the quantity that
        corresponds to the geometry a user actually sees.
        """
        xb = np.where(self.x >= threshold, 1.0, 0.001)
        xb[self.domain.passive_mask == 1.0] = 1.0
        saved = self.penal_k
        try:
            self.penal_k = 3.0
            U, _, _ = self.assemble_and_solve_static(xb, include_self_weight=include_self_weight)
            F = self.domain.F.copy()
            if include_self_weight:
                F = F + self.compute_self_weight_vector(xb)
            return float(F @ U), float(np.mean(self.x >= threshold))
        except RuntimeError:
            return None, float(np.mean(self.x >= threshold))
        finally:
            self.penal_k = saved

    def compute_reactions(self, U, K, x=None, include_self_weight=False):
        U = np.asarray(U, dtype=float)
        if U.shape != (self.domain.ndof,) or not np.all(np.isfinite(U)):
            raise ValueError("Displacement vector is invalid for reaction recovery.")
        F = self.domain.F.copy()
        if include_self_weight:
            reaction_x = self.x if x is None else np.asarray(x, dtype=float)
            F = F + self.compute_self_weight_vector(reaction_x)

        R = np.asarray(K.dot(U) - F, dtype=float)
        if not np.all(np.isfinite(R)):
            raise RuntimeError("Reaction recovery produced non-finite residual forces.")

        fixed = np.unique(self.domain.fixed_dofs).astype(int)
        restrained_R = np.zeros_like(R)
        restrained_R[fixed] = R[fixed]
        global_applied = [
            float(F[0::3].sum()), float(F[1::3].sum()), float(F[2::3].sum())
        ]
        global_reaction = [
            float(restrained_R[0::3].sum()),
            float(restrained_R[1::3].sum()),
            float(restrained_R[2::3].sum()),
        ]

        groups_out = []
        assigned_dofs = set()
        ny1 = self.domain.ny + 1
        nz1 = self.domain.nz + 1
        stride_x = ny1 * nz1
        fixed_set = set(int(d) for d in fixed)

        for grp in getattr(self.domain, "support_groups", []) or []:
            group_axes = set(grp.get("dofs", "xyz"))
            rx = ry = rz = 0.0
            mx = my = mz = 0.0
            nodal = []
            assigned_nodes = set()

            ox, oy, oz = (float(v) for v in grp["origin_xyz"])
            for node in grp.get("nodes", []):
                node = int(node)
                ix = node // stride_x
                rem = node % stride_x
                iy = rem // nz1
                iz = rem % nz1
                px, py, pz = ix * self.domain.dx, iy * self.domain.dy, iz * self.domain.dz
                fx = fy = fz = 0.0
                components = []
                for axis, dof, key in (
                    ("x", 3 * node, "Fx"),
                    ("y", 3 * node + 1, "Fy"),
                    ("z", 3 * node + 2, "Fz"),
                ):
                    if axis not in group_axes or dof not in fixed_set or dof in assigned_dofs:
                        continue
                    assigned_dofs.add(dof)
                    components.append(key)
                    if axis == "x":
                        fx = float(R[dof]); rx += fx
                    elif axis == "y":
                        fy = float(R[dof]); ry += fy
                    else:
                        fz = float(R[dof]); rz += fz

                if not components:
                    continue
                assigned_nodes.add(node)
                nodal.append({
                    "node": node, "x": float(px), "y": float(py), "z": float(pz),
                    "Fx": fx, "Fy": fy, "Fz": fz,
                    "active_components": components,
                })
                dx, dy, dz = px - ox, py - oy, pz - oz
                mx += dy * fz - dz * fy
                my += dz * fx - dx * fz
                mz += dx * fy - dy * fx

            if nodal:
                groups_out.append({
                    "id": grp["id"],
                    "type": grp["type"],
                    "dofs": grp["dofs"],
                    "origin_xyz": [ox, oy, oz],
                    "resultant_N": [rx, ry, rz],
                    "moment_Nmm": [mx, my, mz],
                    "n_nodes": len(assigned_nodes),
                    "nodal": nodal,
                })

        equilibrium_residual = [
            global_applied[i] + global_reaction[i] for i in range(3)
        ]
        return {
            "global_applied_N": global_applied,
            "global_reaction_N": global_reaction,
            "equilibrium_residual_N": equilibrium_residual,
            "groups": groups_out,
        }

    def has_converged(self, window=5, mean_tol=2.0e-3, compliance_tol=1.0e-2):
        """True when the final projection stage has settled.

        The max-norm design change cannot be used: once projection is on, the
        OC move limit is tightened to move/(1 + 0.5*beta) (0.04 at beta=8) and a
        handful of elements keep hitting it every iteration, so max|dx| never
        falls below any sensible tolerance. This instead requires, over the
        last `window` iterations, (a) beta already at its final value, (b) the
        MEAN design change below mean_tol and (c) compliance varying by less
        than compliance_tol relative to its mean.
        """
        h = self.history
        if len(h["compliance"]) < max(10, window):
            return False
        betas = h["beta"][-window:]
        if max(betas) != min(betas) or betas[-1] != max(h["beta"]):
            return False
        c = np.asarray(h["compliance"][-window:], dtype=float)
        mean_c = float(np.mean(c))
        if mean_c <= 0.0:
            return False
        return bool(max(h["mean_change"][-window:]) < mean_tol
                    and (float(c.max() - c.min()) / mean_c) < compliance_tol)
