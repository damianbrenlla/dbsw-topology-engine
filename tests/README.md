# Test scope

`test_audit_fixes.py` verifies the accuracy-audit corrections:

- Isosurface half-element offset, including full-density geometry and volume retention.
- Exact filter/projection chain rule, including passive regions.
- Physical, mesh-independent filter radius where resolved.
- Smooth self-weight mass factor and derivative at the cutoff.
- Symmetric passive protection around loads and supports.
- General hexahedral mapping via the inverse Jacobian transpose.
- Projected optimiser convergence, binarisation, and physical-volume constraint.
- Cantilever connectivity, thresholded compliance, volume retention, and settling.

These are regression and validation checks. They are **not** a full Eurocode
design-code verification suite.

## Planned validation benchmarks

When the solver is next modified, add a separate benchmark class covering:

- Simply supported beam: qualitative topology validation.
- Anisotropic mesh with line support: DOF-capture regression.
- Self-weight on/off: displacement-scale and mass-loading validation.

These benchmarks complement the audit regression tests; they do not replace them.
