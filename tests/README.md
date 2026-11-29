# Test scope

Run the complete regression suite from the repository root:

```bash
python -m unittest discover -s tests -v
```

## Existing audit regression tests

`test_audit_fixes.py` covers:

- Isosurface half-element offset, including full-density geometry and volume retention.
- Exact filter/projection chain rule, including passive regions.
- Physical, mesh-independent filter radius where resolved.
- Smooth self-weight mass factor and derivative at the cutoff.
- Symmetric passive protection around loads and supports.
- General hexahedral mapping via the inverse Jacobian transpose.
- Projected optimiser convergence, binarisation, and physical-volume constraint.
- Cantilever connectivity, thresholded compliance, volume retention, and settling.

## Additional structural validation benchmarks

`test_validation_benchmarks.py` adds:

- **Simply supported beam:** qualitative 3D topology connectivity from the applied load to both support regions, physical/thresholded volume, and finite compliance relative to a full-solid reference.
- **Anisotropic line support:** verifies nearest-node snapping on a mesh with unequal `dx`, `dy`, and `dz`, and checks the exact restrained DOFs.
- **Self-weight on/off:** verifies total gravity load from unit weight and checks that enabling self-weight increases downward displacement in a simple cantilever.

## Interpretation and limitations

These are software regression and numerical plausibility checks. They are **not** a full Eurocode design-code verification suite and do not establish:

- design resistance or member stability;
- mesh-independent optimality for arbitrary geometries;
- validity of every support/load configuration;
- suitability of the generated topology for construction;
- reliability for every material model or nonlinear response.

The simply supported beam is a qualitative topology benchmark, not an analytical validation of every stress or displacement component. The self-weight test checks the static load vector and response direction/magnitude trend, not a complete mass-model validation across all density fields.

A passing suite means the tested code paths satisfy the stated regression checks. It is not proof of universal engineering validity.
