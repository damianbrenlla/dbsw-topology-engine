# DBSW isosurface extraction (density field -> triangle mesh)
# Author: Damian Brenlla / DBSW 2026
#
# Coordinate convention (this is what was wrong before):
#   * element e (0-based) spans [e*d, (e+1)*d] and its density lives at the
#     element CENTRE (e + 0.5) * d;
#   * the density grid is padded by one cell, so element e sits at padded
#     index e + 1;
#   * therefore padded index p corresponds to physical coordinate (p - 0.5) * d,
#     and nodal-grid coordinate p - 0.5.
# The previous code used (p - 1) * d, which shifted the geometry by half an
# element: a fully solid beam rendered half an element short on the far faces
# (about 11% less volume on the default mesh) and was clipped flat on the near
# faces.

import numpy as np

PAD = 1
OFFSET = PAD - 0.5  # padded index -> element-edge/nodal-grid coordinate


def display_iso_level(x_field, target_volfrac):
    """Iso-level whose super-level set has volume fraction ~ target_volfrac.

    Clipped to [0.2, 0.8] so a fully solid or nearly empty field still has a
    well-defined surface. For the near-binary designs produced by the
    projected optimiser the level is immaterial.
    """
    x = np.asarray(x_field, dtype=float)
    q = float(np.quantile(x, float(np.clip(1.0 - target_volfrac, 0.0, 1.0))))
    return float(np.clip(q, 0.2, 0.8))


def pad_density_for_surface(x_field, iso):
    """Pad one cell on every side so boundary-touching material is flush.

    Solid boundary cells get a pad value of 2*iso - x (linear extrapolation
    that crosses the iso-level exactly on the domain face); void boundary
    cells are replicated. Edge and corner pads copy the nearest cell, so the
    surface is a clean box rather than chamfered.
    """
    x = np.asarray(x_field, dtype=float)
    padded = np.pad(x, PAD, mode="edge")
    interior = np.zeros(padded.shape, dtype=bool)
    interior[PAD:-PAD, PAD:-PAD, PAD:-PAD] = True
    solid_edge = (~interior) & (padded >= iso)
    padded[solid_edge] = 2.0 * iso - padded[solid_edge]
    return padded


def extract_isosurface_mesh(x_field, passive_mask, dx, dy, dz, Lx, Ly, Lz, target_volfrac=0.35):
    """Return (verts_grid, verts_mm, faces). passive_mask is kept for API compatibility."""
    from skimage import measure

    x_field = np.asarray(x_field, dtype=float)
    iso = display_iso_level(x_field, target_volfrac)
    lo, hi = float(x_field.min()), float(x_field.max())
    if hi - lo > 1e-9:
        iso = float(np.clip(iso, lo + 1e-4 * (hi - lo), hi - 1e-4 * (hi - lo)))
    padded = pad_density_for_surface(x_field, iso)
    verts, faces, _, _ = measure.marching_cubes(padded, level=iso)

    verts_mm = np.empty_like(verts)
    verts_mm[:, 0] = np.clip((verts[:, 0] - OFFSET) * dx, 0.0, Lx)
    verts_mm[:, 1] = np.clip((verts[:, 1] - OFFSET) * dy, 0.0, Ly)
    verts_mm[:, 2] = np.clip((verts[:, 2] - OFFSET) * dz, 0.0, Lz)
    return verts, verts_mm, faces


def trilinear_nodal(grid, q, nx, ny, nz):
    """Trilinear interpolation of a nodal field (nx+1, ny+1, nz+1) at nodal-grid coords q."""
    xq = float(np.clip(q[0], 0.0, nx))
    yq = float(np.clip(q[1], 0.0, ny))
    zq = float(np.clip(q[2], 0.0, nz))
    x0 = min(int(np.floor(xq)), nx - 1)
    y0 = min(int(np.floor(yq)), ny - 1)
    z0 = min(int(np.floor(zq)), nz - 1)
    tx, ty, tz = xq - x0, yq - y0, zq - z0
    c = grid[x0:x0 + 2, y0:y0 + 2, z0:z0 + 2]
    c = c[0] * (1 - tx) + c[1] * tx
    c = c[0] * (1 - ty) + c[1] * ty
    return float(c[0] * (1 - tz) + c[1] * tz)


def sample_solid_weighted(field, density, verts_padded, solid_threshold=0.5):
    """Interpolate an element-centred field at marching-cubes vertices.

    verts_padded are in padded-grid coordinates, where integer index p + 1 is the
    centre of element p. Void elements carry ~zero stress, so they are excluded
    from the interpolation (weights = 1 where density >= solid_threshold, with
    a smooth ramp below); the result is a weighted average of nearby SOLID
    elements only. Nearest-element sampling flipped between solid and void
    neighbours from vertex to vertex and produced speckled colours.
    """
    from scipy.ndimage import map_coordinates

    f = np.pad(np.asarray(field, dtype=float), PAD, mode="edge")
    d = np.asarray(density, dtype=float)
    w = np.pad(np.clip(d / solid_threshold, 0.0, 1.0) ** 4, PAD, mode="edge")
    coords = np.asarray(verts_padded, dtype=float).T
    num = map_coordinates(f * w, coords, order=1, mode="nearest")
    den = map_coordinates(w, coords, order=1, mode="nearest")
    nearest = map_coordinates(f, coords, order=0, mode="nearest")
    return np.where(den > 1e-6, num / np.maximum(den, 1e-12), nearest)


def solid_node_mask(x_field, level):
    """Boolean (nx+1, ny+1, nz+1) mask of nodes that touch at least one element
    with density >= level.

    Nodes that only touch void/grey-below-level elements carry no displayed
    material. They are held by the ersatz stiffness alone, so under self-weight
    they can sag far more than any real material node (measured up to ~1.9x the
    largest material displacement on a void-bay test). They must not set the
    colour scale or contribute to the colours sampled on the surface.
    """
    solid = np.asarray(x_field, dtype=float) >= float(level)
    nx, ny, nz = solid.shape
    mask = np.zeros((nx + 1, ny + 1, nz + 1), dtype=bool)
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                mask[a:a + nx, b:b + ny, c:c + nz] |= solid
    return mask


def sample_nodal_solid_weighted(grid, node_mask, verts_padded):
    """Interpolate a nodal field at marching-cubes vertices using material nodes only.

    verts_padded are padded-grid coordinates; the nodal-grid coordinate is
    p - OFFSET. Trilinear weights of nodes outside node_mask are set to zero
    and the result is renormalised, so void-node displacements never leak onto
    the displayed surface. Falls back to plain trilinear interpolation for the
    (rare) vertex whose whole cell has no material node.
    """
    from scipy.ndimage import map_coordinates

    grid = np.asarray(grid, dtype=float)
    w = np.asarray(node_mask, dtype=float)
    q = (np.asarray(verts_padded, dtype=float) - OFFSET).T
    num = map_coordinates(grid * w, q, order=1, mode="nearest")
    den = map_coordinates(w, q, order=1, mode="nearest")
    plain = map_coordinates(grid, q, order=1, mode="nearest")
    return np.where(den > 1e-6, num / np.maximum(den, 1e-12), plain)
