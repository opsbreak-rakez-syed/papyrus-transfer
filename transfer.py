"""Transfer predictions across narrow gaps in two flattened meshes of one scan.

Coordinates throughout are (row, column) for grids and (x, y, z) for the scan.
The input and donor must be in the *same* voxel coordinate system.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile
from scipy.spatial import cKDTree


def read_mesh(directory):
    xyz = np.stack([tifffile.imread(Path(directory) / f"{axis}.tif")
                    for axis in "xyz"], axis=-1)
    if xyz.ndim != 3 or min(xyz.shape[:2]) < 3:
        raise ValueError("Expected three equally sized 2D TIFFs")
    return xyz.astype(np.float32, copy=False)


def valid(xyz):
    return np.isfinite(xyz).all(-1) & (xyz != -1).all(-1)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def dot(x, y):
    return (x * y).sum(-1)


def gap_nodes(xyz, min_rows=100):
    """Only isolated missing columns, with repeated evidence in other rows."""
    v = valid(xyz)
    missing = ~v[:, 1:-1] & v[:, :-2] & v[:, 2:]
    missing &= missing.sum(axis=0) >= min_rows
    return np.argwhere(missing) + [0, 1]


def robust_fit(rc, target):
    """Fit a coarse affine prior, repeatedly trimming wrong-winding matches."""
    if len(rc) < 12:
        raise ValueError("Insufficient anchors for an affine prior")
    x = np.column_stack([rc, np.ones(len(rc))])
    mask = np.ones(len(rc), bool)
    for _ in range(6):
        fit, _, rank, _ = np.linalg.lstsq(x[mask], target[mask], rcond=None)
        if rank != 3:
            raise ValueError("Anchors do not span an area")
        err = norm(x @ fit - target)
        mask = err <= max(1.5, 2.5 * np.median(err))
    return fit


class Donor:
    def __init__(self, xyz):
        self.xyz = xyz
        self.ok = valid(xyz)
        self.rc = np.argwhere(self.ok)
        if len(self.rc) < 12:
            raise ValueError("Empty or too small donor mesh")
        self.tree = cKDTree(xyz[self.ok])

    def prior(self, source):
        rc = np.argwhere(valid(source))
        rc = rc[::max(1, len(rc) // 16000)]
        _, ids = self.tree.query(source[tuple(rc.T)])
        return robust_fit(rc, self.rc[ids])

    def project(self, p, prior, step):
        """Find a local inverse of a bilinear patch with a winding guard."""
        _, ids = self.tree.query(p, k=8)
        cells = self.rc[ids]
        near = norm(cells - prior[:, None]) < 12
        # Nearest 3D vertex inside the allowed part of the flattened chart.
        start = cells[np.arange(len(p)), near.argmax(axis=1)]
        uv = start.astype(np.float64)
        accepted = near.any(axis=1)
        for _ in range(5):
            base = np.floor(uv).astype(int)
            r, c = np.clip(base, 0, np.array(self.ok.shape) - 2).T
            accepted &= (r == base[:, 0]) & (c == base[:, 1])
            accepted &= (self.ok[r, c] & self.ok[r+1, c] &
                         self.ok[r, c+1] & self.ok[r+1, c+1])
            x = self.xyz[r, c].astype(float)
            dr, dc = self.xyz[r+1, c] - x, self.xyz[r, c+1] - x
            mix = self.xyz[r+1, c+1] - x - dr - dc
            u, v = (uv - base).T
            surface = x + dr*u[:, None] + dc*v[:, None] + mix*(u*v)[:, None]
            du = dr + mix*v[:, None]
            dv = dc + mix*u[:, None]
            residual = p - surface
            aa, ab, bb = dot(du, du), dot(du, dv), dot(dv, dv)
            det = aa*bb - ab*ab
            accepted &= det > (0.15 * step**2)**2
            au, av = dot(du, residual), dot(dv, residual)
            delta = np.stack([bb*au-ab*av, aa*av-ab*au], axis=-1)
            delta /= np.maximum(det, 1e-14)[:, None]
            uv += np.where(accepted[:, None], delta.clip(-1, 1), 0)
        accepted &= (norm(delta) < .01) & (norm(uv-start) < 1.6)
        error = norm(residual) / step
        accepted &= error < .16
        return uv, accepted, error, norm(cells[:, 0] - prior)


@dataclass
class Strips:
    # Each strip connects two vertically adjacent gap nodes.
    nodes: np.ndarray
    uv: np.ndarray  # N x 2 rows x 2 sides x 2 donor coordinates
    error: np.ndarray
    count: int
    nearest_far: int
    anchor_count: int


def correspond(source, donor, nodes, step=20.0):
    if not len(nodes):
        raise ValueError("No eligible gaps")
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Mesh pitch must be positive")
    if np.any(nodes < [0, 1]) or np.any(nodes >= np.array(source.shape[:2]) - [0, 1]):
        raise ValueError("Gap outside mesh interior")
    # Hide all test nodes before estimating the global registration.
    ref = source.copy()
    ref[tuple(nodes.T)] = -1
    prior = donor.prior(ref)
    anchors = nodes[:, None] + [[0, -1], [0, 1]]
    x = ref[tuple(anchors.reshape(-1, 2).T)]
    if not valid(x).all():
        raise ValueError("An anchor is missing")
    pred = anchors.reshape(-1, 2) @ prior[:2] + prior[2]
    uv, passed, residual, distance = donor.project(x, pred, step)
    uv = uv.reshape(-1, 2, 2)
    xy = x.reshape(-1, 2, 3)
    # Pair consecutive rows only. Never carry coordinates through a boundary.
    ids = np.full(ref.shape[:2], -1, dtype=np.int32)
    ids[tuple(nodes.T)] = np.arange(len(nodes))
    i = np.where(nodes[:, 0] + 1 < len(ref))[0]
    j = ids[nodes[i, 0]+1, nodes[i, 1]]
    pairs = np.column_stack((i, j))[j >= 0]
    quad = uv[pairs]
    ok = passed.reshape(-1, 2)[pairs].all(axis=(1, 2))
    # Reject compressions, folds and flips. Reject an intact but discontinuous
    # source too, even when its two sides project cleanly on their own.
    for grid, pitch in [(xy[pairs], step), (quad, 1.)]:
        down = (grid[:, 1] - grid[:, 0]) / pitch
        right = (grid[:, :, 1] - grid[:, :, 0]) / (2*pitch)
        for vec in [down, right]:
            ok &= ((norm(vec) > .70) & (norm(vec) < 1.30)).all(1)
        ok &= (norm(down[:, 0] - down[:, 1]) < .42)
        for a in (0, 1):
            for b in (0, 1):
                ok &= abs(dot(down[:, a], right[:, b])) < .36
    ok &= (down[:, :, 0] > .65).all(1) & (right[:, :, 1] > .65).all(1)
    e = residual.reshape(-1, 2)[pairs].max(axis=(1, 2))
    return Strips(nodes[pairs[ok, 0]], quad[ok], e[ok], len(pairs),
                  int((distance >= 12).sum()), len(distance))
