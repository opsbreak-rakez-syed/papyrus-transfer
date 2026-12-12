"""Sampling for the PHercParis4 normalized mesh and its 8x preview."""
from dataclasses import dataclass

import cv2
import numpy as np


# The published example has 10 preview pixels per normalized grid interval.
# These offsets describe this export, not all tifxyz renderers.
PITCH = 10
OFFSET = 3.5
BAND = np.arange(-8, 16)
FLANK = np.array([-12, -11, -10, 17, 18, 19])
ROWS = np.arange(4, 14)


def read_ink(path, shape):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError(f"Expected a grayscale uint8 prediction map at {path}")
    expected = tuple(n * PITCH for n in shape[:2])
    if image.shape != expected:
        raise ValueError(f"Expected {expected} at {path}, found {image.shape}")
    return image


@dataclass
class Batch:
    rows: np.ndarray
    cols: np.ndarray
    y: np.ndarray
    x: np.ndarray
    indices: np.ndarray
    flank_error: np.ndarray


def sample(strips, source, image, donor_ok, batch=512, max_error=30):
    """Return reversible indices. Never average, paint or threshold a stroke."""
    cols = np.r_[BAND, FLANK]
    dr = ((ROWS - OFFSET) / PITCH)[None, :, None, None]
    dc = ((cols - OFFSET) / (2*PITCH) + .5)[None, None, :, None]
    for start in range(0, len(strips.nodes), batch):
        sl = slice(start, start+batch)
        r, c = strips.nodes[sl].T
        quad = strips.uv[sl]
        sides = (1-dr)*quad[:, 0, None] + dr*quad[:, 1, None]
        uv = (1-dc)*sides[:, :, :1] + dc*sides[:, :, 1:]
        # The edges extend just beyond the two anchors. Require support in all
        # four corners of each sampled donor cell, including the flanks.
        cell = np.floor(uv).astype(np.int32)
        bound = np.array(donor_ok.shape) - 2
        ok = ((cell >= 0) & (cell <= bound)).all(axis=(1, 2, 3))
        a, b = np.moveaxis(np.clip(cell, 0, bound), -1, 0)
        ok &= (donor_ok[a, b] & donor_ok[a+1, b] &
               donor_ok[a, b+1] & donor_ok[a+1, b+1]).all(axis=(1, 2))
        ij = np.rint(PITCH * uv + OFFSET).astype(np.int32)
        y, x = ij[..., 0], ij[..., 1]
        rows = r[:, None, None]*PITCH + ROWS[None, :, None]
        columns = c[:, None, None]*PITCH + cols[None, None, :]
        ok &= (columns.min(axis=(1, 2)) >= 0) & (columns.max(axis=(1, 2)) < source.shape[1])
        # Evaluate only outside the candidate gap, even in holdout mode.
        take = np.flatnonzero(ok)
        flank = slice(len(BAND), None)
        observed = source[rows[take], columns[take, :, flank]].astype(float)
        projected = image[y[take, :, flank], x[take, :, flank]]
        error = np.abs(observed-projected).mean(axis=(1, 2))
        ids = take[error <= max_error]
        if not len(ids):
            continue
        block = slice(0, len(BAND))
        yield Batch(rows[ids], columns[ids, :, block], y[ids, :, block],
                    x[ids, :, block], ids+start, error[error <= max_error])
