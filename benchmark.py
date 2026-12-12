"""Measure transfer on intact bands, without using their pixels for matching."""
import numpy as np

from sample import BAND, sample
from transfer import correspond, valid


def metrics(ref, estimate):
    diff = np.abs(ref.astype(np.float64) - estimate)
    a, b = ref >= 128, estimate >= 128
    denom = int(a.sum() + b.sum())
    return {
        "mae": round(float(diff.mean()), 5),
        "dice_128": round(2*int((a & b).sum()) / denom, 5) if denom else None,
        "abs_error_95th_percentile": round(float(np.percentile(diff, 95)), 5),
    }


def evaluate(src, donor, gaps, original, other, shift):
    # Use a fixed column shift, far enough to avoid each adjacent true stripe.
    nodes = gaps + [0, shift]
    v = valid(src)
    intact = np.all([v[nodes[:, 0], nodes[:, 1]+j] for j in range(-3, 4)], axis=0)
    nodes = nodes[intact]
    strips = correspond(src, donor, nodes)
    refs, outputs, baselines, columns = [], [], [], []
    for q in sample(strips, original, other, donor.ok):
        r, c = q.rows, q.cols
        # Both methods see the same two nearest uncontaminated reference
        # columns. Exclude the one transition pixel at either side.
        left = original[r, c[:, :, :1]-2].astype(float)
        right = original[r, c[:, :, -1:]+2].astype(float)
        fraction = (BAND - BAND[0] + 2) / (len(BAND)+3)
        baselines.append(left + fraction*(right-left))
        outputs.append(other[q.y, q.x])
        refs.append(original[r, c])
        columns.append(strips.nodes[q.indices, 1])
    if not refs:
        raise RuntimeError("No supported holdout patches")
    truth, estimate, linear, cols = map(np.concatenate, (refs, outputs, baselines, columns))
    delta = (np.abs(linear-truth) -
             np.abs(estimate.astype(np.float64)-truth)).mean(axis=(1, 2))
    details = {str(col): round(float(delta[cols == col].mean()), 5)
               for col in np.unique(cols)}
    return {
        "offset_mesh_columns": shift,
        "candidate_patches": strips.count,
        "scored_patches": len(truth),
        "scored_pixels": truth.size,
        "donor": metrics(truth, estimate),
        "linear_flanks": metrics(truth, linear),
        "columns_lower_mae": sum(x > 0 for x in details.values()),
        "mae_reduction_by_column": details,
    }
