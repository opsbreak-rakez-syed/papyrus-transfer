"""Create a reversible donor overlay for PHercParis4 w038-045."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from benchmark import evaluate
from fetch import check
from sample import BAND, PITCH, ROWS, read_ink, sample
from transfer import Donor, correspond, gap_nodes, read_mesh


def coordinates(nodes):
    """Top-left of the patch is offset by (+4, -8) from the missing node."""
    return (nodes[:, 0, None, None]*PITCH + ROWS[None, :, None],
            nodes[:, 1, None, None]*PITCH + BAND[None, None, :])


def build(mesh, donor, nodes, recipient, other):
    strips = correspond(mesh, donor, nodes)
    batches = list(sample(strips, recipient, other, donor.ok))
    if not batches:
        raise RuntimeError("No supported donor patches")
    indices = np.concatenate([q.indices for q in batches])
    records = {
        "nodes": strips.nodes[indices].astype(np.int32),
        "donor_y": np.concatenate([q.y for q in batches]),
        "donor_x": np.concatenate([q.x for q in batches]),
        "max_surface_error_steps": strips.error[indices].astype(np.float32),
        "flank_mae": np.concatenate([q.flank_error for q in batches]).astype(np.float32),
    }
    # Guard the actual overlay against accidental edits of visible ink.
    # Disabled in the separate holdout experiment where these pixels are unknown.
    rows, cols = coordinates(records["nodes"])
    keep = recipient[rows, cols].max(axis=(1, 2)) <= 16
    records = {name: data[keep] for name, data in records.items()}
    if not len(records["nodes"]):
        raise RuntimeError("Expected a blank source band")
    summary = {
        "missing_columns": len(np.unique(nodes[:, 1])),
        "candidate_patches": strips.count,
        "anchor_queries": strips.anchor_count,
        "nearest_outside_prior": strips.nearest_far,
        "geometry_pass": len(strips.nodes),
        "flank_and_support_pass": len(indices),
        "accepted_patches": len(records["nodes"]),
        "covered_columns": len(np.unique(records["nodes"][:, 1])),
        "overlay_pixels": records["donor_y"].size,
    }
    return records, summary


def compose(records, recipient, other):
    """Preserve original raster. Use actual July pixels at accepted locations."""
    r, c = coordinates(records["nodes"])
    view = recipient.copy()
    mask = np.zeros_like(view)
    mask[r, c] = 255
    if np.count_nonzero(mask) != records["donor_y"].size:
        raise ValueError("Overlapping patches")
    view[r, c] = other[records["donor_y"], records["donor_x"]]
    return view, mask


def save_png(path, image):
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
        raise OSError(f"Could not save {path}")


def run(data, out, benchmark=False, export=False):
    check(data)
    june = data/"20260623"
    july = data/"20260701"
    src = read_mesh(june)
    donor = Donor(read_mesh(july))
    nodes = gap_nodes(src)
    original = read_ink(june/"ink.jpg", src.shape)
    other = read_ink(july/"ink.jpg", donor.xyz.shape)
    records, summary = build(src, donor, nodes, original, other)
    print(json.dumps(summary, indent=2))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/"mapping.npz", **records)
    if benchmark:
        tests = [evaluate(src, donor, nodes, original, other, shift)
                 for shift in (8, -8)]
        for t in tests:
            print(t["offset_mesh_columns"], t["donor"], t["linear_flanks"])
        summary["holdouts"] = tests
    if export:
        view, mask = compose(records, original, other)
        save_png(out/"preview.png", view)
        save_png(out/"donor-mask.png", mask)
    (out/"summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--out", type=Path, default=Path("out"))
    cli.add_argument("--benchmark", action="store_true", help="Run both masked tests")
    cli.add_argument("--export", action="store_true", help="Write composite and provenance PNGs")
    args = cli.parse_args()
    run(args.data, args.out, args.benchmark, args.export)
