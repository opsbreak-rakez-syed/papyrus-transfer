# Papyrus Transfer

Read across missing strips of **PHercParis4, windings 38–45**, while keeping annotations in the June 23 coordinate system. The June preview has blank vertical bands that interrupt strokes. The July 1 release includes corresponding material on a different grid.

This tool overlays existing July ink predictions on selected blank patches. A reader can toggle the overlay, see its exact footprint and follow any copied pixel back to its July coordinates. The two releases share a CT scan. Agreement between predictions does **not** establish the presence of ancient ink.

## Run locally

Use Python 3.14 on a 64-bit machine. Allow about 2 GB of available RAM. The example uses the CPU. It fetches about 65 MB from the Vesuvius Challenge open data bucket and verifies ten checksums.

```sh
python -m venv .venv
# Activate with .venv\Scripts\Activate.ps1 on Windows or source .venv/bin/activate on Unix.
python -m pip install -r requirements.txt
python fetch.py
python overlay.py --benchmark --export
python review.py
```

Open **out/review.html** in a browser. Choose a window, switch between June and Composite, then use Provenance to see the copied areas in teal. Point to a teal pixel to read its source. The four example windows include partial coverage. Black gaps can remain where the transfer lacks support.

For the smallest run, omit both flags on `overlay.py`. The viewer only needs the resulting mapping and the downloaded data. Use `--data` to point all scripts at a different data directory and `--out` to change the output directory for the overlay and viewer.

| Output | Use |
| --- | --- |
| `mapping.npz` | Exact source addresses, mesh residuals and local agreement scores. |
| `summary.json` | Coverage and optional masked comparisons. [Reference run](results.json). |
| `preview.png` | Composite in the original 23,170 × 5,940 June frame, with `--export`. |
| `donor-mask.png` | 255 for copied pixels, 0 for unchanged pixels, with `--export`. |
| `review.html` | Offline comparison with source lookup for four windows. |

Keep the mask with the composite. Both original previews and both surfaces stay intact. For a point on a copied stroke, follow the mapping to the July surface before tracing it into the volume. The June mesh still has a gap there.

## What changes on this scroll

The stripe report in [villa #2923](https://github.com/ScrollPrize/villa/issues/2923) identifies a grid defect in the June export. On the normalized mesh, 43 columns have at least 100 rows with a single missing node between valid neighbors. Adjacent affected rows define 18,522 candidate patches.

| Stage | Patches retained |
| --- | ---: |
| Candidate patches, each 10 × 24 preview pixels | 18,522 |
| Geometric agreement on both sides | 15,967 |
| Donor support, flank agreement and blank target | 12,977 |

The layer supplies **3,114,480 pixel values** on 70.1% of those patches, with some coverage in every affected column. This measures the interior of the recurrent gaps only. It excludes small isolated holes, row endpoints and the partially covered boundary pixels.

## How to check the transfer

Move each gap eight mesh columns to the right and then eight to the left in separate experiments. Keep locations with intact neighbors. Hide the corresponding nodes before fitting the registration. The sampler sees six flank columns outside each withheld band and has no access to the withheld intensities for its decisions. The final blank-target guard runs only on the real gaps.

Compare with linear interpolation between the closest clean flank columns on exactly the same accepted patches. Mean absolute error (MAE) uses 8-bit intensity. Dice compares pixels at or above 128. Both metrics measure agreement with the withheld June prediction. The +8 run informs development. The −8 run checks the same settings on the other side.

| Shift | Accepted / candidate | Pixels | Transfer MAE | Linear MAE | Transfer Dice | Linear Dice |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| +8 | 14,432 / 18,457 | 3,463,680 | 6.95 | 11.05 | 0.927 | 0.885 |
| −8 | 14,334 / 18,455 | 3,440,160 | 7.18 | 11.28 | 0.929 | 0.888 |

Transfer has lower MAE in 37 of 43 columns on the right and 39 of 43 on the left. [Per-column differences](results.json) include the cases where linear interpolation wins. The filter selects areas with better agreement along their edges, so these measurements apply to accepted patches. A missing strip has no direct reference. The test uses two exports of one scroll and cannot establish accuracy on other data.

## Geometry and safeguards

1. Match a sample of intact vertices to the July surface in scan coordinates. Fit an affine map between the flattened grids and trim large residuals.
2. At each left and right anchor, examine eight nearby 3D vertices and choose the closest within 12 grid steps of the affine estimate. In this example, 2,336 of 40,978 first neighbors fall outside that radius. Adjacent wraps can be very close in 3D.
3. Refine the July row and column by least squares on local bilinear surface cells. Require convergence and a residual below 0.16 of the 20-voxel mesh pitch. Reject unsupported cells, extreme local scaling, shear and orientation changes.
4. Interpolate **addresses** across the four projected anchors. Copy the nearest donor pixel at each address. The outer 1.5 pixels extend beyond the anchors. Every sampled cell, including the flanks, needs four valid donor corners.
5. Leave a patch alone if mean absolute disagreement on its six flank columns exceeds 30, or if any recipient pixel in the blank band exceeds 16. These checks reduce risk but cannot rule out a sheet switch or a shared model error.

The command line is specific to the two matched exports below. Their previews have ten pixels per normalized grid step. The local convention uses a 3.5-pixel offset. Do not apply these constants blindly to a different export, cropped map, reversed surface or different voxel frame.

## Inspect a copied value in Python

```python
import numpy as np
from overlay import coordinates

with np.load("out/mapping.npz", allow_pickle=False) as m:
    rows, cols = coordinates(m["nodes"])
    k, i, j = 0, 3, 5
    june = (rows[k, i, 0], cols[k, 0, j])
    july = (m["donor_y"][k, i, j], m["donor_x"][k, i, j])
    print("June row, column", june, "July row, column", july)
```

Run `python -m unittest -v` for the geometry tests. Set the environment variable `PAPYRUS_DATA` to the downloaded data directory to include the full scroll check. The check compares every copied pixel with the donor and every other pixel with the original.

## Data and credit

The [Vesuvius Challenge data catalog](https://scrollprize.org/data) provides the normalized tifxyz grids and downsampled 2.4 µm prediction maps for volume `20260411134726`. The segment IDs are `20260623143441-w038-045` and `20260701183126-w038-045`. [fetch.py](fetch.py) records the full object paths and SHA-256 digests.

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. *Vesuvius Challenge – CT Scans of Herculaneum Papyri*. Vesuvius Challenge.

The source code uses the [MIT license](LICENSE). The scroll data and derived preview crops retain their [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms. The repository contains code and numerical results. Downloaded maps and generated crops stay local.
