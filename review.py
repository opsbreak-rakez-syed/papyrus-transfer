"""Write a self-contained, local review of four windows in the June preview."""
import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np

from fetch import check
from overlay import compose, coordinates
from sample import read_ink


def png(array):
    ok, data = cv2.imencode(".png", array)
    if not ok:
        raise ValueError("Could not encode the sample")
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def review(data, out):
    check(data)
    before = read_ink(data/"20260623/ink.jpg", (594, 2317))
    other = read_ink(data/"20260701/ink.jpg", (936, 2299))
    with np.load(out/"mapping.npz", allow_pickle=False) as archive:
        record = dict(archive)
    result, mask = compose(record, before, other)
    y, x = coordinates(record["nodes"])
    windows = []
    for cx, cy in [(14000, 800), (11900, 3350), (16600, 1600), (18700, 4250)]:
        a, b = cx-480, cy-195
        area = np.s_[b:b+390, a:a+960]
        valid = (x >= a) & (x < a+960) & (y >= b) & (y < b+390)
        k, i, j = np.where(valid)
        ix = (y[k, i, 0]-b)*960 + x[k, 0, j]-a
        donor = record["donor_y"][k, i, j]*other.shape[1] + record["donor_x"][k, i, j]
        windows.append(dict(x=a, y=b, before=png(before[area]), after=png(result[area]),
                            mask=png(mask[area]), ix=ix.tolist(), donor=donor.tolist()))
    html = (Path(__file__).parent/"viewer.template").read_text(encoding="utf8")
    html = html.replace("DATA_HERE", json.dumps(windows, separators=(",", ":")))
    (out/"review.html").write_text(html, encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--out", type=Path, default=Path("out"))
    args = cli.parse_args()
    review(args.data, args.out)
