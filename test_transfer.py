"""Run python -m unittest. Set PAPYRUS_DATA for the published example."""
import os
from pathlib import Path
import unittest

import numpy as np

from benchmark import metrics
from fetch import check
from overlay import build, compose, coordinates
from sample import sample, read_ink
from transfer import Donor, correspond, gap_nodes, read_mesh


def sheet(rows=20, cols=29, offsets=(0, 0)):
    r, c = np.indices((rows, cols), dtype=float)
    r -= offsets[0]
    c -= offsets[1]
    return np.stack([100 + 20*c, 100 + 20*r, 500 + r - 2*c], axis=-1)


class Geometry(unittest.TestCase):
    def setUp(self):
        self.src = sheet()
        self.src[3:17, 12] = -1
        self.nodes = gap_nodes(self.src, min_rows=8)
        self.donor = Donor(sheet(23, 32, offsets=(1.25, 2.5)))

    def test_shifted_surface(self):
        result = correspond(self.src, self.donor, self.nodes)
        self.assertEqual(result.count, 13)
        self.assertEqual(len(result.nodes), 13)
        expected = result.nodes[:, None, None] + np.array(
            [[[0, -1], [0, 1]], [[1, -1], [1, 1]]]) + [1.25, 2.5]
        np.testing.assert_allclose(result.uv, expected, atol=1e-8)
        np.testing.assert_allclose(result.error, 0, atol=1e-7)

    def test_no_crossing_breaks_or_edges(self):
        self.src[6, 12] = [10, 20, 30]
        self.src[:, :2] = -1
        self.src[8, 11] = -1
        self.src[9, 11] = np.nan
        q = correspond(self.src, self.donor, gap_nodes(self.src, min_rows=6))
        self.assertTrue(np.all(q.nodes[:, 1] == 12))
        self.assertFalse(set(q.nodes[:, 0]) & {5, 6, 7, 8, 9})
        self.assertTrue(np.isfinite(q.uv).all())

    def test_exclude_other_plane(self):
        other = sheet()
        other[..., 2] += 6
        self.assertEqual(len(correspond(self.src, Donor(other), self.nodes).nodes), 0)

    def test_mirror_chart_is_rejected(self):
        flip = Donor(sheet()[:, ::-1].copy())
        self.assertEqual(len(correspond(self.src, flip, self.nodes).nodes), 0)

    def test_wrong_winding_closer_in_3d(self):
        # A shorter piece on a second wrap is closer at both gap anchors.
        donor = sheet(20, 70)
        donor[:, 29:] = -1
        donor[:, 48:55] = sheet()[:, 9:16]
        donor[:, :29, 2] += 1.2
        result = correspond(self.src, Donor(donor), self.nodes)
        self.assertEqual(result.nearest_far, 2*len(self.nodes))
        self.assertEqual(len(result.nodes), 13)
        self.assertLess(result.uv[..., 1].max(), 15)

    def test_missing_donor_cells(self):
        other = sheet()
        other[:, 12] = -1
        result = correspond(self.src, Donor(other), self.nodes)
        self.assertEqual(len(result.nodes), 0)

    def test_flanks_and_input_immutability(self):
        result = correspond(self.src, self.donor, self.nodes)
        src = np.zeros((200, 290), np.uint8)
        ink = np.full((230, 320), 200, np.uint8)
        self.assertFalse(list(sample(result, src, ink, self.donor.ok)))
        src[:] = 200
        before = src.copy()
        with self.assertRaisesRegex(RuntimeError, "blank"):
            build(self.src, self.donor, self.nodes, src, ink)
        np.testing.assert_array_equal(src, before)

    def test_exact_provenance_and_coverage(self):
        donor = Donor(sheet())
        a = np.random.default_rng(4).integers(0, 256, size=(200, 290), dtype=np.uint8)
        b = a.copy()
        a[34:164, 112:136] = 0
        records, stats = build(self.src, donor, self.nodes, a, b)
        preview, mask = compose(records, a, b)
        self.assertEqual(stats["overlay_pixels"], 130 * 24)
        self.assertEqual(np.count_nonzero(mask), 130 * 24)
        np.testing.assert_array_equal(preview, b)
        np.testing.assert_array_equal(a[34:164, 112:136], 0)

    def test_invalid_data(self):
        with self.assertRaises(ValueError):
            Donor(np.full((6, 9, 3), -1))
        with self.assertRaises(ValueError):
            correspond(self.src, self.donor, self.nodes, step=0)
        self.assertEqual(metrics(np.zeros(4), np.zeros(4))["dice_128"], None)


@unittest.skipUnless(os.getenv("PAPYRUS_DATA"), "set PAPYRUS_DATA for real scroll check")
class Paris4(unittest.TestCase):
    def test_all_copied_values_and_unchanged_background(self):
        root = Path(os.environ["PAPYRUS_DATA"])
        check(root)
        s = read_mesh(root/"20260623")
        d = Donor(read_mesh(root/"20260701"))
        a = read_ink(root/"20260623/ink.jpg", s.shape)
        b = read_ink(root/"20260701/ink.jpg", d.xyz.shape)
        records, stats = build(s, d, gap_nodes(s), a, b)
        preview, mask = compose(records, a, b)
        self.assertEqual(stats["missing_columns"], 43)
        self.assertGreater(stats["overlay_pixels"], 3000000)
        r, c = coordinates(records["nodes"])
        np.testing.assert_array_equal(preview[r, c], b[records["donor_y"], records["donor_x"]])
        for i in range(0, len(preview), 128):
            rows = slice(i, i+128)
            keep = mask[rows] == 0
            np.testing.assert_array_equal(preview[rows][keep], a[rows][keep])
