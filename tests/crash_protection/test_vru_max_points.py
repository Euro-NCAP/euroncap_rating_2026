# Copyright 2025-2026, Euro NCAP IVZW
# Created by IVEX NV (https://ivex.ai)
#
# Licensed under the Apache License 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Headform maximum points (VRU Impact §4.4.2): the maximum total equals the
number of grid points. A-pillar points (green-40/30/20) count once in the
maximum; their 3/2/1 weights only apply to the points they score."""

import unittest

from euroncap_rating_2026.crash_protection.vru_processing import (
    VruPredictionColor,
    VruTestPoint,
    compute_vru_score,
)

C = VruPredictionColor


class TestHeadformMaxPoints(unittest.TestCase):
    def _region_and_points(self, colors):
        probe = VruTestPoint(row=5, col=0)
        points = [VruTestPoint(row=5, col=i, color=c) for i, c in enumerate(colors)]
        return probe.body_region, points

    def test_each_non_grey_grid_point_counts_once(self):
        colors = [
            C.GREEN,
            C.YELLOW,
            C.RED,
            C.D_RED,
            C.BLUE,
            C.GREEN_40,
            C.GREEN_30,
            C.GREEN_30,
            C.GREEN_20,
            C.GREY,
            C.GREY,
        ]
        region, points = self._region_and_points(colors)
        self.assertEqual(compute_vru_score(points, region).max_points, 9.0)

    def test_a_pillar_weights_stay_out_of_the_maximum(self):
        region, points = self._region_and_points([C.GREEN_40, C.GREEN_30, C.GREEN_20])
        self.assertEqual(compute_vru_score(points, region).max_points, 3.0)


if __name__ == "__main__":
    unittest.main()
