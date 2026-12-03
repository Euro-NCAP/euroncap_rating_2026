# Copyright 2025-2026, Euro NCAP IVZW
# Created by IVEX NV (https://ivex.ai)
#
# Licensed under the Apache License 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""aPLI Femur and Knee & Tibia region scores (VRU Impact §4.4.4): the worst
criterion per grid point, averaged over the grid points -- whether the
legform sheet holds every point in one seat group (the layout
`crash_protection preprocess` writes) or one seat group per point."""

import logging
import unittest

from euroncap_rating_2026.crash_protection.body_region import BodyRegion
from euroncap_rating_2026.crash_protection.criteria import Criteria
from euroncap_rating_2026.crash_protection.dummy import Dummy
from euroncap_rating_2026.crash_protection.load_case import LoadCase
from euroncap_rating_2026.crash_protection.seat import Seat
from euroncap_rating_2026.crash_protection.vru_processing import VruTestData

# Five tested grid points. All criteria score 100 except one brown femur
# point (25) and one yellow tibia point (75), at different points.
POINTS = [5, 3, 1, -1, -3]
FEMUR_SCORES = {3: 25.0}
TIBIA_SCORES = {-1: 75.0}


def _criteria(name, test_point, score):
    criteria = Criteria(name=name, hpl=1.0, lpl=2.0)
    criteria.test_point = test_point
    criteria.score = score
    return criteria


def _body_regions(points):
    femur = BodyRegion(name="Femur")
    knee = BodyRegion(name="Knee")
    tibia = BodyRegion(name="Tibia")
    femur._criteria = []
    knee._criteria = []
    tibia._criteria = []
    for col in points:
        femur_point = f"(1, {col})"
        knee_tibia_point = f"(2, {col})"
        for f in ("F1", "F2", "F3"):
            score = FEMUR_SCORES.get(col, 100.0) if f == "F2" else 100.0
            femur._criteria.append(
                _criteria(f"Bending moment, {f}", femur_point, score)
            )
        knee._criteria.append(_criteria("MCL elongation", knee_tibia_point, 100.0))
        for t in ("T1", "T2", "T3", "T4"):
            score = TIBIA_SCORES.get(col, 100.0) if t == "T3" else 100.0
            tibia._criteria.append(
                _criteria(f"Bending moment, {t}", knee_tibia_point, score)
            )
    return [femur, knee, tibia]


def _seat(points):
    return Seat(
        name="Driver",
        dummy=Dummy(name="aPLI", body_region_list=_body_regions(points)),
    )


def _legform_scores(seats):
    vru = VruTestData()
    vru.legform_loadcases = [LoadCase(name="Lower Leg", seats=seats)]
    logging.disable(logging.CRITICAL)
    try:
        vru.compute_vru_bodyregion_score()
    finally:
        logging.disable(logging.NOTSET)
    return vru.legform_scores


class TestApliRegionScorePerGridPoint(unittest.TestCase):
    def test_section_layout_averages_per_point(self):
        scores = _legform_scores([_seat(POINTS)])

        # Not the worst point (25 / 75): the per-point average.
        self.assertAlmostEqual(scores["Femur"], (4 * 100.0 + 25.0) / 5)
        self.assertAlmostEqual(scores["Knee & Tibia"], (4 * 100.0 + 75.0) / 5)

    def test_per_point_layout_gives_same_scores(self):
        section = _legform_scores([_seat(POINTS)])
        per_point = _legform_scores([_seat([col]) for col in POINTS])

        self.assertEqual(per_point, section)

    def test_blank_test_point_carries_forward(self):
        # Test point only on the first row of each body region (merged cells).
        seats = [_seat([col]) for col in POINTS]
        for seat in seats:
            for body_region in seat.dummy.body_region_list:
                for criteria in body_region._criteria[1:]:
                    criteria.test_point = None
        blank = _legform_scores(seats)
        per_point = _legform_scores([_seat([col]) for col in POINTS])

        self.assertEqual(blank, per_point)


if __name__ == "__main__":
    unittest.main()
