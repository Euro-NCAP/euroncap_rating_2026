# Copyright 2025-2026, Euro NCAP IVZW
# Created by IVEX NV (https://ivex.ai)
#
# Licensed under the Apache License 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Test penalties ('Test Scores' 'Inspection [%]') are a percentage of the
adult dummies' points of the load case (Frontal Impact §4.3.2, Side Impact
§4.2.2), not of the whole test max score that includes the child dummies."""

import unittest
from types import SimpleNamespace

from euroncap_rating_2026.crash_protection.data_loader import get_score


def _dummy(name, score, max_score):
    return SimpleNamespace(
        name=name, get_score=lambda: score, get_max_score=lambda: max_score
    )


def _sheet(dummies):
    """One load case with one seat per (name, score, max score) dummy."""
    seats = [SimpleNamespace(dummy=_dummy(*d)) for d in dummies]
    return [SimpleNamespace(seats=seats)]


def _stage_score(sheet_name, dummies, inspection):
    _, _, final_scores, final_max_scores = get_score(
        {sheet_name: _sheet(dummies)}, {sheet_name: inspection}
    )
    (subelement,) = final_scores
    return final_scores[subelement], final_max_scores[subelement]


class TestTestPenaltyBase(unittest.TestCase):
    def test_mpdb_penalty_on_adult_points(self):
        dummies = [
            ("THOR-50", 4.0, 5.0),
            ("HIII-05", 4.0, 5.0),
            ("Q6", 5.0, 5.0),
            ("Q10", 5.0, 5.0),
        ]
        score, max_score = _stage_score("CP - Frontal Offset", dummies, 10)
        self.assertAlmostEqual(score, 18.0 - 1.0)
        self.assertEqual(max_score, 20.0)

    def test_aemdb_penalty_on_adult_points(self):
        dummies = [
            ("WorldSID-50", 8.0, 10.0),
            ("Q10-Side", 2.5, 2.5),
            ("Q6-Side", 2.5, 2.5),
        ]
        score, max_score = _stage_score("CP - Side MDB", dummies, 5)
        self.assertAlmostEqual(score, 13.0 - 0.5)
        self.assertEqual(max_score, 15.0)

    def test_mpdb_full_penalty_floors_at_zero(self):
        dummies = [
            ("THOR-50", 2.0, 5.0),
            ("HIII-05", 2.0, 5.0),
            ("Q6", 3.0, 5.0),
            ("Q10", 2.0, 5.0),
        ]
        score, _ = _stage_score("CP - Frontal Offset", dummies, 100)
        self.assertEqual(score, 0.0)

    def test_adult_base_from_template_without_data(self):
        dummies = [
            ("THOR-50", 5.0, 5.0),
            ("HIII-05", None, 5.0),
            ("Q6", 5.0, 5.0),
            ("Q10", 5.0, 5.0),
        ]
        score, _ = _stage_score("CP - Frontal Offset", dummies, 10)
        self.assertAlmostEqual(score, 15.0 - 1.0)

    def test_adult_only_stages_unchanged(self):
        stages = {
            "CP - Frontal FW": [
                ("HIII-05", 4.0, 5.0),
                ("THOR-50", 2.0, 2.5),
                ("HIII-05", 2.5, 2.5),
            ],
            "CP - Side Pole": [("WorldSID-50", 7.0, 10.0)],
            "CP - Frontal Sled & VT": [
                ("HIII-50", 1.25, 1.25),
                ("HIII-95", 1.0, 1.25),
                ("HIII-95", 1.25, 1.25),
                ("HIII-05", 1.0, 1.25),
            ]
            + [("HIII-50", 0.5, 10 / 12)] * 6,
            "CP - Rear Whiplash": [
                ("BioRID-50", 1.5, 1.5),
                ("BioRID-50", 1.0, 1.5),
                ("HPM", 0.5, 0.5),
                ("HPM", 0.5, 0.5),
                ("HPM", 0.0, 0.5),
                ("HPM", 0.5, 0.5),
            ],
        }
        for sheet_name, dummies in stages.items():
            with self.subTest(sheet_name):
                total = sum(d[1] for d in dummies)
                score, _ = _stage_score(sheet_name, dummies, 20)
                # Same as the test max score base: every dummy is an adult
                max_total = sum(d[2] for d in dummies)
                self.assertAlmostEqual(score, total - 0.2 * max_total, places=3)


if __name__ == "__main__":
    unittest.main()
