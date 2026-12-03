# Copyright 2025-2026, Euro NCAP IVZW
# Created by IVEX NV (https://ivex.ai)
#
# Licensed under the Apache License 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""The verification-test discount table (Frontal Collisions v1.2 §5.3.4).

The Standard Range Self-claim column for 2 tests reads 100 / 0 / 0: one
passed test out of two earns nothing. Only Virtual Testing gives 50%.
"""

import unittest

from euroncap_rating_2026 import common
from euroncap_rating_2026.crash_avoidance import data_model, matrix_processing

from tests.crash_avoidance.test_same_or_better_than_predicted import (
    STANDARD_TOTAL,
    make_point,
    score,
)


class TestStandardSelfClaimTable(unittest.TestCase):
    def test_standard_self_claim_matches_protocol_table(self):
        self.assertEqual(
            data_model.SCORE_FROM_VERIFICATION_TEST_OUTCOME["Standard"]["Self claimed"],
            {
                5: {5: 100, 4: 80, 3: 0, 2: 0, 1: 0, 0: 0},
                4: {4: 100, 3: 75, 2: 0, 1: 0, 0: 0},
                3: {3: 100, 2: 67, 1: 0, 0: 0},
                2: {2: 100, 1: 0, 0: 0},
                1: {1: 100, 0: 0},
                0: {0: 100},
            },
        )

    def _standard_score(self, method):
        green = common.PredictionColor.GREEN
        red = common.PredictionColor.RED
        standard = matrix_processing.TestRange.STANDARD
        points = [
            make_point(green, green, standard),  # passed
            make_point(green, red, standard),  # failed
        ]
        return score(points, method, method).standard_score

    def test_self_claim_one_of_two_passed_scores_zero(self):
        self.assertEqual(
            self._standard_score(matrix_processing.PredictionSource.SELF_CLAIMED),
            0.0,
        )

    def test_vta_one_of_two_passed_scores_half(self):
        self.assertAlmostEqual(
            self._standard_score(matrix_processing.PredictionSource.VTA),
            0.5 * STANDARD_TOTAL,
        )


if __name__ == "__main__":
    unittest.main()
