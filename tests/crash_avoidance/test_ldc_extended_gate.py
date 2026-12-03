# Copyright 2025-2026, Euro NCAP IVZW
# Created by IVEX NV (https://ivex.ai)
#
# Licensed under the Apache License 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""LDC §5.3.2: Extended Range points count only when >=25% of the Standard
Range total was awarded, checked per scenario. Frontal Collisions has no
such gate."""

import unittest
from types import SimpleNamespace

from euroncap_rating_2026 import common
from euroncap_rating_2026.crash_avoidance import (
    data_model,
    matrix_processing,
    robustness_layer,
    test_info,
)


def score(scenario, standard_share, extended_score):
    """Score with no verification points (discount 1.0), so the final
    Standard score is standard_share of the scenario's Standard total."""
    total_standard = data_model.TOTAL_SCORES[scenario]["Standard"]
    return test_info.compute_loadcase_score(
        scenario,
        scenario,
        [],
        matrix_processing.PredictionSource.VTA,
        matrix_processing.PredictionSource.VTA,
        standard_share * total_standard,
        extended_score,
        robustness_layer.RobustnessLayerScore(tested_score=0.0, constant_score=0.0),
    )


class TestLdcExtendedGate(unittest.TestCase):
    def test_below_quarter_standard_scores_no_extended(self):
        for scenario in ["ELK RE", "CC ELK On", "CM ELK OvI"]:
            with self.subTest(scenario=scenario):
                result = score(scenario, 0.2, 0.1)
                self.assertEqual(result.extended_score, 0.0)
                self.assertAlmostEqual(result.total_score, result.standard_score)

    def test_gate_reads_standard_after_verification_discount(self):
        """60% predicted, VTA, 1 of 3 Standard verification tests passed:
        33% discount, final Standard 19.8% of the total, so no Extended."""
        green = common.PredictionColor.GREEN
        red = common.PredictionColor.RED

        def point(passed):
            return SimpleNamespace(
                test_point=matrix_processing.TestPoint(
                    row=0,
                    col=0,
                    color=green,
                    test_range=matrix_processing.TestRange.STANDARD,
                ),
                computed_color=green if passed else red,
                measured_color=green if passed else red,
                assessment_criteria=None,
                prediction_result=(
                    matrix_processing.PredictionResult.CORRECT
                    if passed
                    else matrix_processing.PredictionResult.INCORRECT
                ),
            )

        scenario = "CC ELK On"
        total_standard = data_model.TOTAL_SCORES[scenario]["Standard"]
        result = test_info.compute_loadcase_score(
            scenario,
            scenario,
            [point(True), point(False), point(False)],
            matrix_processing.PredictionSource.VTA,
            matrix_processing.PredictionSource.VTA,
            0.6 * total_standard,
            0.1,
            robustness_layer.RobustnessLayerScore(tested_score=0.0, constant_score=0.0),
        )
        self.assertAlmostEqual(result.standard_score, 0.6 * 0.33 * total_standard)
        self.assertEqual(result.extended_score, 0.0)

    def test_exactly_quarter_standard_keeps_extended(self):
        result = score("CC ELK OvU", 0.25, 0.1)
        self.assertAlmostEqual(result.extended_score, 0.1)

    def test_frontal_collisions_have_no_quarter_gate(self):
        result = score("CCRm", 0.2, 0.15)
        self.assertAlmostEqual(result.extended_score, 0.15)


if __name__ == "__main__":
    unittest.main()
