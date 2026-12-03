# Copyright 2025-2026, Euro NCAP IVZW
# Created by IVEX NV (https://ivex.ai)
#
# Licensed under the Apache License 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Speed-reduction colour bands of the head-on scenarios (CCFhos, CCFhol),
Crash Avoidance - Frontal Collisions v1.2 sec 5.2, Figure 5-2:

* VUT 30 km/h: Red 0-10, Orange 10-20, Green 20-30;
* VUT >= 40 km/h: Red 0-10, Orange 10-20, Green 20-35, Red > 35.

A boundary value belongs to the band below, so 35.0 is Green and 35.01 Red.
"""

import unittest

from euroncap_rating_2026 import common
from euroncap_rating_2026.crash_avoidance import matrix_processing

GREEN = common.PredictionColor.GREEN
ORANGE = common.PredictionColor.ORANGE
RED = common.PredictionColor.RED

HEAD_ON = ("CCFhos", "CCFhol")


def compute(test_name, vut_speed, value, predicted=GREEN):
    test_point = matrix_processing.TestPoint(
        row=1,
        col=2,
        color=predicted,
        test_range=matrix_processing.TestRange.STANDARD,
        attributes={"VUT speed": f"{vut_speed} km/h"},
    )
    return matrix_processing.ComputedTestPoint(
        test_point=test_point, test_name=test_name, value=value
    )


class TestHeadOnSpeedReductionBands(unittest.TestCase):
    def assert_color(self, test_name, vut_speed, value, expected):
        point = compute(test_name, vut_speed, value)
        self.assertEqual(point.measured_color, expected)
        self.assertEqual(point.computed_color, expected)

    def test_green_up_to_35_from_40_kmh(self):
        for test_name in HEAD_ON:
            for vut_speed in (40, 50, 70, 80):
                for value in (30.01, 33.0, 35.0):
                    with self.subTest(test_name=test_name, vut=vut_speed, v=value):
                        self.assert_color(test_name, vut_speed, value, GREEN)

    def test_red_above_35_from_40_kmh(self):
        for test_name in HEAD_ON:
            for vut_speed in (40, 50, 70, 80):
                for value in (35.01, 35.5):
                    with self.subTest(test_name=test_name, vut=vut_speed, v=value):
                        self.assert_color(test_name, vut_speed, value, RED)

    def test_green_ends_at_30_at_30_kmh(self):
        for test_name in HEAD_ON:
            with self.subTest(test_name=test_name):
                self.assert_color(test_name, 30, 30.0, GREEN)
                self.assert_color(test_name, 30, 30.01, RED)

    def test_lower_bands_unchanged(self):
        for test_name in HEAD_ON:
            with self.subTest(test_name=test_name):
                point = compute(test_name, 50, 9.9)
                self.assertEqual(point.measured_color, RED)
                point = compute(test_name, 50, 15.0)
                self.assertEqual(point.measured_color, ORANGE)
                self.assert_color(test_name, 50, 25.0, GREEN)


if __name__ == "__main__":
    unittest.main()
