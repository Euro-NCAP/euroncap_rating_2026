# Copyright 2025-2026, Euro NCAP IVZW
# Created by IVEX NV (https://ivex.ai)
#
# Licensed under the Apache License 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

import os, sys
import pandas as pd
from euroncap_rating_2026.crash_protection import body_region
from euroncap_rating_2026.crash_protection.load_case import LoadCase
from euroncap_rating_2026.crash_protection.body_region import BodyRegion
from euroncap_rating_2026.crash_protection.dummy import Dummy
from euroncap_rating_2026.crash_protection.seat import Seat
import logging
from euroncap_rating_2026.crash_protection.criteria import (
    ColorCriteria,
    Criteria,
    CriteriaType,
)
from collections import Counter
import numpy as np
from euroncap_rating_2026.crash_protection import vru_processing
from euroncap_rating_2026 import common
from euroncap_rating_2026.numeric import floor_score, round_half_up
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)

# Child dummies: excluded from the adult points that test penalties
# ('Test Scores' 'Inspection [%]') are a percentage of (Frontal Impact
# §4.3.2, Side Impact §4.2.2).
CHILD_DUMMIES = ("Q6", "Q10", "Q6-Side", "Q10-Side")

# Mapping of sheet names to stage subelements
SHEET_MAPPING = {
    "CP - Frontal Offset": "Offset",
    "CP - Frontal FW": "FW",
    "CP - Frontal Sled & VT": "Sled & VT",
    "CP - Side MDB": "MDB",
    "CP - Side Pole": "Pole",
    "CP - Side Farside": "Farside",
    "CP - Rear Whiplash": "Whiplash",
    "CP - VRU Head Impact": "Head Impact",
    "CP - VRU Pelvis & Leg Impact": "Pelvis & Leg Impact",
}


def generate_vru_points(vru_prediction_df, param_df, input_selected_points=None):
    common.validate_input_selected_points(
        input_selected_points,
        context="VRU",
        allowed_top_keys={"Headform", "Legform"},
        nested_group_values=True,
    )
    vru_params = param_df[param_df["param_code"].str.contains("VRU", na=False)]
    # Extract the "CP - VRU Prediction" sheet from dfs if it exists
    headform_test_points = vru_processing.process_headform_test(
        vru_prediction_df,
        vru_params,
        input_selected_points=(
            input_selected_points.get("Headform")
            if input_selected_points is not None
            else None
        ),
    )
    logger.debug(f"Headform test points: {headform_test_points}")

    legform_test_points = vru_processing.process_legform_test(
        vru_prediction_df,
        vru_params,
        input_selected_points=(
            input_selected_points.get("Legform")
            if input_selected_points is not None
            else None
        ),
    )
    logger.debug(f"Legform test points: {legform_test_points}")
    return headform_test_points, legform_test_points


def generate_vru_head_impact_loadcases(headform_test_points):
    # Generate the "CP - VRU Head Impact" sheet
    vru_head_impact_loadcases = vru_processing.process_headform_vru_loadcases(
        headform_test_points
    )
    return vru_head_impact_loadcases


def generate_vru_legform_loadcases(legform_test_points):
    vru_legform_loadcases = vru_processing.process_legform_vru_loadcases(
        legform_test_points
    )
    return vru_legform_loadcases


def select_vru_test_points(
    vru_prediction_df: pd.DataFrame,
    input_parameters_df: pd.DataFrame,
    input_selected_points=None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Process VRU (Vulnerable Road User) test points from input dataframes.
    This function extracts and processes VRU test points, including headform and legform
    test data, from the provided dataframes dictionary.
    Args:
        dfs (dict): Dictionary of dataframes containing VRU test data.
                    Must contain Input Parameters and CP - VRU Prediction keys
    Returns:
        tuple: A tuple containing three elements:
            - headform_test_points: Processed headform test point data
            - vru_test_points_all: All VRU test points data
            - legform_test_points: Processed legform test point data
    """
    param_df = common.get_param_df_from_input_parameters(input_parameters_df)
    headform_test_points, legform_test_points = generate_vru_points(
        vru_prediction_df,
        param_df,
        input_selected_points=input_selected_points,
    )

    headform_test_point_df = vru_processing.vru_points_to_df(headform_test_points)
    legform_test_point_df = vru_processing.vru_points_to_df(legform_test_points)

    return headform_test_point_df, legform_test_point_df


def generate_vru_test_points(input_file, input_selected_points=None):
    """
    Load and process VRU test points from an Excel file.

    This function reads the VRU test points from the specified Excel file and processes them according to the parameters
    defined in the input parameters DataFrame.

    Args:
        input_file (str): The path to the input Excel file.
        param_df (DataFrame): A DataFrame containing the input parameters.

    Returns:
        list: A list of VRU test points.
    """
    dfs = common.read_excel_file_to_dfs(input_file)
    vru_prediction_df = dfs.get("CP - VRU Prediction", pd.DataFrame())
    input_parameters_df = dfs.get("Input parameters", pd.DataFrame())

    headform_test_point_df, legform_test_point_df = select_vru_test_points(
        vru_prediction_df,
        input_parameters_df,
        input_selected_points=input_selected_points,
    )
    headform_test_points = vru_processing.df_to_vru_points(headform_test_point_df)
    legform_test_points = vru_processing.df_to_vru_points(
        legform_test_point_df, legform=True
    )
    vru_test_points_all = vru_processing.compute_all_vru_test_points(vru_prediction_df)
    vru_test_data = vru_processing.VruTestData(
        prediction_df=vru_prediction_df,
        headform_test_points=headform_test_points,
        legform_test_points=legform_test_points,
        vru_test_points_all=vru_test_points_all,
    )
    rear_whiplash_df = get_rear_whiplash_df_with_torso_angle(dfs, strict=False)
    if rear_whiplash_df is not None:
        vru_test_data.df_dict["CP - Rear Whiplash"] = rear_whiplash_df
    return vru_test_data


def _backset_hpl_lpl(torso_angle_value):
    return 7.128 * torso_angle_value + 153.0


# Rear Impact v1.3: the Static-Rear seat row is "Rear (second row)" (the
# previous revision spelled it "Rear") and a "Rear (third row)" block with
# its own torso angle was added. Each seat row's backset limit comes from
# that row's own angle.
REAR_SEAT_SECOND_ROW = "Rear (second row)"
REAR_SEAT_THIRD_ROW = "Rear (third row)"
_SECOND_ROW_SEAT_NAMES = (REAR_SEAT_SECOND_ROW, "Rear")
_SECOND_ROW_TORSO_ANGLE_NAMES = ("Torso angle (rear second row)", "Torso angle (rear)")
TORSO_ANGLE_THIRD_ROW = "Torso angle (rear third row)"
_BACKSET_CRITERIA = ["Backset - Lowest", "Backset - Mid"]


def _rear_whiplash_param(param_df, names):
    """The Value of the first 'CP - Rear Whiplash' input parameter whose
    name is in *names* (current spelling first, then legacy), or None."""
    rows = param_df[param_df["param_code"].str.contains("CP - Rear Whiplash", na=False)]
    for name in names:
        match = rows[rows["Input parameter"] == name]
        if not match.empty:
            return match.iloc[0]["Value"]
    return None


def _as_angle(value):
    """A torso angle as float, or None when the cell is blank, N/A or not a
    finite number (a third-row 'N/A' means the vehicle has no third row; an
    infinite angle would make every backset pass)."""
    if value is None or common.is_not_applicable(value) or common.is_empty_cell(value):
        return None
    try:
        angle = float(value)
    except (TypeError, ValueError):
        return None
    return angle if np.isfinite(angle) else None


def third_row_present(dfs) -> bool:
    """True when the 'Torso angle (rear third row)' input parameter is a
    number: the vehicle has a third seat row, which activates the
    'Rear (third row)' block and halves each rear row's share of the point.
    'N/A', blank, and a file predating the parameter all mean no third row."""
    if dfs.get("Input parameters") is None:
        return False
    param_df = common.get_param_df(dfs)
    return (
        _as_angle(_rear_whiplash_param(param_df, (TORSO_ANGLE_THIRD_ROW,))) is not None
    )


def get_rear_whiplash_df_with_torso_angle(dfs, strict=True):
    """Return an updated CP - Rear Whiplash DataFrame with each Static-Rear
    seat row's Backset HPL/LPL set from that row's own torso angle.

    The second row reads 'Torso angle (rear second row)' (or the legacy
    'Torso angle (rear)'); the third row reads 'Torso angle (rear third
    row)' and is only updated when that angle is a number. When strict is
    True, a missing second-row angle raises a ValueError (mandatory for score
    computation). When strict is False, it only logs a warning and returns
    None, leaving the sheet unchanged (e.g. during preprocessing of a not
    fully filled template).
    """
    rear_whiplash_df = dfs.get("CP - Rear Whiplash")
    if rear_whiplash_df is None:
        return None
    param_df = common.get_param_df(dfs)
    second_row_angle = _as_angle(
        _rear_whiplash_param(param_df, _SECOND_ROW_TORSO_ANGLE_NAMES)
    )
    if second_row_angle is None:
        message = (
            "Missing mandatory parameter: 'Torso angle (rear second row)' in "
            "input parameters for CP - Rear Whiplash."
        )
        if strict:
            raise ValueError(message)
        logger.warning(f"{message} Skipping HPL/LPL update for CP - Rear Whiplash.")
        return None
    third_row_angle = _as_angle(
        _rear_whiplash_param(param_df, (TORSO_ANGLE_THIRD_ROW,))
    )
    df = rear_whiplash_df.copy()
    seat = (
        df["Seat position"]
        .map(lambda v: pd.NA if common.is_empty_cell(v) else v)
        .ffill()
    )
    backset = df["Criteria"].isin(_BACKSET_CRITERIA)
    limits = [(seat.isin(_SECOND_ROW_SEAT_NAMES), second_row_angle)]
    if third_row_angle is not None:
        limits.append((seat == REAR_SEAT_THIRD_ROW, third_row_angle))
    for seat_mask, angle in limits:
        mask = backset & seat_mask
        df.loc[mask, "HPL"] = _backset_hpl_lpl(angle)
        df.loc[mask, "LPL"] = _backset_hpl_lpl(angle)
    return df


# Static-Rear carries 1 point split 75 % seat geometry / 25 % non-use
# position per seat row (Rear Impact protocol §3.1.3.4 / §3.1.4). The second
# row takes the whole point when the vehicle has no third row; with one, the
# two rows take 0.5 each (the packaged template's Max score).
_STATIC_REAR_GEOMETRY_SHARE = 0.75
_STATIC_REAR_NON_USE_SHARE = 0.25


def _static_rear_max_score(load_case_name, seat_name, sheet_max_score, has_third_row):
    """Max score of a 'CP - Body region scores' / 'CP - Dummy Scores' row,
    with the Static-Rear seat rows rescaled by third-row presence: without a
    third row the second row carries the full point and the third row's
    rows go to 0, so they can neither score nor inflate the maximum. Both
    loops go through here so the two sheets always agree."""
    if load_case_name != "Static-Rear" or has_third_row:
        return sheet_max_score
    if seat_name in _SECOND_ROW_SEAT_NAMES:
        return 1.0
    if seat_name == REAR_SEAT_THIRD_ROW:
        return 0.0
    return sheet_max_score


def compute_static_rear_geometry_score(
    body_region, effective_height_near_interior=None
):
    """Static-Rear seat geometry on the 0-100 scale, built up as the Rear
    Impact protocol's points ladder (§3.1.3 / §3.1.4) instead of the min over
    the criteria: both effective heights met -> 50 (0.375 of the row's 0.75
    geometry share), then the mid backset -> +100/3 (0.25), then the
    worst-case (lowest and most rearward) backset -> +50/3 (0.125). Each step
    counts only when the one before it is met. A criterion passes when it is
    not red (score above 0), so an effective height of exactly 720 / 770 mm
    passes; a missing score does not pass. The effective-height step is
    also met by option b) (§3.1.3.2): *effective_height_near_interior* is
    True ("Effective height < 50 mm from interior" PASS); blank or FAIL
    leaves it to the two heights. Stays None only when the body region has
    no criteria at all (a blank criterion scores 0)."""
    scores = {criteria.name: criteria.score for criteria in body_region._criteria}
    if all(score is None for score in scores.values()):
        body_region.bodyregion_score = None
        return None

    def passed(name):
        score = scores.get(name)
        return score is not None and score > 0

    geometry = 0.0
    if (
        passed("Effective height - Lowest") and passed("Effective height - Highest")
    ) or effective_height_near_interior is True:
        geometry = 50.0
        if passed("Backset - Mid"):
            geometry += 100 / 3
            if passed("Backset - Lowest"):
                geometry += 50 / 3
    body_region.bodyregion_score = round_half_up(geometry, 5)
    return body_region.bodyregion_score


def compute_static_rear_score(body_region, non_use_position):
    """Static-Rear Neck score: geometry (the points ladder of
    compute_static_rear_geometry_score, already in
    body_region.bodyregion_score, minus inspection) takes 75 % of the row's
    max score; a non-use position PASS adds the remaining 25 %. Geometry
    scoring 0 (effective height not met) gates the non-use credit
    (§3.1.3.4): the whole row is 0. A blank or FAIL non-use earns nothing, so
    the row tops out at 75 %."""
    geometry = body_region.get_bodyregion_score()
    max_score = body_region.get_max_score()
    inspection = body_region.inspection
    if geometry is None or max_score is None or inspection is None:
        body_region.score = None
        return None
    geometry_after_inspection = max(geometry - inspection, 0)
    score = geometry_after_inspection / 100 * _STATIC_REAR_GEOMETRY_SHARE * max_score
    if non_use_position is True and geometry > 0:
        score += _STATIC_REAR_NON_USE_SHARE * max_score
    body_region.score = round_half_up(score, 5)
    return body_region.score


_FARSIDE_ZONE_RANK = {"green": 0, "yellow": 1, "orange": 2, "red": 3, "capping": 4}
_FARSIDE_ROBUSTNESS_REWARD_COLORS = {"green", "yellow", "orange"}


def farside_robustness_passes(main_color, robustness_color, countermeasure) -> bool:
    """
    Farside robustness excursion criterion (Side Impact protocol 3.5.4).

    A robustness load case passes when its colour is equal to, or at most one
    zone worse than, the main load case of the same pulse and is not red.
    A red (or capping) main load case earns no robustness reward, and without
    a far side countermeasure only a green main load case does.
    """
    if (
        main_color not in _FARSIDE_ROBUSTNESS_REWARD_COLORS
        or robustness_color not in _FARSIDE_ROBUSTNESS_REWARD_COLORS
    ):
        return False
    if not countermeasure and main_color != "green":
        return False
    return _FARSIDE_ZONE_RANK[robustness_color] <= _FARSIDE_ZONE_RANK[main_color] + 1


def apply_farside_capping_rule(farside_load_cases, farside_loadcase_color_dict=None):
    """
    If any criteria in the Main-AEMDB or Main-Pole load cases has capping=True,
    apply capping to all four affected load cases:
      Main-AEMDB, Main-Pole, Robustness-AEMDB, Robustness-Pole.
    Pole-32 is always excluded.

    Additionally, if the Farside excursion color of Main-AEMD/Main-AEMDB or
    Main-Pole is "capping", apply capping to both main load cases only.

    Capping is applied by calling dummy.set_capping(True) and dummy.compute_score()
    so that the dummy score is forced to 0.0.
    """
    FOUR_LOADCASE_CAPPING_NAMES = {
        "Main-AEMDB",
        "Main-AEMD",
        "Main-Pole",
        "Robustness-AEMDB",
        "Robustness-Pole",
    }
    MAIN_LOADCASE_NAMES = {"Main-AEMDB", "Main-AEMD", "Main-Pole"}
    MAIN_ONLY_CAPPING_NAMES = {"Main-AEMDB", "Main-AEMD", "Main-Pole"}

    if farside_loadcase_color_dict is None:
        farside_loadcase_color_dict = {}

    # Check whether any criteria in either main load case is capping
    any_capping = any(
        criteria.capping
        for load_case in farside_load_cases
        if load_case.name in MAIN_LOADCASE_NAMES
        for seat in load_case.seats
        for body_region in seat.dummy.body_region_list
        for criteria in body_region._criteria
    )
    logger.debug(
        f"[Farside capping rule] any_capping from main load cases: {any_capping}"
    )

    any_main_color_capping = any(
        color == "capping"
        for key, color in farside_loadcase_color_dict.items()
        if key in {"AEMD", "AEMDB", "Pole"}
    )
    logger.debug(
        "[Farside capping rule] any_main_color_capping from Farside excursion: "
        f"{any_main_color_capping}"
    )

    if any_capping:
        for load_case in farside_load_cases:
            if load_case.name not in FOUR_LOADCASE_CAPPING_NAMES:
                continue
            for seat in load_case.seats:
                dummy = seat.dummy
                dummy.set_capping(True)
                dummy.compute_score()
                logger.debug(
                    f"[Farside capping rule] Applied capping to dummy '{dummy.name}' "
                    f"in load case '{load_case.name}', score={dummy.get_score()}"
                )
    elif any_main_color_capping:
        for load_case in farside_load_cases:
            if load_case.name not in MAIN_ONLY_CAPPING_NAMES:
                continue
            for seat in load_case.seats:
                dummy = seat.dummy
                dummy.set_capping(True)
                dummy.compute_score()
                logger.debug(
                    "[Farside capping rule] Applied main-loadcase-only capping to "
                    f"dummy '{dummy.name}' in load case '{load_case.name}', "
                    f"score={dummy.get_score()}"
                )

    return farside_load_cases


def _normalize_seat_name(seat_name: str) -> str:
    # Only fully alphabetic words are capitalised: "Rear (second row)" must
    # stay as spelled on the criteria sheet, or the seat silently never
    # matches and scores nothing.
    def normalize(word):
        if word.lower() == "and":
            return "and"
        return word.capitalize() if word.isalpha() else word

    return " ".join(normalize(word) for word in seat_name.split())


def _all_dummy_criteria_below_lpl(dummy: Dummy) -> bool:
    comparable_criteria = [
        criteria
        for body_region in dummy.body_region_list
        for criteria in body_region._criteria
        if criteria.lpl is not None
        and not pd.isna(criteria.lpl)
        and not pd.isna(criteria.value)
    ]

    return bool(comparable_criteria) and all(
        criteria.value < criteria.lpl for criteria in comparable_criteria
    )


def _merge_farside_pole32_front_seats(load_case: LoadCase) -> bool:
    if load_case.name != "Pole-32":
        return False

    seat_names = {seat.name for seat in load_case.seats}
    required_seat_names = {"Driver", "Front Passenger"}
    if seat_names != required_seat_names:
        logger.debug(
            "[Farside Pole-32] Skipping merge because seats are %s", seat_names
        )
        return False

    load_case.raw_seats = load_case.seats.copy()
    all_values_below_lpl = all(
        _all_dummy_criteria_below_lpl(seat.dummy) for seat in load_case.raw_seats
    )

    logger.debug(
        "[Farside Pole-32] Merging seats %s into 'Driver and Front Passenger'; all values below LPL=%s",
        [seat.name for seat in load_case.raw_seats],
        all_values_below_lpl,
    )

    merged_head = BodyRegion(name="Head")
    merged_head.set_bodyregion_score(100.0 if all_values_below_lpl else 0.0)
    merged_dummy = Dummy(
        name=load_case.raw_seats[0].dummy.name,
        body_region_list=[merged_head],
    )
    load_case.seats = [Seat(name="Driver and Front Passenger", dummy=merged_dummy)]
    return all_values_below_lpl


def get_loadcases_from_df(df):
    """Parse every LoadCase from a criteria sheet DataFrame.

    Extraction of the per-sheet parsing loop in load_data, reusable by callers
    that need the loadcase tree of a single sheet (e.g. the VRU KPI
    accessor in compute_score) without running the whole scoring pipeline.

    Args:
        df (pd.DataFrame): A criteria sheet (Loadcase/Seat position/Dummy/... columns).

    Returns:
        list[LoadCase]: The parsed load cases.
    """
    loadcase_list_with_index = [
        (index, loadcase)
        for index, loadcase in enumerate(df["Loadcase"])
        if pd.notna(loadcase)
    ]
    logger.debug(f"loadcase_list_with_index: {loadcase_list_with_index}")

    load_cases = []
    for loadcase_index, loadcase_name in loadcase_list_with_index:
        logger.debug(f"Current loadcase name: %s ", loadcase_name)
        load_case, _ = LoadCase.get_loadcase_from_row(loadcase_index, df)
        load_cases.append(load_case)
    return load_cases


def load_data(dfs):
    """ """

    if "CP - Rear Whiplash" in dfs:
        # Non-strict: a partially filled workbook where only another element (e.g. VRU)
        # is filled in legitimately leaves 'Torso angle (rear)' blank -- warn
        # and keep the sheet's HPL/LPL as-is instead of aborting.
        rear_whiplash_df = get_rear_whiplash_df_with_torso_angle(dfs, strict=False)
        if rear_whiplash_df is not None:
            dfs = dict(dfs)
            dfs["CP - Rear Whiplash"] = rear_whiplash_df
    has_third_row = third_row_present(dfs)

    sheet_dict = {}
    valid_sheet_names = list(SHEET_MAPPING.keys())

    param_df = common.get_param_df(dfs)

    farside_loadcase_color_dict = {}
    farside_loadcase_score_dict = {}
    farside_countermeasure = False
    farside_pole32_all_values_below_lpl = False

    # Process each sheet in the Excel file
    for sheet_name, df in dfs.items():

        if sheet_name in valid_sheet_names:
            logger.debug(f"Loading sheet {sheet_name}")
            print(f"   Processing {sheet_name}..")
        else:
            logger.debug(f"Skipping sheet {sheet_name}")
            continue

        # Get current params by using sheet_name to access all the matching rows in param_df
        current_params = param_df[
            param_df["param_code"].str.contains(sheet_name, na=False)
        ]
        logger.debug(f"Current params for {sheet_name}: {current_params}")

        load_cases = get_loadcases_from_df(df)

        sheet_dict[sheet_name] = load_cases

        # Handle specific operations for CP - Side Farside sheet
        if sheet_name == "CP - Side Farside":
            # Get countermeasure and red line from param_df
            # Extract "Countermeasure?" parameter
            match_countermeasure = param_df[
                (param_df["Input parameter"] == "Countermeasure?")
                & (param_df["param_code"].str.contains(sheet_name, na=False))
            ]
            if not match_countermeasure.empty:
                countermeasure_param = match_countermeasure.iloc[0]["Value"]
            else:
                # Non-strict: blank in a partially filled workbook where this element
                # isn't filled in -- warn and score without it.
                logger.warning(
                    f"Missing parameter: 'Countermeasure?' in input parameters "
                    f"for sheet '{sheet_name}'. Proceeding without it."
                )
                countermeasure_param = None

            # Extract "Red line >125 mm outboard of the orange line" parameter
            # Both the current spelling (with the trailing " ?") and the
            # previous template revision's are accepted.
            match_redline = param_df[
                param_df["Input parameter"].isin(
                    [
                        "Red line >125 mm outboard of the orange line ?",
                        "Red line >125 mm outboard of the orange line",
                    ]
                )
                & (param_df["param_code"].str.contains(sheet_name, na=False))
            ]
            if not match_redline.empty:
                redline_param = match_redline.iloc[0]["Value"]
            else:
                logger.warning(
                    f"Missing parameter: 'Red line >125 mm outboard of the "
                    f"orange line' in input parameters for sheet "
                    f"'{sheet_name}'. Proceeding without it."
                )
                redline_param = None

            logger.debug(
                f"Countermeasure param: {countermeasure_param}, Redline param: {redline_param}"
            )

            last_loadcase = None
            for index, row in df.iterrows():
                if not pd.isna(row["Loadcase"]):
                    last_loadcase = row["Loadcase"]
                if "Robustness" not in last_loadcase:
                    if row.Criteria == "Farside excursion" and not pd.isna(row.Value):
                        cc = ColorCriteria(
                            name=row.Criteria,
                            color=row.Value.lower(),
                            countermeasure=countermeasure_param,
                            redline_above_125mm=redline_param,
                        )
                        if "Main-AEMD" in last_loadcase:
                            last_loadcase_key = "AEMD"
                        elif "Main-Pole" in last_loadcase:
                            last_loadcase_key = "Pole"
                        farside_loadcase_color_dict[last_loadcase_key] = cc.color
                        farside_loadcase_score_dict[last_loadcase] = cc.score
                        farside_countermeasure = cc.countermeasure
                        logger.debug(f"ColorCriteria created: {cc}")
                else:
                    # .get: the main test's color is absent when the Farside
                    # element isn't filled in (partially filled workbook).
                    if "AEMD" in last_loadcase:
                        main_test_color = farside_loadcase_color_dict.get("AEMD")
                    elif "Pole" in last_loadcase:
                        main_test_color = farside_loadcase_color_dict.get("Pole")
                    else:
                        main_test_color = None
                    if row.Criteria == "Farside excursion" and not pd.isna(row.Value):
                        robustness_test_color = row["Value"].lower()
                        logger.debug(
                            f"Robustness test color: {robustness_test_color}, Actual test color: {main_test_color}"
                        )
                        virtual_score = None
                        result = None
                        if farside_robustness_passes(
                            main_test_color,
                            robustness_test_color,
                            farside_countermeasure,
                        ):
                            result = "PASS"
                            virtual_score = 100.0
                        else:
                            result = "FAIL"
                            virtual_score = 0.0

                        farside_loadcase_score_dict[last_loadcase] = virtual_score
                        logger.debug(f"Comparison result: {result}")
                        logger.debug(f"virtual_score: {virtual_score}")

    logger.debug(f"farside_loadcase_color_dict: {farside_loadcase_color_dict}")
    logger.debug(f"farside_loadcase_score_dict: {farside_loadcase_score_dict}")

    # For "CP - Frontal Sled & VT", add Lower Leg, Foot & Ankle body region to Virtual- loadcases
    if "CP - Frontal Sled & VT" in sheet_dict:
        sled_vt_loadcases = sheet_dict["CP - Frontal Sled & VT"]
        for load_case in sled_vt_loadcases:
            if load_case.name.startswith("Virtual-"):
                for seat in load_case.seats:
                    dummy = seat.dummy
                    # Only add if not already present
                    if not any(
                        br.name == "Lower Leg, Foot & Ankle"
                        for br in dummy.body_region_list
                    ):
                        lower_leg_br = BodyRegion(name="Lower Leg, Foot & Ankle")
                        dummy.body_region_list.append(lower_leg_br)

    # Special handling for "CP - Side Farside" Pole-32: merge Driver and Front Passenger into "Driver and Front Passenger" with a single dummy, and set the Head body region score to 100 if all criteria values are below LPL, otherwise 0
    if "CP - Side Farside" in sheet_dict:
        farside_loadcases = sheet_dict["CP - Side Farside"]
        for load_case in farside_loadcases:
            if load_case.name == "Pole-32":
                farside_pole32_all_values_below_lpl = _merge_farside_pole32_front_seats(
                    load_case
                )
                break

    # Dynamically generate VRU test data from the processed sheet_dict
    vru_test_data = vru_processing.VruTestData.from_sheet_dict(sheet_dict)

    vru_points_all = []
    if "CP - VRU Prediction Points" in dfs:
        vru_prediction_points_df = dfs["CP - VRU Prediction Points"]
        vru_points_all = vru_processing.load_vru_prediction_points(
            vru_prediction_points_df
        )
    vru_test_data.vru_test_points_all = vru_points_all
    # Log each VRU point in vru_test_data.vru_test_points_all
    for vru_point in vru_test_data.vru_test_points_all:
        logger.debug(f"VRU point: {vru_point}")
    vru_test_data.compute_vru_bodyregion_score()

    legform_max_scores = {}
    legform_inspection = {}

    # Read the data from the "CP - Body region scores" sheet
    df_body_region_scores = dfs.get("CP - Body region scores")
    if df_body_region_scores is None:
        raise ValueError(
            "The Excel file does not contain the required 'CP - Body region scores' sheet."
        )
    # Normalize column names: parquet sources may save with different casing
    df_body_region_scores = df_body_region_scores.rename(
        columns={
            col: col[0].upper() + col[1:] if col else col
            for col in df_body_region_scores.columns
        }
    )
    _col_map = {c.lower(): c for c in df_body_region_scores.columns}
    df_body_region_scores.columns = [
        _col_map.get(c.lower(), c) for c in df_body_region_scores.columns
    ]
    # Now apply canonical lowercase-first-word normalization expected by the rest of load_data
    _canonical = {
        "Body Region": "Body region",
        "Max Score": "Max score",
        "Body regionscore": "Body regionscore",
    }
    df_body_region_scores = df_body_region_scores.rename(columns=_canonical)

    current_stage_element = None
    current_stage_subelement = None
    current_load_case_name = None
    current_seat_name = None
    current_dummy_name = None

    farside_virtual_aemb_max_score = None
    farside_virtual_aemb_inspection = None
    farside_virtual_pole_max_score = None
    farside_virtual_pole_inspection = None

    lower_leg_bodyregion_scores = []
    # Iterate through each row in df_body_region_scores
    for index, row in df_body_region_scores.iterrows():

        if not pd.isna(row["Stage element"]):
            current_stage_element = row["Stage element"]
        logger.debug("current_stage_element: %s", current_stage_element)

        if not pd.isna(row["Stage subelement"]):
            current_stage_subelement = row["Stage subelement"]
        logger.debug("current_stage_subelement: %s", current_stage_subelement)

        if not pd.isna(row["Stage element"]):
            current_stage_element = (
                row["Stage element"].replace("Impact", "").replace(" ", "")
            )
        logger.debug("current_stage_element: %s", current_stage_element)
        current_stage_subelement = current_stage_subelement.strip()

        sheet_name = "CP - " + current_stage_element + " " + current_stage_subelement

        if sheet_name not in valid_sheet_names:
            logger.debug(f"Skipping sheet {sheet_name}")
            continue

        logger.debug("sheet_name: %s", sheet_name)

        if not pd.isna(row["Loadcase"]):
            current_load_case_name = row["Loadcase"]
        if not pd.isna(row["Seat position"]):
            current_seat_name = row["Seat position"]
        if not pd.isna(row["Dummy"]):
            current_dummy_name = row["Dummy"]

        body_region_name = row["Body region"]

        max_score = row["Max score"]
        if pd.isna(max_score):
            max_score = None
        else:
            max_score = float(round_half_up(max_score, 5))
        max_score = _static_rear_max_score(
            current_load_case_name, current_seat_name, max_score, has_third_row
        )
        inspection = row["Inspection [%]"]
        if pd.isna(inspection):
            inspection = None

        logger.debug("current_load_case_name: %s", current_load_case_name)
        logger.debug("current_seat_name: %s", current_seat_name)
        logger.debug("current_dummy_name: %s", current_dummy_name)
        logger.debug("body_region_name: %s", body_region_name)

        if current_load_case_name == "Robustness-AEMDB":
            farside_virtual_aemb_max_score = max_score
            farside_virtual_aemb_inspection = inspection
        elif current_load_case_name == "Robustness-Pole":
            farside_virtual_pole_max_score = max_score
            farside_virtual_pole_inspection = inspection

        load_cases = []
        if sheet_name in sheet_dict:
            load_cases = sheet_dict[sheet_name]

        # Special handling for VRU Pelvis & Leg Impact: merge Knee and Tibia into "Knee & Tibia"
        if (
            sheet_name == "CP - VRU Pelvis & Leg Impact"
            and current_load_case_name == "Lower Leg"
            and dummy.name == "aPLI"
            and body_region_name == "Knee & Tibia"
        ):
            legform_max_scores[body_region_name] = max_score
            legform_inspection[body_region_name] = inspection

        # Find the corresponding load_case, seat, and dummy
        for load_case in load_cases:
            if load_case.name == current_load_case_name:
                for seat in load_case.seats:
                    if seat.name == current_seat_name:
                        dummy = seat.dummy
                        if dummy.name == current_dummy_name:
                            for body_region in dummy.body_region_list:
                                if body_region.name == body_region_name:
                                    bodyregion_score = None
                                    computed_score = None
                                    if (
                                        sheet_name == "CP - Rear Whiplash"
                                        and current_load_case_name == "Static-Front"
                                        and dummy.name == "HPM"
                                        and body_region.name == "Neck"
                                    ):
                                        body_region.set_max_score(max_score)
                                        body_region.set_inspection(inspection)
                                        bodyregion_score = (
                                            body_region.compute_bodyregion_score()
                                        )
                                        body_region.compute_score()
                                        if load_case.head_restraint_structure is False:
                                            # Structure FAIL: 0 points for the
                                            # whole geometric assessment, both
                                            # front seats (§3.1.1.2).
                                            body_region.set_bodyregion_score(0.0)
                                            body_region.score = 0.0
                                            bodyregion_score = 0.0

                                        computed_score = body_region.get_score()
                                    elif (
                                        sheet_name == "CP - Rear Whiplash"
                                        and current_load_case_name == "Static-Rear"
                                        and dummy.name == "HPM"
                                        and body_region.name == "Neck"
                                    ):
                                        body_region.set_max_score(max_score)
                                        body_region.set_inspection(inspection)
                                        compute_static_rear_geometry_score(
                                            body_region,
                                            dummy.effective_height_near_interior,
                                        )
                                        bodyregion_score = (
                                            body_region.get_bodyregion_score()
                                        )
                                        computed_score = compute_static_rear_score(
                                            body_region, dummy.non_use_position
                                        )
                                    elif sheet_name == "CP - Side Farside":
                                        if (
                                            current_load_case_name == "Pole-32"
                                            and current_seat_name
                                            == "Driver and Front Passenger"
                                            and body_region_name == "Head"
                                        ):
                                            body_region.set_bodyregion_score(
                                                100.0
                                                if farside_pole32_all_values_below_lpl
                                                else 0.0
                                            )
                                            body_region.set_max_score(2.0)
                                            body_region.set_inspection(inspection)
                                            body_region.compute_score()
                                            bodyregion_score = (
                                                body_region.get_bodyregion_score()
                                            )
                                            computed_score = body_region.get_score()
                                        elif (
                                            current_load_case_name
                                            in farside_loadcase_score_dict
                                        ):
                                            bodyregion_score = (
                                                farside_loadcase_score_dict.get(
                                                    current_load_case_name, 0.0
                                                )
                                            )
                                            if bodyregion_score is None:
                                                bodyregion_score = 0.0
                                            body_region.set_bodyregion_score(
                                                bodyregion_score
                                            )
                                        if (
                                            current_load_case_name == "Robustness-AEMDB"
                                            and body_region_name == "Head"
                                        ):
                                            body_region.set_bodyregion_score(
                                                farside_loadcase_score_dict.get(
                                                    "Robustness-AEMDB", 0.0
                                                )
                                            )
                                            body_region.set_measurement_list(
                                                dummy.get_body_region(
                                                    "Pelvis"
                                                )._measurement
                                            )
                                        elif (
                                            current_load_case_name == "Robustness-Pole"
                                            and body_region_name == "Head"
                                        ):
                                            body_region.set_bodyregion_score(
                                                farside_loadcase_score_dict.get(
                                                    "Robustness-Pole", 0.0
                                                )
                                            )
                                            body_region.set_measurement_list(
                                                dummy.get_body_region(
                                                    "Pelvis"
                                                )._measurement
                                            )
                                        body_region.set_max_score(max_score)
                                        body_region.set_inspection(inspection)
                                        body_region.compute_score()
                                        computed_score = body_region.get_score()

                                        logger.debug(
                                            f"Body region: {body_region_name}, "
                                            f"Bodyregion Score: {body_region.get_bodyregion_score()}, "
                                            f"Max score: {body_region.get_max_score()}, "
                                            f"Inspection: {body_region.get_inspection()}, "
                                            f"Measurement: {body_region._measurement}, "
                                            f"Score: {computed_score}"
                                        )
                                    elif sheet_name == "CP - VRU Head Impact":
                                        # body_region.set_max_score(max_score)
                                        body_region.set_inspection(0.0)
                                        body_region.compute_score()
                                        computed_score = body_region.get_score()
                                    elif sheet_name == "CP - VRU Pelvis & Leg Impact":
                                        logger.debug(
                                            f"Current body_region_name: {body_region_name}"
                                        )
                                        logger.debug(
                                            f"Legform_final_scores: {vru_test_data.legform_scores}"
                                        )
                                        if (
                                            body_region_name
                                            in vru_test_data.legform_scores
                                        ):
                                            legform_max_scores[body_region_name] = (
                                                max_score
                                            )
                                            legform_inspection[body_region_name] = (
                                                inspection
                                            )
                                    else:
                                        if (
                                            "Virtual" in current_load_case_name
                                            and body_region_name
                                            == "Lower Leg, Foot & Ankle"
                                        ):
                                            if any(
                                                x == 0
                                                for x in lower_leg_bodyregion_scores
                                                if x is not None
                                            ):
                                                body_region.set_bodyregion_score(0.0)
                                            else:
                                                body_region.set_bodyregion_score(100.0)

                                            body_region.set_max_score(max_score)
                                            body_region.set_inspection(inspection)
                                            body_region.compute_score()

                                            bodyregion_score = (
                                                body_region.get_bodyregion_score()
                                            )
                                            computed_score = body_region.get_score()

                                        else:
                                            if (
                                                body_region_name
                                                == "Lower Leg, Foot & Ankle"
                                            ):
                                                lower_leg_bodyregion_scores.append(
                                                    body_region.get_bodyregion_score()
                                                )

                                            # Update the max score and inspection for the body region
                                            body_region.set_max_score(max_score)
                                            body_region.set_inspection(inspection)
                                            body_region.compute_bodyregion_score()
                                            body_region.compute_score()
                                            bodyregion_score = (
                                                body_region.get_bodyregion_score()
                                            )
                                            computed_score = body_region.get_score()

                                    logger.debug(
                                        f"####### Updated body region '{body_region_name}' with max score '{max_score}' and inspection '{inspection}'. Bodyregion_score {bodyregion_score} - Computed score {computed_score}"
                                    )
                                    break

    # Special rule for "CP - Frontal Sled & VT": if "Virtual" in load case name and all bodyregion scores except Lower Leg, Foot & Ankle are None, set Lower Leg, Foot & Ankle bodyregion score to 0
    if "CP - Frontal Sled & VT" in sheet_dict:
        sled_vt_loadcases = sheet_dict["CP - Frontal Sled & VT"]
        for load_case in sled_vt_loadcases:
            if "Virtual" in load_case.name:
                for seat in load_case.seats:
                    dummy = seat.dummy
                    lower_leg_br = None
                    body_region_only_none = False
                    other_values = []
                    for br in dummy.body_region_list:
                        if br.name == "Lower Leg, Foot & Ankle":
                            lower_leg_br = br
                        else:
                            # Collect all criteria values for this body region
                            crit_values = [crit.get_value() for crit in br._criteria]
                            other_values.extend(crit_values)
                            # If all values for this body region are None, add a marker
                            if all(pd.isna(val) for val in crit_values):
                                body_region_only_none = True

                    logger.debug(f"Other bodyregion values: {other_values}")
                    logger.debug(f"body_region_only_none: {body_region_only_none}")
                    # If all other bodyregion scores are None
                    if body_region_only_none:
                        logger.debug(
                            f"There is a body region with all None values, setting Lower Leg, Foot & Ankle bodyregion score to None"
                        )
                        lower_leg_br.set_bodyregion_score(0.0)
                        lower_leg_br.compute_score()

    # Add new load cases for "CP - Side Farside"
    if "CP - Side Farside" in sheet_dict:
        farside_load_cases = sheet_dict["CP - Side Farside"]
        # Remove load cases starting with "Robustness-Pole" or "Robustness-AEMDB"
        farside_load_cases = [
            load_case
            for load_case in farside_load_cases
            if not (
                load_case.name.startswith("Robustness-Pole")
                or load_case.name.startswith("Robustness-AEMDB")
            )
        ]

        # Create Robustness-AEMBD load case
        aembd_head_bodyregion = BodyRegion(name="Head")
        # default=None: no Farside scores exist when the element isn't
        # filled in (partially filled workbook) -- score stays "not assessed".
        aembd_head_bodyregion.set_bodyregion_score(
            min(
                (
                    value
                    for key, value in farside_loadcase_score_dict.items()
                    if "Robustness-AEMDB" in key
                ),
                default=None,
            )
        )
        aembd_head_bodyregion.set_max_score(farside_virtual_aemb_max_score)
        aembd_head_bodyregion.set_inspection(farside_virtual_aemb_inspection)
        aembd_head_bodyregion.compute_score()
        aembd_head_bodyregion_list = [aembd_head_bodyregion]
        virtual_aembd_dummy = Dummy(
            name="WorldSID-50", body_region_list=aembd_head_bodyregion_list
        )

        virtual_aembd_seat = Seat(name="Driver", dummy=virtual_aembd_dummy)
        aembd_seats = [virtual_aembd_seat]
        virtual_aembd_load_case = LoadCase(name="Robustness-AEMDB", seats=aembd_seats)

        farside_load_cases.append(virtual_aembd_load_case)
        # Create Robustness-Pole load case
        pole_head_bodyregion = BodyRegion(name="Head")
        pole_head_bodyregion.set_bodyregion_score(
            min(
                (
                    value
                    for key, value in farside_loadcase_score_dict.items()
                    if "Robustness-Pole" in key
                ),
                default=None,
            )
        )
        pole_head_bodyregion.set_max_score(farside_virtual_pole_max_score)
        pole_head_bodyregion.set_inspection(farside_virtual_pole_inspection)
        pole_head_bodyregion.compute_score()
        pole_head_bodyregion_list = [pole_head_bodyregion]
        virtual_pole_dummy = Dummy(
            name="WorldSID-50", body_region_list=pole_head_bodyregion_list
        )

        virtual_pole_seat = Seat(name="Driver", dummy=virtual_pole_dummy)
        pole_seats = [virtual_pole_seat]
        virtual_pole_load_case = LoadCase(name="Robustness-Pole", seats=pole_seats)

        farside_load_cases.append(virtual_pole_load_case)

        farside_load_cases = apply_farside_capping_rule(
            farside_load_cases, farside_loadcase_color_dict
        )
        sheet_dict["CP - Side Farside"] = farside_load_cases

    # Special rule for "CP - Rear Whiplash": for "Rear-Mid" and "Rear-High" loadcases, set Neck bodyregion score as average of all criteria scores (not min)
    if "CP - Rear Whiplash" in sheet_dict:
        whiplash_loadcases = sheet_dict["CP - Rear Whiplash"]
        for load_case in whiplash_loadcases:
            if load_case.name in ["Rear-Mid", "Rear-High"]:
                for seat in load_case.seats:
                    dummy = seat.dummy
                    neck = dummy.get_body_region("Neck")
                    if neck is not None and neck._criteria:
                        # Compute average of the scoring criteria (NIC, Fx, Fz);
                        # capping-only rows carry no points, even when blank
                        scores = [
                            c.get_score()
                            for c in neck._criteria
                            if c.get_score() is not None
                            and c.criteria_type != CriteriaType.CAPPING_CRITERIA
                        ]
                        logger.debug(
                            f"[CP - Rear Whiplash] Neck body region criteria scores to be avg: {scores}"
                        )
                        if scores:
                            prev_bodyregionscore = neck.get_bodyregion_score()
                            prev_score = neck.get_score()
                            avg_score = sum(scores) / len(scores)
                            neck.set_bodyregion_score(avg_score)
                            neck.compute_score()
                            logger.debug(
                                f"[CP - Rear Whiplash] Neck body region updated bodyregion score: {neck.get_bodyregion_score()} (was {prev_bodyregionscore}), score: {neck.get_score()} (was {prev_score})"
                            )
    if "CP - VRU Pelvis & Leg Impact" in sheet_dict:

        # Add new load case for "Upper Legform" with body region: Pelvis
        upper_leg_bodyregion = BodyRegion(name="Pelvis")
        upper_leg_bodyregion.set_bodyregion_score(
            vru_test_data.legform_scores.get("Pelvis", 0.0)
        )
        upper_leg_bodyregion.set_max_score(legform_max_scores.get("Pelvis", None))
        upper_leg_bodyregion.set_inspection(legform_inspection.get("Pelvis") or 0.0)

        upper_leg_bodyregion.compute_score()
        upper_leg_bodyregion_list = [upper_leg_bodyregion]
        upper_leg_dummy = Dummy(
            name="Upper legform", body_region_list=upper_leg_bodyregion_list
        )
        upper_leg_seat = Seat(name="Driver", dummy=upper_leg_dummy)
        upper_leg_load_case = LoadCase(name="Upper Leg", seats=[upper_leg_seat])
        sheet_dict["CP - VRU Pelvis & Leg Impact"].append(upper_leg_load_case)

        # Add new load case for "Lower Legform" with body regions: Pelvis, Knee, Tibia
        lower_legform_bodyregions = []
        for br_name in ["Femur", "Knee & Tibia"]:
            br = BodyRegion(name=br_name)
            br.set_bodyregion_score(vru_test_data.legform_scores.get(br_name, 0.0))
            br.set_inspection(legform_inspection.get(br_name) or 0.0)
            br.set_max_score(legform_max_scores.get(br_name, None))
            br.compute_score()
            lower_legform_bodyregions.append(br)
        lower_leg_dummy = Dummy(name="aPLI", body_region_list=lower_legform_bodyregions)
        lower_leg_seat = Seat(name="Driver", dummy=lower_leg_dummy)
        lower_leg_load_case = LoadCase(name="Lower Leg", seats=[lower_leg_seat])
        sheet_dict["CP - VRU Pelvis & Leg Impact"].append(lower_leg_load_case)

    # Read the data from the "CP - Dummy Scores" sheet
    df_dummy_scores = dfs.get("CP - Dummy Scores")
    if df_dummy_scores is None:
        raise ValueError(
            "The Excel file does not contain the required 'CP - Dummy Scores' sheet."
        )

    current_stage_element = None
    current_stage_subelement = None
    current_load_case_name = None
    current_seat_name = None
    current_dummy_name = None

    lower_leg_bodyregion_scores = []

    vru_headform_dummy_max_scores = {}

    # Sum body region max scores for Adult Headform and Child Headform
    for sheet_name, load_cases in sheet_dict.items():
        if sheet_name == "CP - VRU Head Impact":
            for load_case in load_cases:
                for seat in load_case.seats:
                    dummy = seat.dummy
                    if load_case.name == "Headform" and dummy.name in [
                        "Adult Headform",
                        "Child Headform",
                    ]:
                        total_max_score = 0.0
                        for body_region in dummy.body_region_list:
                            max_score = body_region.get_max_score()
                            if max_score is not None:
                                total_max_score += max_score
                        vru_headform_dummy_max_scores[dummy.name] = total_max_score
    logger.debug(f"vru_headform_dummy_max_scores: {vru_headform_dummy_max_scores}")
    # Iterate through each row in df_dummy_scores
    for index, row in df_dummy_scores.iterrows():

        if not pd.isna(row["Stage element"]):
            current_stage_element = row["Stage element"]

        if not pd.isna(row["Stage subelement"]):
            current_stage_subelement = row["Stage subelement"]

        logger.debug("current_stage_subelement: %s", current_stage_subelement)

        if not pd.isna(row["Stage element"]):
            current_stage_element = (
                row["Stage element"].replace("Impact", "").replace(" ", "")
            )
        logger.debug("current_stage_element: %s", current_stage_element)
        sheet_name = "CP - " + current_stage_element + " " + current_stage_subelement

        if sheet_name not in valid_sheet_names:
            logger.debug(f"Skipping sheet {sheet_name}")
            continue
        logger.debug("sheet_name: %s", sheet_name)

        if not pd.isna(row["Loadcase"]):
            current_load_case_name = row["Loadcase"]
        if not pd.isna(row["Seat position"]):
            current_seat_name = row["Seat position"]

        if not pd.isna(row["Seat position"]):
            current_seat_name = _normalize_seat_name(row["Seat position"])

        current_dummy_name = row["Dummy"]

        max_score = row["Max score"]
        if pd.isna(max_score):
            max_score = None
        else:
            max_score = float(round_half_up(max_score, 5))
        max_score = _static_rear_max_score(
            current_load_case_name, current_seat_name, max_score, has_third_row
        )
        logger.debug("current_load_case_name: %s", current_load_case_name)
        logger.debug("current_seat_name: %s", current_seat_name)
        logger.debug("current_dummy_name: %s", current_dummy_name)

        load_cases = []
        if sheet_name in sheet_dict:
            load_cases = sheet_dict[sheet_name]

        # Find the corresponding load_case, seat, and dummy
        for load_case in load_cases:
            if load_case.name == current_load_case_name:
                for seat in load_case.seats:
                    if seat.name == current_seat_name:
                        dummy = seat.dummy
                        if dummy.name == current_dummy_name:
                            if (
                                sheet_name == "CP - Side Farside"
                                and current_load_case_name == "Pole-32"
                                and current_seat_name == "Driver and Front Passenger"
                            ):
                                dummy.set_max_score(2.0)
                            if (
                                load_case.name == "Headform"
                                and current_dummy_name in vru_headform_dummy_max_scores
                            ):
                                # If the dummy is Adult Headform or Child Headform, use the precomputed max score
                                max_score = vru_headform_dummy_max_scores[
                                    current_dummy_name
                                ]
                                dummy.set_max_score(max_score)
                            else:
                                dummy.set_max_score(max_score)

                            already_capped = dummy.get_capping()
                            if not already_capped:
                                dummy.compute_capping()
                            dummy.apply_coupled_color_rule()
                            capping = dummy.get_capping()
                            dummy.compute_score()
                            computed_score = dummy.get_score()

                            logger.debug(
                                f"####### Updated dummy '{current_dummy_name}' with max score '{max_score}'. Capping {capping} - Computed score {computed_score}"
                            )
                            break

    test_score_inspections = []
    current_stage = None
    current_stage_element = None
    current_stage_subelement = None

    for _, row in dfs["Test Scores"].iterrows():
        if not pd.isna(row.get("Stage")):
            current_stage = row["Stage"]
        if not pd.isna(row.get("Stage element")):
            current_stage_element = row["Stage element"]
        if not pd.isna(row.get("Stage subelement")):
            current_stage_subelement = row["Stage subelement"]
        input_inspection = row.get("Inspection [%]")
        if not pd.isna(input_inspection):
            test_score_inspections.append(
                {
                    "Stage": current_stage,
                    "Stage element": current_stage_element,
                    "Stage subelement": current_stage_subelement,
                    "Inspection [%]": input_inspection,
                }
            )
    # Create a DataFrame of test_scores inspections
    test_score_inspection_df = pd.DataFrame(test_score_inspections)

    if test_score_inspection_df.empty:
        # No 'Inspection [%]' filled in anywhere (e.g. a workbook where
        # only one element is filled) -- no per-sheet inspection overrides.
        logger.warning(
            "No 'Inspection [%]' values found in 'Test Scores'; "
            "proceeding without inspection overrides."
        )
        return sheet_dict, {}

    test_score_inspection_df["sheet_code"] = (
        test_score_inspection_df["Stage"].apply(common.get_initials)
        + " - "
        + test_score_inspection_df["Stage element"].apply(common.get_first_word)
        + " "
        + test_score_inspection_df["Stage subelement"].astype(str)
    )
    test_score_inspection_df = test_score_inspection_df[
        ["sheet_code", "Inspection [%]"]
    ]
    test_score_inspection = dict(
        zip(
            test_score_inspection_df["sheet_code"],
            test_score_inspection_df["Inspection [%]"],
        )
    )
    logger.debug(f"test_scores_inspection: {test_score_inspection_df}")
    return sheet_dict, test_score_inspection


def get_score(sheet_dict, test_score_inspection):
    """
    Computes the overall and final scores for each load case.

    Args:
        sheet_dict (dict): A dictionary where the keys are sheet names and the values are lists of LoadCase objects.

    Returns:
        tuple: A tuple containing the overall score, overall maximum score, final scores, and final maximum scores.
    """
    final_scores = {}
    final_max_scores = {}

    for sheet_name, load_cases in sheet_dict.items():
        logger.info(sheet_name)

        # Get inspection value for this sheet_name from test_score_inspection_df
        inspection_value = test_score_inspection.get(sheet_name, 0.0)
        logger.info(f"Inspection value for {sheet_name}: {inspection_value}")

        total_score = 0.0
        total_max_score = 0.0
        adult_max_score = 0.0
        for load_case in load_cases:
            for seat in load_case.seats:
                dummy = seat.dummy
                dummy_score = dummy.get_score()
                if dummy is not None and dummy_score is not None:
                    total_score += dummy_score
                    total_max_score += dummy.get_max_score()
                # Template max score, whether or not the dummy has a score
                dummy_max_score = dummy.get_max_score()
                if dummy.name not in CHILD_DUMMIES and dummy_max_score is not None:
                    adult_max_score += dummy_max_score
        logger.info(f"Total score {total_score} - Total max score {total_max_score}")
        # Test penalties are a percentage of the adult dummies' points
        total_score = max(total_score - inspection_value * adult_max_score / 100, 0.0)
        logger.info(f"Total score {total_score} - Total max score {total_max_score}")
        mapped_value = SHEET_MAPPING[sheet_name]
        if mapped_value not in final_scores:
            final_scores[mapped_value] = 0.0
            final_max_scores[mapped_value] = 0.0

        logger.info(f"Total score {total_score}")
        final_scores[mapped_value] += round_half_up(float(total_score), 3)
        final_max_scores[mapped_value] += round_half_up(float(total_max_score), 3)

    overall_score = float(floor_score(sum(final_scores.values())))
    overall_max_score = float(sum(final_max_scores.values()))

    return overall_score, overall_max_score, final_scores, final_max_scores
