# Copyright 2025-2026, Euro NCAP IVZW
# Created by IVEX NV (https://ivex.ai)
#
# Licensed under the Apache License 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

import pandas as pd
import logging
from typing import Dict, Tuple
import logging
from euroncap_rating_2026 import common
import numpy as np
import io

logger = logging.getLogger(__name__)

REAR_SEAT_NUMBER_SEQUENCE = [4, 6, 5, 7, 9, 8]
# The seatbelt usage verif. sheet always lists every rear seat, like the
# Euro NCAP Lab Assessment Sheet.
ALL_REAR_SEAT_LABELS = [f"Seat {number}" for number in range(4, 10)]
REAR_SEAT_OCCUPANCY = "Rear seat occupancy"
REAR_SEAT_OCCUPANCY_MAX_SCORE = 5.0

SEATBELT_USAGE_CSV_STRING = """
Category;Scenario;Value
General requirements;;
Correct belt routing;Seatbelt buckle only;
;Seatbelt completely behind back;
;Lap belt only;
"""


def generate_seatbelt_usage_df(dfs: dict[str, pd.DataFrame]) -> Dict:
    logger.info("Preprocess Seatbelt usage ...")
    seatbelt_usage_df = pd.read_csv(io.StringIO(SEATBELT_USAGE_CSV_STRING), sep=";")
    seatbelt_usage_df = common.opposite_ffill(
        seatbelt_usage_df, exclude_columns=["Value", "Score"]
    )
    return seatbelt_usage_df


def get_rear_seat_labels(num_rear_seats: int) -> list[str]:
    if common.is_empty_cell(num_rear_seats):
        logger.warning("Number of rear seats not found in param_dict")
        return []

    num_rear_seats = int(num_rear_seats)
    if num_rear_seats > len(REAR_SEAT_NUMBER_SEQUENCE):
        logger.error(
            f"Number of rear seats ({num_rear_seats}) exceeds maximum allowed ({len(REAR_SEAT_NUMBER_SEQUENCE)})"
        )
        raise ValueError(
            f"Number of rear seats ({num_rear_seats}) exceeds maximum allowed ({len(REAR_SEAT_NUMBER_SEQUENCE)})"
        )

    seat_numbers = sorted(REAR_SEAT_NUMBER_SEQUENCE[:num_rear_seats])
    return [f"Seat {seat_number}" for seat_number in seat_numbers]


def generate_seatbelt_usage_rear_seat_df(num_rear_seats=None):
    """Rear seat rows of the seatbelt usage verif. sheet: always Seat 4 to
    Seat 9, whatever "Number of rear seats" says, so the sheet lines up with
    the Euro NCAP Lab Assessment Sheet. A seat that does not exist is
    assessed as N/A. *num_rear_seats* is accepted for compatibility and
    ignored."""
    rows = []
    for index, seat_name in enumerate(ALL_REAR_SEAT_LABELS):
        rows.append(
            {
                "Category": REAR_SEAT_OCCUPANCY if index == 0 else np.nan,
                "Scenario": seat_name,
                "Value": np.nan,
            }
        )
    return pd.DataFrame(rows)


def _find_rear_seat_block(df: pd.DataFrame) -> list:
    """Index labels of the "Rear seat occupancy" block: its first row plus
    the following rows with no Category whose Scenario is a seat label
    ("Seat N"). Empty when the block is missing."""
    if df is None or df.empty or "Category" not in df.columns:
        return []
    category = df["Category"].astype(str).str.strip().str.lower()
    starts = df.index[category == REAR_SEAT_OCCUPANCY.lower()].tolist()
    if not starts:
        return []
    block = [starts[0]]
    for idx in df.index[df.index.get_loc(starts[0]) + 1 :]:
        scenario = str(df.at[idx, "Scenario"]).strip()
        if common.is_empty_cell(df.at[idx, "Category"]) and _is_seat_label(scenario):
            block.append(idx)
        else:
            break
    return block


def _is_seat_label(value) -> bool:
    return str(value).strip().lower().startswith("seat ")


def is_na_value(cell_value) -> bool:
    return isinstance(cell_value, str) and cell_value.strip().upper() == "N/A"


def normalize_rear_seat_rows(om_df: pd.DataFrame) -> pd.DataFrame:
    """Make the rear seat block of the seatbelt usage verif. sheet exactly
    Seat 4 to Seat 9.

    A seat whose row is missing (a sheet written when only the seats from
    "Number of rear seats" were listed) is added with Value "N/A": it does
    not exist, so it does not count towards the score. A row that is present
    but blank stays blank (not yet assessed)."""
    if om_df is None or om_df.empty:
        return om_df
    block = _find_rear_seat_block(om_df)
    if not block:
        logger.warning(
            "OM - Seatbelt usage verif. has no rear seat rows (was 'Number of "
            "rear seats' left blank?). Seat 4 to Seat 9 are added as N/A, so "
            "Rear seat occupancy scores 0."
        )
    values = {}
    for idx in block:
        label = str(om_df.at[idx, "Scenario"]).strip().lower()
        values[label] = om_df.at[idx, "Value"]

    rows = []
    for index, seat_name in enumerate(ALL_REAR_SEAT_LABELS):
        row = {column: np.nan for column in om_df.columns}
        row["Category"] = REAR_SEAT_OCCUPANCY if index == 0 else np.nan
        row["Scenario"] = seat_name
        row["Value"] = values.get(seat_name.lower(), "N/A")
        rows.append(row)
    new_block = pd.DataFrame(rows, columns=om_df.columns).astype(object)

    if block:
        start = om_df.index.get_loc(block[0])
        end = om_df.index.get_loc(block[-1]) + 1
        before, after = om_df.iloc[:start], om_df.iloc[end:]
    else:
        before, after = om_df, om_df.iloc[0:0]
    return pd.concat(
        [before.astype(object), new_block, after.astype(object)], ignore_index=True
    )


def rear_seat_max_scores(om_df: pd.DataFrame) -> Dict[str, float]:
    """Max score per rear seat: the 5 points are shared by the seats that
    are not N/A; an N/A seat has a Max score of 0."""
    om_df = normalize_rear_seat_rows(om_df)
    if om_df is None or om_df.empty:
        return {}
    seat_values = {
        str(om_df.at[idx, "Scenario"]).strip(): om_df.at[idx, "Value"]
        for idx in _find_rear_seat_block(om_df)
    }
    existing = [seat for seat, value in seat_values.items() if not is_na_value(value)]
    return {
        seat: (
            REAR_SEAT_OCCUPANCY_MAX_SCORE / len(existing) if seat in existing else 0.0
        )
        for seat in seat_values
    }


def update_scenario_scores_with_rear_seats(scenario_scores_df, num_rear_seats=None):
    """Replace the "Rear seat occupancy" block of the Scenario Scores sheet
    with one row per rear seat, Seat 4 to Seat 9. The Max score is shared
    evenly here; compute-score sets the final one per seat once the N/A
    seats are known (apply_rear_seat_max_scores). *num_rear_seats* is
    accepted for compatibility and ignored."""
    if scenario_scores_df.empty:
        logger.warning("Scenario Scores sheet is missing or empty.")
        return scenario_scores_df

    block = _find_rear_seat_block(scenario_scores_df)
    if not block:
        logger.warning(
            "No rows with Category 'Rear Seat Occupancy' found in Scenario Scores sheet."
        )
        return scenario_scores_df

    first_row = scenario_scores_df.loc[block[0]]
    new_rear_seat_rows = []
    for index, seat_name in enumerate(ALL_REAR_SEAT_LABELS):
        new_row = {
            "Stage element": np.nan,
            "Stage subelement": np.nan,
            # NaN, not "": a non-NaN Category starts a new section for
            # common.update_score_sum_interval.
            "Category": REAR_SEAT_OCCUPANCY if index == 0 else np.nan,
            "Scenario": seat_name,
            "Score": 0.0,
            "Max score": REAR_SEAT_OCCUPANCY_MAX_SCORE / len(ALL_REAR_SEAT_LABELS),
        }
        if index == 0:
            new_row["Category"] = first_row["Category"]
        new_rear_seat_rows.append(new_row)

    start = scenario_scores_df.index.get_loc(block[0])
    end = scenario_scores_df.index.get_loc(block[-1]) + 1
    return pd.concat(
        [
            scenario_scores_df.iloc[:start],
            pd.DataFrame(new_rear_seat_rows),
            scenario_scores_df.iloc[end:],
        ],
        ignore_index=True,
    )


def apply_rear_seat_max_scores(
    scenario_scores_df: pd.DataFrame, om_df: pd.DataFrame
) -> pd.DataFrame:
    """Rebuild the Scenario Scores rear seat block as Seat 4 to Seat 9 and
    set each seat's Max score from the verif. sheet (0 for an N/A seat).
    A sheet written when only some seats were listed gets the missing seats
    added with a Max score of 0, so its score does not change."""
    if (
        scenario_scores_df is None
        or scenario_scores_df.empty
        or om_df is None
        or om_df.empty
        or not _find_rear_seat_block(scenario_scores_df)
    ):
        return scenario_scores_df
    scenario_scores_df = update_scenario_scores_with_rear_seats(scenario_scores_df)
    for seat_name, max_score in rear_seat_max_scores(om_df).items():
        mask = scenario_scores_df["Scenario"].astype(str).str.strip() == seat_name
        scenario_scores_df.loc[mask, "Max score"] = max_score
    return scenario_scores_df


def compute_seatbelt_score(
    dfs: Dict[str, pd.DataFrame],
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Compute the seatbelt score based on occupant monitoring data."""

    om_df = dfs.get("OM - Seatbelt usage verif.")
    if om_df is None or om_df.empty:
        logging.warning("OM - Seatbelt usage verif. sheet is missing or empty.")
        return pd.DataFrame(), {}

    # Seats missing from the sheet do not exist: add them as N/A.
    om_df = normalize_rear_seat_rows(om_df)

    # NaN means "not yet assessed by the OEM" -- distinct from an explicit
    # FAIL (0.0). Only overwritten below once a row is actually PASS/FAIL.
    om_df["Score"] = np.nan
    seatbelt_score_dict = {}
    seatbelt_score_dict["Seatbelt buckle only"] = np.nan
    seatbelt_score_dict["Seatbelt completely behind back"] = np.nan
    seatbelt_score_dict["Lap belt only"] = np.nan
    for seat_name in ALL_REAR_SEAT_LABELS:
        seatbelt_score_dict[seat_name] = np.nan

    general_req_rows = common.extract_section(
        om_df, "General requirements", col_name="Category"
    )
    correct_belt_routing_rows = common.extract_section(
        om_df, "Correct belt routing", col_name="Category"
    )
    rear_seat_occupancy_rows = om_df.loc[_find_rear_seat_block(om_df)]

    # An N/A seat does not exist: it scores 0 and its points go to the
    # other seats, whatever the General requirements say.
    na_seats = [
        str(row["Scenario"]).strip()
        for _, row in rear_seat_occupancy_rows.iterrows()
        if is_na_value(row["Value"])
    ]
    for idx, row in rear_seat_occupancy_rows.iterrows():
        if str(row["Scenario"]).strip() in na_seats:
            om_df.at[idx, "Score"] = 0.0
    for seat_name in na_seats:
        seatbelt_score_dict[seat_name] = 0.0

    if general_req_rows.empty:
        logging.warning("General requirements section is missing.")

    general_req_states = general_req_rows["Value"].apply(_classify_pass_fail)

    if (general_req_states == "blank").any():
        logging.info(
            "General requirements not yet assessed. Leaving Seatbelt usage unassessed."
        )
        return om_df, seatbelt_score_dict

    if (general_req_states == "fail").any():
        logging.info("One or more General requirements failed. Keeping score to 0.")
        for key in seatbelt_score_dict:
            seatbelt_score_dict[key] = 0.0
        return om_df, seatbelt_score_dict

    # Check for 'Seatbelt buckle only'
    seatbelt_buckle_row = correct_belt_routing_rows[
        correct_belt_routing_rows["Scenario"].str.lower() == "seatbelt buckle only"
    ]
    idx = seatbelt_buckle_row.index[0]
    state = _classify_pass_fail(seatbelt_buckle_row.iloc[0]["Value"])
    if state != "blank":
        score = 2.0 if state == "pass" else 0.0
        om_df.at[idx, "Score"] = score
        seatbelt_score_dict["Seatbelt buckle only"] = score

    # Check for 'Seatbelt completely behind back'
    seatbelt_behind_back_row = correct_belt_routing_rows[
        correct_belt_routing_rows["Scenario"].str.lower()
        == "seatbelt completely behind back"
    ]
    idx = seatbelt_behind_back_row.index[0]
    state = _classify_pass_fail(seatbelt_behind_back_row.iloc[0]["Value"])
    if state != "blank":
        score = 1.0 if state == "pass" else 0.0
        om_df.at[idx, "Score"] = score
        seatbelt_score_dict["Seatbelt completely behind back"] = score

    # Check for 'Lap belt only'
    lap_belt_only_row = correct_belt_routing_rows[
        correct_belt_routing_rows["Scenario"].str.lower() == "lap belt only"
    ]
    idx = lap_belt_only_row.index[0]
    state = _classify_pass_fail(lap_belt_only_row.iloc[0]["Value"])
    if state != "blank":
        score = 2.0 if state == "pass" else 0.0
        om_df.at[idx, "Score"] = score
        seatbelt_score_dict["Lap belt only"] = score

    # The 5 points are shared by the seats that are not N/A.
    max_scores = rear_seat_max_scores(om_df)
    for idx, row in rear_seat_occupancy_rows.iterrows():
        seat_name = str(row["Scenario"]).strip()
        if seat_name in na_seats:
            continue
        state = common.classify_pass_fail_value(row["Value"])
        if state != "blank":
            score = max_scores[seat_name] if state == "pass" else 0.0
            om_df.at[idx, "Score"] = score
            seatbelt_score_dict[seat_name] = score
    return om_df, seatbelt_score_dict


def _classify_pass_fail(cell_value) -> str:
    """PASS/FAIL classification for the rows that take PASS/FAIL only. An
    "N/A" there stays unassessed, as it was before N/A was kept on read."""
    if is_na_value(cell_value):
        return "blank"
    return common.classify_pass_fail_value(cell_value)
