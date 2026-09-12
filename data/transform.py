"""Transforms and feature engineering for kicking data."""

import numpy as np
import pandas as pd

from constants import LEAGUE_BIRTH_DATE, MILE_HIGH_NAMES


def get_first_season(fg_data: pd.DataFrame) -> pd.DataFrame:
    """
    Determines a kicker's first season ~relative to the training dataset~, for
    the purposes of indexing kicker-season timesteps in the model. Note
    this is NOT their rookie season; just their first season in the training dataset.

    Parameters
    ----------
    fg_data : pd.DataFrame
        Kicking data, with "kicker_player_id" and "season".

    Returns
    -------
    pd.DataFrame
        One row per kicker, with columns "kicker_player_id" and "first_season".
    """

    return (
        fg_data.groupby(["kicker_player_id"], as_index=False)["season"]
        .min()
        .rename(columns={"season": "first_season"})
    )


def append_first_season(fg_data: pd.DataFrame) -> pd.DataFrame:
    """
    Applies `get_first_season()` to the dataset, and then binds those
    firsts seasons for which a kicker is present in the dataset onto `fg_data`
    to add the columns:
        - "first_season": each kicker's first season in the dataset
        - "timestep": each kicker's seasonal timestep relative to their "first_season".

    Effectively, this function indexes timesteps for the purpose of time-varying effects
    in the field goal probability model.

    Parameters
    ----------
    fg_data : pd.DataFrame
        Kicking data, with "kicker_player_id" and "season".

    Returns
    -------
    pd.DataFrame
        `fg_data` with "first_season" and "timestep" appended.
    """
    result = fg_data.merge(get_first_season(fg_data), on=["kicker_player_id"])
    result["timestep"] = result["season"] - result["first_season"]
    return result


def add_kick_outcomes(fg_data: pd.DataFrame) -> pd.DataFrame:
    """
    Adds relevant kick outcomes to `fg_data`, to include:
        - "blocked", an indicator of whether or not the kick was blocked.
        - "success", an indicator or whether or not the kick was successful.
        - FINISHME.

    Parameters
    ----------
    fg_data : pd.DataFrame
        Kicking data, with "desc" and "success".

    Returns
    -------
    pd.DataFrame
        `fg_data` with outcome indicators, collapsed miss types, and the
        accuracy/leg success columns and masks appended.
    """

    # indicator if blocked in some way
    fg_data["blocked"] = [
        int("tipped" in item.lower() or "blocked" in item.lower()) for item in fg_data["desc"]
    ]

    # indicator if kick was successful
    fg_data["success"] = np.where(fg_data["blocked"].values, 0.0, fg_data["success"].values)

    def _add_outcome(fg_data: pd.DataFrame, name: str, grep: str) -> pd.DataFrame:
        """
        Flags rows as a miss of type `name` where `grep` appears in "desc".

        Parameters
        ----------
        fg_data : pd.DataFrame
            Kicking data, with "success" and "desc".
        name : str
            Column name for the indicator.
        grep : str
            Substring to match against "desc".

        Returns
        -------
        pd.DataFrame
            `fg_data` with column `name` appended.
        """
        fg_data[name] = (
            fg_data[["success", "desc"]]
            .apply(lambda df: (1 if (df["success"] == 0.0 and grep in df["desc"]) else 0), axis=1)
            .values
        )
        return fg_data

    # encode various flavors of misses based on the language in `desc`
    for name, grep in [
        ("short_not_fielded", "No Good, Short"),
        ("short_fielded", "No Good, Center"),
        ("hit_crossbar", "No Good, Hit Crossbar"),
        ("wide_left", "No Good, Wide Left"),
        ("wide_right", "No Good, Wide Right"),
        ("doink_left", "No Good, Hit Left Upright"),
        ("doink_right", "No Good, Hit Right Upright"),
    ]:
        fg_data = _add_outcome(fg_data, name, grep)
    # collapse short misses
    fg_data["short"] = fg_data[["short_not_fielded", "short_fielded"]].values.sum(axis=1)

    # collapse directional misses
    fg_data["wide"] = fg_data[["wide_left", "wide_right"]].sum(axis=1)
    fg_data["doink"] = fg_data[["doink_left", "doink_right"]].sum(axis=1)

    # overall lateral miss
    fg_data["miss_acc"] = fg_data[["wide", "doink"]].sum(axis=1)
    fg_data["miss_leg"] = fg_data[["short", "hit_crossbar"]].sum(axis=1)

    # knowables
    fg_data["success_acc"] = fg_data[
        [
            "success",
            "hit_crossbar",
        ]
    ].values.max(axis=1)
    fg_data["mask_acc"] = fg_data[["success", "miss_acc", "hit_crossbar"]].values.sum(axis=1).astype(bool)

    fg_data["success_leg"] = fg_data[["success", "doink", "wide"]].values.max(axis=1)
    fg_data["mask_leg"] = fg_data[["success", "miss_leg", "doink", "wide"]].values.sum(axis=1).astype(bool)

    return fg_data


def add_covariate_indicators(fg_data: pd.DataFrame) -> pd.DataFrame:
    """
    Engineers various indicators to surve as fixed effects / quasi-environmental
    offsets in the model. These include:
        - "outdoors", an indicator of whether the kick occurred outdoors.
        - "grass", an indicator of whether the kick occured on natural grass.
        - "altitude", an indicator of whether the kick occurred in Denver / at Mile High.
        - "k_ball", an indicator of whether the kick occured using the new 2025-pres. kicking ball.

    Parameters
    ----------
    fg_data : pd.DataFrame
        Kicking data, with "roof", "surface", "stadium", and "season".

    Returns
    -------
    pd.DataFrame
        `fg_data` with the "outdoors", "grass", "altitude", and "k_ball" indicators appended.
    """
    # indicator for outdoors
    fg_data["outdoors"] = (fg_data[["roof"]].values == "outdoors").astype(float)

    # indicator for grass
    fg_data["grass"] = (fg_data[["surface"]].values == "grass").astype(float)

    # indicator for Mile High
    fg_data["altitude"] = fg_data["stadium"].isin(MILE_HIGH_NAMES).astype(float)

    # indicator for season where the K-ball is in play, which is 2025-pres.
    fg_data["k_ball"] = (fg_data[["season"]].values >= 2025).astype(float)

    return fg_data


def calculate_league_age(row: pd.Series) -> int:
    """
    Calculates a kicker's age relative to a league date of `LEAGUE_BIRTH_DATE`.
    Must have "season" (playing season) and "birth_date" (kicker birth date);
    Ages are calculated between LEAGUE_BIRTH_DATE of the `season` column and the
    kicker's birth date.

    Parameters
    ----------
    row : pd.Series
        A row of a dataframe that contains columns:
            - "season" (the season of the play)
            - "birth_date" (the birth_date of the kicker)


    Returns
    -------
    int
        The kicker's standardized age in the season.
    """
    return int(
        (pd.Timestamp(f"{row['season']}-{LEAGUE_BIRTH_DATE}") - pd.Timestamp(row["birth_date"])).days / 365
    )
