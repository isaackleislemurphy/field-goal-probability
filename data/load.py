"""Loads and assembles the full kicking dataset for the model."""

import numpy as np
import pandas as pd

from constants import LAST_FULL_SEASON, MAX_AGE, MIN_AGE, TRAINING_WINDOW
from data.extract import fetch_field_goal_data, fetch_kicker_bios
from data.transform import (
    add_covariate_indicators,
    add_kick_outcomes,
    append_first_season,
    calculate_league_age,
)


def load_kick_data(
    max_season: int = LAST_FULL_SEASON, training_window: int = TRAINING_WINDOW
) -> pd.DataFrame:
    """
    Pulls raw kicking data, joins kicker bios, and runs the feature-engineering
    pipeline (ages, outcomes, covariate indicators, first-season timesteps).

    Parameters
    ----------
    max_season : int, default LAST_FULL_SEASON
        Most recent season to include.
    training_window : int, default TRAINING_WINDOW
        Number of seasons prior to `max_season` to include.

    Returns
    -------
    pd.DataFrame
        Model-ready kicking data over the training window.
    """

    # pull in the raw data from The Shield.
    fg_data = fetch_field_goal_data(seasons=np.arange(max_season - training_window, max_season + 1).tolist())

    # join kicker identities
    fg_data = pd.merge(fg_data, fetch_kicker_bios(), on=["kicker_player_id"])

    # calculate kicker age for each season
    fg_data["age"] = [calculate_league_age(row) for _, row in fg_data.iterrows()]
    fg_data["age"] = np.maximum(np.minimum(fg_data["age"].values, MAX_AGE), MIN_AGE)

    # tag the kick outcomes
    fg_data = add_kick_outcomes(fg_data)

    # make design matrix for fixed effects
    fg_data = add_covariate_indicators(fg_data)

    # add a column for each kicker's first season; helpful for indexing timesteps
    fg_data = append_first_season(fg_data)

    return fg_data
