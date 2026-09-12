"""Functions to scrape kicking data via `nflreadpy`"""

from typing import Iterable

import nflreadpy as nfl
import pandas as pd
from tqdm import tqdm

from constants import KICKING_COLUMNS


def fetch_field_goal_data_season(season: int) -> pd.DataFrame:
    """
    Wrapper around `nfl.load_pbp()` to scrape a single season's worth
    of kicking data, to include:
        - executing `nfl.load-pbp()`
        - retaining only `KICKING_COLUMNS` (for memory)
        - converting from polars to pandas
        - filtering down to only non-aborted, FG/EP attempts.

    Parameters
    ----------
    season : int
        The season to scrape.

    Returns
    -------
    pd.DataFrame
        Non-aborted FG/EP attempts for the season, restricted to `KICKING_COLUMNS`.
    """

    fg_data = (
        nfl.load_pbp(seasons=[season])[KICKING_COLUMNS]  # restrict columns to save on memory
        .to_pandas()
        .query("(extra_point_attempt == 1 | field_goal_attempt == 1)")
        .query("aborted_play == 0")
        .reset_index(drop=True)
    )

    return fg_data


def fetch_field_goal_data(seasons: Iterable = range(2021, 2026)) -> pd.DataFrame:
    """
    Scrapes multiple seasons of FG data. Calls `fetch_field_goal_data()` over
    multiple seasons and combines the result.

    Parameters
    ----------
    seasons : Iterable, default range(2021, 2026)
        The seasons to scrape.

    Returns
    -------
    pd.DataFrame
        FG/EP attempts across all `seasons`, concatenated.
    """
    return pd.concat([fetch_field_goal_data_season(season) for season in tqdm(seasons)], axis=0).reset_index(
        drop=True
    )


def fetch_kicker_bios() -> pd.DataFrame:
    """
    Fetches basic biographical information about kickers, to include:
    - name
    - NFL ID (GSIS)
    - birth date

    Player must be listed as a kicker for the purposes of `nflreadpy`
    to be included in this data. Thus, on inner join, the dataframe outputted
    here has the effect of filtering to true kickers.

    Parameters
    ----------
    None

    Returns
    -------
    pd.DataFrame
        A dataframe with biographical kicker information.
    """
    return (
        nfl.load_players()
        .to_pandas()
        .query("position == 'K'")[["gsis_id", "display_name", "birth_date"]]
        .rename(columns={"display_name": "kicker", "gsis_id": "kicker_player_id"})
    )
