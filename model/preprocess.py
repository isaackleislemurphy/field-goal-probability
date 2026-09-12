"""Packs kicking data into the vector/tensor/matrix dict a PyMC model consumes."""

from copy import deepcopy
from typing import Optional

import numpy as np
import pandas as pd

from constants import FIXED_EFFECT_COLUMNS, MAX_AGE, MIN_AGE
from utils import scale_age


def preprocess_responses(fg_data: pd.DataFrame, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """
    Packs the response variables and their observability masks into `data`:
    "Y_clean" (unblocked), "Y_acc", "Y_leg", "mask_acc", "mask_leg", and "success".

    Parameters
    ----------
    fg_data : pd.DataFrame
        Model-ready kicking data.
    data : dict[str, np.ndarray]
        The model-data dictionary to populate.

    Returns
    -------
    dict[str, np.ndarray]
        `data` with the response and mask arrays added.
    """

    # 0.) Was it blocked?
    data["Y_clean"] = 1 - fg_data["blocked"].values.astype(int)
    # 1.) Was it accurate?
    data["Y_acc"] = fg_data["success_acc"].values.astype(int)
    # 2.) Did it have the distance?
    data["Y_leg"] = fg_data["success_leg"].values.astype(int)
    # 3.) Is there an accuracy denominator, i.e. on outcome alone
    # can  we know whether it was accurate/not?
    data["mask_acc"] = fg_data["mask_acc"].values.astype(bool)
    # 4.) Is there a distance denominator, i.e. on outcome alone can we
    # know whether it traveled far enough.
    data["mask_leg"] = fg_data["mask_leg"].values.astype(bool)
    # 5.) Was it successful overall
    data["success"] = fg_data["success"].values.astype(int)

    return data


def preprocess_distances(fg_data: pd.DataFrame, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """
    Packs kick distance into `data` as raw values, integer indices, and a
    [-1, 1]-scaled grid (with its resolution) for the distance GP.

    Parameters
    ----------
    fg_data : pd.DataFrame
        Model-ready kicking data.
    data : dict[str, np.ndarray]
        The model-data dictionary to populate.

    Returns
    -------
    dict[str, np.ndarray]
        `data` with "distance", "distance_idx", "distance_grid", and
        "distance_grid_resolution" added.
    """

    # raw distances
    data["distance"] = fg_data["yardline_100"].values.astype(float)
    # distances as an index
    data["distance_idx"] = fg_data["yardline_100"].values.astype(int) - 1
    # distances as a grid
    data["distance_grid"] = np.arange(data["distance_idx"].min(), data["distance_idx"].max() + 1)
    # coerce grid to [-1, 1]
    data["distance_grid"] = (data["distance_grid"] / data["distance_grid"].max() - 0.5) * 2
    data["distance_grid_resolution"] = data["distance_grid"][1] - data["distance_grid"][0]

    return data


def preprocess_fixed_effects(fg_data: pd.DataFrame, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """
    Engineers a design matrix of fixed effects, saved into `data` with the key `X`.

    Parameters
    ----------
    fg_data : pd.DataFrame
        Model-ready kicking data, with the `FIXED_EFFECT_COLUMNS`.
    data : dict[str, np.ndarray]
        The model-data dictionary to populate.

    Returns
    -------
    dict[str, np.ndarray]
        `data` with the fixed-effect design matrix "X" added.
    """

    # other features
    data["X"] = fg_data[FIXED_EFFECT_COLUMNS].values.astype(float)

    return data


def preprocess_kicker_identities(
    fg_data: pd.DataFrame, data: dict[str, np.ndarray], kickers: Optional[np.ndarray] = None
) -> dict[str, np.ndarray]:
    """
    Packs kicker identities into `data` as an integer index ("kicker_idx"), the
    ordered unique kickers ("kickers"), and the count ("K"). Reuses a provided
    `kickers` ordering when predicting on new data.

    Parameters
    ----------
    fg_data : pd.DataFrame
        Model-ready kicking data.
    data : dict[str, np.ndarray]
        The model-data dictionary to populate.
    kickers : np.ndarray, optional
        A fixed kicker ordering to index against; if None, derived from `fg_data`.

    Returns
    -------
    dict[str, np.ndarray]
        `data` with "kicker_idx", "kickers", and "K" added.
    """

    if kickers is None:
        data["kicker_idx"], data["kickers"] = fg_data["kicker_player_id"].factorize()
    else:
        data["kickers"] = np.asarray(kickers)
        data["kicker_idx"] = pd.Index(data["kickers"]).get_indexer(fg_data["kicker_player_id"])

    data["K"] = data["kickers"].size

    return data


def preprocess_timesteps(fg_data: pd.DataFrame, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """
    Packs seasonal timesteps into `data` and sets the horizon "T" (observed max
    plus a forecast buffer).

    Parameters
    ----------
    fg_data : pd.DataFrame
        Model-ready kicking data, with "timestep".
    data : dict[str, np.ndarray]
        The model-data dictionary to populate.

    Returns
    -------
    dict[str, np.ndarray]
        `data` with "timestep" and "T" added.
    """

    data["timestep"] = fg_data["timestep"].values.astype(int)
    data["T"] = data["timestep"].max().item() + 4  # TODO: arg here

    return data


def preprocess_age_grid(fg_data: pd.DataFrame, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """
    Packs kicker age components into `data`: the scaled age grid ("age_grid"), its
    size ("A"), and each kick's age index ("age_idx").

    Parameters
    ----------
    fg_data : pd.DataFrame
        Model-ready kicking data, with "age".
    data : dict[str, np.ndarray]
        The model-data dictionary to populate.

    Returns
    -------
    dict[str, np.ndarray]
        `data` with "age_grid", "A", and "age_idx" added.
    """

    # data["age_grid"] = SplineTransformer().fit_transform(np.arange(MIN_AGE, MAX_AGE + 1)[:, None])
    data["age_grid"] = scale_age(np.arange(MIN_AGE, MAX_AGE + 1)[:, None])
    data["A"] = data["age_grid"].shape[0]
    data["age_idx"] = fg_data["age"].values - MIN_AGE

    return data


def preprocess_age_offset_information(
    fg_data: pd.DataFrame, data: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """
    Builds "timestep_offset_lookup": a per-kicker table mapping model index to
    first season and starting age offset, used to reverse-engineer season and age
    from a model timestep. No-op if the lookup already exists.

    Parameters
    ----------
    fg_data : pd.DataFrame
        Model-ready kicking data, with "age", "timestep", and "first_season".
    data : dict[str, np.ndarray]
        The model-data dictionary to populate; must contain "kickers".

    Returns
    -------
    dict[str, np.ndarray]
        `data` with "timestep_offset_lookup" added.
    """

    if "timestep_offset_lookup" not in data.keys():
        print("Adding timestep offsets to `data` dictionary.")
        # extract each kicker's first season
        offsets = (
            fg_data.assign(age_offset=fg_data.age - fg_data.timestep)  #
            .groupby(["kicker_player_id"], as_index=False)[["kicker_player_id", "first_season", "age_offset"]]
            .head(1)
            .reset_index(drop=True)
        )
        # append the model index to that first-season dataframe to create a lookup,
        # sorted by index, for each kicker's first season. This allows you to reverse
        # engineer forecasted season from model timestep.
        data["timestep_offset_lookup"] = (
            pd.DataFrame({"kicker_player_id": data["kickers"]})
            .reset_index()
            .rename(columns={"index": "kicker_idx"})
            .merge(offsets, on="kicker_player_id")
            .sort_values("kicker_idx")
        )
    else:
        print("Timestep offsets already included in `data` dictionary()`")

    return data


def preprocess_kick_data(fg_data: pd.DataFrame, data: dict = {}) -> dict[str, np.ndarray]:
    """
    Runs the full preprocessing pipeline, packing responses, distances, fixed
    effects, kicker identities, timesteps, ages, and age offsets into one dictionary.

    Parameters
    ----------
    fg_data : pd.DataFrame
        Model-ready kicking data.
    data : dict, default {}
        An existing model-data dictionary to build on; copied, not mutated. If it
        carries "kickers", that ordering is reused (e.g. for out-of-sample prediction).

    Returns
    -------
    dict[str, np.ndarray]
        The assembled model-data dictionary.
    """

    data = deepcopy(data)
    kickers = None if "kickers" not in data.keys() else data["kickers"]

    data = preprocess_responses(fg_data, data)
    data = preprocess_distances(fg_data, data)
    data = preprocess_fixed_effects(fg_data, data)
    data = preprocess_kicker_identities(fg_data, data, kickers=kickers)
    data = preprocess_timesteps(fg_data, data)
    data = preprocess_age_grid(fg_data, data)
    data = preprocess_age_offset_information(fg_data, data)

    return data
