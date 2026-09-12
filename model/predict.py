"""Prediction stuff: extracts forecasted kicker skills and draws posterior predictive samples."""

from typing import Literal, Optional

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm

from data.extract import fetch_kicker_bios
from model.preprocess import preprocess_kick_data
from model.val import run_pp_check_by_distance


def extract_kicker_skill_timeseries_summary_statistic(
    trace: az.InferenceData,
    data: dict,
    skill: Literal["leg", "accuracy"],
    qtl: Optional[float] = None,
) -> pd.DataFrame:
    """
    Summarizes a single skill's posterior time series (mean or a given quantile)
    into a long dataframe of per-kicker, per-timestep values, with season attached.

    Parameters
    ----------
    trace : az.InferenceData
        The fitted posterior.
    data : dict
        Preprocessed model data, with "K", "T", and "timestep_offset_lookup".
    skill : {"leg", "accuracy"}
        Which skill dimension to slice.
    qtl : float, optional
        Quantile to summarize; if None, takes the posterior mean.

    Returns
    -------
    pd.DataFrame
        Columns "kicker_idx", "kicker_player_id", "timestep", "season", and `skill`.
    """

    # determine whether to slice leg skill or accuracy skill; accuracy is second
    skill_idx = 0 if skill == "leg" else 1

    # extract raw samples and stack chains
    player_skills = np.concatenate(
        trace.posterior.xi_t_age.values, axis=0
    )  #  + trace.posterior.lambda_player.values[..., None]

    # do the desired summary
    summary_fn = (lambda x: np.mean(x, axis=0)) if qtl is None else (lambda x: np.quantile(x, qtl, axis=0))
    player_skills = summary_fn(player_skills)

    player_skills_df = pd.DataFrame(
        {
            "kicker_idx": np.repeat(np.arange(data["K"]), data["T"]),
            "timestep": np.arange(data["T"]).tolist() * data["K"],
            skill: player_skills[:, skill_idx, :].flatten(),
        }
    )

    player_skills_df = player_skills_df.merge(data["timestep_offset_lookup"], on="kicker_idx")
    player_skills_df["season"] = player_skills_df[["timestep", "first_season"]].sum(axis=1)
    player_skills_df = player_skills_df[["kicker_idx", "kicker_player_id", "timestep", "season", skill]]

    return player_skills_df


def extract_kicker_skill_timeseries_summary(
    trace: az.InferenceData,
    data: dict,
    skill: Literal["leg", "accuracy"],
    interval_width: float = 0.90,
) -> pd.DataFrame:
    """
    Compiles a skill's posterior time series into mean, lower, and upper columns,
    with the bounds set by `interval_width`.

    Parameters
    ----------
    trace : az.InferenceData
        The fitted posterior.
    data : dict
        Preprocessed model data.
    skill : {"leg", "accuracy"}
        Which skill dimension to summarize.
    interval_width : float, default 0.90
        Central interval width; the tails set the lower/upper quantile columns.

    Returns
    -------
    pd.DataFrame
        Per-kicker, per-timestep skill with mean and interval columns.
    """

    # placeholder
    skill_df = pd.DataFrame()

    # convert interval width to quantiles
    qtls = [None, (1 - interval_width) / 2, interval_width + (1 - interval_width) / 2]

    # format quantiles to be saved as columns
    _format_float = lambda x: str(round(x, 2)).replace("0.", "")
    skill_suffixes = ["", "_" + _format_float(qtls[1]), "_" + _format_float(qtls[2])]

    # extract skills in order of mean --> lower --> upper, and iteratively append
    for i, qtl in enumerate(qtls):
        if i == 0:
            skill_df = extract_kicker_skill_timeseries_summary_statistic(
                trace=trace, data=data, skill=skill, qtl=qtl
            )
        else:
            skill_df = skill_df.merge(
                extract_kicker_skill_timeseries_summary_statistic(
                    trace=trace, data=data, skill=skill, qtl=qtl
                ),
                on=["kicker_idx", "kicker_player_id", "timestep", "season"],
                suffixes=[skill_suffixes[0], skill_suffixes[i]],
            )

    return skill_df


def get_kicker_timeseries_summary(trace: az.InferenceData, data: dict, **kwargs: dict) -> pd.DataFrame:
    """
    Joins the leg and accuracy skill summaries and attaches kicker names.

    Parameters
    ----------
    trace : az.InferenceData
        The fitted posterior.
    data : dict
        Preprocessed model data.
    **kwargs : dict
        Passed through to `extract_kicker_skill_timeseries_summary()` (e.g. `interval_width`).

    Returns
    -------
    pd.DataFrame
        Per-kicker, per-timestep leg and accuracy summaries, with kicker names.
    """

    # compile kicker summary aging curves
    kicker_timeseries_summary = pd.merge(
        extract_kicker_skill_timeseries_summary(trace, data, "leg", **kwargs),
        extract_kicker_skill_timeseries_summary(trace, data, "accuracy", **kwargs),
        on=["kicker_idx", "kicker_player_id", "timestep", "season"],
    )
    kicker_timeseries_summary = fetch_kicker_bios()[["kicker_player_id", "kicker"]].merge(
        kicker_timeseries_summary, on=["kicker_player_id"]
    )

    return kicker_timeseries_summary


def draw_posterior_predictive_samples(
    data_pred: dict[str, np.ndarray],
    data: dict[str, np.ndarray],
    model: pm.Model,
    trace: az.InferenceData,
) -> az.InferenceData:
    """
    Swaps in new data and draws posterior predictive samples, unmasking every row
    so all outcomes are predicted.

    Parameters
    ----------
    data_pred : dict[str, np.ndarray]
        Preprocessed data to predict on.
    data : dict[str, np.ndarray]
        The original model data (for reference/consistency).
    model : pm.Model
        The fitted model.
    trace : az.InferenceData
        The posterior to sample from.

    Returns
    -------
    az.InferenceData
        Posterior predictive samples for `data_pred`.
    """

    # slice down to those
    mutables = {var.name: data_pred[var.name] for var in model.data_vars if not var.name.startswith("mask_")}

    # predict for all rows / don't mask anything out
    mutables["mask_acc"] = True * np.ones_like(data_pred["mask_acc"])
    mutables["mask_leg"] = True * np.ones_like(data_pred["mask_leg"])

    # draw posterior predictive samples
    with model:
        pm.set_data(mutables)
        pp_samples_pred = pm.sample_posterior_predictive(trace)

    return pp_samples_pred


def run_posterior_predictives(
    fg_data_pred: pd.DataFrame,
    data: dict[str, np.ndarray],
    trace: az.InferenceData,
    model: pm.Model,
    path: str,
    skills: list[str] = ["leg", "acc", "clean"],
    thin: bool = False,  # TODO: make this numeric
) -> None:
    """
    Preprocesses new data, draws posterior predictive samples, runs a distance PP
    check, and appends per-skill and overall predicted rates to the frame.

    Parameters
    ----------
    fg_data_pred : pd.DataFrame
        Data to predict on.
    data : dict[str, np.ndarray]
        The original model data (supplies the kicker ordering, etc.).
    trace : az.InferenceData
        The fitted posterior.
    model : pm.Model
        The fitted model.
    path : str
        Directory to write the PP-check plot to.
    skills : list[str], default ["leg", "acc", "clean"]
        Skills to predict; their product gives the overall rate.
    thin : bool, default False
        Whether to thin the trace (every 5th draw) before sampling.

    Returns
    -------
    pd.DataFrame
        `fg_data_pred` with "pred_<skill>" columns and "pred_ovr" appended.
    """

    # do the posterior predictive check
    # preprocess that data according to model specs
    data_pred = preprocess_kick_data(fg_data_pred, data=data)

    # draw posterior predictive samples
    pp_samples_pred = draw_posterior_predictive_samples(
        data_pred=data_pred,
        data=data,
        model=model,
        trace=(trace.sel(draw=slice(None, None, 5)) if thin else trace),
    )

    # run a quick PP check
    first_season, last_season = fg_data_pred.season.min(), fg_data_pred.season.max()
    run_pp_check_by_distance(
        pp_samples_pred,
        data_pred,
        path=path,
        filename=f"pp-check-dist-{first_season}_{last_season}.png",
    )

    y_hat = np.stack(
        [
            np.concatenate(pp_samples_pred.posterior_predictive[f"lkhd_{skill}"].values, axis=0)
            for skill in skills
        ]
    )
    y_hat = np.concatenate([y_hat, np.prod(y_hat, axis=0, keepdims=True)], axis=0)

    fg_data_pred[["pred_" + skill for skill in skills] + ["pred_ovr"]] = y_hat.mean(axis=1).T

    return fg_data_pred
