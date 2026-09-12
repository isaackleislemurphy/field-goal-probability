import os
from typing import Literal, Optional

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve

from constants import (
    DEFAULT_OUTPUT_PATH,
    END_ZONE_PLUS_HOLD_DIST,
    FIXED_EFFECT_COLUMNS,
    MAX_AGE,
    MIN_AGE,
)
from utils import savefig


def plot_trace_diagnostics(
    trace: az.InferenceData,
    var_names: list[str] = [
        "tau_acc",
        "tau_leg",
        "tau_clean",
        "ls_acc",
        "ls_leg",
        "ls_clean",
        "beta",
        "rho",
        "theta",
    ],
    path: str = DEFAULT_OUTPUT_PATH,
) -> None:
    """ """
    # 1.) Plot trace / autocorrs
    az.plot_trace(trace, var_names=var_names)
    savefig(os.path.join(path, "trace.png"))

    az.plot_trace(
        trace, var_names=["tau_acc", "tau_leg", "tau_clean", "ls_acc", "ls_leg", "ls_clean"]
    )
    savefig(os.path.join(path, "trace-distance-gp.png"))

    az.plot_trace(trace, var_names=["beta", "rho", "theta"])
    savefig(os.path.join(path, "trace-other-params.png"))

    # 2.) Plot energy
    az.plot_energy(trace)
    savefig(os.path.join(path, "energy.png"))

    # 3.) Plot autocorrs
    # path_var = os.path.join(path, "autcorrs")
    # os.makedirs(path_var, exist_ok=True)
    # for var_name in var_names:
    #     az.plot_autocorr(trace, var_names=[var_name])
    #     savefig(os.path.join(path_var, f"{var_name}.png"))

    # 4.) Plot ESS
    az.plot_ess(trace, var_names=var_names)
    savefig(os.path.join(path, "ess.png"))

    # 5.) General run of player effects
    az.plot_trace(trace, var_names=["xi_t"])
    savefig(os.path.join(path, "player-dists.png"))


def calculate_empirical_success_rates(fg_data: pd.DataFrame) -> pd.DataFrame:
    """ """
    result = (
        fg_data.assign(
            n_bucket=1,
            kick_distance=END_ZONE_PLUS_HOLD_DIST + fg_data.yardline_100,
            bucket=(END_ZONE_PLUS_HOLD_DIST + fg_data.yardline_100) // 3,
        )
        .groupby(["bucket"], as_index=False)
        .agg(
            {
                "kick_distance": "mean",
                "success": "mean",
                "success_leg": "sum",
                "mask_leg": "sum",
                "success_acc": "sum",
                "mask_acc": "sum",
                "blocked": "mean",
                "n_bucket": "sum",
            }
        )
    )
    # renormalize the masked outcomes
    result[["success_leg", "success_acc"]] = (
        result[["success_leg", "success_acc"]].values / result[["mask_leg", "mask_acc"]].values
    )
    # make unblocked rate
    result["unblocked"] = 1 - result["blocked"]

    return result


def plot_distance_decay(
    trace: az.InferenceData,
    fg_data: pd.DataFrame,
    path: str = DEFAULT_OUTPUT_PATH,
    empirical_kick_rates: Optional[pd.DataFrame] = None,
) -> None:
    """ """
    # instantiate
    fig, ax = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(10, 10),
        sharex=True,
        sharey=True,
    )
    ax = ax.flatten()

    # extract the decay curves from the posterior
    pi_dist_grid = np.concatenate(
        trace.posterior.pi_dist_grid_adj.values, axis=0
    )  # (S, yard_grid, 1)
    pi_dist_grid_hdi = az.hdi(trace, var_names=["pi_dist_grid_adj"]).pi_dist_grid_adj.values

    # the yardages at which baseline probabilities are saved
    grid_size = pi_dist_grid.shape[-2]

    # colors and labels for each prediction type
    colors = ["blue", "red", "purple", "green"]
    labels = ["Leg", "Accuracy", "Not Blocked", "Overall"]
    empirical_cols = ["success_leg", "success_acc", "unblocked", "success"]

    # iterate through: P(leg | distance), P(acc | distance), P(unblocked | distance), P(overall | distance)
    for i in range(4):
        # plot the mean
        ax[i].plot(
            1 + END_ZONE_PLUS_HOLD_DIST + np.arange(grid_size),
            pi_dist_grid[..., i].mean(axis=0),
            label=labels[i],
            color=colors[i],
        )

        # plot the credible interval or highest density interval
        # lwr, upr = np.quantile(pi_dist_grid[..., i], [0.025, 0.975], axis=0)
        lwr, upr = pi_dist_grid_hdi[:, i, :].T
        ax[i].fill_between(
            END_ZONE_PLUS_HOLD_DIST + 1 + np.arange(grid_size),
            lwr,
            upr,
            color=colors[i],
            linestyle="dashed",
            alpha=0.1,
        )

        # overlay the empirical rates, if they are provided
        if isinstance(empirical_kick_rates, pd.DataFrame):
            # plot the empirical rates
            ax[i].scatter(
                *empirical_kick_rates[["kick_distance", empirical_cols[i]]].values.T,
                c="grey",  # colors[i],
                marker="x",
                label="Observed",
            )

        ax[i].legend()

    # add labels and save fig
    fig.supxlabel("Kick Distance (Yards)")
    fig.supylabel("Success Probability")
    fig.tight_layout()
    savefig(os.path.join(path, "decay.png"))


def plot_fixed_effects(trace, path: str = DEFAULT_OUTPUT_PATH) -> None:
    """ """
    # extract the fixed effect samples
    beta_draws = np.concatenate(trace.posterior.beta.values, axis=0)

    fig, ax = plt.subplots(
        nrows=2, ncols=len(FIXED_EFFECT_COLUMNS), figsize=(3 * len(FIXED_EFFECT_COLUMNS), 6)
    )

    for skill_idx, skill in enumerate(("Leg", "Accuracy")):
        for fixef_idx, fixed_effect in enumerate(FIXED_EFFECT_COLUMNS):

            # extract draws for that skill and fixed effect
            beta_draws_skill = beta_draws[:, fixef_idx, skill_idx]

            # plot the density
            sns.kdeplot(beta_draws_skill, ax=ax[skill_idx, fixef_idx], fill=True)

            # plot mean and 90% credible interval
            ax[skill_idx, fixef_idx].scatter([0], [0], c="black", marker=2, label="Zero Effect")
            ax[skill_idx, fixef_idx].scatter(
                np.quantile(beta_draws_skill, [0.05, 0.95]),
                np.zeros(2),
                c="red",
                marker=2,
                label="90% Cred. Int",
            )
            ax[skill_idx, fixef_idx].scatter(
                np.mean(beta_draws_skill), [0], c="red", marker="D", label="Mean"
            )

            if fixef_idx == 0:
                ax[skill_idx, fixef_idx].set_ylabel(skill)
            else:
                ax[skill_idx, fixef_idx].set_ylabel("")
            if skill_idx == 1:
                ax[skill_idx, fixef_idx].set_xlabel(fixed_effect.replace("_", "-").title())

    handles, labels = ax.flat[0].get_legend_handles_labels()

    # stuff the legend at the bottom
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=len(labels),
        frameon=False,
    )

    fig.tight_layout(rect=(0, 0.08, 1, 1))
    savefig(os.path.join(path, "fixed-effects.png"), tight=False)


def plot_age_grid(trace: az.InferenceData, path: str = DEFAULT_OUTPUT_PATH) -> None:
    """ """
    # x axis for ages
    age_grid = np.arange(MIN_AGE, MAX_AGE + 1)

    # init the grid
    fig, ax = plt.subplots(ncols=2, nrows=2, figsize=(10, 8))

    # plot HDIs
    for q in (0.95, 0.9, 0.75):
        f_age_hdi = az.hdi(trace, q, var_names=["f_age"]).f_age.values
        # plot leg aging curve
        ax[0, 0].fill_between(age_grid, *f_age_hdi[:, 0, :].T, color="blue", alpha=0.15)
        ax[0, 1].fill_between(age_grid, *f_age_hdi[:, 1, :].T, color="red", alpha=0.15)

    # plot a 0-intercept and y-label
    for i in [0, 1]:
        ax[0, i].plot(age_grid, np.zeros_like(age_grid), color="grey", linestyle="dashed")
        ax[0, i].set_xlabel("Age")

    # plot the mean aging curve
    f_age_mean = trace.posterior.f_age.mean(("chain", "draw")).values
    ax[0, 0].plot(age_grid, f_age_mean[..., 0], color="black")
    ax[0, 1].plot(age_grid, f_age_mean[..., 1], color="black")

    # set xlabel
    ax[0, 0].set_ylabel("Log-Odds Change")

    # plot param dists themselves
    sns.kdeplot(
        trace.posterior.theta.values[..., 0].flatten(),
        ax=ax[1, 0],
        color="blue",
        fill=True,
        alpha=0.15,
    )
    ax[1, 0].set_xlabel("Theta[leg]")
    sns.kdeplot(
        trace.posterior.theta.values[..., 1].flatten(),
        ax=ax[1, 1],
        color="red",
        fill=True,
        alpha=0.15,
    )
    ax[1, 1].set_xlabel("Theta[acc]")

    # overall titles
    ax[0, 0].set_title("Leg")
    ax[0, 1].set_title("Accuracy")

    savefig(os.path.join(path, "age-grid.png"))


def check_ar1_funnel(trace: az.InferenceData, path: str = DEFAULT_OUTPUT_PATH) -> None:
    """ """
    az.plot_pair(
        trace,
        var_names=["rho", "z_xi_t"],
        divergences=True,
        kind="scatter",
        scatter_kwargs={"alpha": 0.3},
    )
    savefig(os.path.join(path, "funnel-ar1.png"))


def check_hsgp_funnel(
    trace: az.InferenceData, var_names: list[str], path: str = DEFAULT_OUTPUT_PATH
) -> None:
    az.plot_pair(
        trace,
        var_names=var_names,
        divergences=True,
        kind="scatter",
        scatter_kwargs={"alpha": 0.3},
    )
    savefig(os.path.join(path, "funnel-" + "-".join(var_names) + ".png"))


def make_posterior_predictive_distance_calibration_table(
    pp_samples: az.InferenceData,
    data: dict,
    skill: Literal["leg", "acc", "clean", "overall"],
    bucket_yards: int = 5,
) -> pd.DataFrame:
    """Bucket predicted vs. observed success rate by distance for a given skill."""
    # only look at attempts where this skill's outcome was fully obsurved.
    distances = data["distance"] + END_ZONE_PLUS_HOLD_DIST

    if skill == "overall":
        y_true = data["success"]
        pi_hat = (
            np.stack(
                [
                    np.concatenate(pp_samples.posterior_predictive[f"lkhd_{skill_}"].values, axis=0)
                    for skill_ in ("leg", "acc", "clean")
                ]
            )
            .prod(axis=0)
            .T
        )
    else:
        # actual 1/0's
        y_true = data[f"Y_{skill}"]
        # samplewise averages
        pi_hat = np.concatenate(
            pp_samples.posterior_predictive[f"lkhd_{skill}"].values, axis=0
        ).T  # (obs, samples)

    # 5-yard buckets
    dist_bin = distances // bucket_yards
    pp_check_results = []

    # iterate through distances and calculate summary statistics.
    for b in np.unique(dist_bin):

        mask = dist_bin == b
        if skill in ("acc", "leg"):
            mask *= data[f"mask_{skill}"]

        pp_check_results.append(
            (
                b,
                distances[mask].mean(),  # average distance within bucket
                mask.sum(),  # sample size
                pi_hat[mask].mean(0).mean(),  # predicted success rate
                y_true[mask].mean(),  # observed success rate,
                # 95% HDI on the bucket-mean success probability, from the posterior predictive
                az.hdi(pi_hat[mask].mean(0), 0.90)[0],
                az.hdi(pi_hat[mask].mean(0), 0.90)[1],
                # 95% HDI on the bucket-mean success probability, from the posterior predictive
                az.hdi(pi_hat[mask].mean(0), 0.95)[0],
                az.hdi(pi_hat[mask].mean(0), 0.95)[1],
                pi_hat[mask].mean(0).min(),
                pi_hat[mask].mean(0).max(),
            )
        )

    result = pd.DataFrame(
        pp_check_results,
        columns=[
            "dist_bin",
            "distance_mean",
            "n",
            "predicted_rate",
            "observed_rate",
            "predicted_05",
            "predicted_95",
            "predicted_025",
            "predicted_975",
            "predicted_min",
            "predicted_max",
        ],
    )

    return result


def plot_pp_check(ax: plt.Axes, pp_check: pd.DataFrame, title: str, show_legend: bool = False):
    """Plot predicted vs. observed success rate on a single axis."""
    x = pp_check["distance_mean"].values
    n = pp_check["n"].values
    # scale marker size by bucket sample size so bigger buckets = bigger dots
    sizes = n / 15

    # shaded band for the posterior uncertainty on the predicted rate
    ax.fill_between(
        *pp_check[["distance_mean", "predicted_min", "predicted_max"]].values.T,
        color="blue",
        alpha=0.05,
        label="Post. Pred. Range",
    )

    # shaded band for the posterior uncertainty on the predicted rate
    ax.fill_between(
        *pp_check[["distance_mean", "predicted_05", "predicted_95"]].values.T,
        color="blue",
        alpha=0.1,
    )

    # shaded band for the posterior uncertainty on the predicted rate
    ax.fill_between(
        *pp_check[["distance_mean", "predicted_025", "predicted_975"]].values.T,
        color="blue",
        alpha=0.1,
        label="95% Post. Pred. Int.",
    )

    series = [
        ("predicted_rate", "blue", "o", "Predicted Rate"),
        ("observed_rate", "red", "D", "Observed Rate"),
    ]

    for col, color, marker, label in series:
        y = pp_check[col].values
        ax.plot(x, y, color=color, label=label, alpha=0.7)
        # only size/fade the dots for predicted rate; observed rate gets plain solid markers
        ax.scatter(
            x,
            y,
            color=color,
            marker=marker,
            alpha=0.5 if col == "predicted_rate" else 1.0,
        )

    # annotate each observed-rate point with its bucket sample size, offset just above/right
    for xi, yi, ni in zip(x, pp_check["observed_rate"].values, n):
        ax.annotate(
            f"n={int(ni)}",
            (xi, yi),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=7,
            color="black",
            alpha=1.0,
        )

    ax.set_xlabel("Kick Distance")
    ax.set_ylabel(f"Success Rate ({title})")
    if show_legend:
        ax.legend()


def run_pp_check_by_distance(
    pp_samples: az.InferenceData,
    data: dict[str, np.ndarray],
    path: str = DEFAULT_OUTPUT_PATH,
    filename: str = "pp-check-distance.png",
) -> None:
    # build the calibration table for each skill
    pp_checks = {
        skill: make_posterior_predictive_distance_calibration_table(
            pp_samples=pp_samples, data=data, skill=skill
        )
        for skill in ("overall", "clean", "leg", "acc")
    }

    fig, ax = plt.subplots(ncols=2, nrows=2, sharex=True, sharey=True, figsize=(15, 9))

    # leg on the left, accuracy on the right; only show legend once
    plot_pp_check(ax[0, 0], pp_checks["overall"], "Overall")
    plot_pp_check(ax[0, 1], pp_checks["clean"], "Not Blocked")
    plot_pp_check(ax[1, 0], pp_checks["leg"], "Distance")
    plot_pp_check(ax[1, 1], pp_checks["acc"], "Accuracy")

    savefig(os.path.join(path, filename))


def plot_sklearn_calibration_curve(
    y_true: np.ndarray, pi_hat: np.ndarray, filename: Optional[str] = None, **kwargs: dict
) -> None:
    """
    Plot a calibration curve for binary predictions.
    """
    prob_true, prob_pred = calibration_curve(y_true, pi_hat, **kwargs)

    plt.figure(figsize=(6, 6))
    plt.plot(prob_pred, prob_true, marker="o", label="Model")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfectly Calibrated")

    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Fraction of Positives")
    plt.title("Calibration Curve")
    if filename is not None:
        plt.legend()
        plt.grid(True)
        savefig(filename)


def plot_basic_calibration_curve(
    y_true: np.ndarray,
    pi_hat: np.ndarray,
    filename: Optional[str] = None,
    figsize: tuple[float, float] = (7, 7),
) -> None:

    # compile into dataframe
    df = pd.DataFrame({"y_true": y_true, "pi_hat": pi_hat, "n": np.ones_like(y_true, dtype=int)})

    # define bins (akin to `strategy="uniform"`)
    df["bucket"] = ((100 * df["pi_hat"]) // 5) / 100

    # calculate averages by bin
    df = df.groupby("bucket", as_index=False).agg(
        y_true=("y_true", "mean"),
        pi_hat=("pi_hat", "mean"),
        n=("n", "sum"),
    )

    # scale point sizes while keeping them visually manageable
    point_sizes = 40 + 160 * np.sqrt(df["n"] / df["n"].max())

    # plot the calibration curve
    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(
        df["pi_hat"],
        df["y_true"],
        color="seagreen",
        linewidth=2,
        label="Model",
        zorder=2,
    )
    ax.scatter(
        df["pi_hat"],
        df["y_true"],
        s=point_sizes,
        color="seagreen",
        edgecolor="white",
        linewidth=1,
        alpha=0.9,
        zorder=3,
    )

    # annotate sample size next to each point
    for _, row in df.iterrows():
        ax.annotate(
            f"n={int(row['n']):,}",
            xy=(row["pi_hat"], row["y_true"]),
            xytext=(10, 10),
            textcoords="offset points",
            fontsize=8,
            color="dimgray",
        )

    ax.plot(
        [0, 1],
        [0, 1],
        color="black",
        linestyle="--",
        linewidth=1.25,
        alpha=0.7,
        label="Perfect calibration",
        zorder=1,
    )

    ax.set(
        xlabel="Predicted Probability",
        ylabel="Observed Rate",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color="lightgray", linewidth=0.75, alpha=0.5)
    ax.legend(frameon=False)

    fig.tight_layout()

    # save if necessary
    if filename is not None:
        fig.savefig(filename, dpi=300, bbox_inches="tight")
