import argparse
import os

import arviz as az
import pandas as pd
import pymc as pm

from constants import DEFAULT_OUTPUT_PATH, LAST_FULL_SEASON, TRAINING_WINDOW
from data.load import load_kick_data
from model.model import instantiate_model
from model.predict import (
    get_kicker_timeseries_summary,
    run_posterior_predictives,
)
from model.preprocess import preprocess_kick_data
from model.val import (
    calculate_empirical_success_rates,
    check_ar1_funnel,
    check_hsgp_funnel,
    plot_age_grid,
    plot_distance_decay,
    plot_fixed_effects,
    plot_trace_diagnostics,
)
from utils import load_pickle, save_pickle


def run_kick_experiment(
    last_train_season: int = LAST_FULL_SEASON,
    run_folder: str = DEFAULT_OUTPUT_PATH,
    use_cache: bool = False,
) -> None:

    run_folder = os.path.join(run_folder, str(last_train_season))
    os.makedirs(run_folder, exist_ok=True)

    # load the data and/or cache it
    fg_data_csv_name = os.path.join(run_folder, "fg_data.csv")
    if use_cache:
        fg_data = pd.read_csv(fg_data_csv_name)
    else:
        fg_data = load_kick_data(max_season=last_train_season)
        fg_data.to_csv(fg_data_csv_name, index=False)

    # partition out non-blocks and calculate empirical success rates
    empirical_kick_rates = calculate_empirical_success_rates(fg_data)

    # preprocess the data for the model
    data = preprocess_kick_data(fg_data)

    # instantiate the model
    model = instantiate_model(data=data)
    with model:
        # draw samples and/or read in cached samples
        trace_pkl_name = os.path.join(run_folder, "trace.pkl")
        if use_cache:
            trace = load_pickle(trace_pkl_name)
        else:
            trace = pm.sample(  # 5K/10K/0.95
                tune=10_000,
                draws=10_000,
                chains=14,
                cores=14,
                nuts_sampler="nutpie",
                target_accept=0.95,
            )
            save_pickle(trace, trace_pkl_name)

    # [CHECK 1]: Param summaries, sorted by least-efficiently-sampled
    param_summary = az.summary(trace).sort_values("ess_bulk")
    param_summary.to_csv(os.path.join(run_folder, "param_summary.csv"))
    print("===================== PARAM SUMMARY =====================")
    print(param_summary.head(10))
    print("=========================================================")

    # [CHECK 2]: basic sampling diagnostics: trace, energy, etc.
    plot_trace_diagnostics(trace, path=run_folder)

    # [CHECK 3]: plot fixed effects
    plot_trace_diagnostics(trace, path=run_folder)

    # [CHECK 4]: plot model components: yard decay curves, aging effects, and environmental
    # (fixed) effects.
    plot_distance_decay(trace, fg_data, empirical_kick_rates=empirical_kick_rates, path=run_folder)
    plot_age_grid(trace, path=run_folder)
    plot_fixed_effects(trace, path=run_folder)

    # quick pass to check for any egregious funnel behavior
    check_ar1_funnel(trace, path=run_folder)
    check_hsgp_funnel(trace, var_names=["tau_leg", "ls_leg"], path=run_folder)
    check_hsgp_funnel(trace, var_names=["tau_acc", "ls_acc"], path=run_folder)

    # [CHECK 5]: various posterior predictive diagnostics
    # in sample PP check
    run_posterior_predictives(
        fg_data_pred=fg_data.copy(),
        data=data,
        trace=trace,
        model=model,
        path=run_folder,
        thin=True,  # thin traces to not blow up memory
    ).to_csv(os.path.join(run_folder, "preds_in_sample.csv"), index=False)

    # if there's OOS data to check, do that too
    if last_train_season < LAST_FULL_SEASON:
        # get next season's data to predict on
        (
            load_kick_data(max_season=last_train_season + 2, training_window=TRAINING_WINDOW + 2)
            .query(f"season >= {last_train_season + 1} & kicker_player_id in {tuple(data['kickers'])}")
            .pipe(run_posterior_predictives, data=data, trace=trace, model=model, path=run_folder)
            .to_csv(os.path.join(run_folder, "preds_out_of_sample.csv"), index=False)
        )

    # [CHECK 6]: save forecasted skills
    get_kicker_timeseries_summary(trace=trace, data=data).to_csv(
        os.path.join(run_folder, "kicker-timeseries.csv"), index=False
    )


def get_args() -> argparse.Namespace:
    """
    Parses command-line arguments for a training run. This includes:
        --last_train_season (int): maximum training season seen by the data.
            Default is `LAST_FULL_SEASON`
        --run_folder (str): folder to save model / model-checking outputs to.
            Default is `DEFAULT_OUTPUT_PATH`
        --use_cache: if provided, this will load and do model-checking / vizzies /
            testing for a previous sampling run (already stored down `run_folder`).
            Best if amending / updating visuals or re-predicting.

    Returns
    -------
    argparse.Namespace
        Parsed args with "last_train_season" (int), "run_folder" (str),
        and "use_cache" (bool).
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--last_train_season", type=int, default=LAST_FULL_SEASON)
    parser.add_argument("--run_folder", type=str, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--use_cache", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = get_args()
    run_kick_experiment(
        last_train_season=args.last_train_season,
        run_folder=args.run_folder,
        use_cache=args.use_cache,
    )
