import os
from typing import List, Literal, Optional, Union

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt

from utils import scale_age

# https://arxiv.org/pdf/2004.11408


def _make_1d_expquad_hsgp(
    x: Union[np.ndarray, pt.TensorVariable],
    m: List[int] = [25],
    c: float = 5.0,
    mu_fn: float = -10.0,
    suffix: str = "",
    # params pertaining to length scale
    ls_dist=pm.InverseGamma,
    ls_dist_kwargs: dict = {"alpha": 3.0, "beta": 1.0, "initval": 1.0},
    ls_eps: float = 1e-3,
    # params pertaining to variance
    tau_dist=pm.HalfNormal,
    tau_dist_kwargs: dict = {"sigma": 5.0, "initval": 1.0},
    tau_eps: float = 1e-3,
) -> pt.TensorVariable:
    """
    Creates Hilbert Space Gaussian Process (HSGP) with exponential quadratic kernel. Fat,

    Parameters
    ----------
    x : Union[np.ndarray, pt.TensorVariable]
        The input data.
    m : List[int]
        The number of basis functions to use in the HSGP approximation.
    c : float
        A scaling factor for the HSGP.
    mu_fn : float
        The prior mean for the HSGP.
    suffix : str
        A suffix to append to the names of the HSGP parameters.

    Returns
    -------
    pt.TensorVariable
        The HSGP approximation.
    """
    ls = ls_eps + ls_dist("ls" + suffix, **ls_dist_kwargs)
    tau = tau_eps + tau_dist("tau" + suffix, **tau_dist_kwargs)

    gp = pm.gp.HSGP(
        m=m,
        c=c,
        mean_func=pm.gp.mean.Constant(mu_fn),
        cov_func=tau * pm.gp.cov.ExpQuad(input_dim=1, ls=ls),
    )
    f = gp.prior("f" + suffix, x[:, None])
    return f


def _make_ar1_pymc(
    n_groups: int, latent_dim: int, timesteps: int, suffix: str = ""
) -> pt.TensorVariable:
    """

    Parameters
    ----------

    Returns
    -------
    """
    rho = pm.Deterministic(
        "rho", 0.98 * pm.Beta("rho_raw" + suffix, 1, 1, shape=(1, latent_dim, 1))
    )

    # Stationary/marginal SD, shared across groups
    sigma_t = pm.HalfNormal(
        "sigma_t" + suffix,
        sigma=0.5,
        shape=(1, latent_dim),
    )

    # Innovation SD implied by the stationary SD
    sigma_innov = pm.Deterministic(
        "sigma_ar_innov" + suffix,
        pt.sqrt(1 - rho[..., 0] ** 2) * sigma_t,
    )

    init = pm.Normal.dist(
        mu=0.0,
        sigma=sigma_t[..., None],
        shape=(n_groups, latent_dim, 1),
    )

    xi_t = pm.AR(
        "xi_t" + suffix,
        rho=rho,
        sigma=sigma_innov,
        init_dist=init,
        constant=False,
        ar_order=1,
        shape=(n_groups, latent_dim, timesteps),
    )

    return xi_t


def _make_ar1(
    n_groups: int,
    latent_dim: int,
    timesteps: int,
    suffix: str = "",
) -> pt.TensorVariable:
    """
    Construct batched stationary AR(1) processes using a non-centered form. Designed
    to be applied over `n_groups` (players), with multiple dimensions (`latent_dim`)
    in the time series.

    Parameters
    ----------
    n_groups : int
        Number of independent groups.
    latent_dim : int
        Number of latent dimensions per group.
    timesteps : int
        Number of time points in each AR(1) process.
    suffix : str, default=""
        Suffix appended to the PyMC variable names.

    Returns
    -------
    pt.TensorVariable
        AR(1) trajectories with shape
        ``(n_groups, latent_dim, timesteps)``.
    """
    if timesteps < 1:
        raise ValueError("timesteps must be at least 1")

    rho = pm.Deterministic(
        "rho" + suffix,
        0.98 * pm.Beta("rho_raw" + suffix, alpha=3, beta=2, shape=(1, latent_dim, 1)),
    )

    # Stationary marginal SD, shared across groups.
    sigma_t = pm.HalfNormal(
        "sigma_t" + suffix,
        sigma=0.5,
        shape=(1, latent_dim),
    )

    rho_ar = rho[..., 0]  # (1, latent_dim)

    # Innovation SD implied by the stationary marginal SD.
    sigma_innov = pm.Deterministic(
        "sigma_ar_innov" + suffix,
        pt.sqrt(1 - rho_ar**2) * sigma_t,
    )

    # Non-centered standard-normal initial states and innovations.
    z_xi_t = pm.Normal(
        "z_xi_t" + suffix,
        mu=0.0,
        sigma=1.0,
        shape=(n_groups, latent_dim, timesteps),
    )

    # Stationary initial state: (n_groups, latent_dim).
    xi_0 = sigma_t * z_xi_t[..., 0]

    # scan iterates over the leading axis:
    # (group, latent, time) -> (time, group, latent).
    z_innov = z_xi_t[..., 1:].dimshuffle(2, 0, 1)

    def ar1_step(
        z_t: pt.TensorVariable,
        xi_tm1: pt.TensorVariable,
        rho_ar: pt.TensorVariable,
        sigma_innov: pt.TensorVariable,
    ) -> pt.TensorVariable:
        return rho_ar * xi_tm1 + sigma_innov * z_t

    # Shape: (timesteps - 1, n_groups, latent_dim).
    xi_after_0, _ = pytensor.scan(
        fn=ar1_step,
        sequences=[z_innov],
        outputs_info=[xi_0],
        non_sequences=[rho_ar, sigma_innov],
        strict=True,
    )

    # Add the initial state and restore group × latent × time order.
    xi_time_first = pt.concatenate(
        [xi_0[None, ...], xi_after_0],
        axis=0,
    )

    xi_t = pm.Deterministic(
        "xi_t" + suffix,
        xi_time_first.dimshuffle(1, 2, 0),
    )

    return xi_t


def instantiate_model(data: dict) -> pm.Model:

    def _unpack(key: str) -> pm.Data:
        """ """
        return pm.Data(key, data[key])

    def pad_right(x: pt.TensorVariable) -> pt.TensorVariable:
        return pt.concatenate([x, pt.zeros(x.shape[0])[..., None]], axis=1)

    #
    # ls_prior_params = {'alpha': np.float64(2.3933903492414133), 'beta': np.float64(0.785695545413491)}

    # Sampling efficacy is somewhat dependent on choice of length scale prior; PyMC has some good advice here
    # https://discourse.pymc.io/t/possible-ways-to-speed-up-spatio-temporal-gp-modeling/13127/5. This
    # more or less implements that, setting a prior such that ls is unlikely to be narrower than the
    # distance between grid points while also not wider than the [-1, 1] grid itself
    ls_prior_params = pm.find_constrained_prior(
        pm.InverseGamma,
        lower=data["distance_grid_resolution"],
        upper=1.5,
        mass=0.95,
        init_guess={"alpha": data["distance_grid_resolution"], "beta": 1.0},
    )

    with pm.Model() as model:

        # extract the distance grid (effectively a constant)
        distance_grid = _unpack("distance_grid")
        age_grid = _unpack("age_grid")
        T, K, A = data["T"], data["K"], data["A"]

        # indices
        distance_idx = _unpack("distance_idx")
        kicker_idx = _unpack("kicker_idx")
        age_idx = _unpack("age_idx")
        timestep = _unpack("timestep")

        age_minus_timestep_offset = data["timestep_offset_lookup"]["age_offset"].values.astype(int)

        Y_clean = _unpack("Y_clean")

        # unpack response variables (and associated masks)
        Y_leg = _unpack("Y_leg")
        mask_leg = _unpack("mask_leg")
        Y_acc = _unpack("Y_acc")
        mask_acc = _unpack("mask_acc")

        # fixed effects / environmental features
        X = _unpack("X")

        # success deterioration curves by kick dimension
        f_dist_clean = _make_1d_expquad_hsgp(
            distance_grid, suffix="_clean", ls_dist_kwargs=ls_prior_params, mu_fn=-10.0
        )
        f_dist_leg = _make_1d_expquad_hsgp(
            distance_grid, suffix="_leg", ls_dist_kwargs=ls_prior_params, mu_fn=-10.0
        )
        f_dist_acc = _make_1d_expquad_hsgp(
            distance_grid, suffix="_acc", ls_dist_kwargs=ls_prior_params, mu_fn=-10.0
        )
        f_dist_grid = pt.stack([f_dist_leg, f_dist_acc, f_dist_clean], axis=-1)

        theta = pm.Normal("theta", 0, 0.5, shape=(data["age_grid"].shape[-1], 2))
        f_age = pm.Deterministic("f_age", age_grid @ theta)

        # time-varying player effects
        xi_t_player = _make_ar1(K, 2, T)  # (K, 2, T)

        # GENERATED QUANTITY
        # (K, 1) + (1, T) = (K, T) ==> (K, T, 1) ==> (K, T, 2)
        ages_for_xi_t = (
            scale_age(age_minus_timestep_offset[:, None] + np.arange(T)[None, :])[..., None] @ theta
        )
        ages_for_xi_t = pt.swapaxes(ages_for_xi_t, 1, 2)

        # fixed effects for: EP / outdoors / grass
        beta = pm.Normal("beta", 0, 1, size=(data["X"].shape[-1], 3))

        # contribution to logit from
        logit_p_effects = (
            pad_right(f_age[age_idx])  # (N, 2)
            + X @ beta
            + pad_right(xi_t_player[kicker_idx, :, timestep])
        )
        # put the entire mean function together
        logit_p_distance = f_dist_grid[distance_idx]
        logit_p = logit_p_effects + logit_p_distance

        # save these for better posterior predictive checks
        # pm.Deterministic("pi_leg", pt.sigmoid(logit_p[mask_leg, 0]))
        # pm.Deterministic("pi_acc", pt.sigmoid(logit_p[mask_acc, 1]))

        # joint bernoullis
        pm.Bernoulli("lkhd_leg", observed=Y_leg[mask_leg], logit_p=logit_p[mask_leg, 0])
        pm.Bernoulli("lkhd_acc", observed=Y_acc[mask_acc], logit_p=logit_p[mask_acc, 1])
        pm.Bernoulli("lkhd_clean", observed=Y_clean, logit_p=logit_p[:, 2])

        approx_offset = pm.Deterministic(
            "approx_offset", pt.mean(logit_p_effects, axis=0, keepdims=True)
        )
        _ = pm.Deterministic(
            "pi_dist_grid",
            pt.concatenate(
                [pt.sigmoid(f_dist_grid), pt.prod(pt.sigmoid(f_dist_grid), axis=1)[:, None]], axis=1
            ),
        )
        _ = pm.Deterministic(
            "pi_dist_grid_adj",
            pt.concatenate(
                [
                    pt.sigmoid(f_dist_grid + approx_offset),
                    pt.prod(pt.sigmoid(f_dist_grid + approx_offset), axis=1)[:, None],
                ],
                axis=1,
            ),
        )
        _ = pm.Deterministic("xi_t_age", xi_t_player + ages_for_xi_t)

    return model
