"""Utils files"""

from typing import Any

import cloudpickle
import matplotlib.pyplot as plt
import numpy as np

from constants import MAX_AGE, MIN_AGE


def savefig(filename: str, tight: bool = True) -> None:
    """
    Saves a matplotlib figure and then clears the plot.

    Parameters
    ----------
    filename : str
        Plot filename, including ".png" suffix.
    tight : bool, default = True
        Boolean to call `plt.tight_layout()` prior to saving.
        Default True.

    Returns
    -------
    """
    if tight:
        plt.tight_layout()
    plt.savefig(filename)
    plt.clf()


def save_pickle(obj: Any, filename: str) -> None:
    """
    Saves an object via cloudpickle.

    Parameters
    ----------
    obj : Any
        The object to be pickled
    filename : str
        The filename, including path, along which
        the object will be saved.

    Returns
    -------
    None
    """
    with open(filename, "wb") as f:
        cloudpickle.dump(obj, f)


def load_pickle(filename: str) -> Any:
    """
    Loads a pickled object saved by `save_pickle()`.

    Parameters
    ----------
    filename : str
        The filename, including path, along which
        the object will be saved.

    Returns
    -------
    Any
        The recovered object.
    """
    with open(filename, "rb") as f:
        return cloudpickle.load(f)


def scale_age(age: np.ndarray, min_age: int = MIN_AGE, max_age: int = MAX_AGE) -> np.ndarray:
    """
    Scales age onto [-1, 1] via a min-max transform.

    Parameters
    ----------
    age : np.ndarray
        Ages to scale.
    min_age : int, default MIN_AGE
        Age mapped to -1.
    max_age : int, default MAX_AGE
        Age mapped to 1.

    Returns
    -------
    np.ndarray
        Ages scaled to [-1, 1].
    """
    return 2 * (age - min_age) / (max_age - min_age) - 1
