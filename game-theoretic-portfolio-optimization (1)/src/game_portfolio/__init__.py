"""Game-theoretic portfolio optimization."""

from .model import PortfolioGame, softmax
from .historical import (
    simple_returns,
    rolling_mean_covariance,
    type_conditioned_means,
    signal_labels,
    empirical_joint_distribution,
)
from .solvers import (
    SolverResult,
    newton,
    broyden,
    bfgs,
    trust_region,
    best_response_iteration,
)

__all__ = [
    "PortfolioGame",
    "softmax",
    "simple_returns",
    "rolling_mean_covariance",
    "type_conditioned_means",
    "signal_labels",
    "empirical_joint_distribution",
    "SolverResult",
    "newton",
    "broyden",
    "bfgs",
    "trust_region",
    "best_response_iteration",
]
