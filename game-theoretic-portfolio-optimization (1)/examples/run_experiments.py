"""Historical-parameter Bayesian-Nash experiment with convergence plots.

Run from the repository root:

    python -m pip install -e ".[dev]"
    PYTHONPATH=src python examples/run_experiments.py

Use --prices-csv for a CSV of adjusted close prices. Without a CSV, a
reproducible synthetic historical sample is used so the workflow runs offline.
"""

import argparse
from pathlib import Path
import numpy as np

from game_portfolio import (
    PortfolioGame, newton, broyden, bfgs, trust_region,
    simple_returns, rolling_mean_covariance, type_conditioned_means,
    signal_labels, empirical_joint_distribution,
)


def synthetic_prices(seed=7, periods=900, assets=4):
    rng = np.random.default_rng(seed)
    base_mu = np.array([0.00035, 0.00025, 0.00015, 0.00010])[:assets]
    factor = rng.normal(0.0, 0.008, size=periods)
    idiosyncratic = rng.normal(0.0, 0.006, size=(periods, assets))
    returns = base_mu + 0.5 * factor[:, None] + idiosyncratic
    return 100.0 * np.exp(np.cumsum(returns, axis=0))


def read_prices(path: str) -> np.ndarray:
    """Read numeric prices from CSV; ignore a nonnumeric first date column."""
    raw = np.genfromtxt(path, delimiter=",", names=True)
    if raw.dtype.names is None:
        raise ValueError("CSV must contain a header row")
    columns = []
    for name in raw.dtype.names:
        try:
            values = np.asarray(raw[name], dtype=float)
        except (TypeError, ValueError):
            continue
        if np.all(np.isfinite(values)):
            columns.append(values)
    if len(columns) < 2:
        raise ValueError("CSV must contain at least two numeric asset columns")
    return np.column_stack(columns)


def make_game(mu_by_type, covariance, joint):
    mu_types = np.stack([mu_by_type, mu_by_type])
    n_assets = covariance.shape[0]
    return PortfolioGame(
        mu_types, covariance,
        risk_aversion=np.array([3.0, 3.0]),
        concentration=np.array([0.05, 0.05]),
        crowding=np.array([0.02, 0.02]),
        interaction=np.eye(n_assets),
        joint_types=joint,
    )


def plot_convergence(results, output_path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, result in results.items():
        ax.semilogy(np.arange(1, len(result.history) + 1), result.history,
                    marker="o", markersize=3, label=name)
    ax.set_xlabel("Iteration")
    ax.set_ylabel(r"Equilibrium residual $\|F(x_k)\|_2$")
    ax.set_title("Bayesian-Nash solver convergence")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def run(prices, window=252, output_path=Path("outputs/convergence.png")):
    returns = simple_returns(prices)
    if len(returns) <= window + 60:
        raise ValueError("historical sample must contain more than window + 60 returns")
    labels_fast = signal_labels(returns, lookback=20)
    labels_slow = signal_labels(returns, lookback=60)
    valid = np.arange(59, len(returns))
    joint = empirical_joint_distribution(labels_fast[valid], labels_slow[valid])
    means, covariances = rolling_mean_covariance(returns, window=window, ridge=1e-6)
    current_covariance = covariances[-1]
    historical_window = returns[-window:]
    historical_labels = labels_fast[-window:]
    mu_by_type = type_conditioned_means(historical_window, historical_labels)
    game = make_game(mu_by_type, current_covariance, joint)

    x0 = np.zeros(2 * game.n_types * game.dimension)
    results = {}
    for solver in (newton, broyden, bfgs, trust_region):
        results[solver.__name__] = solver(game.incomplete_residual, x0, max_iter=500)
        result = results[solver.__name__]
        print(f"{solver.__name__:>14}: converged={result.converged!s:<5} "
              f"iterations={result.iterations:>4} residual={result.residual_norm:.3e}")
    plot_convergence(results, output_path)
    print(f"saved convergence graph to {output_path}")
    print(f"historical estimates used: {len(historical_window)} returns, {game.n_assets} assets")
    print(f"joint type distribution:\n{joint}")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prices-csv", type=str, default=None)
    parser.add_argument("--window", type=int, default=252)
    parser.add_argument("--output", type=Path, default=Path("outputs/convergence.png"))
    args = parser.parse_args()
    prices = read_prices(args.prices_csv) if args.prices_csv else synthetic_prices()
    run(prices, window=args.window, output_path=args.output)


if __name__ == "__main__":
    main()
