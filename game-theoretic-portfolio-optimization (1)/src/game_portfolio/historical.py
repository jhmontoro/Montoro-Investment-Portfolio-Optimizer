"""Historical parameter estimation for the Bayesian portfolio game."""

import numpy as np


def simple_returns(prices: np.ndarray) -> np.ndarray:
    """Convert a positive price matrix to simple one-period returns."""
    prices = np.asarray(prices, dtype=float)
    if prices.ndim != 2 or prices.shape[0] < 2:
        raise ValueError("prices must have shape (time, assets) with at least two rows")
    if np.any(prices <= 0):
        raise ValueError("prices must be strictly positive")
    return prices[1:] / prices[:-1] - 1.0


def rolling_mean_covariance(returns: np.ndarray, window: int, ridge: float = 1e-6):
    """Estimate rolling mean and regularized covariance matrices."""
    returns = np.asarray(returns, dtype=float)
    if returns.ndim != 2 or window < 2 or len(returns) < window:
        raise ValueError("returns must be 2-D and contain at least window rows")
    means, covariances = [], []
    for end in range(window, len(returns) + 1):
        sample = returns[end - window:end]
        means.append(sample.mean(axis=0))
        covariances.append(np.cov(sample, rowvar=False) + ridge * np.eye(sample.shape[1]))
    return np.asarray(means), np.asarray(covariances)


def type_conditioned_means(returns: np.ndarray, labels: np.ndarray, n_types: int = 2,
                           shrinkage: float = 0.25) -> np.ndarray:
    """Estimate expected returns conditional on historical type labels."""
    returns = np.asarray(returns, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if len(returns) != len(labels):
        raise ValueError("returns and labels must have the same length")
    unconditional = returns.mean(axis=0)
    result = np.empty((n_types, returns.shape[1]))
    for typ in range(n_types):
        subset = returns[labels == typ]
        conditional = subset.mean(axis=0) if len(subset) else unconditional
        result[typ] = (1.0 - shrinkage) * conditional + shrinkage * unconditional
    return result


def signal_labels(returns: np.ndarray, lookback: int) -> np.ndarray:
    """Classify periods as defensive (0) or bullish (1) from trailing returns."""
    returns = np.asarray(returns, dtype=float)
    if lookback < 1 or len(returns) < lookback:
        raise ValueError("lookback must be positive and no longer than returns")
    market_return = returns.mean(axis=1)
    labels = np.zeros(len(returns), dtype=int)
    for t in range(lookback - 1, len(returns)):
        labels[t] = int(market_return[t - lookback + 1:t + 1].mean() >= 0.0)
    return labels


def empirical_joint_distribution(labels_a: np.ndarray, labels_b: np.ndarray,
                                 n_types: int = 2, smoothing: float = 1e-3) -> np.ndarray:
    """Estimate a smoothed joint type distribution from historical signals."""
    labels_a = np.asarray(labels_a, dtype=int)
    labels_b = np.asarray(labels_b, dtype=int)
    if len(labels_a) != len(labels_b):
        raise ValueError("signal label arrays must have the same length")
    counts = np.full((n_types, n_types), smoothing, dtype=float)
    for a, b in zip(labels_a, labels_b):
        if 0 <= a < n_types and 0 <= b < n_types:
            counts[a, b] += 1.0
    return counts / counts.sum()
