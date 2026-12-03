import numpy as np

from game_portfolio import (
    simple_returns, rolling_mean_covariance, type_conditioned_means,
    signal_labels, empirical_joint_distribution,
)


def test_historical_estimators_shapes_and_constraints():
    rng = np.random.default_rng(4)
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.001, 0.01, size=(40, 3)), axis=0))
    returns = simple_returns(prices)
    means, covariances = rolling_mean_covariance(returns, window=10)
    assert means.shape == (30, 3)
    assert covariances.shape == (30, 3, 3)
    assert np.all(np.linalg.eigvalsh(covariances[-1]) > 0)
    labels = signal_labels(returns, lookback=5)
    conditional = type_conditioned_means(returns, labels)
    assert conditional.shape == (2, 3)
    joint = empirical_joint_distribution(labels, labels[::-1])
    assert joint.shape == (2, 2)
    assert np.isclose(joint.sum(), 1.0)
