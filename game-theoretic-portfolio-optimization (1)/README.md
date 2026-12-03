# Incomplete-Information Portfolio Game

A reproducible Math 693A project centered on one incomplete-information portfolio game. Two portfolio managers observe private market types and choose portfolios strategically. The equilibrium concept is a Bayesian Nash equilibrium.

The complete-information equations remain in the source code as a diagnostic baseline, but the main experiment is now:

1. define two private market types, such as bullish and defensive;
2. assign a joint probability distribution to the private types;
3. solve for a type-contingent strategy for each manager;
4. simulate type draws and evaluate the resulting portfolios and payoffs.

The implementation includes Newton, Broyden, BFGS, trust-region Gauss–Newton, and alternating best-response iteration. The model uses a softmax reparameterization so the long-only, fully-invested portfolio constraint is handled while the numerical algorithms operate on unconstrained logits.

## Installation

```bash
python -m pip install -e ".[dev]"
pytest -q
```

## Why softmax reparameterization?

A portfolio with `n` assets must satisfy `w_k >= 0` and `sum(w_k) = 1`. Directly optimizing the weights therefore requires constrained optimization. Instead, the code optimizes unconstrained logits `z` and maps them to portfolio weights:

```text
w_k(z) = exp(z_k) / sum_l exp(z_l)
```

The exponential makes every weight positive, and normalization makes the weights sum to one. The implementation fixes the final logit to zero, so an `n`-asset portfolio uses only `n-1` free variables. This removes the fact that adding the same constant to every logit leaves the portfolio unchanged. The resulting numerical problem is unconstrained in the free logits, which makes it a natural application of Newton, Broyden, BFGS, and trust-region methods.

See `docs/derivation.md` for the Jacobian, an explicit numerical example, and the Bayesian first-order conditions.

## Minimal usage

```python
import numpy as np
from game_portfolio import PortfolioGame, newton, broyden, bfgs, trust_region

mu = np.array([
    [[0.08, 0.10, 0.04], [0.03, 0.01, 0.06]],
    [[0.07, 0.09, 0.05], [0.02, 0.02, 0.07]],
])
cov = np.array([[0.04, 0.01, 0.00], [0.01, 0.05, 0.01], [0.00, 0.01, 0.01]])
game = PortfolioGame(mu, cov, risk_aversion=np.array([3., 3.]), crowding=np.array([.02, .02]))
x0 = np.zeros(2 * game.dimension)
result = trust_region(lambda x: game.complete_residual(x, (0, 0)), x0)
print(result.converged, result.residual_norm)
```

For the main incomplete-information experiment, initialize a vector with shape `(2, n_types, n_assets-1)` and solve `game.incomplete_residual` with any of the four methods.

## Main experiment

Run:

```bash
PYTHONPATH=src python examples/run_experiments.py
```

The script estimates rolling expected returns and a regularized covariance matrix from historical prices, estimates the joint private-type distribution from trailing signals, solves the Bayesian Nash system with all four numerical methods, and writes `outputs/convergence.png`. It accepts a CSV of adjusted close prices:

```bash
PYTHONPATH=src python examples/run_experiments.py --prices-csv data/etf_prices.csv
```

Without a CSV, it uses a reproducible synthetic historical sample so the workflow remains testable offline. The convergence graph plots the equilibrium residual \(\|F(x_k)\|_2\) against solver iteration on a logarithmic y-axis.

## Repository map

- `docs/derivation.md`: formal model, detailed softmax explanation, and Bayesian Nash equilibrium.
- `src/game_portfolio/model.py`: portfolio game and residual functions.
- `src/game_portfolio/historical.py`: rolling historical parameter and type-signal estimators.
- `src/game_portfolio/solvers.py`: numerical methods.
- `tests/`: automated mathematical and solver tests.
- `examples/run_experiments.py`: focused incomplete-information simulation.

Run the demonstration with:

```bash
PYTHONPATH=src python examples/run_experiments.py
```

The model is a research prototype, not investment advice or a production trading system.
