# Mathematical derivation

## 1. Portfolio parameterization and softmax reparameterization

Suppose a portfolio contains (n) assets. Direct portfolio weights must lie in the simplex

\[
\Delta^{n-1}=\{w\in\mathbb{R}^n:w_k\geq0,\ \mathbf 1^Tw=1\}.
\]

The simplex is a constrained set. To use unconstrained algorithms, introduce (n-1) free variables (z_i\in\mathbb{R}^{n-1}), append a reference logit, and define

\[
w_i(z_i)_k=\frac{\exp(\tilde z_{ik})}{\sum_{\ell=1}^n\exp(\tilde z_{i\ell})},
\qquad \tilde z_i=(z_i,0).
\]

For example, with three assets and (z=(0.8,-0.3)), the full logit vector is ((0.8,-0.3,0)), which produces approximately

\[
w=(0.550,0.167,0.302).
\]

Thus every finite (z) produces a long-only, fully invested portfolio automatically. The optimizer never has to repair negative weights or enforce a budget constraint.

There is one redundancy: (\operatorname{softmax}(\tilde z+c\mathbf 1)=\operatorname{softmax}(\tilde z)). Fixing the final logit to zero removes this additive invariance and leaves exactly (n-1) free variables.

Let (w=\operatorname{softmax}(\tilde z)). The full softmax Jacobian is

\[
\frac{\partial w}{\partial \tilde z}=\operatorname{diag}(w)-ww^T.
\]

Since the final logit is fixed, the code uses the first (n-1) columns:

\[
J(z)=\left[\operatorname{diag}(w)-ww^T\right]_{[:,1:n-1]}.
\]

If (u(w(z))) is a portfolio objective, the chain rule gives

\[
\nabla_z u=J(z)^T\nabla_wu.
\]

This is the gradient supplied to the equilibrium residual. The algorithms operate on (z\in\mathbb R^{n-1}), while the map (z\mapsto w(z)) enforces the portfolio geometry.

## 2. Utility

For player (i\), with private type (\theta_i), define

\[
u_i(w_i,w_j;\theta_i)=\mu_i(\theta_i)^Tw_i-
\frac{\lambda_i}{2}w_i^T\Sigma w_i-
\frac{\gamma_i}{2}w_i^Tw_i-
\eta_iw_i^TQw_j.
\]

The weight-space gradient is

\[
\nabla_{w_i}u_i=\mu_i(\theta_i)-\lambda_i\Sigma w_i-\gamma_iw_i-\eta_iQw_j.
\]

If (J_i=\partial w_i/\partial z_i), then

\[
\nabla_{z_i}u_i=J_i^T\nabla_{w_i}u_i,
\qquad J_i=\left[\operatorname{diag}(w_i)-w_iw_i^T\right]_{[:,1:n-1]}.
\]

## 3. Complete-information baseline

For known types ((\theta_1,\theta_2)), an interior equilibrium satisfies

\[
F(z_1,z_2)=
\begin{bmatrix}
\nabla_{z_1}u_1(w_1(z_1),w_2(z_2);\theta_1)\\
\nabla_{z_2}u_2(w_2(z_2),w_1(z_1);\theta_2)
\end{bmatrix}=0.
\]

The repository solves (F(x)=0) with Newton and Broyden, and minimizes (\phi(x)=\frac12\|F(x)\|^2) with BFGS and trust-region Gauss--Newton.

## 4. Incomplete-information simulation and Bayesian Nash equilibrium

Let (p_{ab}=P(\theta_1=a,\theta_2=b)). Each player uses a type-contingent strategy (s_i(a)=z_i^a). Player 1's conditional first-order condition is

\[
\sum_bP(\theta_2=b\mid\theta_1=a)\nabla_{z_1}u_1(s_1(a),s_2(b);a)=0.
\]

Player 2's condition is analogous:

\[
\sum_aP(\theta_1=a\mid\theta_2=b)\nabla_{z_2}u_2(s_2(b),s_1(a);b)=0.
\]

Stacking these conditions gives a nonlinear system in all type-contingent logits. Its zero is a Bayesian Nash equilibrium under the interior assumption. In the simulation, a solver returns four portfolios when there are two types and two players: (w_1(0),w_1(1),w_2(0),w_2(1)). A simulated round draws ((\theta_1,\theta_2)) from (p_{ab}), reveals each type only to its corresponding player, and uses the associated strategy portfolio.

## 5. Historical parameter estimation

Let (r_t) be the vector of asset returns observed through date (t). With a rolling window of length (W), the historical estimators are

\[
\widehat{\mu}_t=\frac{1}{W}\sum_{\tau=t-W+1}^{t}r_\tau,
\qquad
\widehat{\Sigma}_t=\frac{1}{W-1}\sum_{\tau=t-W+1}^{t}(r_\tau-\widehat{\mu}_t)(r_\tau-\widehat{\mu}_t)^T+\varepsilon I.
\]

The ridge term (arepsilon I) keeps the covariance matrix positive definite enough for numerical linear algebra. The example estimates type-conditioned means from trailing signal labels. A label is bullish when the trailing average market return is nonnegative and defensive otherwise. The fast and slow signals are used to estimate the empirical joint distribution (P(\theta_1,\theta_2)).

All estimates at a rebalancing date use only returns available at that date. This prevents look-ahead bias. The resulting estimates are passed into the Bayesian-Nash game, and the equilibrium residual is solved using the current historical parameter estimates.

## 6. Numerical diagnostics

For each solver report the residual (\|F(x)\|_2), iteration count, initial-point sensitivity, covariance perturbation sensitivity, and out-of-sample performance. A trust-region step uses the ratio

\[
\rho_k=\frac{\phi(x_k)-\phi(x_k+p_k)}{-\nabla\phi(x_k)^Tp_k-\frac12p_k^T B_kp_k},
\]

to accept or reject the step and update the trust-region radius.
