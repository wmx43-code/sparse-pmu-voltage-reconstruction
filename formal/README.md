# Lean proofs for sparse-PMU voltage reconstruction

The thirteen theorems in `VoltageReconstruction.lean` concern exact real arithmetic. The response operator and the set of evaluated buses are fixed within each error decomposition.

| Manuscript result | Lean declarations | Hypotheses and conclusion |
|---|---|---|
| Proposition 1, representation error | `fixed_rows`, `fitted_rows` | Orthogonal projection, or the least-squares normal equations for the hidden-row response, splits squared error into representation error and coefficient-fit error. |
| Proposition 1, mean and variance | `finite_risk`, `covariance_trace` | For finite weighted outcomes with total mass one and centered prediction deviations, the expected squared error splits into representation, squared bias and variance. The coordinate identity expands the finite variance as the trace of the response times coefficient covariance times the transposed response. Probability weights are nonnegative in this interpretation. |
| Changing the evaluation buses | `changing_rows` | The least squared error of a constant fit to zero and one is one half. Keeping only the zero observation allows an exact fit. |
| Passive-bus current balance | `kcl_residual` | A correction in the kernel of a linear constraint preserves the backbone residual. A backbone that violates balance retains that mismatch. |
| Proposition 2, nested observation rows | `measurement_precision`, `inverse_precision` | An added row block contributes nonnegative energy. For the same right-hand side and fixed symmetric original precision, adding positive semidefinite precision decreases the inverse quadratic form when both systems have solutions. Positive definiteness guarantees unique solutions in the matrix case. |
| Sensor interpolation | `interpolation_error` | An interpolant reproducing the selected basis component acts on the residual as in the manuscript's interpolation identity. |
| Modal update | `modal_minimum`, `modal_energy_sign` | A positive frozen scalar denominator gives the minimizer of its quadratic. The Rayleigh coefficient is invariant under a sign flip of its eigenvector. |
| Temporal whitening and residual gate | `whitening_invariance`, `closed_gate` | A rank-one temporal perturbation preserves the edge operator when the two maps annihilate one another in both orders. A closed gate returns the base prediction. |

The projection normal equations, basis reproduction and whitening null-space conditions appear as explicit premises. The risk result covers finite laws. The Python solver, floating-point conditioning, source localization, and empirical RMSE comparisons have separate numerical evidence.

## Build

Use Lean 4.19.0 and mathlib v4.19.0, as specified by the project files. With Elan installed, run from the repository root:

```sh
cd formal
lake update
lake exe cache get
lake build
lake env lean -DwarningAsError=true VoltageReconstruction.lean
```

The namespace is `VoltageReconstruction`. For an individual dependency audit, append a command such as `#print axioms VoltageReconstruction.finite_risk` to a temporary copy of the source and run the same Lean command on it.
