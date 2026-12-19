# Data guide

All paths are relative to the repository root. The [known issues](../KNOWN_ISSUES.md) explain which quantities can be compared.

## Geometry and routing

- [BB code definitions](../qldpc_layout/data/BB_codes.csv) use a pipe delimiter. The first columns give the code parameters and the polynomial periods `l,m`. Each entry under A1–A3 and B1–B3 is an exponent pair for a monomial. The distance entries for 360 and 756 are upper bounds. These two additional sizes appear in Figs. 8 and 9.
- [Gross coupler lengths](fig8-ranges.json) exclude nearest neighbors. The histogram begins at five lattice spacings. Legend totals count all lengths greater than one.
- [Routing records](routing.json) contain one row per code size. Fig. 9 uses the maximum toric Manhattan distance and the sum of Euclidean gate lengths. The sum uses planar distances for the fixed design and toric distances for the Ball design. The Ball search minimizes the maximum toric distance among candidates at the first feasible radius.
- Fig. 10 uses the first six rows and selects the last feasible Ball candidate at that radius. The `torus_counts` and `lattice_counts` arrays give CNOTs per round, with cycle durations in microseconds. Fields prefixed with `torus_minimax_` record the other selection rule. The [torus grids](../reference/fig10-torus.json) preserve the labels in row-major order.
- [Lattice parameters](../qldpc_layout/data/fig10-bases.json) give five exponent pairs in the order L1, L2, R1, R2 and LR of [Poole et al.](https://arxiv.org/pdf/2404.18809#page=9). The [reconstruction](../qldpc_layout/tables.py) folds the data sites, finds the smallest feasible distance bound for these fixed parameters, then assigns checks by maximizing the sum of inverse sixth powers of distance. It compares every grid with its SHA-256 digest. The original parameter search is omitted. A tied assignment can depend on the SciPy version.

## Gate and circuit models

All backend times are in microseconds. The scan uses milliseconds for the cavity lifetime and inverse microseconds for the SWAP rate. Probabilities are fractions.

- [Fig. 11](fig11-gates.json) gives durations and effective gate error probabilities at ranges 1 through 11. The earlier Swap-Wait-Swap expressions are limited to the [analytical comparison](../paper/hardware.py).
- [Fig. 12](fig12-errors.json) gives the terms stacked at those same ranges. The later models are used for Figs. 12–14. The detection setting controls the false-positive term and the gate duration.
- [Fig. 13](fig13-scan.json) stores the 50 × 50 grid, descent path, and ten sampled triples of lifetime, SWAP rate and effective error probability. Rows index SWAP rate, columns index lifetime. The samples are sorted by increasing error. Fig. 14 indexes the same pairs from the current device toward longer lifetimes.
- [Fig. 14 inputs](fig14-parameters.csv) are ordered by model and scan index. The suffixes `00` through `09` label the ten paired settings rounded to two decimals. Model `sws_wodetv2` omits erasure detection and `swsv2` includes it. `r_plot` is the historical horizontal-axis range. `r_schedule` is the longest one-way scheduled duration in SWAP time units. Re-evaluating the model at that duration is a diagnostic only.
- [Fig. 14 display parameters](fig14-annotations.json) preserve the original endpoint labels and horizontal extent of the fit. The fit uses the simulated points and a quadratic least-squares model for $\log(p_L/p_{2Q}^2)$. The red cross uses the 8.91% experimental value from [Wang et al.](https://arxiv.org/pdf/2505.09684#page=6) and the historical plotting convention described in the [comparison notes](../KNOWN_ISSUES.md#comparison-with-the-experiment).

## Counts, circuits and decoder fixtures

[Batch counts](batches.csv) come from the archived Sinter checkpoints. Join on `strong_id` or `task_id` with the [20-row summary](fig14-parameters.csv). Shots, errors and discards agree exactly. Batch and summary durations were recorded at different precisions. The `seconds` and `sinter_seconds` columns describe accumulated runtime, not physical gate time.

[Task records](../reference/tasks.json) retain the ordered Sinter metadata, decoder name, hashes, and counts. Each ID corresponds to one [Stim circuit and DEM](../reference/circuits/). The historical worker transfer serialized each circuit through text before DEM generation. The verification code preserves this detail because rounding probabilities changes the identifiers. The [checksums](../reference/SHA256SUMS) cover the data, circuits, task records and diagnostic fixtures.

For each task, the original analysis counted a failure if any of four logical Z observables was decoded incorrectly. The columns `P_block_4Z`, `p_L_paper` and `epsilon_k_paper` follow the [reported normalization](../KNOWN_ISSUES.md). Original individual shots are unavailable here.

[Decoder fixtures](../tests/fixtures/cases.json) come from a separate fixed-seed replay. Each NPZ contains bit-packed detector events, true observables, BP+OSD predictions, and a Boolean failure vector. Load with `numpy.load(path, allow_pickle=False)`. Do not pool them with the original counts.
