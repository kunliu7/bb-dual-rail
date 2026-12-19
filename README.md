# BB codes on a dual-rail toric network

Companion code and data for [*Efficient Routing of Quantum LDPC Codes on Programmable 2D Toric Architectures*](https://arxiv.org/abs/2604.18714), [IEEE Quantum Week 2026](https://qce.quantum.ieee.org/2026/qce26-schedule/paper-schedule/), paper 382.

This repository implements layouts and syndrome extraction routing for bivariate bicycle (BB) codes. It includes the numerical inputs for Figs. 8–14, the dual-rail memory circuits, and the archived failure counts.

**Before interpreting Fig. 14**, read [Known issues and reproduction notes](KNOWN_ISSUES.md). The reported 3.06% comes from four cycles of Z memory and a particular normalization. The experimental comparison used a different estimator. The improvement factor has not been independently established under a common protocol.

## Run the Gross code example

Use CPython 3.12 and run the commands from the repository root. The full environment pins the versions used to reconstruct the historical Stim circuits and detector error models (DEMs).

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m paper example
```

The example lays out the [[144,12,12]] Gross code on a torus and routes one syndrome extraction cycle using the selection rule in Fig. 10. The seven rounds contain **72, 144, 144, 144, 144, 144, 72** CNOTs. The modeled duration with erasure detection is **35.3 μs**.

To use the layout and routing library outside this checkout, install it with `python -m pip install -e .` in the same environment. The figure and verification commands use the data in the checkout.

## Reproduce the figures

For plotting alone, install `requirements-plot.txt` in place of the full environment. No decoder or simulation is needed to plot the archived results.

```sh
python -m paper plot --out build/plots
```

Each figure is saved as a PDF and a PNG. Use a new directory for each run. Inside the checkout, generated files go under `build/` or `runs/`.

| Figure | What to inspect | Data and implementation |
| --- | --- | --- |
| 8 | Long-range couplers and their lengths | [Gross ranges](data/fig8-ranges.json) · [Routing](paper/routing.py) |
| 9 | Maximum toric distance and total gate length | [Geometry and timings](data/routing.json) · [Ball layout](qldpc_layout/bb/layouts/ball.py) |
| 10 | Lattice and torus routing schedules | [Lattice parameters](qldpc_layout/data/fig10-bases.json) · [Torus layouts](reference/fig10-torus.json) · [Routers](qldpc_layout/bb/routers/) |
| 11 | Four analytical gate comparisons | [Gate curves](data/fig11-gates.json) · [Equations](paper/hardware.py) |
| 12 | Error contributions with and without detection | [Breakdown](data/fig12-errors.json) · [Dual-rail models](qldpc_layout/thresh_sim/backends.py) |
| 13 | Cavity lifetime and SWAP rate | [Grid and path](data/fig13-scan.json) · [Path calculation](paper/landscape.py) |
| 14 | Four-cycle [[18,4,4]] memory | [Simulation inputs and counts](data/fig14-parameters.csv) · [Circuit builder](qldpc_layout/thresh_sim/perf.py) · [Plot and fit](paper/plots.py) |

The [data guide](data/README.md) explains units, layout choices, task IDs, and the difference between the figure annotations and the parameters used to generate the circuits.

## Verify the archived results

Use the full environment for these commands.

```sh
python -m paper verify --out build/check --replay-decoder
python -m pip install pytest==8.4.1
python -m pytest -q
```

Verification recalculates geometry, schedules, gate models and the hardware scan. It aggregates 4,416 batches and rebuilds the 20 circuits and their DEMs. It checks Sinter task IDs, compares serialized files, and runs noiseless tests. The report and rebuilt circuits go into the new output directory.

The optional `--replay-decoder` check decodes 32 saved shots at each of six points. It also reports whether 512 fixed-seed draws at each point match the saved samples. Exact draws can depend on the CPU and Stim version. These fixtures are separate from the 200,000 historical shots.

## Run independent samples

```sh
python -m paper sample --plan smoke --workers 2 --out runs/smoke
```

The smoke test runs 32 shots at each of six points. To sample all 20 points at 10,000 shots each, explicitly select `--plan full` and a new output directory. The full run can take hours. Pass `--seed` to change the starting seed. The command records its plan, bit-packed samples, predictions, and failure counts separately from the published data. New Monte Carlo counts will vary.

## Acknowledgments

We thank Cody Poole for sharing his layout optimization notebook and Michael A. Perlin for forwarding it to us. We adapted the notebook to search for the lattice layouts used as the baseline in Fig. 10, following the method of [Poole et al.](https://arxiv.org/abs/2404.18809). This repository does not include the original notebook or the scripts we used to run that search.

## Code provenance

Kun Liu wrote the project's own research code by hand. During preparation for public release, OpenAI Codex helped organize the code, write reproduction tools, and identify discrepancies between the implementation, archived simulation records, and manuscript. [Known issues](KNOWN_ISSUES.md) describes the evidence and remaining uncertainties. The release preserves the original numerical conventions.

## Citation and licenses

Please cite the [paper](https://arxiv.org/abs/2604.18714) when using these results. See [CITATION.cff](CITATION.cff) for citation metadata.

The project's original software and documentation are covered by the [MIT License](LICENSE). Original project-generated numerical data are covered by [CC BY 4.0](DATA_LICENSE.md). Third-party materials retain their own terms.
