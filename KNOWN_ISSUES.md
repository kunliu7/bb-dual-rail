# Known issues and reproduction notes

These notes describe the original calculations for [Figs. 8–14 of the paper](https://arxiv.org/pdf/2604.18714#page=8). An AI-assisted review during release preparation compared the implementation with the manuscript, the archived task records, and the reconstructed circuits. The checks below establish how the original numbers were obtained. The effect of changing the noise model on logical performance remains unknown.

## Fig. 14 — From failure counts to 3.06%

The experiment used the [[18, 4, 4]] BB code, an ideal initial round of syndrome extraction, four noisy rounds, a final Z readout, and BP+OSD decoding. A shot failed if any of the four logical Z observables was decoded incorrectly.

At the [current hardware point](data/fig14-parameters.csv) without erasure detection, 4,678 of 10,000 shots failed. The original analysis used two distinct factors of four.

| Quantity | Calculation | Result |
| --- | --- | --- |
| Four-cycle block failure probability | 4,678 / 10,000 | 0.4678 |
| Reported block error rate per cycle, $p_L$ | 0.4678 / 4 cycles | 0.11695 |
| Reported rate per logical qubit per cycle, $\epsilon_k$ | $1-(1-p_L)^{1/4}$ for $k=4$ logical qubits | 0.03061494 |

Dividing by the number of cycles is a linear approximation. A single experiment length cannot establish a fitted decay rate. The final transformation also cannot recover the measured error probability of each logical qubit from an aggregate block count.

### Comparison with the experiment

[Wang et al., Fig. 3 and “Decoding and logical error rates”](https://arxiv.org/pdf/2505.09684#page=6) fitted success probabilities over several cycle counts after rejecting runs with detected leakage. They reported 9.15% in Z memory and 8.67% in X memory, averaging to 8.91%. The simulation above used Z memory alone.

The plotting script converted 8.91% to a block rate of about 0.3115 and placed the experimental marker at a fixed horizontal coordinate of 0.021. The ratios of the displayed block rates and per-qubit rates are approximately 2.66 and 2.91, respectively. Neither calculation resolves the different estimators and memory bases. The paper's 2.6× comparison should therefore be read with these limitations in mind.

## Circuit noise

### Measurement errors

The [measurement helper](qldpc_layout/thresh_sim/backends.py) inserted a Pauli Z error with probability 0.00023 before each noisy Z-basis measurement. This also applied to X checks because their final Hadamard preceded the inserted error. A Z error immediately before a Z measurement leaves the outcome unchanged.

For each of the 20 reconstructed circuits, removing these errors at all 90 measured qubit locations produced an identical serialized detector error model (DEM). The intended readout flips were therefore absent. Other faults can still affect measurement outcomes. Estimating the impact of effective readout flips requires new simulations.

### Erasure detection and false positives

The manuscript gives a false-positive probability of 0.0051. The simulation used 0.005. For a two-qubit gate with detection enabled, the circuit added this term separately to the loss probability on each qubit and applied a heralded erasure channel to each. The plotted effective two-qubit error rate included the term only once. The decoder did not explicitly use the erasure flags.

This distinction affects how the plotted error budget relates to the circuit. Treating a false alarm as an erasure also makes a physical assumption about the response to that alarm. Changing the response or the circuit probabilities would require new sampling.

The hardware table lists separate control and target parameters. The historical runs used a common single-qubit error probability of 0.00009 and a common pre-measurement parameter of 0.00023.

## Figures and parameter choices

| Figure | What the reconstruction showed |
| --- | --- |
| 9(b) | Across the eight plotted code sizes, the total length reduction ranges from 14.1% to 38.0%. The value at $n=90$ is 14.1%, below the 18% lower bound stated in the text. |
| 9, 10 and 14 | Fig. 10 timing used the last feasible Ball layout in the search. The geometry in Fig. 9 and the circuits in Fig. 14 used the candidate with the smallest maximum toric distance at the first feasible search radius. For the Gross code, these choices give 35.3 and 32.9 microseconds per cycle, respectively. |
| 11 and 12 | The original Swap-Wait-Swap comparison in Fig. 11 used the full gate time for coupler exposure and fixed residual Pauli terms. Figs. 12–14 used a later model with half the gate time for effective coupler exposure and additional travel-dependent Pauli terms. |
| 13 and 14 | The plots evaluated the two-qubit error model at range 5. The longest scheduled one-way duration in the reconstructed 18-qubit circuit was 3 SWAP time units. At the current hardware point without detection, the same formula gives 1.6246% at 5 and 1.2692% at 3. Re-evaluating this coordinate does not change the observed failure count. |
| 14 | The long-lifetime endpoint was labeled 2.08 ms. The task metadata give 2.06 ms and a SWAP rate of 5.41 per microsecond. The simulation inputs follow the ten paired points from Fig. 13 rounded to two decimal places. |

## Scope of the checks

The two detection settings and ten hardware points account for 200,000 historical shots. Reconstructing all 20 tasks reproduced their Sinter identifiers. These identifiers include the decoder name and do not establish which decoder binary was originally installed.

The release review replayed 3,072 fixed-seed samples from a separate six-point check and redecoded 192 of those samples. It did not repeat the full 200,000-shot campaign. All seven figures matched the local manuscript at 85 dpi in the tested environment. Fig. 12 uses a 200 dpi canvas for layout before PDF export. Rendering can vary with fonts and Matplotlib versions.
