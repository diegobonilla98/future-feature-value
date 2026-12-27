# Does learning the value of a feature slot pay off?

**Decision, 26 December 2026.** Under stable demand, estimating what recurs was valuable. Training a predictor for that decision saved **0.496 labels** over the best simple rule selected on development data, with a paired 95% interval of **0.038 to 0.954**. This misses the one-label minimum set before the pilot. With reversal, relying on the historical pattern cost 10.59 more labels than the current-task rule. I would keep a simple correlation score as the reference and investigate when past demand stops being predictive.

[Figure as PDF](../analysis/slot-value.pdf) · [Experiment notes](experiment-notes.md) · [Design and theory](../analysis/identification.md) · [Reproduction](../REPRODUCE.md) · [Paired contrasts](../analysis/contrasts.csv) · [Per-run results](../analysis/replicates.csv)

![Independent diagnostics on the learned and simple feature selection rules](../analysis/slot-value.png)

## Test

A learner has one available memory slot, four proposed nonlinear detectors and two incumbent detectors. It has seen 16 earlier tasks. Each proposal is a product of two learned projections. The selected detector persists and an identical later detector is added to every branch. A ridge classifier must then learn unseen mixtures from few examples. Every branch receives matched input tensors, proposal training and future support draws. The choice cannot change later feature training. This isolates a single admission and lets the scorer evaluate every alternative on common data.

The hypothesis was that training a small network on the outcomes of earlier simulated decisions would improve on a fixed rule. The predictor receives eight possible measurements per proposal. It learns to predict the restricted future label cost from all four alternatives in each of 256 training worlds. The training targets average over the generator's true distribution of future tasks in those worlds. That privileged training signal is a favorable assumption. For test worlds the policy sees only history and present features. The evaluator alone uses future outcomes and weights.

The original comparison selects the proposal with greatest validation loss reduction on its own binary label. The strongest development heuristic uses the average signed correlation between detector outputs and old task labels. A second rule averages squared correlations, and a hybrid adds standardized current gain to that squared statistic. A fixed proposal index is the random reference under exchangeable ordering.

For each possible future task, measure accuracy on 512 queries after 4, 8, 16, 32 or 64 labeled examples, averaging over eight nested support draws per budget. Take the first crossing of 75% and charge 65 for a miss. Average over which future task occurs. These are restricted costs per binary task. A miss does not establish how many labels would truly suffice.

## What was selected

The development period used the same 64 worlds for every candidate. A higher search score equals 65 minus restricted cost. The simple signed rule was locked as the primary comparator before the native search.

| Development policy | Cost ↓ | Score ↑ |
|---|---:|---:|
| Current validation | 50.535 | 14.465 |
| Hybrid | 43.160 | 21.840 |
| Squared correlation | 41.089 | 23.911 |
| Initial learned predictor with all features | 40.610 | 24.390 |
| Cycle 1, historical statistics and eigenvalue spread | 40.610 | 24.390 |
| Cycle 2, also use validation gain and accuracy | 40.610 | 24.390 |
| Signed correlation | 39.853 | 25.147 |
| Hindsight minimum using query outcomes | 37.896 | 27.104 |

Two native cycles finished, with two valid evaluated candidates and no interrupted investigation attempts. Cycle 1 passed. Cycle 2 tied and failed both rubrics. Its code implements the intended seven-input mask, but the literal source test asked for a separate variable that violates the single-assignment interface. The independent strict-improvement test also failed. The native result was preserved. The [frozen first candidate](../analysis/winner.py) has width 16, uses 100 AdamW updates and disables the three current-validation statistics. The tie with the [unmodified learned policy](../analysis/reference.py) gives no reason to credit the search with improvement.

## Independent diagnostic

The winner was frozen and replayed on the public evaluator before the diagnostic. All non-resource metrics matched. Eight new seeds trained eight separate predictors per variant, each paired with 64 independent evaluation worlds. No diagnostic outcome informed selection. The pilot and development numbers are excluded. The original diagnostic seed is not disclosed. Paired Student intervals use the eight means and seven degrees of freedom. The 512 worlds do not count as 512 independent predictor fits. These are fresh diagnostic results, without native sealed-evaluation certification.

| Policy | Stable cost | Uniform cost | Reversed cost | Stable miss rate | Stable mean accuracy |
|---|---:|---:|---:|---:|---:|
| Current validation | 50.45 | 50.33 | 50.68 | 74.1% | 70.35% |
| Signed correlation | 36.77 | 51.81 | 61.36 | 46.1% | 73.69% |
| Squared correlation | 36.64 | 51.27 | 60.89 | 47.2% | 73.77% |
| Hybrid | 39.73 | 50.63 | 58.87 | 54.7% | 73.11% |
| Initial learned policy | 36.39 | 51.60 | 61.21 | 45.6% | 73.78% |
| **Selected learned policy** | **36.28** | **51.59** | **61.27** | **45.5%** | **73.82%** |
| Random under exchangeability | 52.92 | 52.63 | 52.61 | 75.1% | 69.38% |
| Hindsight minimum | 34.56 | 49.95 | 34.22 | 43.6% | 74.06% |

Stable weighting assumes the same factor probabilities that generated historical tasks. Uniform weighting removes recurrence information. Reversal uses normalized reciprocal probabilities. Only the weights change. All three regimes score the same decisions on the same panel. Mean accuracy equally weights the five shot counts. The hindsight row selects the lowest observed cost with query access and is optimistically biased. See [all intervals](../analysis/summary.csv).

### What explains the gain?

- **History matters in the favorable regime.** The selected rule saved 14.17 labels [11.80, 16.54] over current validation. Signed correlation alone saved 13.67 of those labels. The restricted cost matched to within 0.0001 on 474 of 512 worlds between signed correlation and the selected policy. The latter won on 28 and lost on 10. Tied costs need not imply identical choices.
- **The incremental gain was small.** Against signed correlation the learned rule improved average accuracy by 0.122 percentage points and reduced the miss fraction by 0.55 percentage points [−0.10, 1.20]. Earlier-task accuracy after refitting heads was 78.20% versus 78.13%. These results satisfy the coverage guard, but the primary effect misses the threshold. Squared correlation was slightly stronger on fresh data and lost only 0.359 labels [0.004, 0.715]. The selected policy saved 0.112 [−0.030, 0.253] over its full-feature reference.
- **The benefit depended on the future resembling the past.** The learned policy cost 1.26 extra labels [0.90, 1.62] versus current validation under uniform weights and 10.59 extra [8.11, 13.07] under reversal. The stable-minus-uniform contrast against current validation was +15.43 [13.19, 17.67]. Against signed correlation it was just +0.29 [−0.04, 0.61]. This is evidence that the large interaction is shared by simple history-based policies.

There is a direct reason for this pattern. If admitting detector a primarily saves d(a) labels on its own future task, the expected saving is approximately p(a)d(a). The signed correlation statistic already estimates a combination of recurrence and detector quality because past mixture coefficients have consistent positive signs. Arbitrary label-sign flips could defeat this shortcut. See the [derivation and cost accounting](../analysis/identification.md).

### Robustness and uncertainty

The primary contrast was positive for six seeds, zero for one and negative for one. Leaving one seed out gives 0.34 to 0.59 labels saved. A post-hoc sign-symmetry sensitivity calculation gives a two-sided tail fraction of 0.0469. The eight seeds give limited precision, and additional comparisons are unadjusted. Under penalties of 96 and 128 per missed target, the same recorded policies save 0.67 and 0.84 labels. At a penalty of 160 the mean reaches 1.02. These are alternative valuations of failure, not measurements above the 64-label limit. See [sensitivity](../analysis/sensitivity.csv).

For a mixture of stable and reversed future demand, holding observations and decisions fixed, the mean advantage over current validation crosses zero at 57.2% reversed weight. The [shift table](../analysis/shift.csv) interpolates fixed risks exactly. It does not test a different input distribution or an adaptive drift detector.

### Scope and next decision

The benchmark creates a situation where recurrence is informative and detectors are identifiable. It tests a constrained choice between learned features with no text or factor annotation at deployment. It does not show semantic learning on images, a decreasing label trajectory through many admissions, or the value of training detectors from scratch for future use. The common later module is computed independently of selection. Replaying all prior examples is expensive. The synthetic training procedure generates 786,432 proxy-future labels for one predictor fit. The small gain over a simple rule may not repay this overhead.

The next distinguishing test is a sequence of recurring and changing regimes with an observable cue available before admission. Compare the signed and squared rules, current validation and a learned switch on chronologically held-out streams. Separately randomize label signs to test whether correlation survives relabeling. Without predictive information about regime changes, no policy can know whether to exploit or invert the same history.

## Evaluation notes

The independent GB10 checks used the original evaluator and pinned PyTorch environment. Native task preparation and the two-cycle investigation completed. Optional framework ablations stopped during baseline preflight because the runtime did not provision the GPU; zero variants ran in that phase. Native posthoc was therefore skipped. The final diagnostic described above was run separately with the frozen policy and fresh seeds. It is not a sealed benchmark evaluation.

Exact per-world diagnostic records, original seed, framework journals, and local runtime logs are not part of this release. The released CSVs preserve the seed-level measurements needed to reproduce the reported summaries and plots.
