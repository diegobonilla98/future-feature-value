# Can a learner make future learning easier?

**The idea:** learn a small library of reusable feature directions early, protect it, then teach new concepts by recombining those directions. When recombination cannot explain a new task, add a new direction and make it available to future tasks.

The goal is cumulative learning: each useful concept should make the next related concept cheaper to learn.

## The proposed mechanism

![Diagram of the proposed expandable orthogonal basis](assets/proposed-mechanism.svg)

In the foundation phase, train primitives with an approximate orthogonality constraint and then freeze or protect them. For a new concept, fit sparse coefficients over the stored directions. If the residual stays large, learn a new orthogonal component and consider consolidating it into the library.

Orthogonality is a geometric bias; it does **not** make a direction semantic by itself. The research question is whether this constraint helps produce reusable primitives, and whether future concepts take fewer examples to learn as the library grows.

## What this pilot actually tested

The full architecture above is the research hypothesis, not a result of this repository. This short pilot tested one controlled piece of it: **can a learner use task history to decide which candidate feature to keep for a future task?** It did not train or freeze an orthogonal primitive basis, use images, or test a long sequence of concept acquisitions.

![Flow of the one-slot synthetic feature-selection experiment](assets/pilot-experiment.svg)

The synthetic benchmark offers four noisy nonlinear features and one open slot. A learned selector, trained on simulated counterfactual future costs, is compared with signed and squared history correlation, current validation, and other simple rules. The selected feature is then evaluated on later synthetic tasks by counting the support examples needed to reach 75% accuracy.

## Result: history helps; the learned selector barely adds to it

With stable task relevance, the selected policy saved **0.496 labels** over signed historical correlation (paired 95% CI **[0.038, 0.954]**). That missed the predeclared target of at least one label saved. The learned policy did save 14.17 labels over current-validation selection, but signed correlation captured nearly all of that gain.

When relevance was reversed, the learned policy cost 10.59 more labels than current validation. The apparent benefit depends on future tasks resembling the past.

![Measured label costs, shift sensitivity, and paired comparisons](analysis/slot-value.png)

[Open the figure as PDF](analysis/slot-value.pdf)

| Selector | Stable relevance | Uniform relevance | Reversed relevance |
|---|---:|---:|---:|
| Current validation | 50.45 | 50.33 | 50.68 |
| Signed history correlation | 36.77 | 51.81 | 61.36 |
| Selected learned policy | **36.28** | 51.59 | 61.27 |

Lower is better. A miss at 64 examples is charged 65, so these are restricted synthetic label costs, not real-world labeling time. Uncertainty is computed across eight independent policy-training seeds; each seed has 64 paired diagnostic worlds. See the [results and limitations](docs/results-and-limitations.md) for all comparisons and caveats.

## Why keep this result?

The useful finding is that a direct history statistic explains most of the benefit. The benchmark gives a falsifiable starting point for the larger hypothesis and points to a sharper next experiment: test whether a learned policy can beat simple history rules when relevance changes and an observable cue signals that change.

The results are exploratory, not a state-of-the-art comparison. Only two search candidates were evaluated, optional framework ablations did not run, and the final diagnostic is small. This is not evidence that orthogonal semantic bases work; they remain to be tested.

## Related work

Historical utility has been used to manage continually learned components, as in [Continual Backprop](https://arxiv.org/abs/2108.06325). [Cetin et al. (ICCV 2023)](https://openaccess.thecvf.com/content/ICCV2023/papers/Cetin_A_Simple_Recipe_to_Meta-Learn_Forward_and_Backward_Transfer_ICCV_2023_paper.pdf) meta-learn forward and backward transfer. [Lifelong Learning of Compositional Structures](https://arxiv.org/abs/2007.07732) is closer to the broader motivation of accumulating reusable structure. This pilot asks a narrower question about one feature-admission choice and does not establish novelty over those directions.

## Repository map

- [`PAPER.md`](PAPER.md) — concise manuscript-style account.
- [`docs/experiment-notes.md`](docs/experiment-notes.md) — protocol and development snapshot.
- [`docs/results-and-limitations.md`](docs/results-and-limitations.md) — detailed results and interpretation.
- [`REPRODUCE.md`](REPRODUCE.md) — commands and exact reproduction limits.
- [`task/evaluate.py`](task/evaluate.py) — synthetic task generator and evaluator.
- [`analysis/`](analysis/) — policy variants, paired CSV tables, and result figure.

MIT licensed. See [`LICENSE`](LICENSE).
