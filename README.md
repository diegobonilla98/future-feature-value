# Does learning the value of a feature slot pay off?

**A small continual-learning pilot on whether counterfactual training makes future feature admission more sample-efficient.**

> **Result:** No clear improvement over the best simple history rule. In a synthetic benchmark where future task relevance matched historical recurrence, the learned policy saved **0.496 labels** versus signed historical correlation (paired 95% CI **[0.038, 0.954]**). This was below the predeclared one-label target. It did save 14.17 labels versus current-validation selection, showing that history mattered, but the simple rule captured nearly all of that benefit. Under reversed relevance, history-based selection became costly.

![Results: label cost and sensitivity to task relevance shift](analysis/slot-value.png)

[PDF figure](analysis/slot-value.pdf) · [Paper-style report](PAPER.md) · [Full results](REPORT.md) · [Study protocol](PLAN.md) · [Reproduction](REPRODUCE.md)

## Why this study

The motivating idea was that a learner should acquire reusable representations that make future concepts cheaper to learn. A one-hour pilot cannot establish that broad claim. This repository reports a narrower falsifiable proxy: when a learner has one feature slot, can it use simulated future-task outcomes to choose a feature that reduces the support examples required by subsequent tasks?

The result is useful partly because it is not a win. Historical task statistics already provide a strong signal. The experiment exposes how much a learned allocation policy adds beyond that simple signal, and how brittle the benefit is when task relevance changes.

## Experiment at a glance

- Synthetic Gaussian inputs with latent nonlinear pair-product detectors and noisy binary tasks.
- One admission decision among four candidate features, with two incumbent features and a later shared feature.
- A small MLP trained on counterfactual future costs versus current validation, signed and squared historical correlations, a hybrid rule, random choice, and hindsight reference.
- Four novel task mixtures; support budgets of 4, 8, 16, 32, and 64 examples.
- Primary metric: first support budget to reach 75% query accuracy, with 65 charged for a miss.
- Eight independent policy-training seeds, each paired with 64 diagnostic worlds. Intervals use seed-level paired means.

## Main outcomes

| Policy | Stable cost ↓ | Uniform cost ↓ | Reversed cost ↓ |
|---|---:|---:|---:|
| Current validation | 50.45 | 50.33 | 50.68 |
| Signed correlation | 36.77 | 51.81 | 61.36 |
| Squared correlation | 36.64 | 51.27 | 60.89 |
| Selected learned policy | **36.28** | 51.59 | 61.27 |
| Hindsight minimum¹ | 34.56 | 49.95 | 34.22 |

¹ Hindsight uses query outcomes unavailable when choosing a feature; it is not an achievable policy.

Against signed correlation, the learned policy saved 0.496 labels [0.038, 0.954]. Against current validation it saved 14.17 [11.80, 16.54] under stable demand, but cost 10.59 [8.11, 13.07] extra labels under reversed demand. Cost is a restricted synthetic metric, not wall-clock or real-world labeling expense. See the [complete report](REPORT.md) for miss rates, accuracy, retention, paired contrasts, robustness checks, and caveats.

## Project contents

```text
.
├── PAPER.md                 # concise manuscript-style account
├── REPORT.md                # detailed results and interpretation
├── PLAN.md                  # benchmark and decision protocol
├── REPRODUCE.md             # commands and reproducibility limits
├── task/
│   ├── task.md              # task contract and metric
│   ├── evaluate.py          # synthetic generator and evaluator
│   └── program_0/           # current-validation reference policy
└── analysis/
    ├── winner.py            # selected learned policy
    ├── reference.py         # learned full-feature reference
    ├── replicates.csv       # paired seed-level results
    ├── summary.csv          # means and intervals
    ├── contrasts.csv        # paired contrasts
    ├── sensitivity.csv      # metric sensitivity
    ├── shift.csv            # fixed-risk interpolation under reversal
    └── slot-value.png/.pdf  # figure
```

## Relation to prior work

The closest connection is continual learning that estimates component utility before protecting, replacing, or growing capacity. [Continual Backprop](https://arxiv.org/abs/2108.06325) uses historical utility to manage units. [Cetin et al. (ICCV 2023)](https://openaccess.thecvf.com/content/ICCV2023/papers/Cetin_A_Simple_Recipe_to_Meta-Learn_Forward_and_Backward_Transfer_ICCV_2023_paper.pdf) explicitly meta-learn forward and backward transfer. This pilot instead asks whether counterfactual future label cost improves a single feature-admission decision beyond a history-correlation heuristic.

The broad ambition also relates to [lifelong learning of compositional structures](https://arxiv.org/abs/2007.07732), but this benchmark contains no semantic primitives, hierarchy discovery, visual concepts, or repeated sequence of admissions. It should not be read as evidence for semantic compositional learning. The small, controlled allocation result motivates a next study of regime changes and observable cues, not a claim of state-of-the-art performance.

## Status and limitations

This is an exploratory benchmark study, not a state-of-the-art comparison. The selected model did not meet its success threshold; only two native candidates were evaluated, optional framework ablations did not run, and the final diagnostic contains eight independent seeds. Raw world-level measurements and the diagnostic seed are not released, so summary and figure regeneration is possible but exact original per-world replay is not. Full limits are in [REPRODUCE.md](REPRODUCE.md).

The most promising next test is a chronological stream with stable and changing relevance, an observable regime cue, and enough independent task families to test whether a learned switch beats signed and squared correlation under distribution shift.

## License

MIT. See [LICENSE](LICENSE).
