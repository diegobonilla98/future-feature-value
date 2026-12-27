# Does Learning the Value of a Feature Slot Pay Off?

## Abstract

Continual learners must decide which representations to preserve or acquire, yet a feature that scores well on the current task need not help with future tasks. We study a narrow version of this problem: whether a predictor trained on simulated counterfactual outcomes can choose one of four candidate nonlinear features so that a later task requires fewer labeled examples. In a synthetic benchmark, each candidate is evaluated through its effect on four possible future label mixtures. We compare learned allocation with current-task validation, signed and squared historical correlations, a hybrid rule, and an unavailable hindsight reference. Across eight independent policy-training seeds and paired diagnostic worlds, the learned policy saved 0.496 restricted labels over signed correlation (paired 95% CI [0.038, 0.954]), below a predeclared one-label target. It saved 14.17 labels over current validation under stable task relevance, but this gain was largely shared by the simple history baseline and reversed when future relevance changed. The results provide limited evidence that history can improve one-step feature allocation in this generator, but no evidence that learned counterfactual allocation is better than a strong simple rule. The experiment is a controlled pilot rather than a test of semantic compositional learning.

## 1. Introduction

A learner that accumulates reusable knowledge should make later tasks cheaper to acquire. An operational test of this idea must distinguish future transfer from current-task fit and must charge for the information needed to learn the allocation policy itself. We isolate the first issue in a synthetic setting with one feature slot and an explicit set of possible future tasks.

The question is intentionally modest: when counterfactual future outcomes are available during policy training, does a learned selector improve the label cost of a new task beyond summary statistics of the task history? A positive answer would motivate sequential studies. A negative or inconclusive answer is informative if a simple rule explains the apparent gain.

## 2. Benchmark and methods

Each generated world contains 16-dimensional Gaussian inputs, seven latent pair-product detectors, and noisy binary tasks. The learner observes 16 historical tasks and statistics for four candidate detectors. Two incumbent detectors are fixed. One candidate is selected, then a common later detector is added to every branch. This makes the comparison focus on the admission choice.

A small MLP is trained on simulated counterfactual costs in separate worlds. At deployment it receives candidate-level measurements and history summaries, but no future-task identity, labels, or sampling weights. Baselines select by current validation gain, mean signed history correlation, mean squared correlation, a hybrid of current gain and squared correlation, or a fixed random index. Hindsight selects using query outcomes and is only an optimistic reference.

For each candidate, a ridge classifier is fit to four possible novel task mixtures using 4, 8, 16, 32, or 64 support examples. The outcome is the first support budget at which average query accuracy reaches 75%; a miss is charged 65. The cost is capped and retrospective. Stable weighting matches historical recurrence; uniform weighting removes recurrence information; reversed weighting emphasizes less frequent factors.

The winner and all-feature learned reference tied on development data. Signed correlation was selected as the primary simple comparator before final diagnostics. Eight independent policy-training seeds were evaluated on 64 fresh worlds each. Paired 95% t intervals are computed across the eight seed means, not across the 512 worlds as if independent. The predeclared threshold was at least one fewer label than signed correlation with a positive interval lower bound.

## 3. Results

Under stable task relevance, current-validation selection cost 50.45 labels, signed correlation 36.77, and the selected learned policy 36.28. The paired learned-versus-signed saving was 0.496 labels [0.038, 0.954], below the one-label target. The result is small relative to uncertainty and does not establish a meaningful advantage. Squared correlation cost 36.64 labels, slightly less than the learned policy in this diagnostic.

The learned policy saved 14.17 labels [11.80, 16.54] over current validation under stable weights. Signed correlation accounted for 13.67 of this difference. Under uniform weights the learned selector cost 1.26 extra labels [0.90, 1.62] versus current validation; under reversed weights it cost 10.59 extra [8.11, 13.07]. The strong stable-to-reversed interaction is shared by simple history-based selectors, consistent with reliance on a stationary relationship between past recurrence and future utility.

The learned policy improved mean accuracy over signed correlation by 0.122 percentage points and reduced the miss fraction by 0.55 percentage points [-0.10, 1.20]. The small changes in secondary outcomes do not alter the primary conclusion. Alternative miss penalties change the numeric label savings but do not measure costs beyond the 64-example support budget.

## 4. Interpretation and relation to prior work

Historical utility has already been used to manage components in continual learning; for example, [Continual Backprop](https://arxiv.org/abs/2108.06325) uses utility signals to decide which units to replace. [Cetin et al. (ICCV 2023)](https://openaccess.thecvf.com/content/ICCV2023/papers/Cetin_A_Simple_Recipe_to_Meta-Learn_Forward_and_Backward_Transfer_ICCV_2023_paper.pdf) meta-learn forward and backward transfer. The present pilot combines counterfactual future-task costs with a discrete feature-admission choice, but the result indicates little incremental value over a direct history statistic in this task.

A simple explanation is available. If candidate a reduces label cost mainly on its own future task, expected benefit is approximately recurrence probability times candidate quality. Signed historical correlation can estimate both under this generator's consistent label-sign convention. Thus, the large gain over a current-only rule does not isolate a benefit from learned future composability. Randomly flipping historical task signs is a useful follow-up control.

## 5. Limitations and next experiment

This is one synthetic task family, one decision, four candidates, and a short diagnostic with eight independent seeds. The selector is trained on privileged simulated counterfactual outcomes. Candidate fitting cost and predictor-training cost are not included in the label metric; one learned fit uses 256 simulated worlds and 786,432 proxy-future labels. The benchmark does not test images, semantic abstractions, unseen primitive combinations, long sequences of admissions, or dynamic feature extraction. It is not a comparison with state-of-the-art continual learning systems.

Only two native search candidates were evaluated. Optional framework ablations did not run because their runtime preflight did not provision the GPU. Raw world-level diagnostic records are not included in this release, and the reported final diagnostic is not sealed benchmark evidence. These limits prevent a confirmatory or broad generalization claim.

A focused next study should generate chronological streams with recurring and changing relevance, give the learner a possible observable regime cue, and compare a learned switching policy against signed and squared correlation. A separate randomized-sign condition should test whether the current heuristic relies on an arbitrary generator convention. More task families and preregistered independent streams are needed before extending the result to continual representation learning.

## References

- Dohare, S., Sutton, R. S., and Mahmood, A. R. *Continual Backprop: Stochastic Gradient Descent with Persistent Randomness*. arXiv:2108.06325, 2021.
- Cetin, E. et al. *A Simple Recipe to Meta-Learn Forward and Backward Transfer*. ICCV, 2023.
- Mendez, J. A. and Eaton, E. *Lifelong Learning of Compositional Structures*. arXiv:2007.07732, 2020.

## Reproducibility

See [REPRODUCE.md](REPRODUCE.md) for the evaluator command and the exact boundary between released summary data and unavailable raw diagnostic records. All values and uncertainty intervals are also reported in [analysis/summary.csv](analysis/summary.csv) and [analysis/contrasts.csv](analysis/contrasts.csv).
