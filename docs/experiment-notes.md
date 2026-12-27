# Experiment notes

## Protocol

The benchmark has 16-dimensional Gaussian inputs, seven latent pair-product detectors, noisy binary tasks, and four candidate features. A learner sees 16 earlier tasks, keeps two incumbent features, and chooses one candidate. A common later feature is then added in every branch so the comparison isolates the admission choice.

A small MLP is trained with simulated counterfactual future costs. At test time it sees candidate measurements and history summaries, but not future task identities, labels, or sampling weights. Baselines select by current validation, signed or squared history correlation, a hybrid rule, or random choice. Hindsight is an unavailable upper reference.

The cost is the first support budget in {4, 8, 16, 32, 64} reaching 75% query accuracy; a miss costs 65. This is a retrospective, capped metric. Eight independent policy-training seeds were paired with 64 diagnostic worlds apiece. The predeclared target was at least one fewer label than signed correlation, with a positive paired 95% interval lower bound.

## Pilot and development snapshot

The learned policy beat current-validation selection by 9.925 labels on the development seeds, but was 0.756 labels worse than the best simple control, signed historical correlation. The full-feature learned reference and final selected candidate tied on development data.

Two native search candidates were evaluated. One met the stated implementation rubric; the other tied it and failed the strict-improvement criterion. Optional framework ablations stopped at baseline preflight because the runtime did not provision the GPU. They are not reported as completed experiments.

## Current status and next study

This one-hour pilot did not meet its one-label success threshold. Its large gain over current-task validation was mostly captured by signed history correlation. The strongest next test is a chronological stream with stable and changing relevance, an observable regime cue, and more independent task families. Randomizing historical label signs would test whether the current heuristic relies on the generator's fixed sign convention.
