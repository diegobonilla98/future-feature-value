# Study protocol

## Research question

Can a small predictor trained on simulated counterfactual outcomes choose a feature that reduces the number of examples needed for a later task, beyond simple historical statistics?

This is a deliberately narrow, one-decision proxy for cumulative learning. It tests future utility of a feature slot; it does not test the original broad claim about semantic primitives or multi-stage representation growth.

## Synthetic environment

Each generated world has 16-dimensional Gaussian inputs, seven latent pair-product detectors, noisy binary labels, and four candidate detectors with differing noise. A learner has two incumbent detectors and one slot for a candidate. It sees 16 previous binary tasks and summary statistics for each candidate. The selected candidate is retained alongside the incumbents and a common later detector. A ridge classifier then learns four possible novel mixtures from 4, 8, 16, 32, or 64 examples.

The primary cost is the first support size reaching 75% query accuracy, with 65 assigned if no measured support size crosses the threshold. This is a capped, retrospective label-cost metric. It is not an online stopping rule.

## Policies and controls

The learned policy is a small MLP trained using simulated counterfactual costs in separate worlds. At decision time, it receives only candidate-level measurements and history summaries. Controls select by current validation gain, mean signed historical correlation, mean squared historical correlation, a hybrid rule, or exchangeable random index. Hindsight chooses the best action using query outcomes and is reported only as an unattainable reference.

The selected learned policy and a full-feature learned reference tied on development data. The signed-correlation heuristic was frozen as the primary comparator before the search. Stable, uniform, and reversed task weights are evaluated on matched diagnostic worlds to probe reliance on recurrence.

## Evaluation and decision rule

The final diagnostic used eight independent policy-training seeds, each paired with 64 newly generated evaluation worlds. We compute uncertainty across the eight seed-level means. The predeclared success bar was at least one fewer label than the signed-correlation comparator with a positive paired 95% confidence interval. The study also tracks missed-threshold rate, accuracy, retention, and distribution-shift sensitivity.

This pilot is exploratory. The success bar and analysis choices are included to make the result auditable, not to imply confirmatory statistical power. See [REPORT.md](REPORT.md) for all measured outcomes and caveats.
