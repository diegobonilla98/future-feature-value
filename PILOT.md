# Pilot and development snapshot

Before the final diagnostic, a small pilot checked evaluator behavior and a limited development search selected the fixed comparison. The learned policy beat current-validation selection by 9.925 labels on the search seeds, but was 0.756 labels worse than the best simple control, signed historical correlation. The unmodified learned reference and final selected candidate tied on the development score.

The candidate search evaluated two policies. One met the stated implementation rubric; the second tied the first and failed the strict-improvement criterion. Optional framework ablations did not run because their runtime preflight did not provision the GPU. They are not represented as completed experiments.

The pilot was used for debugging and selection, so it is not pooled with the final diagnostic. All reported uncertainty comes from the eight independent diagnostic seeds described in [REPORT.md](REPORT.md). The search and final diagnostic reused the same synthetic task generator; they are independent draws, not independent task families.
