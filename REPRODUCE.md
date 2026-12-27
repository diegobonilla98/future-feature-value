# Reproduction

## Inspect the released result

The paired run-level measurements used by the paper are in `analysis/replicates.csv`; summaries, contrasts, and sensitivity tables are alongside them. The summary and paired contrast tables can be regenerated from the committed seed-level measurements, followed by the figure from the summary tables:

```bash
python3 analysis/analyze.py
python3 -m pip install matplotlib
python3 analysis/plot.py
```

The released figure is `analysis/slot-value.png` (also available as PDF). No raw evaluation worlds or hidden diagnostic seed are included.

## Evaluator

`task/evaluate.py` is the synthetic task and scoring implementation. `task/task.md` records its objective and policy interface. It expects Python, PyTorch with CUDA, and one CUDA device; the original diagnostic was run with PyTorch 2.11.0+cu130 on an NVIDIA GB10. Run a policy with:

```bash
python3 task/evaluate.py \
  --program_path task/program_0 \
  --results_dir /tmp/slot-value-results \
  --profile diagnostic \
  --diagnostic_seed SEED
```

The released policy files are declarative inputs to the evaluator. `analysis/winner.py` is the selected learned policy, `analysis/reference.py` is its all-features learned reference, and `task/program_0/src/program.py` is the current-validation baseline. Evaluation is stochastic and GPU-dependent; the command above is a new run, not a reconstruction of the original eight-run diagnostic. The original seed remains undisclosed, and exact original per-world records were not released. The CSVs are the source of truth for reported estimates.

## Scope of reproducibility

The eight independent training seeds and paired 64-world diagnostic batches are summarized at seed level in `analysis/replicates.csv`. Intervals use the eight paired seed means, not 512 worlds treated as independent observations. This release provides enough data to regenerate the summaries and figures, but not to recompute each world-level statistic or certify a sealed benchmark evaluation.
