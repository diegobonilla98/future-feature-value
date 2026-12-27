# Synthetic feature-admission task

A generated CUDA task for studying a single feature-slot decision. `task.md` defines the objective and policy interface; `evaluate.py` contains the data generator, candidate fitting, selector training, and scoring. No external dataset is needed.

The evaluator requires one CUDA device and PyTorch. The original study used PyTorch 2.11.0+cu130 on an NVIDIA GB10. A command for a new run and the scope of the released measurements are in the repository-level [reproduction guide](../REPRODUCE.md).
