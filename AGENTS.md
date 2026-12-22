# Agent instructions

## Local environment

- Install with `uv sync`. Do not run `uv sync --all-groups` or `uv sync --group baselines`
  locally: the `baselines` group installs SDV, which pulls in PyTorch and the CUDA
  libraries (about 4.5 GB).
- Run tests locally with `uv run pytest`. The suite does not need SDV.
- Do not add SDV or PyTorch to the main dependencies or the `dev` group.

## SDV work runs on Kaggle

Anything that needs the `sdv_gaussian_copula` baseline runs on Kaggle, never locally:

- `benchmark.py` (the `empirical` and `all` stages)
- `analysis/p0_utility_benchmark.py`
- `analysis/adult_calibration.py`
- `analysis/adult_f1_gap.py`

Running these without SDV skips or fails that baseline without stopping, and can
overwrite the committed files in `results/` with incomplete ones.

In a Kaggle notebook with Internet on (no GPU needed). `uv` supplies Python 3.13 and the
locked package versions, whatever Python the Kaggle image has:

```
!pip install -q uv
!git clone https://github.com/attabeezy/agentdataset.git /tmp/agentdataset
%cd /tmp/agentdataset
!uv sync --no-dev --group baselines
!uv run --no-sync python -c "import benchmark; assert benchmark._SDV_AVAILABLE"
!uv run --no-sync python -m analysis.p0_utility_benchmark --seeds 30
!cp -r results /kaggle/working/
```

- The clone only has pushed commits. Use `git clone -b BRANCH` for a branch.
- Stop if the `_SDV_AVAILABLE` check fails.
- `benchmark.py` and `analysis/adult_f1_gap.py` call a model. Supply `OPENROUTER_API_KEY`
  through Kaggle Secrets as an environment variable; never write it in the notebook.
- Before copying results back, check that they contain `sdv_gaussian_copula` rows with
  values, not `run_failure` rows.
