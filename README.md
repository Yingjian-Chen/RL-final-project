# ConCal · RL Final Project

Code and supporting results for the course report on **Continuation Calibration (ConCal)**. ConCal estimates action values from the actual successors in collected rollouts, partially sharing continuation evidence across visits with the same incoming transition. The calibrated values are used to compute local advantages in the GiGPO training pipeline.

## Report materials

| Report item | Repository location |
|---|---|
| ConCal estimator and policy integration | [Estimator](context_credit/core.py), [advantage adapter](context_credit/adapter.py) |
| Training configurations | [ALFWorld](run_concal_alfworld.sh), [WebShop](run_concal_webshop.sh) |
| Training and checkpoint evaluation entry point | [run_experiment.py](scripts/run_experiment.py) |
| Table 1 · Main comparison | [main.csv](results/main.csv) |
| Table 2 · Estimator ablation | [ablation.csv](results/ablation.csv) |
| Figure 3 · Training success curves | [training_curves.pdf](results/training_curves.pdf) |
| Historical ConCal training runs | [ConCal results and W&B log index](https://github.com/Yingjian-Chen/ConCal/blob/79e82ebcc95692e36ae4dc24b083cd5682edbf1d/README.md#3-results) |

The CSVs contain the report's aggregate means and sample standard deviations. ALFWorld and WebShop success are percentages. WebShop task score is the mean product-match score multiplied by 100. The report uses GRPO, GiGPO, and GraphGPO as comparison methods. The training scripts in this repository cover ConCal and the three estimator ablations. The historical log index links the ConCal runs by benchmark and model. Keep the newly generated per-run logs when repeating experiments.

## 1. Set up an environment

Run commands from the repository root on Linux with NVIDIA CUDA. Use separate Conda environments because the two benchmarks use different vLLM stacks. The report used two H100 80 GB GPUs for Qwen2.5-1.5B-Instruct and four for Qwen2.5-7B-Instruct.

### ALFWorld

```bash
conda create -n concal-alfworld python=3.12 -y
conda activate concal-alfworld
pip install vllm==0.11.0 "ray[default]==2.50.0" tensordict==0.10.0 transformers==4.57.3
pip install flash-attn==2.8.3 --no-build-isolation
pip install -r requirements.txt
pip install -e . --no-deps
pip install gymnasium==0.29.1 stable-baselines3==2.6.0 alfworld==0.4.2
export ALFWORLD_DATA="$HOME/.cache/alfworld"
alfworld-download -f
mkdir -p data/verl-agent/text
python examples/data_preprocess/prepare.py --mode text \
  --local_dir ./data/verl-agent --train_data_size 16 --val_data_size 128
```

Set `ALFWORLD_DATA` again when starting a new shell for ALFWorld runs.

### WebShop

```bash
conda create -n concal-webshop python=3.10 -y
conda activate concal-webshop
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pushd agent_system/environments/env_package/webshop/webshop
bash setup.sh -d small
popd
pip install vllm==0.8.4 "ray[default]==2.58.0" tensordict==0.8.3 transformers==4.51.1 typer==0.9.4
pip install flash-attn==2.7.4.post1 --no-build-isolation
pip install -r requirements.txt
pip install -e . --no-deps
mkdir -p data/verl-agent/webshop/text
python examples/data_preprocess/prepare.py --mode text \
  --local_dir ./data/verl-agent/webshop --train_data_size 16 --val_data_size 128
```

The validation parquet contains 128 rows for both benchmarks, matching the report's 128-episode evaluation. The upstream WebShop setup example prepared 256 rows. This trainer iterates through all validation rows in batches of 128, so use the course setup above for new runs under the report protocol.

### Model weights

Download the model for the planned run before starting the offline launchers. To download Qwen2.5-7B-Instruct, replace both occurrences of the model name in the following command.

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen2.5-1.5B-Instruct", local_dir="models/Qwen2.5-1.5B-Instruct")'
```

Use `--model-dir` to point to a compatible local download and `--data-dir` to use an existing directory containing `train.parquet` and `test.parquet`.

## 2. Check, train, and evaluate

The examples use seed 123. Specify an explicit seed for each independent run. The report's aggregation uses three runs per condition.

```bash
python scripts/run_experiment.py check-config --benchmark alfworld \
  --model Qwen2.5-1.5B-Instruct --seed 123

python scripts/run_experiment.py train --benchmark alfworld \
  --model Qwen2.5-1.5B-Instruct --seed 123

python scripts/run_experiment.py train --benchmark webshop \
  --model Qwen2.5-1.5B-Instruct --seed 123 --estimator single-pass
```

`--dry-run` prints the launch plan with the Python standard library alone. `check-config` resolves Hydra and validates the estimator settings without loading a model or starting Ray. The report settings use 150 updates, 16 tasks per update, eight rollouts per task, and interaction limits of 50 for ALFWorld and 15 for WebShop. Evaluation and saving run every five updates.

| `--estimator` | Report variant |
|---|---|
| `concal` | Recursively mixes each visit's own continuation estimate with its matched-pool mean |
| `own-mc` | Uses the same trajectory's discounted return |
| `fully-pooled` | Uses the matched-pool mean at each recursive update |
| `single-pass` | Mixes matched Monte Carlo continuation estimates once at each horizon |

The three course ablation switches implement the estimator definitions in the report. They inherit the same benchmark launch settings and advantage normalization as ConCal.

To evaluate a retained FSDP actor checkpoint, use the same benchmark, model, and GPU count as in training:

```bash
python scripts/run_experiment.py evaluate --benchmark alfworld \
  --model Qwen2.5-1.5B-Instruct --seed 123 \
  --checkpoint runs/alfworld-Qwen2.5-1.5B-Instruct-concal-seed123/checkpoints/global_step_150
```

Each invocation writes to a new directory under `runs/`. It records the launch parameters in `launch.json`, the resolved configuration in `config.yaml`, console output in `train.log`, and full-precision evaluation metrics in `validation.jsonl`. W&B defaults to offline mode. New training runs retain the final three actor checkpoints.

Summarize three completed runs of the same benchmark, model, and estimator. The utility selects the checkpoint with the highest success rate at updates 140, 145, and 150 for each run, breaks ties in favor of the later checkpoint, and reports the mean and sample standard deviation.

```bash
python scripts/summarize_validation.py --benchmark alfworld \
  runs/alfworld-Qwen2.5-1.5B-Instruct-concal-seed{123,456,789}/validation.jsonl
```

## 3. CPU checks and frozen rollouts

Install NumPy, CPU PyTorch, and pytest to run the estimator tests.

```bash
python -m pytest -q tests/context_credit
```

Add `--dump-every 5` to a training command to record rollout snapshots. A snapshot can be replayed with NumPy on a CPU to compare the four estimators on the same recorded visits:

```bash
python scripts/replay_rollout.py --benchmark alfworld path/to/step_000005.npz
```

The replay reports the fraction of recorded successors whose incoming-transition pool contains more than one trajectory, and how much the estimated values change relative to Own-MC. It operates on a fixed rollout and measures changes in action-value estimates.

## Source

The training implementation is based on [ConCal revision `79e82eb`](https://github.com/Yingjian-Chen/ConCal/tree/79e82ebcc95692e36ae4dc24b083cd5682edbf1d), which builds on verl-agent (GiGPO) and verl. The course repository adds experiment selection, the ablation switches, validation logging, and the report materials. See [LICENSE](LICENSE) and [Notice.txt](Notice.txt).
