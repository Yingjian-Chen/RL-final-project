"""Select the best of the final three evaluations and summarize completed runs."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev


SUCCESS = "val/success_rate"
WEBSHOP_SCORE = "val/webshop_task_score (not success_rate)"


def select_checkpoint(path, keys, final_steps):
    results = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            step = row["step"]
            if step not in final_steps:
                continue
            if step in results:
                raise ValueError(f"{path} contains duplicate evaluations at step {step}")
            metrics = {key: row["metrics"][key] for key in keys}
            if any(not 0 <= value <= 1 for value in metrics.values()):
                raise ValueError(f"{path} contains a metric outside [0, 1] at step {step}")
            results[step] = metrics
    missing = set(final_steps) - results.keys()
    if missing:
        raise ValueError(f"{path} is missing evaluations at steps {sorted(missing)}")
    # Break ties by selecting the later checkpoint.
    step = max(results, key=lambda step: (results[step][SUCCESS], step))
    return {"log": str(path), "selected_step": step, **results[step]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, choices=("alfworld", "webshop"))
    parser.add_argument("logs", nargs="+", type=Path, help="validation.jsonl from each completed training run")
    args = parser.parse_args()
    if len(args.logs) < 2 or len({p.resolve() for p in args.logs}) != len(args.logs):
        parser.error("Provide at least two distinct run logs to compute sample standard deviation")
    keys = (SUCCESS,) if args.benchmark == "alfworld" else (SUCCESS, WEBSHOP_SCORE)
    try:
        runs = [select_checkpoint(path, keys, (140, 145, 150)) for path in args.logs]
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))

    summary = {}
    for key in keys:
        values = [100 * run[key] for run in runs]
        summary[key] = {"mean": mean(values), "sample_std": stdev(values)}
    print(json.dumps({"benchmark": args.benchmark, "runs": runs, "summary_out_of_100": summary}, indent=2))


if __name__ == "__main__":
    main()
