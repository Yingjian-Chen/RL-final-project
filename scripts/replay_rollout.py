"""Compare continuation estimates on a saved rollout batch, without training."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from context_credit.core import POOLING_MODES, compute_context_return


VISIT_FIELDS = (
    "task_uid", "traj_uid", "step_idx", "anchor_obs", "rewards",
    "env_done", "truncated", "executed_actions",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="A step_N.npz saved with run_experiment.py --dump-every")
    parser.add_argument("--benchmark", required=True, choices=("alfworld", "webshop"))
    args = parser.parse_args()
    max_steps = 50 if args.benchmark == "alfworld" else 15
    with np.load(args.snapshot, allow_pickle=False) as snapshot:
        visits = {field: snapshot[field] for field in VISIT_FIELDS}

    summary = {}
    for mode in POOLING_MODES:
        result = compute_context_return(**visits, max_steps=max_steps, pooling_mode=mode)
        successors = result.next_index[result.next_index >= 0]
        multi_trajectory = result.context_source_count[result.context_id[successors]] > 1
        summary[mode] = {
            "physical_visits": len(result.q),
            "recorded_successors": len(successors),
            "matched_successor_fraction": float(multi_trajectory.mean()) if len(successors) else None,
            "mean_absolute_change_from_own_mc": float(np.abs(result.delta).mean()),
            "action_values": result.q.tolist(),
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
