"""Resolve a ConCal launch configuration without starting training."""

import argparse
import json
import os
from pathlib import Path
import sys

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from context_credit.adapter import validate_runtime_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("alfworld", "webshop"), required=True)
    args, overrides = parser.parse_known_args()
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        config = compose(config_name="ppo_trainer", overrides=overrides)
    OmegaConf.resolve(config)
    validate_runtime_config(config)
    if snapshot := os.environ.get("COURSE_CONFIG_SNAPSHOT"):
        OmegaConf.save(config, snapshot)
    print(json.dumps({
        "validation": "passed",
        "benchmark": args.benchmark,
        "repo": str(ROOT),
        "seed": config.env.seed,
        "data_seed": config.data.seed,
        "model": config.actor_rollout_ref.model.path,
        "gpus": config.trainer.n_gpus_per_node,
        "pooling_mode": config.algorithm.context_credit.pooling_mode,
        "normalization": config.algorithm.context_credit.local_normalization,
        "gigpo_mode": config.algorithm.gigpo.mode,
        "rollout_group_size": config.env.rollout.n,
        "training_updates": config.trainer.total_training_steps,
        "eval_every": config.trainer.test_freq,
        "validation_batch_size": config.data.val_batch_size,
        "interaction_limit": config.env.max_steps,
        "val_only": config.trainer.val_only,
        "resume_checkpoint": config.trainer.resume_from_path,
        "run_dir": str(Path(config.trainer.default_local_dir).parent),
    }))


if __name__ == "__main__":
    main()
