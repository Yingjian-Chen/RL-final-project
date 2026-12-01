"""Launch a course-report experiment or evaluate a saved policy."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
MODEL_GPUS = {"Qwen2.5-1.5B-Instruct": 2, "Qwen2.5-7B-Instruct": 4}
ESTIMATORS = {
    "concal": "actual_prior",
    "own-mc": "own_mc",
    "fully-pooled": "fully_pooled",
    "single-pass": "single_pass",
}
DATA_PATHS = {"alfworld": "data/verl-agent/text", "webshop": "data/verl-agent/webshop/text"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check-config", "train", "evaluate"))
    parser.add_argument("--benchmark", required=True, choices=DATA_PATHS)
    parser.add_argument("--model", required=True, choices=MODEL_GPUS)
    parser.add_argument("--estimator", choices=ESTIMATORS, default="concal")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--gpus", type=int, help="Defaults to the number used for this model in the report.")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--run-dir", type=Path, help="Output directory for this invocation.")
    parser.add_argument("--checkpoint", type=Path, help="Path to a global_step_N folder for evaluate.")
    parser.add_argument("--dump-every", type=int, default=0, help="Save a rollout snapshot every N updates.")
    parser.add_argument("--dry-run", action="store_true", help="Print the launch plan without importing the training stack.")
    args = parser.parse_args()

    gpus = MODEL_GPUS[args.model] if args.gpus is None else args.gpus
    if gpus < 2 or gpus % 2:
        parser.error("--gpus must be a positive multiple of tensor parallel size 2")
    if not 0 <= args.seed < 2**32 - 1000 or args.dump_every < 0:
        parser.error("--seed must allow a 1000-step validation seed offset, and --dump-every must be nonnegative")
    evaluating = args.command == "evaluate"
    if evaluating != (args.checkpoint is not None):
        parser.error("evaluate requires --checkpoint, which is only used for evaluate")

    model_dir = (args.model_dir or ROOT / "models" / args.model).resolve()
    data_dir = (args.data_dir or ROOT / DATA_PATHS[args.benchmark]).resolve()
    run_name = f"{args.benchmark}-{args.model}-{args.estimator}-seed{args.seed}"
    if evaluating:
        checkpoint = args.checkpoint.resolve()
        if not re.fullmatch(r"global_step_[0-9]+", checkpoint.name):
            parser.error("--checkpoint must name a global_step_N folder")
        run_name = f"eval-{run_name}-{checkpoint.name}"
    run_dir = (args.run_dir or ROOT / "runs" / run_name).resolve()

    launch_env = {
        "PROJECT_ROOT": ROOT.as_posix(),
        "MODEL_DIR": model_dir.as_posix(),
        "DATA_DIR": data_dir.as_posix(),
        "RUN_DIR": run_dir.as_posix(),
        "SEED": str(args.seed),
        "N_GPUS": str(gpus),
        "DUMP_EVERY": str(args.dump_every),
        "SKIP_CONDA_ACTIVATE": "1",
        "PREPARE_VALIDATE_ONLY": "1" if args.command == "check-config" else "0",
        "COURSE_VALIDATION_OVERRIDE": "+trainer.course_validation_log="
        + json.dumps((run_dir / "validation.jsonl").as_posix(), ensure_ascii=False),
        "COURSE_RESUME_OVERRIDE": "",
    }
    overrides = [
        f"algorithm.context_credit.pooling_mode={ESTIMATORS[args.estimator]}",
        "trainer.project_name=concal-course-project",
        f"trainer.experiment_name={run_name}",
    ]
    if evaluating:
        overrides.extend([
            "trainer.val_only=True",
            "trainer.resume_mode=resume_path",
        ])
        launch_env["COURSE_RESUME_OVERRIDE"] = (
            "trainer.resume_from_path=" + json.dumps(checkpoint.as_posix(), ensure_ascii=False)
        )
    launcher = f"run_concal_{args.benchmark}.sh"
    plan = {"launcher": launcher, "environment": launch_env, "overrides": overrides}
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    bash = shutil.which("bash")
    if not bash:
        parser.error("Bash is required to run the training launcher")
    env = os.environ | launch_env
    # Call the launcher with the same Python environment as this CLI.
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    if os.name == "nt":
        env["MSYS2_ARG_CONV_EXCL"] = "*"
    env.pop("COURSE_CONFIG_SNAPSHOT", None)
    if args.command != "check-config":
        if not (model_dir / "config.json").is_file():
            parser.error(f"Missing Hugging Face model config in {model_dir}")
        for split in ("train", "test"):
            if not (data_dir / f"{split}.parquet").is_file():
                parser.error(f"Missing {split}.parquet in {data_dir}")
        if evaluating and not (checkpoint / "actor").is_dir():
            parser.error(f"Missing actor checkpoint in {checkpoint}")
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            parser.error(f"Output directory already exists. Choose a new --run-dir ({run_dir})")
        (run_dir / "launch.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        env["COURSE_CONFIG_SNAPSHOT"] = (run_dir / "config.yaml").as_posix()
        env.setdefault("WANDB_MODE", "offline")
        env.setdefault("WANDB_DIR", run_dir.as_posix())
    return subprocess.run([bash, launcher, *overrides], cwd=ROOT, env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
