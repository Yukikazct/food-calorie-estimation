"""Run the fixed seed-43/44 controls sequentially on MPS without redeployment."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodcal.data import file_hash

SEEDS = (43, 44)
CONDITIONS = [["A_frozen", "frozen", False], ["B_last_block", "last_block", False],
              ["C_last_block_color", "last_block", True]]
BASELINE = Path("runs/food10_seed42")
OUTPUT = Path("runs/food10_repeats")
LOG = Path("runs/setup/repeat_food_experiments.log")
PYTHON = Path(".venv-sitting-posture/bin/python")


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fixed_plan():
    require(Path(sys.prefix).resolve() == (ROOT / ".venv-sitting-posture").resolve(),
            "Use .venv-sitting-posture/bin/python for this fixed experiment")
    import torch
    import torchvision
    require(torch.backends.mps.is_available(), "Apple MPS is required; CPU fallback is not permitted")
    require(sys.version_info[:3] == (3, 12, 2), "The fixed experiment requires Python 3.12.2")
    require(torch.__version__.split("+")[0] == "2.8.0" and torchvision.__version__.split("+")[0] == "0.23.0",
            "The fixed experiment requires PyTorch 2.8.0 / torchvision 0.23.0")
    protocol = read(BASELINE / "suite_protocol.json")
    require(read(BASELINE / "status.json")["state"] == "completed", "Seed 42 must be complete first")
    config = protocol["config"]
    require(config["training"]["seed"] == 42 and config["data"]["seed"] == 42, "Unexpected original seeds")
    require(protocol["conditions"] == CONDITIONS, "Original controls differ from the fixed repeat plan")
    require(protocol["device"] == "mps", "Original experiment did not use MPS")
    selection = read(BASELINE / "selection.json")
    require(selection["basis"] == "validation_macro_f1" and selection["test_used_for_selection"] is False,
            "The baseline must have been selected using validation only")
    selected_checkpoint = BASELINE / selection["condition"] / "checkpoint.pt"
    require(file_hash(selected_checkpoint) == selection["checkpoint_sha256"], "Original checkpoint has changed")
    require(file_hash(Path("models/food10/best.pt")) == selection["checkpoint_sha256"], "Deployment is not the original seed-42 choice")
    manifest = Path(config["data"]["manifest"])
    require(file_hash(manifest) == protocol["manifest_sha256"], "Original manifest has changed")
    require(file_hash(Path(config["model"]["pretrained_weights"])) == protocol["pretrained_sha256"], "Initial weights have changed")
    for name, digest in protocol["implementation_sha256"].items():
        require(file_hash(Path("foodcal") / name) == digest, f"Original training implementation changed: {name}")
    preserved = [manifest, Path(config["model"]["pretrained_weights"]),
                 BASELINE / "suite_protocol.json", BASELINE / "selection.json",
                 Path("models/food10/best.pt"), Path("models/food10/best.json")]
    preserved += [BASELINE / condition[0] / "checkpoint.pt" for condition in CONDITIONS]
    preserved += [Path("foodcal") / name for name in protocol["implementation_sha256"]]
    preserved += [Path("scripts/run_food_experiments.py"), Path("scripts/repeat_food_experiments.py")]
    configs = {}
    for seed in SEEDS:
        item = deepcopy(config)
        item["training"]["seed"] = seed
        configs[str(seed)] = item
    return {
        "schema_version": 1,
        "baseline_seed": 42,
        "repeat_seeds_in_order": list(SEEDS),
        "only_changed_setting": "training.seed",
        "data_split_seed": 42,
        "manifest": str(manifest),
        "manifest_sha256": protocol["manifest_sha256"],
        "conditions": CONDITIONS,
        "configs": configs,
        "device": "mps",
        "environment": {"python": "3.12.2", "torch": torch.__version__, "torchvision": torchvision.__version__,
                        "interpreter": str(PYTHON)},
        "original_seed42_selection": {"condition": selection["condition"], "checkpoint": str(selected_checkpoint),
                                      "checkpoint_sha256": selection["checkpoint_sha256"]},
        "original_suite_implementation_sha256": protocol["suite_implementation_sha256"],
        "suite_implementation_change": "Added --no-deploy; original seed42 artifacts are not rerun or rewritten",
        "deployment": {"enabled": False, "preserve": ["models/food10/best.pt", "models/food10/best.json"]},
        "selection_policy": "Each fixed suite selects using validation Macro-F1 before test evaluation",
        "test_policy": "Evaluate all predeclared conditions once; no test-based tuning, seed selection or deployment changes",
        "scope": "Three fixed training seeds 42/43/44 with a single unchanged data split; repeat results are descriptive",
        "outputs": {str(seed): f"runs/food10_seed{seed}" for seed in SEEDS},
        "log": str(LOG),
        "preserved_artifacts_sha256": {str(path): file_hash(path) for path in preserved},
    }


def guard(plan):
    for path, digest in plan["preserved_artifacts_sha256"].items():
        require(file_hash(Path(path)) == digest, f"A fixed artifact changed: {path}")


def interrupt(signum, _frame):
    raise KeyboardInterrupt(f"Received signal {signum}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true", help="Freeze and verify the repeat plan without starting training")
    args = parser.parse_args()
    os.chdir(ROOT)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, interrupt)
    with (OUTPUT / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("The fixed repeat plan is already running")
        completed = []
        child = None
        active_seed = None
        plan_path = OUTPUT / "fixed_plan.json"
        try:
            plan = fixed_plan()
            if plan_path.exists():
                existing = read(plan_path)
                require({k: v for k, v in existing.items() if k != "created_utc"} == plan,
                        "The frozen repeat plan has changed; preserved runs must be inspected before proceeding")
                plan = existing
            else:
                plan["created_utc"] = now()
                save(plan_path, plan)
            for seed in SEEDS:
                config_path = OUTPUT / f"config_seed{seed}.json"
                if config_path.exists():
                    require(read(config_path) == plan["configs"][str(seed)], "Saved repeat configuration changed")
                else:
                    save(config_path, plan["configs"][str(seed)])
            guard(plan)
            if args.prepare_only:
                save(OUTPUT / "status.json", {"state": "planned", "updated_utc": now(), "pid": os.getpid(),
                     "seeds": list(SEEDS), "completed_seeds": [], "plan": str(plan_path)})
                print(f"Fixed plan verified: {plan_path}", flush=True)
                return
            with LOG.open("a", encoding="utf-8", buffering=1) as log:
                for seed in SEEDS:
                    active_seed = seed
                    guard(plan)
                    config_path = OUTPUT / f"config_seed{seed}.json"
                    require(read(config_path) == plan["configs"][str(seed)], "Saved repeat configuration changed")
                    command = [str(PYTHON), "-u", "scripts/run_food_experiments.py", "--config", str(config_path),
                               "--output", plan["outputs"][str(seed)], "--device", "mps", "--no-deploy"]
                    event = {"event": "starting_seed", "seed": seed, "updated_utc": now(), "command": command}
                    print(json.dumps(event), file=log, flush=True)
                    child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    status = {"state": "running", "updated_utc": now(), "pid": os.getpid(), "child_pid": child.pid,
                              "active_seed": seed, "seeds": list(SEEDS), "completed_seeds": completed,
                              "suite_status": plan["outputs"][str(seed)] + "/status.json", "log": str(LOG),
                              "deployment_preserved": True, "plan": str(plan_path)}
                    save(OUTPUT / "status.json", status)
                    print(json.dumps(status, ensure_ascii=False), flush=True)
                    return_code = child.wait()
                    child = None
                    require(return_code == 0, f"Seed {seed} suite exited with status {return_code}; incomplete artifacts preserved")
                    suite_output = Path(plan["outputs"][str(seed)])
                    suite_status = read(suite_output / "status.json")
                    require(suite_status["state"] == "completed" and suite_status.get("deployed") is False,
                            "Repeat suite did not complete with deployment disabled")
                    guard(plan)
                    completed.append(seed)
                    print(json.dumps({"event": "completed_seed", "seed": seed, "updated_utc": now()}), file=log, flush=True)
                save(OUTPUT / "status.json", {"state": "completed", "updated_utc": now(), "pid": os.getpid(),
                     "seeds": list(SEEDS), "completed_seeds": completed, "deployment_preserved": True,
                     "outputs": plan["outputs"], "log": str(LOG), "plan": str(plan_path)})
                print("Both fixed repeat seeds completed; original deployment preserved.", flush=True)
        except BaseException as exc:
            if child is not None and child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            save(OUTPUT / "status.json", {"state": "failed" if isinstance(exc, Exception) else "interrupted",
                 "updated_utc": now(), "pid": os.getpid(), "active_seed": active_seed, "completed_seeds": completed,
                 "error_type": type(exc).__name__, "error": str(exc), "log": str(LOG)})
            raise


if __name__ == "__main__":
    main()
