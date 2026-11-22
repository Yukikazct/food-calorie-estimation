"""Run the fixed clean-manifest revalidation for seeds 42/43/44 on MPS.

The reviewed duplicate CSV removes five train images that have a test or
validation counterpart.  This script keeps the original deployment untouched,
runs the same three predeclared controls for each seed, and refuses to reuse an
incomplete suite directory.
"""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(".venv-sitting-posture/bin/python")
BASE_CONFIG = Path("configs/clean_v1.json")
SUITE = Path("scripts/run_food_experiments.py")
SEEDS = (42, 43, 44)
CONDITIONS = [["A_frozen", "frozen", False], ["B_last_block", "last_block", False],
              ["C_last_block_color", "last_block", True]]
OUTPUT = Path("runs/food10_clean_v1")
LOG = OUTPUT / "revalidation.log"


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def config_for_seed(base, seed):
    config = deepcopy(base)
    config["training"]["seed"] = seed
    return config


def fixed_plan():
    require(Path(sys.prefix).resolve() == (ROOT / ".venv-sitting-posture").resolve(),
            "Use .venv-sitting-posture/bin/python for this fixed experiment")
    import torch
    import torchvision
    require(torch.backends.mps.is_available(), "Apple MPS is required; CPU fallback is not permitted")
    require(sys.version_info[:3] == (3, 12, 2), "The fixed experiment requires Python 3.12.2")
    require(torch.__version__.split("+")[0] == "2.8.0" and torchvision.__version__.split("+")[0] == "0.23.0",
            "The fixed experiment requires PyTorch 2.8.0 / torchvision 0.23.0")
    config = read(BASE_CONFIG)
    require(config["training"]["seed"] == 42 and config["data"]["seed"] == 42,
            "The clean base config must use seed 42")
    manifest = Path(config["data"]["manifest"])
    reviewed = Path("data/processed/reviewed_duplicates_food101_10_v1.csv")
    preparation = manifest.parent / "preparation.json"
    for path in (manifest, reviewed, preparation, BASE_CONFIG, SUITE):
        require(path.is_file(), f"Missing required input: {path}")
    prepared = read(preparation)
    require(prepared["counts"] == {"train": 5995, "val": 1500, "test": 2500},
            "The clean manifest counts are not the expected 5995/1500/2500")
    require(prepared["manifest_sha256"] == sha(manifest), "Clean manifest hash does not match preparation.json")
    require(len(prepared.get("reviewed_duplicates", {}).get("excluded", [])) == 5,
            "Expected exactly five reviewed duplicate exclusions")

    configs = {str(seed): config_for_seed(config, seed) for seed in SEEDS}
    preserved = [manifest, reviewed, preparation, BASE_CONFIG, SUITE,
                 Path("foodcal/model.py"), Path("foodcal/training.py"), Path("foodcal/metrics.py"),
                 Path("models/food10/best.pt"), Path("models/food10/best.json")]
    preserved = [path for path in preserved if path.exists()]
    return {
        "schema_version": 1,
        "purpose": "Course revalidation after removing five cross-split near-duplicate training images",
        "seeds_in_order": list(SEEDS),
        "only_changed_setting_across_seeds": "training.seed",
        "data_split_seed": 42,
        "conditions": CONDITIONS,
        "base_config": str(BASE_CONFIG),
        "configs": configs,
        "manifest": str(manifest),
        "manifest_sha256": sha(manifest),
        "preparation": str(preparation),
        "preparation_sha256": sha(preparation),
        "reviewed_duplicates": str(reviewed),
        "reviewed_duplicates_sha256": sha(reviewed),
        "device": "mps",
        "environment": {"python": "3.12.2", "torch": torch.__version__,
                        "torchvision": torchvision.__version__, "interpreter": str(PYTHON)},
        "selection_policy": "Within each seed, select the control with highest validation Macro-F1 before test.",
        "test_policy": "Evaluate all three fixed controls once; no test-based tuning or seed selection.",
        "deployment": {"enabled": False, "preserved": {str(path): sha(path) for path in preserved}},
        "outputs": {str(seed): str(OUTPUT / f"seed{seed}") for seed in SEEDS},
        "log": str(LOG),
        "scope": "Three fixed training seeds on one clean split; repeat results are descriptive",
    }


def guard(plan):
    for path, digest in plan["deployment"]["preserved"].items():
        require(Path(path).is_file(), f"A preserved artifact is missing: {path}")
        require(sha(path) == digest, f"A preserved artifact changed: {path}")


def suite_state(seed, plan):
    output = Path(plan["outputs"][str(seed)])
    status_path = output / "status.json"
    if not status_path.is_file():
        return None
    status = read(status_path)
    if status.get("state") != "completed" or status.get("deployed") is not False:
        raise ValueError(f"Seed {seed} has a non-completed suite at {output}; inspect it before retrying")
    selection = read(output / "selection.json")
    protocol = read(output / "suite_protocol.json")
    comparison = read(output / "comparison.json")
    require(protocol["manifest_sha256"] == plan["manifest_sha256"], f"Seed {seed} used a different manifest")
    require(protocol["config"] == plan["configs"][str(seed)], f"Seed {seed} used a different config")
    require(selection["test_used_for_selection"] is False, f"Seed {seed} selection used test")
    require(len(comparison["results"]) == 3, f"Seed {seed} does not contain three results")
    return status


def run_seed(seed, plan, log):
    output = Path(plan["outputs"][str(seed)])
    config_path = OUTPUT / f"config_seed{seed}.json"
    save(config_path, plan["configs"][str(seed)])
    if output.exists():
        raise ValueError(f"Incomplete output preserved at {output}; use a new run directory")
    command = [str(PYTHON), "-u", str(SUITE), "--config", str(config_path),
               "--output", str(output), "--device", "mps", "--no-deploy"]
    event = {"event": "starting_seed", "seed": seed, "updated_utc": now(), "command": command}
    print(json.dumps(event), file=log, flush=True)
    child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    status = {"state": "running", "updated_utc": now(), "pid": os.getpid(), "child_pid": child.pid,
              "active_seed": seed, "completed_seeds": [s for s in SEEDS if s < seed],
              "deployment_preserved": True, "log": str(LOG)}
    save(OUTPUT / "status.json", status)
    print(json.dumps(status, ensure_ascii=False), flush=True)
    return_code = child.wait()
    require(return_code == 0, f"Seed {seed} suite exited with status {return_code}; artifacts preserved")
    return suite_state(seed, plan)


def aggregate(plan):
    rows = []
    for seed in SEEDS:
        output = Path(plan["outputs"][str(seed)])
        comparison = read(output / "comparison.json")
        for result in comparison["results"]:
            rows.append({"seed": seed, **result})
    save(OUTPUT / "aggregate.json", {"manifest_sha256": plan["manifest_sha256"],
                                     "conditions": CONDITIONS, "rows": rows})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda signum, _frame: (_ for _ in ()).throw(KeyboardInterrupt(signum)))
    with (OUTPUT / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("The clean revalidation is already running")
        plan_path = OUTPUT / "fixed_plan.json"
        try:
            plan = fixed_plan()
            if plan_path.exists():
                existing = read(plan_path)
                require({k: v for k, v in existing.items() if k != "created_utc"} == plan,
                        "The frozen clean plan has changed; inspect preserved runs before proceeding")
                plan = existing
            else:
                plan["created_utc"] = now()
                save(plan_path, plan)
            for seed in SEEDS:
                config_path = OUTPUT / f"config_seed{seed}.json"
                if config_path.exists():
                    require(read(config_path) == plan["configs"][str(seed)], "Saved config changed")
                else:
                    save(config_path, plan["configs"][str(seed)])
            guard(plan)
            if args.prepare_only:
                save(OUTPUT / "status.json", {"state": "planned", "updated_utc": now(), "seeds": list(SEEDS),
                                              "completed_seeds": [], "plan": str(plan_path)})
                print(f"Clean plan verified: {plan_path}", flush=True)
                return
            completed = []
            with LOG.open("a", encoding="utf-8", buffering=1) as log:
                for seed in SEEDS:
                    guard(plan)
                    print(json.dumps({"event": "checking_seed", "seed": seed, "updated_utc": now()}),
                          file=log, flush=True)
                    state = suite_state(seed, plan) if (Path(plan["outputs"][str(seed)]) / "status.json").exists() else None
                    if state is None:
                        state = run_seed(seed, plan, log)
                    completed.append(seed)
                    row = read(Path(plan["outputs"][str(seed)]) / "comparison.json")
                    print(json.dumps({"event": "completed_seed", "seed": seed, "updated_utc": now(),
                                      "selection": row["selection"], "results": row["results"]},
                                     ensure_ascii=False), file=log, flush=True)
                    save(OUTPUT / "status.json", {"state": "running", "updated_utc": now(),
                                                  "completed_seeds": completed, "seeds": list(SEEDS),
                                                  "deployment_preserved": True, "log": str(LOG)})
                rows = aggregate(plan)
                save(OUTPUT / "status.json", {"state": "completed", "updated_utc": now(),
                                              "completed_seeds": completed, "seeds": list(SEEDS),
                                              "deployment_preserved": True, "aggregate": str(OUTPUT / "aggregate.json"),
                                              "log": str(LOG), "plan": str(plan_path)})
                print(json.dumps({"state": "completed", "rows": len(rows), "deployment_preserved": True},
                                 ensure_ascii=False), flush=True)
        except BaseException as exc:
            save(OUTPUT / "status.json", {"state": "failed" if isinstance(exc, Exception) else "interrupted",
                                          "updated_utc": now(), "error_type": type(exc).__name__,
                                          "error": str(exc), "log": str(LOG)})
            raise


if __name__ == "__main__":
    main()
