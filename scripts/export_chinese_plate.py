"""Package only Chinese plate tasks passing the locked development and held-out checks."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors.torch import save_file

from prepare_chinese_portions import DATASET, ROOT
from prepare_dishseg_pilot import digest_file
from train_chinese_portion_menu import STUDY, chosen, read


def build(study, output):
    deployment = study.parent / "depth"
    verification = read(deployment / "independent_verification.json")
    if verification.get("passed") is not True:
        raise ValueError("Independent recalculation is incomplete")
    for name, expected in verification["source_sha256"].items():
        if name in ("photos.json", "menu.json"):
            path = DATASET / name
        else:
            path = (study if name in ("selected.json", "source_availability.json") else deployment) / name
        if digest_file(path) != expected:
            raise ValueError(f"Verified source changed: {name}")
    lock = read(deployment / "locked.json")
    held = read(deployment / "held_out_metrics.json")
    decision = read(deployment / "decision.json")
    if decision["development_choices"] != lock["tasks"] or decision["lock_sha256"] != digest_file(deployment / "locked.json"):
        raise ValueError("The release decision differs from the preregistered choice")
    total, presence = decision["passed"]["total"], decision["passed"]["presence"]
    portion = lock["tasks"]["portion_scope"] if decision["passed"]["portion"] else None
    source = read(study.parent / "feature_protocol.json")
    if digest_file(ROOT / "foodcal/chinese_portions.py") != source["visual_code"]:
        raise ValueError("Plate image processing changed after feature extraction")
    if digest_file(ROOT / "foodcal/menu_model.py") != read(study / "protocol.json")["head_sha256"]:
        raise ValueError("Regression head changed after fitting")
    config = {"version": 1, "heads": {}, "references": {}, "portion_radii": {}, "validation": {},
              "source":"https://doi.org/10.57760/sciencedb.28012", "study_sha256":digest_file(deployment / "locked.json"),
              "locator_sha256":source["locator"], "corrections":{},
              "menu_sha256":digest_file(ROOT / "data/chinese_portion_menu.json"),
              "extractor_sha256":source["visual_code"], "head_sha256":read(study / "protocol.json")["head_sha256"],
              "held_out":{"photos":held["photos"], "located":held["located"], "participants":held["total"]["patients"]}}
    ck, _ = chosen(study, "portion")
    stats = ck["stats"]
    config["codes"] = [f"dfood_{n:03d}" for n in stats["codes"]]
    for i, code in enumerate(config["codes"]):
        if stats["supported"][i]:
            ref = stats["reference"][i]
            config["references"][code] = {"n":ref["n"], "groups":ref["patients"], "median":stats["medians"][i],
                                            "range":ref["q10_q90"]}
            if portion == "all" or (portion == "selected" and lock["selected_dishes"][i]):
                config["portion_radii"][code] = lock["portion_radius"][i]
    for task, active in (("total",total), ("portion",portion), ("presence",presence)):
        if active:
            ck, head = chosen(study, task)
            path = output / (task + ".safetensors")
            save_file(head.state_dict(), str(path))
            config["heads"][task] = {"encoder":ck["encoder"], "spatial":ck["spatial"], "sha256":digest_file(path)}
            correction = read(deployment / "corrections.json").get(task)
            if correction:
                weights = output / (task + "_correction.json")
                weights.write_text(json.dumps(correction,allow_nan=False)+"\n")
                config["corrections"][task] = {"kind":lock["tasks"][task].split("_")[0], "sha256":digest_file(weights)}
    if config["corrections"]:
        config["correction_sha256"] = read(deployment/"protocol.json")["correction"]
        config["relative_depth_sha256"] = read(deployment/"features.json")["code"]
    if total:
        config["total_radius"] = lock["total_radius"]
        config["validation"]["total"] = {**held["total"], "band":held["empirical_total_band"]["coverage"]}
    if portion:
        result = held["portion"] if portion == "all" else held["selected_portions"]["portion"]
        band = held["band_all_supported" if portion == "all" else "band_selected"]["coverage"]
        config["validation"]["portion"] = {**result, "band":band, "menu_count":len(config["portion_radii"])}
    if presence:
        config["validation"]["presence"] = held["presence"]
    (output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"heads":list(config["heads"]), "portion_menu":len(config["portion_radii"]),
                      "reference_menu":len(config["references"])}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "models/chinese-plate")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new model directory")
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        generated = Path(temporary) / "package"
        generated.mkdir()
        build(STUDY, generated)
        generated.rename(args.output)
