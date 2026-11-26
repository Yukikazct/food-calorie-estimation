"""Freeze the published FPB comparison on the preselected DFood held-role photographs."""
from pathlib import Path

from compare_dfood_external_auto_portions import FPB, OUT as DEVELOPMENT, ROOT, fpb
from prepare_named_rgb_mass import digest, read, write_new

HELD = ROOT / "runs/dfood_set_prediction_heldout_v1"
OUT = ROOT / "runs/dfood_set_prediction_heldout_fpb_v1"


def freeze():
    photos = HELD / "images_only.json"
    if digest(photos) != "e47b0828e77278bcc4ec84b92f8384c657efd0fca652a89cc0df09fce4537f94":
        raise ValueError("Held-role image identities changed")
    crosswalk = DEVELOPMENT / "class_match.json"
    if digest(crosswalk) != read(DEVELOPMENT / "protocol.json")["artifacts_sha256"]["class_match.json"]:
        raise ValueError("Historical ontology changed")
    inputs = read(photos)
    if any(set(r) != {"photo","person","component","meal","path","image_sha256"} for r in inputs):
        raise ValueError("Unexpected input metadata")
    OUT.mkdir(exist_ok=False)
    write_new(OUT / "fpb_inputs.json", inputs)
    write_new(OUT / "class_match.json", read(crosswalk))
    sources = (photos, crosswalk, HELD/"protocol.json", HELD/"without_market_ids.json",
               ROOT/"scripts/compare_dfood_external_auto_portions.py", Path(__file__),
               FPB/"model.safetensors", FPB/"config.json", FPB/"provenance.json")
    write_new(OUT/"protocol.json", {
        "operation": "Run the same published FPB weights, default 640 px geometry, CPU and 300 region cap on each of the 98 fixed raw images. No name, weight, count or localization supplied.",
        "arms":"Compare official FPB and preselected FoodCal set prediction. Both journals must be sealed before scoring. No final-role metric may change the deployed model or either model's rule.",
        "cohorts":"Primary all 98 meals; repeat on the predeclared 69 without historical market-worklist overlap.",
        "metrics":"Primary shared rice/spinach/egg grams incl. misses and extra per true portion, all images including zero-positive. Also report complete vocabulary, class-specific errors and shared true-positive mass MAE (rice separately); aggregate matched absolute grams + missed measured grams + spurious predicted grams. Include TP/FP/FN, all-meal exact count, unknown FPB grams and abstentions. Summarize paired differences (set minus FPB) over person bootstrap 4000 repeats seed 20261126, retaining only replicates with positive denominator. Full-menu comparison has a vocabulary mismatch. No ungrounded calorie conversion for FPB outputs outside the authored menu.",
        "artifacts_sha256":{p:digest(OUT/p) for p in ("fpb_inputs.json","class_match.json")},
        "sources_sha256":{str(p.relative_to(ROOT)):digest(p) for p in sources}
    })


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze","infer"))
    if cli.parse_args().action == "freeze":
        freeze()
    else:
        if any(digest(ROOT/p) != v for p,v in read(OUT/"protocol.json")["sources_sha256"].items()):
            raise ValueError("Final published-comparator protocol changed")
        fpb(OUT, "cpu")
