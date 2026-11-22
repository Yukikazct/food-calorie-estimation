"""Check live single-plate predictions against the chosen model's saved development outputs."""
import argparse
import base64
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.request import Request, urlopen

from fetch_dfood_portion_images import RAW, ROOT
from prepare_dishseg_pilot import digest_file, write_json
from train_chinese_portion_menu import STUDY, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new verification output")
    root = f"http://127.0.0.1:{args.port}"
    with urlopen(root + "/api/info", timeout=15) as response:
        info = json.load(response)
    study = STUDY.parent / "depth"
    config = read(ROOT / "models/chinese-plate/config.json")
    published = info["chinese_plate_model"]
    if set(published["tasks"]) != set(config["heads"]) or published["held_out"] != config["held_out"]:
        raise ValueError("Live version differs from the exported study")
    examples = defaultdict(list)
    with (study / "development_predictions.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            examples[row["photo"]].append(row)
    with (study / "development_names.csv").open(newline="") as stream:
        names = {r["photo"]: [f"dfood_{int(v):03d}" for v in r["predicted"].split()] for r in csv.DictReader(stream)}
    # Take one deterministic plate from every development participant and up to two abstentions.
    ids = []
    groups = set()
    for key, parts in sorted(examples.items()):
        group = parts[0]["anonymous_group"]
        if group not in groups:
            ids.append(key)
            groups.add(group)
    abstained = sorted(set(read(STUDY / "splits.json")["development"]) - set(examples))[:2]
    ids.extend(abstained)
    checks, timings, differences = [], [], []
    for key in ids:
        image = RAW / "photos" / (key + ".png")
        request = Request(root + "/api/estimate-chinese-plate",
                          data=json.dumps({"image":base64.b64encode(image.read_bytes()).decode("ascii")}).encode(),
                          headers={"Content-Type":"application/json", "X-Food-Token":info["token"]})
        start = perf_counter()
        with urlopen(request,timeout=90) as response:
            result = json.load(response)
        timings.append(perf_counter()-start)
        assert result["target_scope"] == "single_chinese_plate"
        assert result["located"] == (key in examples)
        assert "calories" not in result and "confirmed" not in result
        if not result["located"]:
            assert result["total"] is None and not result["portions"] and not result["suggestions"]
        else:
            assert set(result["portions"]) == set(config["portion_radii"])
            if "presence" in config["heads"]:
                assert result["suggestions"] == names[key]
            else:
                assert result["suggestions"] == []
            if "total" in config["heads"]:
                differences.append(abs(result["total"]["grams"]-float(examples[key][0]["estimated_total"])))
            else:
                assert result["total"] is None
            for part in examples[key]:
                code = f"dfood_{int(part['food_id']):03d}"
                if code in result["portions"]:
                    grams = result["portions"][code]["grams"]
                    differences.append(abs(grams-float(part["estimated_grams"])))
                    assert 0 <= result["portions"][code]["range"][0] <= grams <= result["portions"][code]["range"][1]
        checks.append({"photo":key, "sha256":digest_file(image), "located":result["located"]})
    maximum = max(differences,default=0.)
    if maximum > 1.:
        raise ValueError(f"Serving/study difference exceeds 1 g: {maximum:.2f}")
    output = {"checks":checks, "groups":len(groups), "compared_gram_outputs":len(differences),
              "maximum_grams_difference":maximum, "median_seconds":median(timings), "cold_seconds":timings[0],
              "config_sha256":digest_file(ROOT / "models/chinese-plate/config.json"), "passed":True}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write_json(args.output,output)
    print(json.dumps({k:v for k,v in output.items() if k!="checks"}))


if __name__=="__main__":
    main()
