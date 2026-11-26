"""Join the independent inference receipts before unblinding the publication's energy table."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = RUNS / "commercial_22_local_models_v1"
OPEN = RUNS / "market_open_web_nutrients_2024_v1"
NATIVE = RUNS / "foodlmm_native_energy_v1"
CAFE = RUNS / "cafe1_sourced_meal_energy_v1"
MANIFEST = RUNS / "commercial_nutrients_2024_v1/images_only.json"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines()]
    return json.loads(path.read_text())


def write(path, value):
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")


def sealed(path, receipt):
    if digest(path) != read(receipt)["sha256"]:
        raise ValueError(f"Prediction digest differs from {receipt.name}")
    return read(path)


def meal(grams, kcal):
    return {"meal_g": grams, "meal_kcal": kcal}


def main():
    manifest = read(MANIFEST)
    originals = {r["photo"]: r["sha256"] for r in manifest}
    if len(originals) != 22 or any(digest(ROOT/r["path"]) != r["sha256"] for r in manifest):
        raise ValueError("Commercial image manifest changed")
    methods = {name:{} for name in originals}
    receipts = [MANIFEST, OPEN/"lock.json", OUT/"dfood_lock.json", OUT/"dpf_lock.json",
                CAFE/"commercial_lock.json", CAFE/"selection.json", NATIVE/"prediction_lock.json"]

    def add(name, rows, transform):
        if len(rows) != len(originals) or {r["photo"]:r["sha256"] for r in rows} != originals:
            raise ValueError(f"Image cohort mismatch for {name}")
        for r in rows:
            methods[r["photo"]][name] = transform(r)

    open_rows = []
    for photo, checksum in read(OPEN/"lock.json")["case_sha256"].items():
        path = OPEN/"cases"/(photo+".json")
        if digest(path) != checksum:
            raise ValueError("Open-mode response checksum mismatch")
        case = read(path)
        arm = case["meals"]["unique_entry/original"]
        summary = arm["summary"]
        if summary["state"] not in ("no_output", "partial", "candidate_complete"):
            raise ValueError("Unrecognized open-mode coverage")
        complete = summary["state"] == "candidate_complete"
        entries = arm["simulated_confirmed_entries"]
        grams = sum(item["grams"] for item in entries) if complete and entries else None
        open_rows.append({"photo":case["case_id"], "sha256":case["image_sha256"],
                          "grams":grams, "kcal":summary["scalar_kcal"] if complete else None,
                          "state":summary["state"]})
    add("foodcal_open", open_rows,
        lambda r: {**meal(r["grams"], r["kcal"]), "candidate_coverage":r["state"]})
    for method, arm in (("foodcal_set_research", "dfood"), ("dpf_published", "dpf")):
        rows = sealed(OUT/(arm+".jsonl"), OUT/(arm+"_lock.json"))
        add(method, rows, lambda r: meal(r["grams"], r["kcal"]))
    selected = read(CAFE/"selection.json")["chosen"]
    rows = sealed(CAFE/"commercial.json", CAFE/"commercial_lock.json")
    if not all(r["selected"] == selected for r in rows):
        raise ValueError("A model selected outside the Cafe1 training folds was requested")
    add("foodcal_cafe1_selected_research", rows,
        lambda r: meal(r["results"][selected]["grams"], r["results"][selected]["kcal"]))
    native = sealed(NATIVE/"predictions.jsonl", NATIVE/"prediction_lock.json")
    add("foodlmm_published", [r for r in native if r["cohort"] == "commercial"],
        lambda r: meal(r["meal_g"], r["meal_kcal"]))
    path = OUT/"comparison_predictions.json"
    write(path, {"selected_cafe1":selected, "rows":[{"photo":photo, "sha256":image_hash, "methods":methods[photo]}
                                                   for photo,image_hash in originals.items()]})
    write(OUT/"comparison_lock.json", {"utc":datetime.now(timezone.utc).isoformat(),
          "predictions_sha256":digest(path), "images":len(originals),
          "sources":{str(p.relative_to(ROOT)):digest(p) for p in [*receipts, Path(__file__)]}})
    print("Sealed 22 five-method rows", digest(path))


if __name__ == "__main__":
    main()
