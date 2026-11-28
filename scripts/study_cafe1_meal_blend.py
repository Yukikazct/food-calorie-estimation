"""Select a whole-meal RGB blend on Café1 and replay two frozen photo cohorts."""

import argparse
from pathlib import Path

import numpy as np

from prepare_named_rgb_mass import ROOT, digest, read, write_new


RUNS = ROOT / "runs"
CAFE1 = RUNS / "cafe1_sourced_meal_energy_v1"
CAFE2 = RUNS / "nutrition5k_cafe2_native_meal_v1"
COMMERCIAL = RUNS / "commercial_nutrients_2024_v1/paired_locked_v1"
DEFAULT_OUTPUT = RUNS / "cafe1_meal_blend_v1"
APPS = ("Fastic", "Foodvisor", "HealthifyMe", "MyFitnessPal")
DIRECT_SHARES = tuple(i / 8 for i in range(9))


def require_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Checksum differs: {path}")


def selection_summary(rows, additive, direct):
    actual = np.array([r["grams_kcal"] for r in rows])
    first = np.array([r["methods"][additive] for r in rows])
    second = np.array([r["methods"][direct] for r in rows])
    _, groups = np.unique([r["group"] for r in rows], return_inverse=True)
    group_sizes = np.bincount(groups)
    group_equal_weight = 1 / (len(group_sizes) * group_sizes[groups])
    results = []
    for share in DIRECT_SHARES:
        error = np.abs((1 - share) * first + share * second - actual)
        grams, kcal = error.mean(axis=0).tolist()
        session_g, session_kcal = (group_equal_weight @ error).tolist()
        results.append({
            "direct_share": share, "mae_g": grams, "mae_kcal": kcal,
            "session_equal_mae_g": session_g, "session_equal_mae_kcal": session_kcal,
            "selection_loss": (kcal + session_kcal) / 2,
        })
    return results


def seal(output):
    model_path = CAFE1 / "model.json"
    model = read(model_path)
    require_hash(CAFE1 / "selection.json", model["selection"])
    oof_path = CAFE1 / "train_oof.json"
    require_hash(oof_path, read(CAFE1 / "selection.json")["oof_hash"])
    training = read(oof_path)
    if len(training) != 1873 or len({row["photo"] for row in training}) != len(training):
        raise ValueError("Expected 1,873 unique Café1 training photos")

    additive = model["per_arm"]["ingredient_sum"]
    direct = model["per_arm"]["direct"]
    if additive != model["best"]:
        raise ValueError("Expected the original additive baseline")
    grid = selection_summary(training, additive, direct)
    chosen = min(grid, key=lambda row: (row["selection_loss"], row["session_equal_mae_g"], row["direct_share"]))
    share = chosen["direct_share"]
    output.mkdir(parents=True, exist_ok=False)
    selection_path = output / "selection.json"
    write_new(selection_path, {
        "training_photos": len(training), "training_sessions": len({row["group"] for row in training}),
        "criterion": "Equal mix of photo-weighted and session-weighted training kcal MAE; ties use session grams MAE then lower direct share.",
        "primary_commercial_mask": "Energy reference and numeric outputs from all four historical apps.",
        "secondary_commercial_masks": ["all published energy references", "six mixed cases in the primary mask"],
        "cafe2_reference": "Published weight and the sum of source density times scale weight; source total kcal is missing.",
        "training_oof_sha256": digest(oof_path), "model_sha256": digest(model_path),
        "baseline": additive, "other_model": direct, "direct_share": share, "grid": grid,
    })
    sealed = {}
    for role, count in (("commercial", 22), ("cafe2", 48)):
        path = CAFE1 / f"{role}.json"
        lock = read(CAFE1 / f"{role}_lock.json")
        require_hash(path, lock["sha256"])
        rows = read(path)
        if lock["model"] != digest(model_path) or len(rows) != count or len({row["photo"] for row in rows}) != count:
            raise ValueError(f"Wrong frozen model or cohort for {role}")
        sealed[role] = []
        for row in rows:
            if row["selected"] != additive:
                raise ValueError(f"{role} row does not use the original baseline")
            first, second = (row["results"][name] for name in (additive, direct))
            blended = {key: (1 - share) * first[key] + share * second[key] for key in ("grams", "kcal")}
            sealed[role].append({
                "photo": row["photo"], "sha256": row["sha256"],
                "baseline": {key: first[key] for key in blended}, "blend": blended,
            })
    predictions = output / "predictions.json"
    write_new(predictions, sealed)
    write_new(output / "prediction_lock.json", {
        "selection_sha256": digest(selection_path), "predictions_sha256": digest(predictions),
        "code_sha256": digest(Path(__file__)),
    })


def paired_errors(actual, baseline, blend):
    old = np.abs(np.asarray(baseline) - actual)
    new = np.abs(np.asarray(blend) - actual)
    difference = new - old
    remapped = np.random.default_rng(20261128).integers(len(actual), size=(4000, len(actual)))
    return {
        "n": len(actual), "baseline_mae": float(old.mean()), "blend_mae": float(new.mean()),
        "change": float(difference.mean()),
        "paired_95": np.quantile(difference[remapped].mean(axis=1), [.025, .975]).tolist(),
    }


def score(output):
    lock = read(output / "prediction_lock.json")
    require_hash(output / "selection.json", lock["selection_sha256"])
    require_hash(output / "predictions.json", lock["predictions_sha256"])
    require_hash(Path(__file__), lock["code_sha256"])
    predicted = read(output / "predictions.json")
    cases_path = COMMERCIAL / "paired_cases.json"
    require_hash(cases_path, read(COMMERCIAL / "score_lock.json")["rows_sha256"])
    cases = {r["photo"]: r for r in read(cases_path)}
    market = predicted["commercial"]
    if {r["photo"] for r in market} != cases.keys():
        raise ValueError("Frozen commercial photos differ from the published study panel")
    for row in market:
        old = cases[row["photo"]]["energy"]["foodcal_cafe1_selected_research"]
        if old != row["baseline"]["kcal"]:
            raise ValueError("Baseline commercial kcal did not reproduce")
    referenced = [r for r in market if cases[r["photo"]]["reference_kcal"] is not None]
    common = [r for r in referenced if all(cases[r["photo"]]["energy"][app] is not None for app in APPS)]
    mixed = [r for r in common if cases[r["photo"]]["panel"] == "B"]
    if (len(market), len(referenced), len(common), len(mixed)) != (22, 17, 9, 6):
        raise ValueError("Commercial denominator changed")
    commercial = {}
    for name, pool in (("all_with_reference", referenced), ("four_app_common", common), ("mixed_common", mixed)):
        actual = np.array([cases[r["photo"]]["reference_kcal"] for r in pool])
        entry = paired_errors(actual, [r["baseline"]["kcal"] for r in pool], [r["blend"]["kcal"] for r in pool])
        if name != "all_with_reference":
            entry["apps_kcal_mae"] = {
                app: float(np.abs([cases[r["photo"]]["energy"][app] for r in pool] - actual).mean()) for app in APPS
            }
        commercial[name] = entry
    cafe2 = predicted["cafe2"]
    restaurant_path = CAFE2 / "scored_rows.json"
    restaurant = {r["photo"]: r["truth"] for r in read(restaurant_path)}
    if {r["photo"] for r in cafe2} != restaurant.keys():
        raise ValueError("Frozen Café2 photos do not match the weighed reference")
    restaurant_metrics = {}
    for key, reference in (("grams", "official_mass_g"), ("kcal", "ingredient_density_kcal")):
        actual = np.array([restaurant[r["photo"]][reference] for r in cafe2])
        restaurant_metrics[key] = paired_errors(actual, [r["baseline"][key] for r in cafe2], [r["blend"][key] for r in cafe2])
    write_new(output / "metrics.json", {
        "commercial": commercial, "commercial_output_coverage": len(market), "cafe2": restaurant_metrics,
        "commercial_reference_sha256": digest(cases_path), "cafe2_reference_sha256": digest(restaurant_path),
        "prediction_lock_sha256": digest(output / "prediction_lock.json"),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("seal", "score"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    (seal if args.phase == "seal" else score)(args.output)
