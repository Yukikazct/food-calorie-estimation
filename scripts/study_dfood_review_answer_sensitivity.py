"""Replay imperfect answers to fixed one-dish review prompts."""

import argparse
from pathlib import Path

from evaluate_dfood_dish_reporting import COHORTS, menu_errors
from prepare_named_rgb_mass import ROOT, digest, read, write_new
from study_dfood_candidate_ranges import MENU


INPUT = ROOT / "runs/dfood_protected_rescue_v1/assisted_review"
OUTPUT = ROOT / "runs/dfood_review_answer_sensitivity_v1"
ACCEPT_WHEN_PRESENT = (0, .25, .50, .75, 1.)
ACCEPT_WHEN_ABSENT = (0, .10, .25, .50, 1.)


def changes(row, arm, density):
    actual = {int(food): grams for food, grams in row["actual_dishes"].items()}
    baseline = menu_errors(row["baseline"], actual, density, row["person"])
    question = row["questions"][arm]
    if question is None:
        return baseline, None, 0., 0.
    if question["food_id"] in {p["food_id"] for p in row["baseline"]}:
        raise ValueError("Only questions about unreported dishes belong to this experiment")
    after = menu_errors([*row["baseline"], question], actual, density, row["person"])
    return (
        baseline, question["food_id"] in actual,
        after["all_grams"] - baseline["all_grams"],
        after["meal_error_kcal"] - baseline["meal_error_kcal"],
    )


def break_even(true_yes_delta, false_yes_delta, acceptance):
    """Largest false-yes fraction that keeps expected error no worse."""
    return min(1., max(0., -true_yes_delta * acceptance / false_yes_delta)) if false_yes_delta > 0 else 1.


def report(rows, arm, density):
    recorded = [changes(row, arm, density) for row in rows]
    portion_count = sum(ref["portions"] for ref, _, _, _ in recorded)
    meal_count = len(recorded)
    sums = {
        outcome: {
            "questions": sum(positive is outcome for _, positive, _, _ in recorded),
            "inclusive_g_change": sum(g for _, positive, g, _ in recorded if positive is outcome) / portion_count,
            "meal_kcal_change": sum(k for _, positive, _, k in recorded if positive is outcome) / meal_count,
        } for outcome in (True, False)
    }
    base_g = sum(ref["all_grams"] for ref, _, _, _ in recorded) / portion_count
    base_kcal = sum(ref["meal_error_kcal"] for ref, _, _, _ in recorded) / meal_count

    def adjusted(key, acceptance, false_acceptance):
        return acceptance * sums[True][key] + false_acceptance * sums[False][key]

    grid = []
    for acceptance in ACCEPT_WHEN_PRESENT:
        for wrong in ACCEPT_WHEN_ABSENT:
            grid.append({
                "true_yes_rate": acceptance, "false_yes_rate": wrong,
                "grams_per_true_portion": base_g + adjusted("inclusive_g_change", acceptance, wrong),
                "meal_kcal_mae": base_kcal + adjusted("meal_kcal_change", acceptance, wrong),
            })
    return {
        "meals": meal_count, "portions": portion_count, "baseline_grams": base_g, "baseline_kcal": base_kcal,
        "effect_of_accepting_every_true_question": sums[True], "effect_of_accepting_every_false_question": sums[False],
        "simulated_grid": grid,
        "at_50_percent_true_yes": {
            "break_even_false_yes_inclusive_grams": break_even(sums[True]["inclusive_g_change"], sums[False]["inclusive_g_change"], .5),
            "break_even_false_yes_meal_kcal": break_even(sums[True]["meal_kcal_change"], sums[False]["meal_kcal_change"], .5),
        },
    }


def run(output):
    source = INPUT / "per_meal.json"
    lock = read(INPUT / "score_lock.json")
    if digest(source) != lock["sha256"][source.name]:
        raise ValueError("Fixed review prompts or measured answers changed")
    rows = read(source)
    density = {r["id"]: r["kcal_per_100g"] / 100 for r in read(MENU)}
    metrics = {}
    for role, (meals, people, portions) in COHORTS.items():
        group = [row for row in rows if row["role"] == role]
        if (len(group), len({row["person"] for row in group}), sum(len(r["actual_dishes"]) for r in group)) != (meals, people, portions):
            raise ValueError("Unexpected historical denominator")
        metrics[role] = {
            arm: report(group, arm, density)
            for arm in ("current_kcal_question", "local_only_question", "local_priority_then_current")
        }
        for arm, summary in metrics[role].items():
            certain = next(row for row in summary["simulated_grid"] if row["true_yes_rate"] == 1 and not row["false_yes_rate"])
            recorded = [row["outcomes"][arm] for row in group]
            if (abs(certain["grams_per_true_portion"] - sum(r["all_grams"] for r in recorded) / portions) > 1e-9
                    or abs(certain["meal_kcal_mae"] - sum(r["meal_error_kcal"] for r in recorded) / meals) > 1e-9):
                raise ValueError("The previous correct-answer simulation failed parity")
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "metrics.json", {
        "definition": "An affirmative answer appends the one fixed reference estimate. No and skip retain baseline. "
                      "True/false yes rates are stipulated, common within each cohort. "
                      "They are hypothetical, not estimates of human behavior, time or deployment effect.",
        "source_sha256": digest(source), "menu_sha256": digest(MENU), "cohorts": metrics,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
