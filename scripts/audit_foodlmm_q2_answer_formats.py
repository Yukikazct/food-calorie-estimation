"""Rebind already-generated FoodLMM mass markers using both author answer forms."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from shutil import copyfile

from compare_dfood_external_auto_portions import NUTRITION_TEMPLATES, OUT, digest, read, write_new
from replay_foodlmm_automatic_q2 import MARKER, MAX_TOKENS, NAMED_LINE


SUPPLEMENT = OUT / "foodlmm_author_format_audit_v2"
NAME = r"(?P<name>[^\r\n\[\]]{1,100}?)"
NUTRITION_LINE = re.compile(
    r"(?mi)^[\t ]*" + NAME + r"[\t ]*\([\t ]*(?:about|approximately)[\t ]+"
    r"(?P<mark>" + MARKER.pattern + r")[\t ]+(?:g|grams?)[\t ]*\)[\t ]*:"
)
SOURCE_LINE = re.compile(
    r"(?mi)^[\t ]*" + NAME + r"[\t ]*:[\t ]*"
    r"(?:about|approximately)[\t ]+(?P<mark>" + MARKER.pattern + r")[\t ]+grams?[\t ]*,"
)
CUTOFF_LINE = re.compile(
    r"(?mi)^[\t ]*" + NAME + r"[\t ]*"
    r"(?P<grammar>\(|:)[\t ]*(?:about|approximately)[\t ]+"
    r"(?P<mark>" + MARKER.pattern + r")(?P<tail>[^\r\n]*)\Z"
)


def policy():
    original = read(OUT / "foodlmm_receipt.json")
    return {
        "question": "Use the original frozen Q2 run as generated, with no new inference.",
        "author_template_source_sha256": digest(NUTRITION_TEMPLATES),
        "author_template_source": "https://github.com/YuehaoYin/FoodLMM/blob/"
                                  "b1c52d8ea94ef19e4801dbb5a13673732bafce27/utils/nutrition5k_dataset.py",
        "q2_form": "NAME (about [MASSn] grams):",
        "q0_form": "NAME: About or Approximately [MASSn] grams,",
        "name_lexing": "Keep the author's distinct NAME span and its qualifiers intact, including parentheses. "
                        "Only trim the initial parser's whitespace and list punctuation at the edges.",
        "cutoff": "At the cap without EOS, allow a complete named marker on the final line if its remaining "
                  "text is a prefix of the matching author unit and punctuation suffix. Never infer a missing marker, "
                  "name, continuation, or value.",
        "cutoff_cap": MAX_TOKENS,
        "scoring": "Same frozen exact English/Chinese dish match, summation, truth and per-dish endpoint. No aliases added.",
        "primary_prediction_sha256": original["sha256"],
        "primary_generation_protocol_sha256": original["protocol_sha256"],
        "binder_sha256": digest(Path(__file__)),
    }


def named_items(row):
    raw = row["raw_text"]
    observed = list(MARKER.finditer(raw))
    if [part.group() for part in observed] != [marker["marker"] for marker in row["markers"]]:
        raise ValueError("The raw transcript and model marker journal disagree")
    initial = {part.start("mark") for part in NAMED_LINE.finditer(raw)}
    matches = {part.start("mark"): (part, fmt) for pattern, fmt in
               ((NUTRITION_LINE, "q2"), (SOURCE_LINE, "q0")) for part in pattern.finditer(raw)}
    if row["tokens"] == MAX_TOKENS and not row["stopped_at_eos"]:
        ending = CUTOFF_LINE.search(raw)
        if ending and ending.start("mark") not in matches:
            suffixes = (" g):", " gram):", " grams):") if ending["grammar"] == "(" else (" gram,", " grams,")
            if any(suffix.startswith(ending["tail"].casefold()) for suffix in suffixes):
                matches[ending.start("mark")] = (ending, "cutoff_complete_marker")
    original, items, breakdown, unassociated = [], [], Counter(), []
    for part, marker in zip(observed, row["markers"], strict=True):
        match = matches.get(part.start())
        if match is None:
            unassociated.append(marker)
            continue
        named, fmt = match
        name = named["name"].strip(" \t.-*•0123456789")
        if not name:
            unassociated.append(marker)
            continue
        item = {"source_class": name, "grams_estimate": marker["grams"], "marker": marker["marker"]}
        items.append(item)
        breakdown[fmt] += 1
        if part.start() in initial:
            original.append(item)
    if original != row["regions"]:
        raise ValueError("The supplementary parser changed an initial Q2 association")
    return items, breakdown, unassociated


def freeze(output):
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "binding_rules.json", policy())


def bind(output):
    rules = output / "binding_rules.json"
    spec = read(rules)
    raw_path = OUT / "foodlmm_predictions.jsonl"
    if (spec != policy() or digest(raw_path) != spec["primary_prediction_sha256"]
            or digest(OUT / "foodlmm_q2_protocol.json") != spec["primary_generation_protocol_sha256"]):
        raise ValueError("The frozen rules, generation settings, or responses changed")
    old = [json.loads(line) for line in raw_path.read_text().splitlines()]
    if len(old) != read(OUT / "foodlmm_receipt.json")["photos"]:
        raise ValueError("Unexpected number of responses in the model journal")
    for filename in ("protocol.json", "class_match.json", "foodlmm_inputs.json"):
        copyfile(OUT / filename, output / filename)
    audit, total, predictions = [], Counter(), []
    for row in old:
        regions, formats, unassociated = named_items(row)
        total.update(formats)
        predictions.append(row | {"regions": regions, "unassociated_markers": len(unassociated)})
        audit.append({"photo": row["photo"], "tokens": row["tokens"], "stopped_at_eos": row["stopped_at_eos"],
                      "markers": len(row["markers"]), "complete_name_markers": dict(formats),
                      "unassociated": unassociated})
    path = output / "foodlmm_predictions.jsonl"
    with path.open("x") as stream:
        for row in predictions:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    write_new(output / "foodlmm_receipt.json", {"sha256": digest(path), "primary_sha256": digest(raw_path),
              "rules_sha256": digest(rules), "photos": len(old)})
    write_new(output / "binding_audit.json", {"by_format": dict(total), "rows": audit})
    print(json.dumps({"photos": len(old), "named_markers_by_format": total}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "bind"))
    parser.add_argument("--output", type=Path, default=SUPPLEMENT)
    args = parser.parse_args()
    (freeze if args.stage == "freeze" else bind)(args.output)
