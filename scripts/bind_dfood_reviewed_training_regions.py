"""Bind frozen training-only reviews to original DFood-TJ regions and weighed rows."""
from collections import Counter, defaultdict
from pathlib import Path
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = RUNS / "dfood_train_reviewed_bindings_v1"
TRAIN = RUNS / "dfood_train_assignment_controls_v1"
PACK = TRAIN / "blind_train_v1"
DEV = RUNS / "dfood_development_blind_binding_v1"
sys.path.insert(0, str(DEV))

from bind_official import BOOK, DOI, TRUTH_MEMBER, TRUTH_SHA256, SHEET, raw_portions
from prepare import FOREGROUND, MEALS, MENU, PARTICIPANTS, PHOTOS, SPLITS, allowed_photos, digest, read, write
from prepare_dishseg_pilot import difference_hash
from reconcile import ABSTAIN, convert

REVIEW_HASHES = {
    "A": "824044e2367d25cbafe68a13c8b6f248bb9b44bd9a7204d9c15d3a977bfc659d",
    "B": "703f2bc6b570d1e455b8cba5529f483c8a4276d74dd04ad40cc13e8d728e9bc8",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_review(version, lock, source):
    folder = PACK / f"reviewer_{version}"
    key_path = PACK / f"private/{version}_codebook.json"
    submitted = folder / "reviews_completed.json"
    require(digest(submitted) == REVIEW_HASHES[version] and digest(key_path) == lock["private_key_checksums"][version],
            "Frozen review submission or codebook changed")
    require(all(digest(folder / path) == old for path, old in lock["public_file_checksums"][version].items()),
            "Public review material changed")
    key = read(key_path)
    form = {r["card"]: r for r in read(folder / "review_template.json")}
    require(key.keys() == form.keys() and len(key) == lock["photos"], "Card key or count changed")
    converted = {}
    for card, row in key.items():
        p = row["photo"]
        s = source[p]
        require(all(row[k] == s[src] for k, src in (
            ("role","role"), ("group","person"), ("meal","meal"), ("component","component"),
            ("image_sha256","image_sha256"), ("mask_sha256","mask_sha256"))), "Card identity does not match source")
        names, gray = row["food_id_by_prompt"], row["label_to_gray"]
        require(all(s["menu"][i] == n for n, i in names.items()) and names.keys() == form[card]["responses"].keys()
                and gray.keys() | ABSTAIN == set(form[card]["options"]), "Card names or options changed")
        with Image.open(ROOT / s["mask_path"]) as mask:
            actual = {value for count, value in mask.getcolors(256) if value}
        require(actual == set(gray.values()) and len(gray) == len(actual), "Non-bijective native region mapping")
        converted[card] = {"nutr": p, "food_id_for_name": names, "source_gray_for_letter": gray}
    require(len({v["nutr"] for v in converted.values()}) == len(key), "Repeated photo within reviewer packet")
    return convert(submitted, (converted, form))


def main():
    lock = read(PACK / "receipt.json")
    require(all(digest(ROOT / path) == old for path, old in lock["sources_sha256"].items()),
            "Training packet input changed")
    src = {r["photo"]: r for r in read(TRAIN / "train_images.json")}
    a, b = [load_review(v, lock, src) for v in "AB"]
    require(a.keys() == b.keys() and len(a) == lock["questions"] == 42, "Changed training question denominator")
    splits = {p: role for role, ids in read(SPLITS).items() for p in ids}
    people = {p: role for role, ids in read(PARTICIPANTS)["participants"].items() for p in ids}
    meals, components = read(MEALS), read(FOREGROUND / "source_components.json")
    wanted_photos = sorted({p for p, _ in a})
    dev = read(DEV / "private/native_assets.json")
    native_areas, hashes = {}, []
    for p in wanted_photos:
        row = src[p]
        m, c = row["meal"], row["component"]
        require(row["role"] == splits[p] == people[row["person"]] == "train" and m == meals[p]
                and m.startswith(row["person"] + "-") and p in components[c]
                and {splits[x] for x in components[c] if x in splits} == {"train"}, "Role isolation failed")
        require(all(all(row[k] != d[k] for k in ("person","meal","component","image_sha256")) for d in dev),
                "Training shares source identity with scored development")
        rgb, mask = ROOT / row["image_path"], ROOT / row["mask_path"]
        require(digest(rgb) == row["image_sha256"] == row["seg_rgb_archive_sha256"]
                and digest(mask) == row["mask_sha256"], "Source image or mask changed")
        with Image.open(rgb) as im, Image.open(mask) as mi:
            require(im.size == mi.size and mi.mode == "L", "Source pixel grid differs")
            native_areas[p] = {v: n for n, v in mi.getcolors(256) if v}
            d = difference_hash(im)
            require(all((d ^ int(r["dhash"], 16)).bit_count() > 5 for r in dev)
                    and all((d ^ other).bit_count() > 5 for other in hashes), "Near-duplicate meal image")
            hashes.append(d)
    require(all(len({src[p][k] for p in wanted_photos}) == lock["photos"] == 15
                for k in ("person","meal","component","image_sha256")), "Non-distinct training review meals")
    accepted, decisions = [], []
    for (p, food), x in sorted(a.items()):
        y = b[p, food]
        outcome = ("agree" if isinstance(x, int) and x == y else
                   "different_native_regions" if isinstance(x, int) and isinstance(y, int) else "abstention_or_duplicate")
        decisions.append({"photo": p, "food_id": food, "reviewer_A_gray": x, "reviewer_B_gray": y, "outcome": outcome})
        if outcome == "agree":
            r = src[p]
            accepted.append({k: r[k] for k in ("photo", "seg_id", "role", "image_path", "image_sha256", "mask_path", "mask_sha256")}
                            | {"participant": r["person"], "meal": r["meal"], "foreground_component": r["component"],
                               "food_id": food, "food_name": r["menu"][str(food)], "source_native_mask_index": x,
                               "source_native_pixels": native_areas[p][x], "strict_same_role_component": True})
    require(len({(r["photo"], r["source_native_mask_index"]) for r in accepted}) == len(accepted),
            "Multiple accepted dishes share one region")
    wanted = defaultdict(set)
    for r in accepted:
        wanted[r["photo"]].add(r["food_id"])
    source_rows = raw_portions(wanted)
    menus = {r["id"]: r for r in read(MENU)}
    clean = {r["id"]: r for r in allowed_photos(set(wanted))}
    weighed, rejected = [], []
    for r in accepted:
        p, food = r["photo"], r["food_id"]
        raw = source_rows[p, food]
        vals = [x["grams"] for x in clean[p]["portions"] if x["food_id"] == food]
        if len(raw) != 1 or len(vals) != 1:
            rejected.append({"photo": p, "food_id": food, "official_rows": len(raw), "processed_rows": len(vals)})
            continue
        n, name, value = raw[0]
        require(menus[food]["name_en"].casefold() == name.casefold() and menus[food]["name"] == r["food_name"]
                and clean[p]["patient_group"] == r["participant"] and float(value) == vals[0],
                "Unmatched official name, participant or grams")
        weighed.append(r | {"observed_grams": float(value), "official_workbook": {
            "release": "DFood-TJ V3", "doi": DOI, "archive_member": TRUTH_MEMBER, "workbook_sha256": TRUTH_SHA256,
            "worksheet_member": SHEET, "row": n, "official_name_cell": f"D{n}", "food_id_cell": f"E{n}",
            "weight_g_cell": f"F{n}", "official_name_as_written": name, "grams_as_written": str(value)}})
    OUT.mkdir(exist_ok=True)
    names, weights = OUT / "confirmed_name_region_only.json", OUT / "official_weighed_bindings.json"
    write(names, accepted)
    write(weights, weighed)
    sources = [Path(__file__), PACK / "receipt.json", TRAIN / "train_images.json", BOOK, PHOTOS, MENU, SPLITS,
               PARTICIPANTS, MEALS, FOREGROUND / "source_components.json", DEV / "private/native_assets.json",
               DEV / "reconcile.py", DEV / "bind_official.py"]
    write(OUT / "receipt.json", {
        "scope": "Two independently randomized Codex visual reviews on train; same-name unique native-region consensus only. "
                 "Official original workbook and processed photo independently checked by exact photo and food ID.",
        "roles": ["train"], "review_sha256": REVIEW_HASHES, "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sources},
        "confirmed_sha256": digest(names), "bindings_sha256": digest(weights), "questions": len(decisions),
        "consensus": len(accepted), "weighed": len(weighed), "foods": len({r["food_id"] for r in weighed}),
        "people": len(wanted_photos), "meals": len(wanted_photos), "unique_official_row_failures": rejected,
        "outcomes": dict(Counter(r["outcome"] for r in decisions)), "decisions": decisions,
        "isolation": "15 distinct people, meals, components, original RGB hashes. Components train-only in split manifest. "
                     "Source IDs and dHash Hamming distance >5 verified against frozen 15 development meals and inter-train."})
    print(len(decisions), len(accepted), len(weighed), weights)


if __name__ == "__main__":
    main()
