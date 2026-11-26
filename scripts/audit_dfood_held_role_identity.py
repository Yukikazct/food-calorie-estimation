"""Count candidate held-role meals using only existing identities and source fingerprints."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import numpy as np


ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/"runs"
SPLITS=RUNS/"chinese_portion_study_v1/menu/splits.json"
MEALS=ROOT/"data/processed/chinese_plate_meals_v1/meals.json"
COMPONENTS=RUNS/"dfood_plate_fragment_audit_v1/source_components.json"
REPRESENTATIVES=COMPONENTS.with_name("component_audit.json")
SOURCE_INDEX=COMPONENTS.with_name("source.json")
FEATURES=RUNS/"chinese_portion_study_v1/features"
MARKET=RUNS/"market_comparison_20261125/same_image_worklist.json"
OUT=RUNS/"dfood_set_prediction_v1/held_role_identity.json"


def read(path):
    return json.loads(path.read_text())


def audit():
    known=read(SPLITS)
    assigned={p:role for role,photos in known.items() for p in photos}
    meal={p:m for p,m in read(MEALS).items() if m is not None}
    group={p:m.split("-")[0] for p,m in meal.items()}
    components=read(COMPONENTS)
    component={p:c for c,photos in components.items() for p in photos}
    role_people={k:{group[p] for p in photos if p in group} for k,photos in known.items()}
    full={k:{"photos":len(photos),"meals":len({meal[p] for p in photos if p in meal}),"people":len(role_people[k])} for k,photos in known.items()}
    held=set(known["held_out"])
    before=read(REPRESENTATIVES)["retained"]["held_out"]
    references=(RUNS/"dfood_full_menu_regions_v1/auto_plan.json",RUNS/"dfood_single_dish_views_v1/singleton_train.json",
                RUNS/"dfood_region_bags_calibration_v1/worklist.json",RUNS/"dfood_native_region_transfer_v1/assignment.json")
    touched=set()
    for file in references:
        document=read(file)
        rows=document["train"]+document["development"] if isinstance(document,dict) else document
        touched.update(r["photo"] for r in rows)
    # Decode only non-image SHA/dHash metadata from archived NPZ files. No arrays of pixels,
    # feature vectors, model predictions, labels, or portions are opened for the held role.
    def identity(p):
        with np.load(FEATURES/(p+".npz"),allow_pickle=False) as z:
            return str(z["source_sha"]),int(str(z["dhash"]),16)
    fingerprints={p:identity(p) for p in held|touched}
    seen_sha={fingerprints[p][0] for p in touched}
    seen_dhash={fingerprints[p][1] for p in touched}
    seen_people={group[p] for p in touched}
    seen_meals={meal[p] for p in touched}
    seen_components={component[p] for p in touched}
    market={Path(r["image"]).stem for r in read(MARKET)["cases"]}
    market_meals={meal[p] for p in market}
    market_components={component[p] for p in market}
    eligible=[]
    rejected=Counter()
    # Select one representative per person-meal and foreground component without looking at contents.
    for p in sorted(before,key=lambda p:sha256(("dfood-held-identity-audit-v1/"+p).encode()).hexdigest()):
        c=component[p]
        if set(assigned.get(q) for q in components[c])!={"held_out"}:
            rejected["component_contains_other_role_or_unassigned"]+=1;continue
        if c in seen_components or group[p] in seen_people or meal[p] in seen_meals:
            rejected["model_study_person_meal_or_component"]+=1;continue
        source,dh=fingerprints[p]
        if source in seen_sha or min((dh^old).bit_count() for old in seen_dhash)<=5:
            rejected["model_study_source_sha_or_raw_dhash"]+=1;continue
        if any(meal[p]==meal[q] or c==component[q] or source==fingerprints[q][0] or (dh^fingerprints[q][1]).bit_count()<=5 for q in eligible):
            rejected["duplicate_meal_component_sha_or_raw_dhash_within_proposal"]+=1;continue
        eligible.append(p)
    # Exclude the entire physical meal/component of every previous market worklist photo, even if a different image.
    separate=[p for p in eligible if meal[p] not in market_meals and component[p] not in market_components
              and not any((fingerprints[p][1]^fingerprints[q][1]).bit_count()<=5 for q in market)]
    metadata=read(SOURCE_INDEX)
    valid=set(metadata["valid"])
    unassigned=valid-set(assigned)
    other_people={group[p] for p in unassigned if p in group}-set.union(*role_people.values())
    known_overlap={k:len(held&set(v)) for k,v in (
        ("historical_menu_role_rows_from_existing_report",known["held_out"]),
        ("this_study_training_development_calibration",touched),("past_market_worklist_exact_photo",market))}
    summary=lambda ids:{"photos":len(ids),"meals":len({meal[p] for p in ids}),"components":len({component[p] for p in ids}),
                        "people":len({group[p] for p in ids})}
    source_files=[SPLITS,MEALS,COMPONENTS,REPRESENTATIVES,SOURCE_INDEX,MARKET,*references]
    result={"purpose":"Identity audit only. No held raw images, food names, counts, weights, or prediction rows were opened. "
                      "Counts are prospective planning information. No new held evaluation is authorized by this script.",
            "role_counts":full,"all_valid_photo_count":len(valid),"unassigned_valid_photos":len(unassigned),
            "unassigned_valid_photos_without_recovered_identity":sum(p not in group for p in unassigned),
            "new_participants_in_known_unassigned_identities":sorted(other_people),"cohort_people_disjoint":all(
                not role_people[a]&role_people[b] for i,a in enumerate(known) for b in list(known)[i+1:]),
            "past_representatives":summary(before),"training_and_used_comparison_identities":summary(touched),
            "after_identity_screen":summary(eligible),"excluded_representatives":dict(rejected),
            "remaining_after_prior_market_meal_component_and_dhash":summary(separate),
            "eligible_original_ids":eligible,"eligible_excluding_market_ids":separate,"historical_overlap":known_overlap,
            "prior_studies":["docs/中餐单盘称重与公开模型复核.md","docs/已知餐盘净重的逐菜估算.md","docs/市场同图评测复算.md"],
            "sha256":{str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in source_files}}
    with OUT.open("x") as dest:json.dump(result,dest,indent=2,ensure_ascii=False)
    print({k:v for k,v in result.items() if k not in ("eligible_original_ids","eligible_excluding_market_ids","sha256","prior_studies")})


if __name__=="__main__":
    audit()
