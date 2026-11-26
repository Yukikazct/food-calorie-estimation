"""Freeze a CPU-only study of abstaining on supplied but unconfirmed ingredient names."""
from datetime import datetime, timezone
from pathlib import Path

from prepare_clip_named_portions import OUT as MASS, ROOT, RGB, TRAIN, digest, read, write

OUT=ROOT/"runs/clip_named_presence_v1"
METHODS=("name_frequency","visual_neighbors","shared_logistic")
RETENTIONS=(.95,.80)


def freeze():
    source=read(MASS/"protocol.json")
    files=[MASS/"protocol.json",MASS/"clip_text.npy",RGB/"train_tokens.npy",TRAIN/"train.json",
           TRAIN/"protocol.json",ROOT/"foodcal/clip_named_mass.py",Path(__file__).resolve()]
    spec={"files_sha256":{str(p.relative_to(ROOT)):digest(p) for p in files},
          "scope":"Separate optional research gate for a proposed English ingredient whose presence is uncertain. "
                  "It never overrides an ingredient already confirmed by the user and does not recompute mass. "
                  "Nutrition5k official training images only. Group/name folds already frozen by the mass study.",
          "photo_folds":source["photo_folds"],"name_folds":source["name_folds"],"names":source["vocabulary"],
          "design":"For each of four outer scene folds k, reserve outer fold k+1 modulo 4 for calibration, and "
                   "fit on the other two folds. In the strict name comparison, test ingredient-family fold f and "
                   "calibrate on f+1 modulo 4, with neither name fold present in fitting (including negative labels). "
                   "Thus the 16 strict fits leave names and photo components out of both fitting and threshold calibration. "
                   "Ordinary photo-only outer folds calibrate the same eligible names on different scenes. "
                   "Evaluate every candidate name on every outer photograph before opening held labels for scoring.",
          "training_examples":"Only inventory membership is used. For each training photo and eligible true ingredient, "
                             "generate one maximum-total-cosine, distinct absent name from the legal fitting vocabulary with Hungarian "
                             "assignment and one deterministic shuffled absent name. No negative is actually listed on that plate. "
                             "Deduplicate identical image-name negatives. Weight each observed session/name/binary-label group equally "
                             "and balance positive and negative total weight.",
          "methods":{"name_frequency":"Training name prevalence among photos, sessions weighted equally. For unknown names average "
                                     "over four nearest fit names using CLIP cosine, softmax temperature 0.07.",
                     "visual_neighbors":"Frozen DINO 5-vector signature. For each query take the closest photo per fitting session, "
                                        "then 8 best sessions. Weight by exp(cosine/0.06), estimate their incidence of the query "
                                        "using the same transfer to known ingredient names.",
                     "shared_logistic":"Predesignated. Fit logistic regression on separate training-only 32-D text/scene PCA coordinates "
                                        "and 12x12 cross-products, standardized with training weights, L2=0.02 on coefficients "
                                        "(intercept unpenalized). Up to 100 quasi-Newton iterations. It cannot use a ranked name set, "
                                        "other ingredient outputs, grams, label positions or a second image during inference."},
          "threshold":"Primary .95, secondary .80 intended positive retention. Per method and independent calibration group take "
                      "the observed-positive score at the lower (1-retention) empirical quantile; decline scores strictly lower. "
                      "Keep threshold ties. No parameters or threshold chosen on outer-fold output.",
          "verified_absence":"First evaluation family is all previously absent names introduced in adjacent frames of the same capture "
                             "session <=120s apart, with exact unchanged (ingredient ID, weight) prefix and exactly one newly appended "
                             "positive ingredient. The name must be absent in the entire earlier recorded inventory and have no other "
                             "new or changed weight; require before and after RGB digests to differ. This supplies an absent/present "
                             "pair for the same plated assembly and target, queried separately. As a ground-truth check include a blind "
                             "visual sheet of up to 16 session-distinct highest-sha256 before/after pairs, one per raw session, with "
                             "no prediction or outcome available during review. The raw table does not certify hidden recipe constituents.",
          "population":"All official indexed foods on each held scene are positives. Evaluate separately an equal/near-equal set "
                       "of unique hard negatives (same Hungarian rule) and a deterministic set of unique random negatives per scene. "
                       "Rates reflect those explicit query populations rather than naturally observed suggestions.",
          "report":"Publish coverage, positive false-decline and absent decline rates at each threshold, false accepts, balanced "
                   "AUROC, correctness of both ends of increment pairs, scores increasing across an actual addition, per-name errors, "
                   "ten most frequent test names, confusable close hard negatives (CLIP cosine>=0.85), component-cluster uncertainty. "
                   "For true positives also report reviewed masses >=100g and the three heaviest, only at scoring time.",
          "not_used":"Café2, side views, commercial products, historical test answers, measured gram targets in any classifier fit."}
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/"protocol.json"
    spec["created_utc"]=read(path)["created_utc"] if path.exists() else datetime.now(timezone.utc).isoformat()
    write(path,spec)
    print("Frozen optional presence protocol",digest(path))


if __name__=="__main__":
    freeze()
