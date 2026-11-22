"""Auditable passage-level review of the frozen eight free answers and a paired cluster bootstrap."""
from collections import defaultdict
import random
from statistics import mean

from score_foodlmm_mass import RUN, digest, read, write

SHA = "a8b6900fcb7e414edfd9795e7d1b2fc94b9618aab1e2e33874acff49b46015f6"
# Distinguish plain rice from separately named prepared rice. Duplicate mentions
# assigned different weights are ambiguous under the one-portion source labels.
READINGS = {
    "000182": ("other_rice_food_only", None, "Country rice", "只出现 Country rice，未说明是标注的白米饭。"),
    "000636": ("unique_white_plus_other_rice", "[MASS1]", "White rice", "White rice 单列一次，另报 Brown rice 9.17 克。后者没有对应的本图米饭标注。"),
    "000630": ("absent", None, "", "列出猪肉、芝麻菜与蘑菇，已生成片段中未提到米饭。"),
    "000338": ("unique_white", "[MASS1]", "The White rice is approximately", "首句话明确将 White rice 与第一质量标记相连。"),
    "000327": ("unique_white", "[MASS1]", "The White rice is the major portion, with approximately", "第一段直接说明 White rice 对应第一质量标记。"),
    "000334": ("unique_white", "[MASS1]", "White rice", "White rice 单列一次。"),
    "000332": ("duplicate_plain_rice", None, "the rice / the white rice", "先报 rice 127.88 克，后报 white rice 50.88 克。源图只有一个白米饭重量，两个读数无法唯一对应。"),
    "000377": ("absent", None, "", "列出猪肉、黄瓜与小白菜，已生成片段中未提到米饭。"),
}


def percentile(a, q):
    pos = (len(a)-1)*q
    lo = int(pos)
    return a[lo]+(a[min(lo+1,len(a)-1)]-a[lo])*(pos-lo)


def main():
    freestream = RUN/"free_generation.json"
    if digest(freestream) != SHA:
        raise ValueError("Free transcript changed; passage review must be repeated")
    scored = read(RUN/"paired_foodlmm.json")
    truth = {r["id"]:r["actual"] for r in scored if r["dataset"]=="dfood"}
    reviews=[]
    for r in read(freestream):
        status,marker,phrase,comment=READINGS[r["id"]]
        grams=next((p["grams"] for p in r["mass_tokens"] if p["marker"]==marker),None)
        if marker and (grams is None or phrase.lower() not in r["text"].lower()):
            raise ValueError("Reviewed marker or phrase changed")
        reviews.append({**r,"status":status,"relevant_phrase":phrase,"review_zh":comment,"unique_plain_rice_marker":marker,
                        "predicted_plain_rice_grams":grams,"source_plain_rice_grams":truth[r["id"]],
                        "error_grams":grams-truth[r["id"]] if marker else None,"contains_eos":r["text"].endswith("</s>")})
    unique=[r for r in reviews if r["unique_plain_rice_marker"]]
    clean=[r for r in unique if r["status"]=="unique_white"]
    result={"source_free_generation_sha256":SHA,"max_generated_tokens":128,"all_eight_truncated_at_limit":all(not r["contains_eos"] for r in reviews),
            "scope":"逐文核对可见的生成片段。8 张均实称有米饭。没有结尾 EOS，所有回答均达到 128 个生成 token 的上限，末尾缺失的内容没有计入。",
            "rice_word_images":6,"explicit_plain_white_with_marker":5,"other_rice_food_only":1,"no_rice_word":2,
            "duplicate_plain_white_readouts":1,"unique_plain_white_readouts":len(unique),"unique_without_other_named_rice":len(clean),
            "unique_plain_white_mae_grams":mean(abs(r["error_grams"])for r in unique),
            "unique_plain_white_mean_bias_grams":mean(r["error_grams"]for r in unique),
            "clean_without_other_named_rice_mae_grams":mean(abs(r["error_grams"])for r in clean),
            "all_measured_target_details_and_raw_transcripts":reviews}
    write(RUN/"free_review.json",result)
    groups=defaultdict(list)
    for r in scored:
        if r["dataset"]=="nutrition5k_side":
            groups[r["group"]].append(abs(r["grams"]-r["actual"])-abs(r["class_median"]-r["actual"]))
    units=sorted(groups)
    diffs=[mean(groups[g]) for g in units]
    rng=random.Random(20261122)
    cluster,pooled=[],[]
    for _ in range(20000):
        sampled=rng.choices(units,k=len(units))
        cluster.append(mean(mean(groups[g]) for g in sampled))
        pooled.append(mean(d for g in sampled for d in groups[g]))
    cluster.sort();pooled.sort()
    ci={"n_frames":sum(map(len,groups.values())),"sessions":len(units),"samples":20000,"seed":20261122,
        "difference":"absolute error of conditioned FoodLMM minus absolute error of source training class median, in grams; negative favors FoodLMM",
        "group_balanced_mean_delta":mean(diffs),"group_balanced_95pct_percentile_ci":[percentile(cluster,.025),percentile(cluster,.975)],
        "frame_weighted_mean_delta":mean(x for v in groups.values() for x in v),
        "frame_weighted_95pct_cluster_bootstrap_ci":[percentile(pooled,.025),percentile(pooled,.975)],
        "per_session_deltas":{g:mean(groups[g]) for g in units},
        "limitations":"29 camera-A frames, 16 acquisition sessions. Nutrition5k was an upstream FoodLMM training source. These sessions do not overlap prior local overhead data; individual upstream training membership is unknown."}
    write(RUN/"side_paired_cluster_bootstrap.json",ci)
    print({k:v for k,v in result.items() if k not in ("scope","all_measured_target_details_and_raw_transcripts")})
    print({k:ci[k]for k in ("group_balanced_mean_delta","group_balanced_95pct_percentile_ci","frame_weighted_mean_delta","frame_weighted_95pct_cluster_bootstrap_ci")})


if __name__=="__main__":
    main()
